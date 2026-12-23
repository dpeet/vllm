# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapted from vllm/model_executor/kernels/linear/cute_dsl/ll_bf16.py.

Fused Qwen4Exp mHC down projection + SiLU epilogue, where
columns < lora_rank get `silu(bf16(acc) / hc_count)`, the hc_count
injection-logit columns pass through as `bf16(acc)`, and the pad columns
are never computed. Output is bf16 (ll_bf16's fp32-output bonus is given up
to preserve the production rounding boundary).

The GEMM uses an FMA backend for M <= 4 and a split-K MMA backend beyond,
both with PDL. Above M=48 the model runs the SM100 tcgen05 down+inject+SiLU
kernel (`hc_down_silu_sm100`); elsewhere it uses its Linear module.
"""

import json
import logging
import os
import sys
from collections.abc import Iterable
from functools import lru_cache, partial
from typing import Any

import torch

from vllm.platforms import current_platform

logger = logging.getLogger(__name__)

# The fused kernel stops winning past M ~ 64 on Qwen3.8-Next-Flash.
MAX_FUSED_M = 48

# Split-K configs tuned on SM100f for Qwen3.8-Flash-Next (K=10240, N=324).
_SM100F_TUNED_SPLITK: dict[int, tuple[int, int, int]] = {
    **{m: (6, 5, 8) for m in range(5, 17)},
    **{m: (6, 5, 16) for m in range(17, 33)},
    **{m: (6, 4, 16) for m in range(33, MAX_FUSED_M + 1)},
}

# Split-K configs for SM12x, measured on SM120 and SM121 (K = 8192, 10240).
_SM120F_TUNED_SPLITK: dict[int, tuple[int, int, int]] = {
    **{m: (2, 5, 8) for m in range(5, 17)},
    **{m: (2, 4, 16) for m in range(17, MAX_FUSED_M + 1)},
}

# FMA: (backend, M, K, threadblock_size[, weight tiles read before the PDL wait,
# maxrregcount, early trigger]); MMA: (backend, split_k, stages, tile_n[, early
# trigger]).
CompileKey = tuple[Any, ...]

# Rows -> compile key on SM90 for K = 10240 (hidden 2560), measured on H200
# between the real combine+norm and up + gate mix. Rows not listed keep the
# default dispatch.
SM90_PLANS: dict[int, CompileKey] = {4: ('fma', 4, 10240, 128, 5, 128, True), 5: ('mma', 8, 5, 32, True), 6: ('mma', 8, 5, 16, True), 7: ('mma', 8, 5, 32, True), 12: ('mma', 8, 5, 16, True), 14: ('mma', 8, 5, 16, True), 16: ('mma', 8, 5, 16, True), 18: ('mma', 5, 5, 32, True), 20: ('mma', 5, 5, 32, True), 21: ('mma', 5, 5, 32, True), 24: ('mma', 5, 5, 32, True), 28: ('mma', 5, 5, 32, True)}
# The same table as JSON, because the fastest plans differ between GPUs.
SM90_PLANS_ENV = "QWEN4EXP_HC_DOWN_PLANS"
_PLAN_FIELDS = {
    "fma": {"threads": int, "ahead": int, "regs": int, "early": bool},
    "mma": {"split": int, "stages": int, "tile_n": int, "early": bool},
}


def parse_sm90_plans(raw: str) -> dict[int, CompileKey]:
    """Parse QWEN4EXP_HC_DOWN_PLANS: `{"<rows>": {"kind": "fma" or "mma", ...}}`.

    A plan sets every field of its kind in `_PLAN_FIELDS`. Anything else raises,
    because a dropped plan would look like one that did not help.
    """
    try:
        entries = json.loads(raw).items()
    except (AttributeError, ValueError) as e:
        raise ValueError(f"{SM90_PLANS_ENV}: not a JSON object: {e}") from None
    plans: dict[int, CompileKey] = {}
    for rows, entry in entries:
        given = dict(entry) if isinstance(entry, dict) else {}
        kind = given.pop("kind", None)
        fields = _PLAN_FIELDS.get(kind, {})
        # `type` instead of isinstance, because bool is an int.
        types = {name: type(value) for name, value in given.items()}
        if not fields or types != fields or not 1 <= int(rows) <= MAX_FUSED_M:
            raise ValueError(f"{SM90_PLANS_ENV}: bad plan for {rows} rows: {entry!r}")
        values = [given[name] for name in fields]
        plans[int(rows)] = (
            ("fma", int(rows), 10240, *values) if kind == "fma" else ("mma", *values)
        )
    return plans


class HcDownSiluGemm:
    """Dispatch/compile cache for the fused mHC down+SiLU GEMM."""

    def __init__(
        self, rank: int, hc: int, k: int, *, prefetch_pdl_weights: bool = False
    ) -> None:
        self.rank = rank
        self.hc = hc
        self.k = k
        self._prefetch_pdl_weights = prefetch_pdl_weights
        self._splitk_plans = (
            _SM120F_TUNED_SPLITK
            if current_platform.is_device_capability_family(120)
            else _SM100F_TUNED_SPLITK
        )
        self._sm90_plans: dict[int, CompileKey] = {}
        if k == 10240 and current_platform.is_device_capability(90):
            raw = os.environ.get(SM90_PLANS_ENV)
            self._sm90_plans = parse_sm90_plans(raw) if raw else SM90_PLANS
            logger.info("HC down projection plans: %s", self._sm90_plans)
        self._compiled: dict[CompileKey, Any] = {}
        self._warmup_m: set[int] = set()
        self._warmup_registered = False

    def dispatch(self, m: int) -> CompileKey:
        if m in self._sm90_plans:
            return self._sm90_plans[m]
        if m <= 4 or self.k < 2048:
            return ("fma", m, self.k, 128)
        return ("mma", *self._splitk_plans[m])

    def compile(self, compile_key: CompileKey) -> None:
        if compile_key in self._compiled:
            return

        from vllm.model_executor.warmup.cutedsl_aot_cache import cached_cute_compile

        if compile_key[0] == "mma":
            from . import _hc_down_silu_mma as kernel_module

            options = "--enable-tvm-ffi"
        else:
            from . import _hc_down_silu_fma as kernel_module  # type: ignore[no-redef]

            regs = compile_key[5] if len(compile_key) > 4 else 64
            options = f"--enable-tvm-ffi --ptxas-options -maxrregcount={regs}"
        # rank, hc and the prefetch flag are baked into the kernel while N and K
        # are sym_int (the MMA key doesn't even carry K), so all of them key it.
        self._compiled[compile_key] = cached_cute_compile(
            "qwen4-exp-hc-down-silu",
            (
                self.rank,
                self.hc,
                self.k,
                self._prefetch_pdl_weights,
                compile_key,
                options,
            ),
            partial(self._compile_uncached, compile_key, options),
            (sys.modules[__name__], kernel_module),
        )
        logger.debug("Compiled hc_down_silu: %s", compile_key)

    def _compile_uncached(self, compile_key: CompileKey, options: str) -> Any:
        import cutlass.cute as cute
        from cutlass import BFloat16
        from quack.compile_utils import make_fake_tensor

        N = cute.sym_int()
        gemm: Any
        extra_args: tuple[int, ...]
        if compile_key[0] == "mma":
            from ._hc_down_silu_mma import HcDownSiluMma

            split_k, num_stages, tile_n = compile_key[1:4]
            M, K = cute.sym_int(), cute.sym_int()
            gemm = HcDownSiluMma(
                tile_n=tile_n,
                num_stages=num_stages,
                split_k=split_k,
                rank=self.rank,
                hc=self.hc,
                early_trigger=len(compile_key) > 4 and compile_key[4],
            )
            extra_args = ()
        else:
            from ._hc_down_silu_fma import HcDownSiluFma

            M, K, threadblock_size = compile_key[1:4]
            ahead = compile_key[4] if len(compile_key) > 4 else None
            gemm = HcDownSiluFma(
                k=K,
                threadblock_size=threadblock_size,
                prefetch_pdl_weights=(
                    self._prefetch_pdl_weights if ahead is None else ahead > 0
                ),
                rank=self.rank,
                hc=self.hc,
                early_trigger=len(compile_key) > 6 and compile_key[6],
            )
            if ahead is not None:
                gemm.main_prefetch_tiles = min(gemm.main_tiles, ahead)
            extra_args = (M, K, 1)  # runtime N placeholder

        hidden_states = make_fake_tensor(BFloat16, (M, K), divisibility=8)
        router_weight = make_fake_tensor(BFloat16, (N, K), divisibility=8)
        output = make_fake_tensor(BFloat16, (M, N), divisibility=1)
        return cute.compile(
            gemm,
            hidden_states,
            router_weight,
            output,
            *extra_args,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=options,
        )

    def request_warmup(self, m_values: Iterable[int]) -> None:
        m_values = set(m_values)
        if not m_values:
            return
        self._warmup_m.update(m_values)
        if self._warmup_registered:
            return
        from vllm.model_executor.warmup.cutedsl_warmup import (
            register_cutedsl_warmup_provider,
        )

        register_cutedsl_warmup_provider(self)
        self._warmup_registered = True

    def get_cutedsl_warmup_compile_units(self):
        from vllm.model_executor.warmup.cutedsl_warmup import CuTeDSLCompileUnit

        return tuple(
            CuTeDSLCompileUnit(
                name="Qwen4Exp HC down+SiLU GEMM",
                key=(
                    "qwen4-exp-hc-down-silu",
                    self.rank,
                    self.hc,
                    self.k,
                    self._prefetch_pdl_weights,
                    compile_key,
                ),
                compile=partial(self.compile, compile_key),
            )
            for compile_key in dict.fromkeys(
                self.dispatch(m) for m in sorted(self._warmup_m)
            )
        )

    def __call__(
        self,
        hidden_states: torch.Tensor,  # [M, K] bf16
        router_weight: torch.Tensor,  # [N, K] bf16
    ) -> torch.Tensor:  # [M, N] bf16
        M = hidden_states.shape[0]
        N = router_weight.shape[0]
        n_compute = self.rank + self.hc
        w_gemm = router_weight[:n_compute]
        compile_key = self.dispatch(M)
        self.compile(compile_key)
        kernel = self._compiled[compile_key]

        output = torch.empty(M, N, dtype=torch.bfloat16, device=hidden_states.device)
        out_gemm = output[:, :n_compute]
        if compile_key[0] == "mma":
            kernel(hidden_states, w_gemm, out_gemm)
        else:
            kernel(hidden_states, w_gemm, out_gemm, n_compute)
        return output


@lru_cache
def _get_kernel(
    rank: int, hc: int, k: int, prefetch_pdl_weights: bool = False
) -> HcDownSiluGemm:
    return HcDownSiluGemm(rank, hc, k, prefetch_pdl_weights=prefetch_pdl_weights)


def hc_down_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    rank: int,
    hc: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Qwen4Exp HC down projection + SiLU.

    Args:
        x: Normalized hyper-hidden input, [M, K].
        weight: Merged down+inject weight, [N, K].
        rank: Number of low-rank output columns.
        hc: Number of injection-logit output columns.

    Returns:
        LoRA activations [M, rank] and injection logits [M, hc].

    """
    kernel = _get_kernel(rank, hc, weight.shape[1], x.shape[0] <= 3)
    output = kernel(x, weight)
    return output[:, :rank], output[:, rank : rank + hc]


def request_hc_down_silu_warmup(
    m_values: Iterable[int], rank: int, hc: int, k: int
) -> None:
    """Precompile the fused kernels for CUDA-graph capture token counts.

    Args:
        m_values: Token counts the model may capture CUDA graphs for; values
            outside the fused dispatch range are ignored.
        rank: Number of low-rank output columns.
        hc: Number of injection-logit output columns.
        k: Input feature size.

    """
    if not current_platform.has_device_capability(90) or k % 8 != 0:
        return
    m_set = {int(m) for m in m_values if 1 <= m <= MAX_FUSED_M}
    # M <= 3 dispatches to the weight-prefetching PDL variant.
    prefetch_ms = {1, 2, 3}
    _get_kernel(rank, hc, k, True).request_warmup(m_set & prefetch_ms)
    _get_kernel(rank, hc, k, False).request_warmup(m_set - prefetch_ms)


__all__ = [
    "MAX_FUSED_M",
    "hc_down_silu",
    "request_hc_down_silu_warmup",
]
