# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""INT8 copies of BF16 projections for small decode batches. Off by default.

A decode step reads each projection's whole weight for a handful of rows, so
its time is the weight's size over memory bandwidth, and an INT8 copy halves
it. This is quantization, not rounding: outputs move by about 1%. Larger
batches keep the BF16 weight, which stays loaded.
"""

import json
import os
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Projection name -> (outputs, inputs) of its weight.
SHAPES = {
    "gdn_in": (16384, 2560),
    "attn_in": (13952, 2560),
    "out": (2560, 6144),
    "head": (248320, 2560),
}
MAX_ROWS = 32
GROUP_SIZE = 128
# BF16's own output error is about 0.0017 and INT8's about 0.01 on the
# checkpoint's weights, so more than this means a wrongly packed weight.
MAX_ERROR = 0.03


def _plan(
    block: tuple[int, int, int], warp: tuple[int, int, int], stages: int, per_sm: int
) -> dict[str, Any]:
    return {
        "mma_type": "mma",
        "use_stream_k": False,
        "use_f16_accum": False,
        "block_shape": list(block),
        "warp_shape": list(warp),
        "num_stages": stages,
        "num_ctas_per_sm": per_sm,
    }


# Projection name -> plan up to 8 rows, plan up to `MAX_ROWS`: the fastest of
# up to 200 layouts at 4 to 7 and 20 to 24 rows on an H100, without the
# stream-K ones, which sum in random order. None: BF16 is faster there.
PLANS: dict[str, tuple[dict[str, Any], dict[str, Any] | None]] = {
    "gdn_in": (
        _plan((8, 64, 128), (8, 32, 64), 3, 4),
        _plan((32, 64, 128), (16, 64, 64), 3, 4),
    ),
    "attn_in": (
        _plan((8, 64, 128), (8, 32, 64), 3, 2),
        _plan((32, 64, 128), (16, 64, 64), 3, 2),
    ),
    "out": (_plan((8, 64, 256), (8, 32, 64), 4, 1), None),
    "head": (
        _plan((8, 128, 64), (8, 32, 64), 3, 2),
        _plan((32, 64, 128), (16, 64, 64), 3, 4),
    ),
}


def enabled_names() -> list[str]:
    return [n for n in os.environ.get("QWEN4EXP_INT8_PROJ", "").split(",") if n]


def enabled_shapes() -> set[tuple[int, int]]:
    names = enabled_names()
    if unknown := set(names) - set(SHAPES):
        raise ValueError(f"QWEN4EXP_INT8_PROJ: unknown {sorted(unknown)}")
    return {SHAPES[n] for n in names}


def pack_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric 8-bit codes, four to an int32 with an offset of 128, and one
    scale per `GROUP_SIZE` weights of a row."""
    # By slices: the LM head in FP32 alone is 2.4 GiB, too much on an 80 GB card.
    parts = [_pack_rows(rows) for rows in weight.split(8192)]
    return torch.cat([p for p, _ in parts]), torch.cat([s for _, s in parts])


def _pack_rows(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    groups = weight.float().unflatten(1, (-1, GROUP_SIZE))
    scale = (groups.abs().amax(-1) / 127).clamp_min(1e-12).to(torch.bfloat16)
    codes = (groups / scale.float()[..., None]).round().clamp(-127, 127)
    codes = codes.flatten(1).to(torch.int32) + 128
    packed = (
        codes[:, 0::4]
        | codes[:, 1::4] << 8
        | codes[:, 2::4] << 16
        | codes[:, 3::4] << 24
    )
    return packed.to(torch.int32), scale


class Int8Projection:
    def __init__(self, weight: torch.Tensor) -> None:
        from humming.kernel.humming import HummingKernel

        from vllm.utils.humming import (
            BaseWeightSchema,
            HummingInputSchema,
            create_humming_locks,
            prepare_and_transform_humming_tensors,
        )

        self.shape_n, self.shape_k = weight.shape
        name = next(n for n, shape in SHAPES.items() if shape == tuple(weight.shape))
        self.small_plan, self.large_plan = PLANS[name]
        self.max_rows = MAX_ROWS if self.large_plan else 8
        packed, scale = pack_int8(weight)
        schema, tensors = BaseWeightSchema.from_config(
            {
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "type": "int",
                "num_bits": 8,
                "strategy": "group",
                "group_size": GROUP_SIZE,
                "symmetric": True,
            }
        ).convert_humming(
            {"weight_packed": packed, "weight_scale": scale},
            [self.shape_n],
            [self.shape_k],
            torch.bfloat16,
            device=weight.device,
        )
        self.config, tensors = prepare_and_transform_humming_tensors(
            tensors,
            shape_n=self.shape_n,
            shape_k=self.shape_k,
            weight_schema=schema,
            input_schema=HummingInputSchema(),
            has_bias=False,
            torch_dtype=torch.bfloat16,
            device=weight.device,
        )
        self.weight = tensors["weight"]
        self.weight_scale = tensors["weight_scale"]
        self.locks = create_humming_locks(weight.device)
        self.compute = json.dumps(
            {
                "use_batch_invariant": False,
                "use_f16_accum": False,
                "gemm_type": "dense",
            }
        )
        for plan in filter(None, (self.small_plan, self.large_plan)):
            HummingKernel.prepare_kernels(
                self.config.to_str(), self.compute, json.dumps(plan), weight.device
            )
        self._check(weight)

    def takes(self, x: torch.Tensor) -> bool:
        return (
            x.dim() == 2
            and 0 < x.shape[0] <= self.max_rows
            and x.shape[1] == self.shape_k
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from vllm.utils.humming import humming_forward

        out = torch.empty(
            (x.shape[0], self.shape_n), dtype=torch.bfloat16, device=x.device
        )
        humming_forward(
            self.config,
            inputs=x,
            weight=self.weight,
            weight_scale=self.weight_scale,
            outputs=out,
            locks=self.locks,
            compute_config=self.compute,
            tuning_config=json.dumps(
                self.small_plan if x.shape[0] <= 8 else self.large_plan
            ),
            use_pdl=False,
        )
        return out

    def _check(self, weight: torch.Tensor) -> None:
        for rows in (5, self.max_rows):
            gen = torch.Generator(weight.device).manual_seed(rows)
            x = torch.randn(rows, self.shape_k, device=weight.device, generator=gen)
            x = x.to(torch.bfloat16)
            want = torch.nn.functional.linear(x, weight).float()
            error = ((self(x).float() - want).norm() / want.norm()).item()
            if not error < MAX_ERROR:
                raise RuntimeError(
                    f"INT8 copy of a {tuple(weight.shape)} projection is off by "
                    f"{error:.3f} at {rows} rows"
                )


def make_int8_copy(weight: torch.Tensor) -> Int8Projection | None:
    if (
        tuple(weight.shape) not in enabled_shapes()
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
    ):
        return None
    logger.info_once(
        "INT8 decode copies of BF16 projections: %s",
        ", ".join(enabled_names()),
    )
    return Int8Projection(weight)


__all__ = ["Int8Projection", "make_int8_copy", "pack_int8"]
