# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode-time fusions around Qwen4Exp's routed experts on Hopper (SM90, TP1).

At decode row counts the routed branch sets the step time, and around its two
GEMMs it runs six short kernels. Each fix has its own switch, "1" or "0" in the
environment, which falls back to `_DEFAULTS`:

- `QWEN4EXP_FUSED_ROUTE`: top-k, block alignment and token sort in one launch.
- `QWEN4EXP_FUSED_REDUCE`: the routed weighted sum runs inside the next
  HyperConnection combine+norm instead of as its own launch.
- `QWEN4EXP_EXPERT_EARLY`: the expert GEMMs and the activation between them
  launch while the kernel before each one still runs (PDL).
- `QWEN4EXP_EXPERT_TILES`: measured Humming tiles for the expert GEMMs, from
  `QWEN4EXP_EXPERT_TILE_PLANS` or else `EXPERT_TILES`.
- `QWEN4EXP_COMBINE_PRELOAD`: HyperConnection combine+norm reads the residual
  before it waits for the kernel in front of it (used in `hyperconnection.py`).
- `QWEN4EXP_GEMM_EARLY`: the skinny BF16 GEMMs let the next kernel launch once
  their inputs are ready (used in `skinny_gemm.py`).
- `QWEN4EXP_HC_BOUNDARY`: a HyperConnection boundary in two launches
  (`ops/hc_boundary.py`); it replaces the combine+norm, down and up kernels.
- `QWEN4EXP_L2_PREFETCH`: weights brought into L2 while HBM is idle, by the plans
  in `l2_prefetch.py`.

All but the expert tiles and the boundary are written to be bit-identical to the
kernels they replace.
"""

import ctypes
import json
import os
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

logger = init_logger(__name__)

_DEFAULTS = {
    "QWEN4EXP_FUSED_ROUTE": "1",
    "QWEN4EXP_FUSED_REDUCE": "1",
    "QWEN4EXP_EXPERT_EARLY": "1",
    "QWEN4EXP_EXPERT_TILES": "1",
    "QWEN4EXP_COMBINE_PRELOAD": "0",
    "QWEN4EXP_GEMM_EARLY": "1",
    "QWEN4EXP_HC_BOUNDARY": "0",
    "QWEN4EXP_L2_PREFETCH": "0",
}

# The route kernel is one CTA with a warp per token, and a CTA holds 32 warps.
MAX_ROWS = 32
# Most rows whose expert GEMMs and activation launch early. At 20 rows the early
# launch lost 0.2 to 0.8 us a layer in all five H100 runs.
EARLY_MAX_ROWS = 16
NUM_EXPERTS = 512
TOP_K = 10

# sublayer -> (first row count, last row count, Humming tuning config)
ExpertTiles = dict[str, list[tuple[int, int, dict[str, Any]]]]
EXPERT_TILES: ExpertTiles = {'w13': [(4, 4, {'mma_type': 'mma', 'block_shape': [8, 128, 128], 'warp_shape': [8, 32, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 4, 'num_ctas_per_sm': 3, 'use_pdl': True}), (5, 5, {'mma_type': 'mma', 'block_shape': [8, 128, 128], 'warp_shape': [8, 32, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 4, 'num_ctas_per_sm': 3, 'use_pdl': True}), (6, 6, {'mma_type': 'mma', 'block_shape': [8, 256, 128], 'warp_shape': [8, 64, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 3, 'num_ctas_per_sm': 2, 'use_pdl': True}), (7, 7, {'mma_type': 'mma', 'block_shape': [8, 256, 128], 'warp_shape': [8, 64, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 3, 'num_ctas_per_sm': 2, 'use_pdl': True}), (16, 16, {'mma_type': 'mma', 'block_shape': [8, 256, 128], 'warp_shape': [8, 64, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 3, 'num_ctas_per_sm': 2, 'use_pdl': True}), (20, 20, {'mma_type': 'mma', 'block_shape': [8, 128, 256], 'warp_shape': [8, 64, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 4, 'num_ctas_per_sm': 2, 'use_pdl': True}), (24, 24, {'mma_type': 'mma', 'block_shape': [8, 256, 128], 'warp_shape': [8, 64, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 3, 'num_ctas_per_sm': 3, 'use_pdl': True}), (28, 28, {'mma_type': 'mma', 'block_shape': [8, 128, 256], 'warp_shape': [8, 64, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 3, 'num_ctas_per_sm': 2, 'use_pdl': False})], 'w2': [(4, 4, {'mma_type': 'mma', 'block_shape': [8, 256, 64], 'warp_shape': [8, 32, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 4, 'num_ctas_per_sm': 3, 'use_pdl': True}), (5, 5, {'mma_type': 'mma', 'block_shape': [8, 256, 64], 'warp_shape': [8, 32, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 3, 'num_ctas_per_sm': 3, 'use_pdl': True}), (6, 6, {'mma_type': 'mma', 'block_shape': [8, 256, 64], 'warp_shape': [8, 32, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 4, 'num_ctas_per_sm': 3, 'use_pdl': True}), (7, 7, {'mma_type': 'mma', 'block_shape': [8, 256, 64], 'warp_shape': [8, 32, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 6, 'num_ctas_per_sm': 2, 'use_pdl': True}), (16, 16, {'mma_type': 'mma', 'block_shape': [8, 256, 64], 'warp_shape': [8, 32, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 6, 'num_ctas_per_sm': 2, 'use_pdl': True}), (20, 20, {'mma_type': 'mma', 'block_shape': [8, 256, 64], 'warp_shape': [8, 32, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 6, 'num_ctas_per_sm': 3, 'use_pdl': True}), (24, 24, {'mma_type': 'mma', 'block_shape': [8, 256, 64], 'warp_shape': [8, 64, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 3, 'num_ctas_per_sm': 3, 'use_pdl': True}), (28, 28, {'mma_type': 'mma', 'block_shape': [8, 256, 64], 'warp_shape': [8, 64, 64], 'use_stream_k': False, 'use_f16_accum': False, 'num_stages': 4, 'num_ctas_per_sm': 3, 'use_pdl': True})]}
# The same table as JSON, because the fastest tiles differ between GPUs.
EXPERT_TILE_PLANS_ENV = "QWEN4EXP_EXPERT_TILE_PLANS"

# Selection and weights follow `topkGating` with FULL_WARP_SELECT in
# csrc/moe/topk_softmax_kernels.cu operation for operation, so that ids, order
# and weight bits match it. The alignment writes what `moe_align_block_size`
# writes, with each expert's tokens in ascending order (there it is a race).
ROUTE_SRC = r"""
#define LANES 32
#define VPT (NUM_EXPERTS / LANES)
#define PER_LOAD 8
#define MAX_ROUTES (MAX_ROWS * TOP_K)
#define GROUPS (NUM_EXPERTS / LANES)
#ifndef GRID_WAIT
#define GRID_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define GRID_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")
#endif

__device__ __forceinline__ bool not_finite(float x) {
  return (__float_as_uint(x) & 0x7f800000u) == 0x7f800000u;
}

extern "C" __global__ void qwen4_exp_route(
    const unsigned short* __restrict__ logits, const bool* __restrict__ is_padding,
    float* __restrict__ weights, int* __restrict__ ids, int* __restrict__ sorted_ids,
    int* __restrict__ block_experts, int* __restrict__ num_padded, int num_rows) {
  __shared__ unsigned chosen_by[NUM_EXPERTS];  // one bit per row
  __shared__ int first_block[NUM_EXPERTS];     // within the expert's group of 32
  __shared__ int group_blocks[GROUPS];
  __shared__ int blocks_smem[MAX_ROUTES];
  __shared__ int sorted_smem[MAX_ROUTES * BLOCK];
  const int tid = threadIdx.x;
  const int threads = blockDim.x;
  const int lane = tid % LANES;
  const int row = tid / LANES;
  const int routes = num_rows * TOP_K;
  const unsigned full = 0xffffffffu;

  for (int i = tid; i < NUM_EXPERTS; i += threads) chosen_by[i] = 0;
  for (int i = tid; i < routes * BLOCK; i += threads) sorted_smem[i] = routes;
  if (tid < routes) blocks_smem[tid] = -1;
  __syncthreads();

  GRID_WAIT();
  // Lets an expert GEMM with PDL set up; it reads the routes after its own wait.
  GRID_TRIGGER();

  // Lane l holds columns [8l, 8l + 8) of each group of 256.
  float score[VPT];
#pragma unroll
  for (int load = 0; load < VPT / PER_LOAD; ++load) {
    const uint4 v = *reinterpret_cast<const uint4*>(
        logits + row * NUM_EXPERTS + load * LANES * PER_LOAD + lane * PER_LOAD);
    const unsigned words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      score[load * PER_LOAD + 2 * i] = __uint_as_float(words[i] << 16);
      score[load * PER_LOAD + 2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
    }
  }

  float row_max = score[0];
#pragma unroll
  for (int i = 1; i < VPT; ++i) row_max = fmaxf(row_max, score[i]);
#pragma unroll
  for (int mask = LANES / 2; mask > 0; mask /= 2)
    row_max = fmaxf(row_max, __shfl_xor_sync(full, row_max, mask));
  float row_sum = 0;
#pragma unroll
  for (int i = 0; i < VPT; ++i) {
    score[i] = expf(score[i] - row_max);
    row_sum += score[i];
  }
#pragma unroll
  for (int mask = LANES / 2; mask > 0; mask /= 2)
    row_sum += __shfl_xor_sync(full, row_sum, mask);
  const float inv_sum = 1.f / row_sum;

  // Scores are >= +0, so their bits order like the values; + 1 keeps a zero
  // score above the 0 that marks a taken slot.
  unsigned keys[VPT];
#pragma unroll
  for (int i = 0; i < VPT; ++i) {
    score[i] = score[i] * inv_sum;
    if (not_finite(score[i])) score[i] = 0.f;
    keys[i] = __float_as_uint(score[i]) + 1u;
  }
  unsigned best_key, best_expert;
  int best_slot;
  const auto scan = [&]() {
    best_key = keys[0];
    best_slot = 0;
#pragma unroll
    for (int i = 1; i < VPT; ++i) {
      if (keys[i] > best_key) {
        best_key = keys[i];
        best_slot = i;
      }
    }
    best_expert = lane * PER_LOAD + best_slot / PER_LOAD * (LANES * PER_LOAD) +
                  best_slot % PER_LOAD;
  };
  scan();
  float my_score = 0.f, selected_sum = 0.f;
  int my_expert = 0;
  for (int k = 0; k < TOP_K; ++k) {
    const unsigned max_key = __reduce_max_sync(full, best_key);
    const unsigned expert =
        __reduce_min_sync(full, best_key == max_key ? best_expert : 0xffffffffu);
    const float s = __uint_as_float(max_key - 1u);
    selected_sum += s;
    if (lane == k) {
      my_score = s;
      my_expert = static_cast<int>(expert);
    }
    if (best_expert == expert) {
#pragma unroll
      for (int i = 0; i < VPT; ++i) keys[i] = i == best_slot ? 0u : keys[i];
      scan();
    }
  }
  // One thread per route. A row picks an expert at most once, so an expert's
  // tokens in ascending order are its rows in ascending order.
  const bool owner = lane < TOP_K;
  const int expert = is_padding != nullptr && is_padding[row] ? -1 : my_expert;
  if (owner) {
    const float scale = 1.f / (selected_sum > 0.f ? selected_sum : 1.f);
    weights[row * TOP_K + lane] = my_score * scale;
    ids[row * TOP_K + lane] = expert;
    if (expert >= 0) atomicOr(&chosen_by[expert], 1u << row);
  }
  __syncthreads();

  // Each group of 32 experts: blocks before each expert, and the group's total.
  for (int group = row; group < GROUPS; group += num_rows) {
    const int e = group * LANES + lane;
    const int blocks = (__popc(chosen_by[e]) + BLOCK - 1) / BLOCK;
    int through = blocks;
#pragma unroll
    for (int dist = 1; dist < LANES; dist *= 2) {
      const int before = __shfl_up_sync(full, through, dist);
      if (lane >= dist) through += before;
    }
    first_block[e] = through - blocks;
    if (lane == LANES - 1) group_blocks[group] = through;
  }
  __syncthreads();

  if (owner) {
    int total = 0, first = 0;
#pragma unroll
    for (int group = 0; group < GROUPS; ++group) {
      const int n = group_blocks[group];
      total += n;
      first += group < expert / LANES ? n : 0;
    }
    if (expert >= 0) {
      const unsigned rows = chosen_by[expert];
      const int rank = __popc(rows & ((1u << row) - 1u));
      first += first_block[expert];
      sorted_smem[first * BLOCK + rank] = row * TOP_K + lane;
      if (rank % BLOCK == 0) blocks_smem[first + rank / BLOCK] = expert;
    }
    if (tid == 0) *num_padded = total * BLOCK;
  }
  __syncthreads();
  for (int i = tid; i < routes * BLOCK; i += threads) sorted_ids[i] = sorted_smem[i];
  if (tid < routes) block_experts[tid] = blocks_smem[tid];
}
"""
_ROUTE_NAME = "qwen4_exp_route"
_route_functions: dict[tuple[int, int], tuple[Any, Any]] = {}


def switch(name: str) -> bool:
    """One of this module's switches; a value other than 0 or 1 is an error."""
    value = os.environ.get(name, _DEFAULTS[name])
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    return value == "1"


def route_defines(block_size: int) -> list[str]:
    return [
        f"-DNUM_EXPERTS={NUM_EXPERTS}",
        f"-DTOP_K={TOP_K}",
        f"-DMAX_ROWS={MAX_ROWS}",
        f"-DBLOCK={block_size}",
    ]


def load_route_kernel(device: torch.device, block_size: int) -> None:
    """Compile and load the route kernel; a CUDA graph capture may not do it."""
    if (device.index, block_size) in _route_functions:
        return
    from vllm.models.nemotron_shortcut.nvidia.gdp_recur import load_kernels

    (loaded,) = load_kernels(
        device,
        ROUTE_SRC,
        f"{_ROUTE_NAME}.cu",
        route_defines(block_size),
        (_ROUTE_NAME,),
    )
    _route_functions[device.index, block_size] = loaded


def small_batch_route(
    logits: torch.Tensor, block_size: int, is_padding: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Softmax top-k with renormalized weights, plus the expert GEMMs' blocks.

    Returns `(topk_weights, topk_ids)` as `fused_topk` does. The alignment is
    attached to `topk_ids`, where `moe_align_block_size` finds it.
    """
    from cuda.bindings import driver as cu

    rows, device = logits.shape[0], logits.device
    routes = rows * TOP_K

    def ints(*shape: int) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.int32, device=device)

    weights = torch.empty(rows, TOP_K, dtype=torch.float32, device=device)
    ids, sorted_ids = ints(rows, TOP_K), ints(routes * block_size)
    block_experts, num_padded = ints(routes), ints(1)

    fn, _ = _route_functions[device.index, block_size]
    buffers = (logits, is_padding, weights, ids, sorted_ids, block_experts, num_padded)
    params = [ctypes.c_void_p(None if b is None else b.data_ptr()) for b in buffers]
    num_rows = ctypes.c_int(rows)
    addresses = (ctypes.c_void_p * (len(params) + 1))(
        *(ctypes.addressof(p) for p in params), ctypes.addressof(num_rows)
    )

    # The kernel waits for its producer itself, so it may launch early.
    pdl = cu.CUlaunchAttribute()
    kinds = cu.CUlaunchAttributeID
    pdl.id = kinds.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    pdl.value.programmaticStreamSerializationAllowed = 1
    config = cu.CUlaunchConfig()
    config.gridDimX, config.gridDimY, config.gridDimZ = 1, 1, 1
    config.blockDimX, config.blockDimY, config.blockDimZ = 32 * rows, 1, 1
    config.sharedMemBytes = 0
    config.hStream = cu.CUstream(torch.cuda.current_stream(device).cuda_stream)
    config.attrs, config.numAttrs = [pdl], 1
    (err,) = cu.cuLaunchKernelEx(config, fn, ctypes.addressof(addresses), 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{_ROUTE_NAME} launch failed: {err}")

    ids.precomputed_alignment = (  # type: ignore[attr-defined]
        block_size,
        NUM_EXPERTS,
        (sorted_ids, block_experts, num_padded),
    )
    return weights, ids


class SmallBatchRouter:
    """Routes the row counts whose expert tiles are known; `None` otherwise."""

    def __init__(self, block_sizes: dict[int, int]) -> None:
        self.block_sizes = block_sizes

    def __call__(
        self, logits: torch.Tensor, indices_type: torch.dtype | None
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        rows = logits.shape[0]
        block_size = self.block_sizes.get(rows)
        if (
            block_size is None
            or envs.VLLM_BATCH_INVARIANT
            or logits.dtype != torch.bfloat16
            or logits.shape[1] != NUM_EXPERTS
            or not logits.is_contiguous()
            or logits.data_ptr() % 16
            or indices_type not in (None, torch.int32)
        ):
            return None
        return small_batch_route(logits, block_size, get_moe_padding_mask(rows))


def parse_expert_tiles(raw: str) -> ExpertTiles:
    """Parse QWEN4EXP_EXPERT_TILE_PLANS.

    It is `{"w13": [[first rows, last rows, plan], ...], "w2": [...]}`. Anything
    that could not apply raises, because a dropped plan would look like one that
    did not help.
    """

    def fail(message: str) -> ValueError:
        return ValueError(f"{EXPERT_TILE_PLANS_ENV}: {message}")

    try:
        tiles = json.loads(raw)
    except ValueError as e:
        raise fail(f"not valid JSON: {e}") from None
    if not isinstance(tiles, dict) or not tiles or set(tiles) - set(EXPERT_TILES):
        raise fail(f"expected an object with the keys {sorted(EXPERT_TILES)}")
    table: ExpertTiles = {}
    for name in EXPERT_TILES:
        table[name], covered = [], set()
        for entry in tiles.get(name, []):
            try:
                first, last, plan = entry
                rows = range(first, last + 1)
                shapes = [plan["block_shape"], plan["warp_shape"]]
            except (KeyError, TypeError, ValueError):
                raise fail(
                    f"{name} entry {entry!r} is not [first, last, plan]"
                ) from None
            if not rows or first < 1 or last > MAX_ROWS or covered.intersection(rows):
                raise fail(
                    f"{name} rows {first} to {last} are empty, taken or too many"
                )
            if any(len(shape) != 3 for shape in shapes):
                raise fail(f"{name} entry {entry!r} has a shape without 3 sizes")
            covered.update(rows)
            table[name].append((first, last, plan))
    return table


def block_size_for(table: list, routes: int) -> int | None:
    """Rows per block of the tuning config that serves `routes` routed rows."""
    return next((c["block_shape"][0] for lo, hi, c in table if lo < routes <= hi), None)


def merge_tiles(ours: list[tuple[int, int, dict]], table: list) -> list:
    """Humming's tuning table with our row counts replaced, as `(lo, hi]` routes."""
    rows: list[tuple[int, int, dict]] = [
        *(((lo - 1) * TOP_K, hi * TOP_K, plan) for lo, hi, plan in ours),
        *(tuple(entry) for entry in table),
    ]
    edges = sorted({edge for lo, hi, _ in rows for edge in (lo, hi)})
    return [
        [lo, hi, next(plan for a, b, plan in rows if a <= lo and hi <= b)]
        for lo, hi in zip(edges, edges[1:])
    ]


def launch_early(table: list) -> list:
    """The tuning table with PDL on up to EARLY_MAX_ROWS rows,
    unless a plan sets `use_pdl` itself.

    Humming's SM90 heuristics leave PDL off. With it an indexed GEMM waits for
    the kernel before it, then reads routes and activations, so results are the
    same; only its launch overlaps.
    """
    split = merge_tiles([], [*table, (0, EARLY_MAX_ROWS * TOP_K, None)])
    return [
        [lo, hi, {"use_pdl": True} | plan if hi <= EARLY_MAX_ROWS * TOP_K else plan]
        for lo, hi, plan in split
    ]


def _install_tuning(experts: "HummingIndexedExperts", on: list[str]) -> None:
    raw = os.environ.get(EXPERT_TILE_PLANS_ENV)
    for name, tiles in (parse_expert_tiles(raw) if raw else EXPERT_TILES).items():
        table = getattr(experts, f"{name}_tuning_config")
        if "QWEN4EXP_EXPERT_TILES" in on:
            table = merge_tiles(tiles, table)
            logger.info_once("Expert GEMM %s: %d tile plans", name, len(tiles))
        if "QWEN4EXP_EXPERT_EARLY" in on:
            table = launch_early(table)
        setattr(experts, f"{name}_tuning_config", table)
        setattr(experts, f"{name}_tuning_config_str", json.dumps(table))
    if "QWEN4EXP_EXPERT_EARLY" in on:
        experts.activation_early_max_rows = EARLY_MAX_ROWS * TOP_K


def enable_hopper_moe(runner: "MoERunner") -> "HummingIndexedExperts | None":
    """Apply the switched-on fixes to one MoE layer, after its weights load.

    Returns the experts when they leave their weighted sum to the caller.
    """
    on = [name for name in _DEFAULTS if switch(name)]
    if not on or not current_platform.is_device_capability(90):
        return None
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        FusedTopKRouter,
    )

    kernel = getattr(runner.routed_experts.quant_method, "moe_kernel", None)
    experts = getattr(kernel, "fused_experts", None)
    if type(experts) is not HummingIndexedExperts:
        return None  # the MTP draft layer runs on FlashInfer
    config = experts.moe_config
    if (
        config.num_experts != NUM_EXPERTS
        or config.num_local_experts != NUM_EXPERTS
        or config.experts_per_token != TOP_K
        or config.is_lora_enabled
    ):
        return None
    _install_tuning(experts, on)
    router = runner.router
    if (
        "QWEN4EXP_FUSED_ROUTE" in on
        and type(router) is FusedTopKRouter
        and router.scoring_func == "softmax"
        and router.renormalize
    ):
        table = experts.w13_tuning_config
        sizes = {m: block_size_for(table, m * TOP_K) for m in range(1, MAX_ROWS + 1)}
        known = {rows: size for rows, size in sizes.items() if size is not None}
        device = torch.device("cuda", torch.accelerator.current_device_index())
        for size in set(known.values()):
            load_route_kernel(device, size)
        router.small_batch_router = SmallBatchRouter(known)
    if "QWEN4EXP_FUSED_REDUCE" in on:
        experts.defer_reduce_max_rows = MAX_ROWS
    logger.info_once("Hopper MoE fixes on: %s", ", ".join(on))
    return experts if experts.defer_reduce_max_rows else None
