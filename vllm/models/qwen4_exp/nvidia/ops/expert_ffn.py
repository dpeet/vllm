# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp's routed experts in two launches on SM90, for decode row counts.

Humming runs an expert block (one expert and up to eight token rows) as a gate_up
GEMM, an activation and a down GEMM. At decode most blocks hold one or two rows, so
the step waits for INT4 weights, and those kernels read them at half to two thirds
of what HBM delivers. Here one source builds two kernels that differ in shape:

- `qwen4_exp_expert_up`: `silu(gate) * up`, 640 columns per route.
- `qwen4_exp_expert_down`: 2560 columns per route.

A block is split over ten CTAs by output columns. In each, one warp streams weights,
scales and inputs through a ring in shared memory with bulk copies, and eight warps
decode and multiply. The weights stay in the layout Humming's repack leaves for BF16
inputs: for every 16 input columns, 512 bytes per 64 output columns, of which a lane
takes 16, its part of four MMAs.

Values are rounded where Humming rounds them; only the order of the sums differs.
"""

import ctypes
from typing import Any

import torch

HIDDEN, INNER, TOP_K, BLOCK_ROWS = 2560, 640, 10, 8
MAX_ROWS = 32

FFN_SRC = r"""
typedef unsigned long long u64;
#ifndef HOST
#define GRID_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define GRID_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")
#define WARP_SYNC() asm volatile("bar.warp.sync 0xffffffff;" ::: "memory")
#define SMEM(type, name) __shared__ type name

__device__ __forceinline__ unsigned local(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void bar_init(u64* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(local(bar)), "r"(count)
               : "memory");
}
__device__ __forceinline__ void bar_init_done() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
// Arrive, and hold the phase open until `bytes` have landed.
__device__ __forceinline__ void bar_expect(u64* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(
                   local(bar)),
               "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void bar_arrive(u64* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(local(bar))
               : "memory");
}
__device__ __forceinline__ void bar_wait(u64* bar, int parity) {
  int done;
  do {
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
        "selp.s32 %0, 1, 0, p;\n\t}"
        : "=r"(done)
        : "r"(local(bar)), "r"(parity)
        : "memory");
  } while (!done);
}
__device__ __forceinline__ void bulk(void* dst, const void* src, int bytes, u64* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1], %2, [%3];" ::"r"(local(dst)),
      "l"(src), "r"(bytes), "r"(local(bar))
      : "memory");
}
__device__ __forceinline__ unsigned bf16(float x) {
  unsigned short r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float rcp(float x) {
  asm("rcp.approx.ftz.f32 %0, %0;" : "+f"(x));
  return x;
}
__device__ __forceinline__ float exp2(float x) {
  asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(x));
  return x;
}
// Two offset-binary nibbles, in bits 0-3 and 16-19, as BF16 values - 8: 128 + n is
// exact with n in the low mantissa bits, and so is the subtraction of 136.
__device__ __forceinline__ unsigned decode(unsigned nibbles) {
  unsigned r = (nibbles & 0x000f000fu) | 0x43004300u;
  asm("fma.rn.bf16x2 %0, %0, %1, %2;" : "+r"(r) : "r"(0x3f803f80u), "r"(0xc308c308u));
  return r;
}
// C[16, 8] += A[16, 16] * B[16, 8], spread over a warp as the PTX ISA lays it out.
__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                    unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

#define LANES 32
#define SLABS 8         // of 16 input columns, in a scale group of 128
#define CTAS 10         // per block
#define WARPS 8         // that multiply; one more loads
#define ROWS 8          // per block
#define STRIDE 68       // 64 columns, spread over the banks
#if UP
#define KERNEL qwen4_exp_expert_up
#define N_OUT 1280      // gate, then up
#define GROUPS 20
#define PARTS 2         // of 64 output columns per CTA: one of gate, one of up
#define STAGES 4
#else
#define KERNEL qwen4_exp_expert_down
#define N_OUT 2560
#define GROUPS 5
#define PARTS 4
#define STAGES 3
#endif
#define K_WARPS (WARPS / PARTS)       // share the slabs of a group
#define MY_SLABS (SLABS / K_WARPS)
#define K_IN (GROUPS * 128)
#define COLS (N_OUT / 2 / CTAS)       // written per route by the up kernel

__device__ __forceinline__ float lo(unsigned v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float hi(unsigned v) {
  return __uint_as_float(v & 0xffff0000u);
}

struct Stage {
  uint4 w[SLABS][PARTS][LANES];
  unsigned short scale[PARTS][64];
#if UP
  unsigned x[ROWS][64];
#endif
};
struct Smem {
  Stage stage[STAGES];
#if !UP
  unsigned x[ROWS][K_IN / 2];
  u64 have_x;
#endif
  float4 part[K_WARPS][PARTS][ROWS][STRIDE / 4];
  u64 full[STAGES], empty[STAGES];
  int route[ROWS];
};

extern "C" __global__ void KERNEL(const unsigned short* __restrict__ x,
                                  const unsigned* __restrict__ weight,
                                  const unsigned short* __restrict__ scale,
                                  const int* __restrict__ sorted_ids,
                                  const int* __restrict__ experts,
                                  unsigned short* __restrict__ out, int routes) {
  SMEM(Smem, s);
  const int tid = threadIdx.x, warp = tid / LANES, lane = tid % LANES;
  const int block = blockIdx.x / CTAS, tile = blockIdx.x % CTAS;
#if UP
  GRID_WAIT();
  // From here on the routes are final, so the down kernel may read them early.
  GRID_TRIGGER();
#endif
  const int expert = experts[block];
  if (expert < 0) return;
  if (tid == 0) {
#pragma unroll 1
    for (int i = 0; i < STAGES; ++i) {
      bar_init(&s.full[i], 1);
      bar_init(&s.empty[i], WARPS);
    }
#if !UP
    bar_init(&s.have_x, 1);
#endif
    bar_init_done();
  }
  if (tid < ROWS) s.route[tid] = sorted_ids[block * ROWS + tid];
  __syncthreads();

  if (warp == WARPS) {
    // Lanes 0-15 copy weights, 16-23 a token row each, 24 on the scales.
    const int row = lane - 16;
    const int route = row >= 0 && row < ROWS ? s.route[row] : routes;
    const bool used = route < routes;
    const int rows = __popc(__ballot_sync(0xffffffffu, used));
    const unsigned* w = weight + (size_t)expert * (N_OUT / 8 * K_IN);
    const unsigned short* sc = scale + (size_t)expert * GROUPS * N_OUT;
#if UP
    const unsigned short* from = x + (size_t)(route / TOP_K) * K_IN;
#endif
#pragma unroll 1
    for (int g = 0; g < GROUPS; ++g) {
      const int i = g % STAGES, turn = g / STAGES & 1;
      Stage& st = s.stage[i];
#if !UP
      if (g == STAGES) {
        // The first stages went ahead of the wait; the inputs are ready now.
        GRID_WAIT();
        GRID_TRIGGER();
        if (lane == 0) bar_expect(&s.have_x, rows * K_IN * 2);
        WARP_SYNC();
        if (used)
          bulk(s.x[row], x + (size_t)route * K_IN, K_IN * 2, &s.have_x);
      }
#endif
      bar_wait(&s.empty[i], turn ^ 1);
      if (lane == 0)
        bar_expect(&s.full[i],
                   sizeof(st.w) + sizeof(st.scale) + (UP ? rows * 256 : 0));
      WARP_SYNC();
      if (lane < 16) {
        const int slab = lane % SLABS;
        const unsigned* row_of_slab = w + (g * SLABS + slab) * (N_OUT * 2);
#if UP
        const int part = lane / SLABS;
        bulk(st.w[slab][part], row_of_slab + (tile + part * CTAS) * 128, 512,
             &s.full[i]);
#else
        if (lane < SLABS)
          bulk(st.w[slab], row_of_slab + tile * PARTS * 128, PARTS * 512, &s.full[i]);
#endif
      } else if (lane >= 24 && lane < 24 + PARTS) {
        const int part = lane - 24;
        const int at = UP ? tile + part * CTAS : tile * PARTS + part;
        bulk(st.scale[part], sc + g * N_OUT + at * 64, 128, &s.full[i]);
      }
#if UP
      if (used) bulk(st.x[row], from + g * 128, 256, &s.full[i]);
#endif
    }
  } else {
    const int group = lane / 4, quad = lane % 4;
    const int part = warp % PARTS, k_warp = warp / PARTS;
    float acc[4][4] = {};
#if !UP
    bar_wait(&s.have_x, 0);
#endif
#pragma unroll 1
    for (int g = 0; g < GROUPS; ++g) {
      const int i = g % STAGES;
      const Stage& st = s.stage[i];
      bar_wait(&s.full[i], g / STAGES & 1);
      float sum[4][4] = {};
#pragma unroll 1
      for (int slab = k_warp * MY_SLABS; slab < (k_warp + 1) * MY_SLABS; ++slab) {
        const uint4 v = st.w[slab][part][lane];
#if UP
        const unsigned* from = &st.x[group][slab * 8 + quad];
#else
        const unsigned* from = &s.x[group][(g * SLABS + slab) * 8 + quad];
#endif
        const unsigned b0 = from[0], b1 = from[4];
        const unsigned word[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const unsigned a[4] = {decode(word[t]), decode(word[t] >> 8),
                                 decode(word[t] >> 4), decode(word[t] >> 12)};
          mma(sum[t], a, b0, b1);
        }
      }
      const uint4 f = reinterpret_cast<const uint4*>(st.scale[part])[group];
      const unsigned pair[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        acc[t][0] += sum[t][0] * lo(pair[t]);
        acc[t][1] += sum[t][1] * lo(pair[t]);
        acc[t][2] += sum[t][2] * hi(pair[t]);
        acc[t][3] += sum[t][3] * hi(pair[t]);
      }
      WARP_SYNC();
      if (lane == 0) bar_arrive(&s.empty[i]);
    }
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        reinterpret_cast<float*>(s.part[k_warp][part][2 * quad + (i & 1)])
            [t * 16 + group + 8 * (i >> 1)] = acc[t][i];
  }
  __syncthreads();

  // A thread finishes four neighbouring columns of a row.
  constexpr int vecs = 16 * (UP ? 1 : PARTS);
#pragma unroll 1
  for (int item = tid; item < ROWS * vecs; item += blockDim.x) {
    const int row = item / vecs, vec = item % vecs, route = s.route[row];
    if (route >= routes) continue;
    const auto total = [&](int part, float (&v)[4]) {
#pragma unroll
      for (int k = 0; k < K_WARPS; ++k) {
        const float4 p = s.part[k][part][row][vec % 16];
        v[0] += p.x, v[1] += p.y, v[2] += p.z, v[3] += p.w;
      }
    };
    unsigned r[4];
#if UP
    float gate[4] = {}, up[4] = {};
    total(0, gate);
    total(1, up);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float a = lo(bf16(gate[i]));
      r[i] = bf16(a * rcp(1.f + exp2(a * -1.44269504f)) * lo(bf16(up[i])));
    }
    const size_t at = (size_t)route * COLS * CTAS + tile * COLS + vec * 4;
#else
    float v[4] = {};
    total(vec / 16, v);
#pragma unroll
    for (int i = 0; i < 4; ++i) r[i] = bf16(v[i]);
    const size_t at = (size_t)route * N_OUT + tile * PARTS * 64 + vec * 4;
#endif
    uint2 packed;
    packed.x = r[0] | r[1] << 16, packed.y = r[2] | r[3] << 16;
    *reinterpret_cast<uint2*>(out + at) = packed;
  }
}
"""
CTAS, THREADS = 10, 288
_functions: dict[tuple[int, bool], Any] = {}


def defines(up: bool) -> list[str]:
    return [f"-DUP={int(up)}", f"-DTOP_K={TOP_K}"]


def load(device: torch.device) -> None:
    """Compile and load both kernels; a CUDA graph capture may not do it."""
    if (device.index, True) in _functions:
        return
    from vllm.models.nemotron_shortcut.nvidia.gdp_recur import load_kernels

    for up in (True, False):
        name = "qwen4_exp_expert_up" if up else "qwen4_exp_expert_down"
        _functions[device.index, up] = load_kernels(
            device, FFN_SRC, f"{name}.cu", defines(up), (name,)
        )[0]


def _launch(up: bool, routes: int, tensors: tuple[torch.Tensor, ...]) -> None:
    from cuda.bindings import driver as cu

    device = tensors[0].device
    params = [ctypes.c_void_p(t.data_ptr()) for t in tensors]
    count = ctypes.c_int(routes)
    addresses = (ctypes.c_void_p * (len(params) + 1))(
        *(ctypes.addressof(p) for p in params), ctypes.addressof(count)
    )
    pdl = cu.CUlaunchAttribute()
    kinds = cu.CUlaunchAttributeID
    pdl.id = kinds.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    pdl.value.programmaticStreamSerializationAllowed = 1
    config = cu.CUlaunchConfig()
    # One block per route is the most there can be; unused ones exit at once.
    config.gridDimX, config.gridDimY, config.gridDimZ = routes * CTAS, 1, 1
    config.blockDimX, config.blockDimY, config.blockDimZ = THREADS, 1, 1
    config.sharedMemBytes = 0
    config.hStream = cu.CUstream(torch.cuda.current_stream(device).cuda_stream)
    config.attrs, config.numAttrs = [pdl], 1
    fn, _ = _functions[device.index, up]
    (err,) = cu.cuLaunchKernelEx(config, fn, ctypes.addressof(addresses), 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"expert FFN launch failed: {err}")


def expert_ffn(
    hidden_states: torch.Tensor,
    w13: tuple[torch.Tensor, torch.Tensor],
    w2: tuple[torch.Tensor, torch.Tensor],
    sorted_ids: torch.Tensor,
    block_experts: torch.Tensor,
    middle: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """The routed experts, up to the weighted sum over a token's routes.

    Args:
        hidden_states: `[M, 2560]`.
        w13: Weight and scale of gate and up, as Humming's repack leaves them.
        w2: Weight and scale of the down projection.
        sorted_ids: Routes by block of eight, `M * 10` where a block has fewer.
        block_experts: Expert of each block, -1 after the last.
        middle: Scratch `[M * 10, 640]`.
        out: `[M * 10, 2560]`, written for every route in a block.

    """
    routes = hidden_states.shape[0] * TOP_K
    load(hidden_states.device)
    _launch(True, routes, (hidden_states, *w13, sorted_ids, block_experts, middle))
    _launch(False, routes, (middle, *w2, sorted_ids, block_experts, out))
