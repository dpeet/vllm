# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A HyperConnection boundary in two launches on SM90, for decode row counts.

A boundary runs `x = residual + inject * block`, a per-stream RMSNorm, a low-rank
down projection with SiLU, an up projection and the gated mean over the four
streams. Elsewhere that is three launches or more, and each spends most of its
time on latency. Here:

- `qwen4_exp_hc_down` does the combine and the down projection. Every CTA owns 80
  of the 10240 columns and all output columns, so nothing is read twice. The RMS
  of a stream is unknown until all its columns are done, so the projection runs on
  `x * (1 + w)` and leaves one partial sum per cluster of eight CTAs, a quarter of
  a stream's columns.
- `qwen4_exp_hc_up` scales the partial sums by the RMS, finishes the down
  projection, shares it over its cluster and runs the up projection and the mean.

Both read their weights into registers before they wait for the kernel in front of
them. Values are rounded to BF16 where the separate kernels round them, but for the
normalized input, which is rounded before the RMS scale instead of after it.
"""

import ctypes
from typing import Any

import torch

HC, TOP_K = 4, 10
CLUSTERS = 16  # partial sums per output value
MAX_ROWS = 32

BOUNDARY_SRC = r"""
#ifndef HOST
#define GRID_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define GRID_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")
#define CLUSTER_ARRIVE() \
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory")
#define CLUSTER_WAIT() \
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory")
#define SMEM(type, name) __shared__ type name

__device__ __forceinline__ unsigned peer(const void* p, int rank) {
  unsigned r;
  asm("mapa.shared::cluster.u32 %0, %1, %2;"
      : "=r"(r)
      : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p))), "r"(rank));
  return r;
}
__device__ __forceinline__ void put(float* p, int rank, float v) {
  asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(peer(p, rank)), "f"(v)
               : "memory");
}
__device__ __forceinline__ void put(uint2* p, int rank, uint2 v) {
  asm volatile("st.shared::cluster.v2.u32 [%0], {%1, %2};" ::"r"(peer(p, rank)),
               "r"(v.x), "r"(v.y)
               : "memory");
}
// Static weights: skip the L1, which holds nothing worth keeping for them.
__device__ __forceinline__ uint2 weight2(const unsigned short* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 weight4(const unsigned short* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ unsigned bf16(float x) {
  unsigned short r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
// C[16, 8] += A[16, 16] * B[16, 8], spread over a warp as the PTX ISA lays it out.
__device__ __forceinline__ void mma(float (&c)[4], uint2 row0, uint2 row8, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(row0.x), "r"(row8.x), "r"(row0.y), "r"(row8.y), "r"(b.x), "r"(b.y));
}
#endif

#define LANES 32
#define ROWS (8 * GROUPS)
#define WIDTH (HC * HIDDEN)
#define COLS 80                   // hidden columns per CTA of the down kernel
#define TILES 21                  // of 16 output columns: RANK + HC and padding
#define DOWN_WARPS 7
#define WARP_TILES (TILES / DOWN_WARPS)
#define OWN (TILES * 16 / 8)      // output columns each CTA of a cluster sums
#define SSQ (RANK + HC)           // the padding column that carries sum(x * x)
#define OUTPUTS (TILES * 16)
#define VECS (COLS / 8)

__device__ __forceinline__ float lo(unsigned v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float hi(unsigned v) {
  return __uint_as_float(v & 0xffff0000u);
}
__device__ __forceinline__ void unpack(uint4 v, float (&f)[8]) {
  const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = lo(w[i]);
    f[2 * i + 1] = hi(w[i]);
  }
}
__device__ __forceinline__ uint4 pack(const float (&f)[8]) {
  unsigned w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) w[i] = bf16(f[2 * i]) | bf16(f[2 * i + 1]) << 16;
  uint4 v;
  v.x = w[0], v.y = w[1], v.z = w[2], v.w = w[3];
  return v;
}
__device__ __forceinline__ uint4 load4(const unsigned short* p) {
  return *reinterpret_cast<const uint4*>(p);
}
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

struct DownSmem {
  uint4 x[ROWS][VECS];           // bf16(x * (1 + w))
  float ssq[ROWS][VECS];
  float partial[8][ROWS][OWN];   // by the peer that computed it
};

extern "C" __global__ void qwen4_exp_hc_down(
    const unsigned short* __restrict__ block, const float* __restrict__ route_w,
    const int* __restrict__ route_id, const unsigned short* __restrict__ residual,
    const unsigned short* __restrict__ inject,
    const unsigned short* __restrict__ shared,
    const unsigned short* __restrict__ shared_gate,
    const unsigned short* __restrict__ norm_w,
    const unsigned short* __restrict__ w_down,
    unsigned short* __restrict__ out, unsigned short* __restrict__ scaled,
    float* __restrict__ sums, int rows, int inject_stride) {
  SMEM(DownSmem, s);
  const int tid = threadIdx.x;
  const int warp = tid / LANES, lane = tid % LANES;
  const int group = lane / 4, quad = lane % 4;
  const int chunk = blockIdx.x, rank = chunk % 8;
  const int first = chunk * COLS, stream = first / HIDDEN;
  constexpr int threads = DOWN_WARPS * LANES;
  constexpr int steps = (ROWS * VECS + threads - 1) / threads;
  CLUSTER_ARRIVE();  // peers may only write into a CTA that has started

  uint2 w[WARP_TILES][COLS / 16][2];
#pragma unroll
  for (int t = 0; t < WARP_TILES; ++t)
#pragma unroll
    for (int k = 0; k < COLS / 16; ++k)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const size_t col = (warp * WARP_TILES + t) * 16 + group + 8 * h;
        w[t][k][h] = weight2(w_down + col * WIDTH + first + 16 * k + 4 * quad);
      }

  // The residual comes from the boundary before the block, and a kernel in between
  // has waited for that one, so it may be read ahead of the wait. So may the routes.
  uint4 res[steps], nw[steps];
#if MOE
  float take[steps][TOP_K];
#endif
#pragma unroll
  for (int step = 0; step < steps; ++step) {
    const int item = step * threads + tid, row = item / VECS;
    const int col = first + item % VECS * 8;
    if (row >= rows) continue;
    res[step] = load4(residual + (size_t)row * WIDTH + col);
    nw[step] = load4(norm_w + (NORM_SHARED ? col - stream * HIDDEN : col));
#if MOE
#pragma unroll
    for (int k = 0; k < TOP_K; ++k)
      take[step][k] =
          route_id[row * TOP_K + k] >= 0 ? route_w[row * TOP_K + k] : 0.f;
#endif
  }
  GRID_TRIGGER();
  GRID_WAIT();

#pragma unroll
  for (int step = 0; step < steps; ++step) {
    const int item = step * threads + tid, row = item / VECS, vec = item % VECS;
    const int col = first + vec * 8, inner = col - stream * HIDDEN;
    if (row >= rows) continue;
    const float inj = lo(inject[row * inject_stride + stream]);
    float b[8];
#if MOE
    uint4 routed[TOP_K];
#pragma unroll
    for (int k = 0; k < TOP_K; ++k)
      routed[k] = load4(block + ((size_t)row * TOP_K + k) * HIDDEN + inner);
    const uint4 sh = load4(shared + (size_t)row * HIDDEN + inner);
    const float gate = sigmoid(lo(shared_gate[row]));
    float acc[8] = {}, f[8];
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
      unpack(routed[k], f);
      // An unused route's row is unwritten memory and may hold NaN.
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc[i] += take[step][k] != 0.f ? f[i] * take[step][k] : 0.f;
    }
    unpack(sh, f);
#pragma unroll
    for (int i = 0; i < 8; ++i) b[i] = lo(bf16(acc[i])) + gate * f[i];
#else
    unpack(load4(block + (size_t)row * HIDDEN + inner), b);
#endif
    const float scale = 2.f * sigmoid(inj / HC);
    float r[8], n[8], ssq = 0.f;
    unpack(res[step], r);
    unpack(nw[step], n);
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = lo(bf16(r[i] + b[i] * scale));
    *reinterpret_cast<uint4*>(out + (size_t)row * WIDTH + col) = pack(r);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ssq += r[i] * r[i];
      r[i] += r[i] * n[i];
    }
    const uint4 x = pack(r);
    s.x[row][vec] = x;
    s.ssq[row][vec] = ssq;
    *reinterpret_cast<uint4*>(scaled + (size_t)row * WIDTH + col) = x;
  }
  __syncthreads();

  float acc[GROUPS][WARP_TILES][4] = {};
#pragma unroll
  for (int g = 0; g < GROUPS; ++g)
#pragma unroll
    for (int k = 0; k < COLS / 16; ++k) {
      const uint2 x =
          reinterpret_cast<const uint2*>(s.x[8 * g + group])[4 * k + quad];
#pragma unroll
      for (int t = 0; t < WARP_TILES; ++t) mma(acc[g][t], w[t][k][0], w[t][k][1], x);
    }
  CLUSTER_WAIT();
#pragma unroll
  for (int g = 0; g < GROUPS; ++g)
#pragma unroll
    for (int t = 0; t < WARP_TILES; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = 8 * g + 2 * quad + (i & 1);
        const int col = (warp * WARP_TILES + t) * 16 + group + 8 * (i >> 1);
        if (row >= rows || col > SSQ) continue;
        float v = acc[g][t][i];
        if (col == SSQ) {
          v = 0.f;
#pragma unroll
          for (int j = 0; j < VECS; ++j) v += s.ssq[row][j];
        }
        put(&s.partial[rank][row][col % OWN], col / OWN, v);
      }
  CLUSTER_ARRIVE();
  CLUSTER_WAIT();
  for (int item = tid; item < rows * OWN; item += threads) {
    const int row = item / OWN, col = item % OWN;
    float v = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) v += s.partial[j][row][col];
    sums[(row * CLUSTERS + chunk / 8) * OUTPUTS + rank * OWN + col] = v;
  }
}

#define UP_COLS 16             // hidden columns per CTA of the up kernel, all streams
#define SHARE (RANK / 8)       // low-rank columns each CTA of a cluster finishes
#define PER_STREAM (CLUSTERS / HC)

struct UpSmem {
  uint2 low[ROWS][RANK / 4];
  float rrms[ROWS][HC];
  float gated[HC][ROWS][UP_COLS];
};

extern "C" __global__ void qwen4_exp_hc_up(
    const float* __restrict__ sums, const unsigned short* __restrict__ scaled,
    const unsigned short* __restrict__ w_up, unsigned short* __restrict__ mixed,
    unsigned short* __restrict__ inject, int rows) {
  SMEM(UpSmem, s);
  const int tid = threadIdx.x;
  const int stream = tid / LANES, lane = tid % LANES;
  const int group = lane / 4, quad = lane % 4;
  const int first = blockIdx.x * UP_COLS, rank = blockIdx.x % 8;
  constexpr int threads = HC * LANES;
  // The first CTA also finishes the injection logits, one vector after the ranks.
  const int vecs = SHARE / 4 + (blockIdx.x == 0 ? 1 : 0);
  CLUSTER_ARRIVE();

  uint4 w[RANK / 32][2];
#pragma unroll
  for (int k = 0; k < RANK / 32; ++k)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const size_t col = stream * HIDDEN + first + group + 8 * h;
      w[k][h] = weight4(w_up + col * RANK + 32 * k + 8 * quad);
    }
  GRID_TRIGGER();
  GRID_WAIT();

  unsigned short x[GROUPS][4];
#pragma unroll
  for (int g = 0; g < GROUPS; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = 8 * g + 2 * quad + (i & 1);
      if (row < rows)
        x[g][i] = scaled[(size_t)row * WIDTH + stream * HIDDEN + first + group +
                         8 * (i >> 1)];
    }
  float4 part[CLUSTERS];
  const auto load_parts = [&](int item) {
    const int row = item / vecs, vec = item % vecs;
    const int col = vec < SHARE / 4 ? rank * SHARE + 4 * vec : RANK;
#pragma unroll
    for (int c = 0; c < CLUSTERS; ++c)
      part[c] = *reinterpret_cast<const float4*>(
          sums + (row * CLUSTERS + c) * OUTPUTS + col);
  };
  if (tid < rows * vecs) load_parts(tid);
  if (tid < rows * HC) {
    const int row = tid / HC, st = tid % HC;
    float ssq[PER_STREAM], total = 0.f;
#pragma unroll
    for (int c = 0; c < PER_STREAM; ++c)
      ssq[c] = sums[(row * CLUSTERS + st * PER_STREAM + c) * OUTPUTS + SSQ];
#pragma unroll
    for (int c = 0; c < PER_STREAM; ++c) total += ssq[c];
    s.rrms[row][st] = 1.f / sqrtf(total / HIDDEN + EPS);
  }
  __syncthreads();
  CLUSTER_WAIT();
  for (int item = tid; item < rows * vecs; item += threads) {
    if (item != tid) load_parts(item);
    const int row = item / vecs, vec = item % vecs;
    float v[4] = {};
#pragma unroll
    for (int st = 0; st < HC; ++st) {
      float t[4] = {};
#pragma unroll
      for (int c = 0; c < PER_STREAM; ++c) {
        const float4 p = part[st * PER_STREAM + c];
        t[0] += p.x, t[1] += p.y, t[2] += p.z, t[3] += p.w;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] += t[i] * s.rrms[row][st];
    }
    unsigned r[4];
    const bool logits = vec == SHARE / 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float z = lo(bf16(v[i])) * (1.f / HC);
      r[i] = bf16(logits ? v[i] : z * sigmoid(z));
    }
    uint2 packed;
    packed.x = r[0] | r[1] << 16, packed.y = r[2] | r[3] << 16;
    if (logits) {
      *reinterpret_cast<uint2*>(inject + row * HC) = packed;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        put(&s.low[row][rank * SHARE / 4 + vec], j, packed);
    }
  }
  CLUSTER_ARRIVE();
  CLUSTER_WAIT();

  float acc[GROUPS][4] = {};
#pragma unroll
  for (int k = 0; k < RANK / 32; ++k)
#pragma unroll
    for (int g = 0; g < GROUPS; ++g)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint2 low = s.low[8 * g + group][8 * k + 2 * quad + h];
        uint2 a, b;
        a.x = h ? w[k][0].z : w[k][0].x, a.y = h ? w[k][0].w : w[k][0].y;
        b.x = h ? w[k][1].z : w[k][1].x, b.y = h ? w[k][1].w : w[k][1].y;
        mma(acc[g], a, b, low);
      }
#pragma unroll
  for (int g = 0; g < GROUPS; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = 8 * g + 2 * quad + (i & 1);
      if (row < rows)
        s.gated[stream][row][group + 8 * (i >> 1)] =
            sigmoid(acc[g][i]) * (lo(x[g][i]) * s.rrms[row][stream]);
    }
  __syncthreads();
  for (int item = tid; item < rows * UP_COLS; item += threads) {
    const int row = item / UP_COLS, col = item % UP_COLS;
    float v = s.gated[0][row][col];
#pragma unroll
    for (int st = 1; st < HC; ++st) v += s.gated[st][row][col];
    mixed[(size_t)row * HIDDEN + first + col] = bf16(v * (1.f / HC));
  }
}
"""
_NAMES = ("qwen4_exp_hc_down", "qwen4_exp_hc_up")
# (device index, rows / 8, routed experts in front, hidden, rank, shared norm, eps)
Key = tuple[int, int, bool, int, int, bool, float]
_functions: dict[Key, list[tuple[Any, Any]]] = {}


def defines(key: Key) -> list[str]:
    _, groups, moe, hidden, rank, norm_shared, eps = key
    return [
        f"-DGROUPS={groups}",
        f"-DMOE={int(moe)}",
        f"-DHIDDEN={hidden}",
        f"-DRANK={rank}",
        f"-DNORM_SHARED={int(norm_shared)}",
        f"-DEPS={eps!r}f",
        f"-DHC={HC}",
        f"-DTOP_K={TOP_K}",
        f"-DCLUSTERS={CLUSTERS}",
    ]


def load(key: Key) -> None:
    """Compile and load both kernels; a CUDA graph capture may not do it."""
    if key in _functions:
        return
    from vllm.models.nemotron_shortcut.nvidia.gdp_recur import load_kernels

    device = torch.device("cuda", key[0])
    _functions[key] = load_kernels(
        device, BOUNDARY_SRC, "qwen4_exp_hc_boundary.cu", defines(key), _NAMES
    )


def _launch(fn: Any, grid: int, block: int, stream: int, args: tuple) -> None:
    """Launch in clusters of eight, ahead of the producer's end where possible."""
    from cuda.bindings import driver as cu

    params = [
        ctypes.c_int(a)
        if isinstance(a, int)
        else ctypes.c_void_p(None if a is None else a.data_ptr())
        for a in args
    ]
    addresses = (ctypes.c_void_p * len(params))(*map(ctypes.addressof, params))
    kinds = cu.CUlaunchAttributeID
    pdl, cluster = cu.CUlaunchAttribute(), cu.CUlaunchAttribute()
    pdl.id = kinds.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    pdl.value.programmaticStreamSerializationAllowed = 1
    cluster.id = kinds.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    dim = cluster.value.clusterDim
    dim.x, dim.y, dim.z = 8, 1, 1
    config = cu.CUlaunchConfig()
    config.gridDimX, config.gridDimY, config.gridDimZ = grid, 1, 1
    config.blockDimX, config.blockDimY, config.blockDimZ = block, 1, 1
    config.sharedMemBytes = 0
    config.hStream = cu.CUstream(stream)
    config.attrs, config.numAttrs = [pdl, cluster], 2
    (err,) = cu.cuLaunchKernelEx(config, fn, ctypes.addressof(addresses), 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"HC boundary launch failed: {err}")


def hc_boundary(
    residual: torch.Tensor,
    block: torch.Tensor,
    routes: tuple[torch.Tensor, torch.Tensor] | None,
    shared: torch.Tensor | None,
    shared_gate: torch.Tensor | None,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine, norm, down, up and gated mean.

    Args:
        residual: `[M, 4 * hidden]`, already written when this kernel can launch.
        block: `[M, hidden]`, or the routed rows `[M, 10, hidden]` with `routes`.
        routes: Weights and expert ids `[M, 10]`; ids below 0 are skipped.
        shared: Shared expert output `[M, hidden]`.
        shared_gate: Logits `[M, 1]` of the shared expert's gate.
        injection: Logits `[M, 4]` of the previous boundary, any row stride.
        norm_weight: `[hidden]` or `[4 * hidden]`.
        w_down: `[336, 4 * hidden]`: rank 320, 4 injection rows, 12 unused.
        w_up: `[4 * hidden, 320]`.
        eps: The RMSNorm's epsilon.

    Returns:
        The combined residual, the block input `[M, hidden]` and new injection
        logits `[M, 4]`.

    """
    rows, width = residual.shape
    hidden, rank = width // HC, w_up.shape[1]
    device = residual.device
    key = (
        device.index,
        (rows + 7) // 8,
        routes is not None,
        hidden,
        rank,
        norm_weight.numel() == hidden,
        eps,
    )
    load(key)
    (down, _), (up, _) = _functions[key]
    stream = torch.cuda.current_stream(device).cuda_stream
    out, scaled = residual.new_empty(rows, width), residual.new_empty(rows, width)
    sums = residual.new_empty(rows, CLUSTERS, rank + 16, dtype=torch.float32)
    mixed, logits = residual.new_empty(rows, hidden), residual.new_empty(rows, HC)
    weights, ids = routes if routes is not None else (None, None)
    args = (block, weights, ids, residual, injection, shared, shared_gate)
    args += (norm_weight, w_down, out, scaled, sums, rows, injection.stride(0))
    _launch(down, width // 80, 224, stream, args)
    args = (sums, scaled, w_up, mixed, logits, rows)
    _launch(up, hidden // 16, 128, stream, args)
    return out, mixed, logits


def supported(
    norm_weight: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor
) -> bool:
    """The kernels' tiles need hidden 2560 and rank 320."""
    return (
        w_down.shape == (336, 10240)
        and w_up.shape == (10240, 320)
        and norm_weight.numel() in (2560, 10240)
        and w_down.dtype == w_up.dtype == norm_weight.dtype == torch.bfloat16
    )
