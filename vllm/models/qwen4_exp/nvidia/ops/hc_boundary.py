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

Both copy their weights into shared memory before they wait for the kernel in front
of them, from a reordered copy that each CTA reads as one run of bytes. Values are
rounded to BF16 where the separate kernels round them, but for the normalized input,
which is rounded before the RMS scale instead of after it.
"""

import ctypes
from typing import Any

import torch

HC, TOP_K = 4, 10
CLUSTERS = 16  # partial sums per output value
MAX_ROWS = 32
# With 64 registers a thread, two CTAs fit an SM: a cluster needs eight SMs of one
# GPC at once, and 16 clusters do not find 128 free SMs on every card.
DOWN_THREADS = 384

BOUNDARY_SRC = r"""
#ifndef HOST
#define GRID_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define GRID_TRIGGER() asm volatile("griddepcontrol.launch_dependents;")
#define CLUSTER_ARRIVE() \
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory")
#define CLUSTER_WAIT() \
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory")
#define SMEM(type, name) __shared__ type name

__device__ __forceinline__ unsigned local(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void put(uint4* p, int rank, uint4 v) {
  unsigned at;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(at) : "r"(local(p)), "r"(rank));
  asm volatile("st.shared::cluster.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(at),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ void put(uint2* p, int rank, uint2 v) {
  unsigned at;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(at) : "r"(local(p)), "r"(rank));
  asm volatile("st.shared::cluster.v2.u32 [%0], {%1, %2};" ::"r"(at), "r"(v.x),
               "r"(v.y)
               : "memory");
}
// One thread starts a copy of `bytes` into shared memory; `bulk_wait` ends it.
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes,
                                          unsigned long long* bar) {
  asm volatile(
      "mbarrier.init.shared::cta.b64 [%0], 1;\n\t"
      "fence.mbarrier_init.release.cluster;\n\t"
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %3;\n\t"
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%1], [%2], %3, [%0];" ::"r"(local(bar)),
      "r"(local(dst)), "l"(src), "r"(bytes)
      : "memory");
}
__device__ __forceinline__ void bulk_wait(unsigned long long* bar) {
  int done;
  do {
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\t"
        "selp.s32 %0, 1, 0, p;\n\t}"
        : "=r"(done)
        : "r"(local(bar))
        : "memory");
  } while (!done);
}
__device__ __forceinline__ void copy16(uint4* dst, const unsigned short* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(local(dst)), "l"(src)
               : "memory");
}
__device__ __forceinline__ void copy16_wait() {
  asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
}
__device__ __forceinline__ unsigned bf16(float x) {
  unsigned short r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
// The approximate forms, as Triton and CuTe emit them; the exact ones branch into
// long slow paths.
__device__ __forceinline__ float rcp(float x) {
  asm("rcp.approx.ftz.f32 %0, %0;" : "+f"(x));
  return x;
}
__device__ __forceinline__ float rsqrt(float x) {
  asm("rsqrt.approx.ftz.f32 %0, %0;" : "+f"(x));
  return x;
}
__device__ __forceinline__ float exp2(float x) {
  asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(x));
  return x;
}
// C[16, 8] += A[16, 16] * B[16, 8], spread over a warp as the PTX ISA lays it out;
// `a` holds a lane's four values of row g, then those of row g + 8.
__device__ __forceinline__ void mma(float (&c)[4], uint4 a, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.z), "r"(a.y), "r"(a.w), "r"(b.x), "r"(b.y));
}
#endif

// The kernels run once per boundary, between others that evict the instruction
// cache, so their code is kept short: weights stay in shared memory, not in
// registers, because only that lets the loops stay loops.
#define LANES 32
#define ROWS (8 * GROUPS)
#define WIDTH (HC * HIDDEN)
#define COLS 80                   // hidden columns per CTA of the down kernel
#define DOWN_K (COLS / 16)
#define VECS (COLS / 8)
#define TILES 21                  // of 16 output columns: RANK + HC and padding
#define OUTPUTS (TILES * 16)
#define OUT_VECS (OUTPUTS / 4)
#define OWN 11                    // vectors of 4 output columns a CTA sums
#define SSQ (RANK + HC)           // the padding column that carries sum(x * x)
#define STRIDE (OUTPUTS + 4)      // spreads a warp's stores over the banks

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
__device__ __forceinline__ float sigmoid(float x) {
  return rcp(1.f + exp2(x * -1.44269504f));
}

struct DownSmem {
  uint4 w[TILES][DOWN_K][LANES];
  uint4 x[ROWS][VECS];           // bf16(x * (1 + w))
  float ssq[ROWS][VECS];
  float route_w[ROWS][TOP_K];
  uint4 inbox[8][ROWS][OWN];     // partial sums, by the peer that computed them
  union {
    uint4 routed[MOE ? TOP_K : 1][ROWS * VECS];
    float sums[ROWS][STRIDE];
  };
  unsigned long long bar;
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
  const int tid = threadIdx.x, threads = blockDim.x;
  const int warp = tid / LANES, lane = tid % LANES;
  const int group = lane / 4, quad = lane % 4;
  const int chunk = blockIdx.x, rank = chunk % 8;
  const int first = chunk * COLS, stream = first / HIDDEN;
  if (tid == 0)
    bulk_load(s.w, w_down + (size_t)chunk * sizeof(s.w) / 2, sizeof(s.w), &s.bar);
  CLUSTER_ARRIVE();  // peers may only write into a CTA that has started

  // One thread per eight columns of a row.
  const int row = tid / VECS, vec = tid % VECS;
  const bool active = row < rows;
  const int col = first + vec * 8, inner = col - stream * HIDDEN;
  // The residual comes from the boundary before the block, and a kernel in between
  // has waited for that one, so it may be read ahead of the wait. So may the routes.
  uint4 res, nw;
  if (active) {
    res = load4(residual + (size_t)row * WIDTH + col);
    nw = load4(norm_w + (NORM_SHARED ? inner : col));
  }
#if MOE
  if (tid < rows * TOP_K)
    s.route_w[tid / TOP_K][tid % TOP_K] = route_id[tid] >= 0 ? route_w[tid] : 0.f;
#endif
#ifndef LATE
  GRID_TRIGGER();
#endif
  GRID_WAIT();
#if MOE
  if (active) {
#pragma unroll 1
    for (int k = 0; k < TOP_K; ++k)
      copy16(&s.routed[k][tid], block + ((size_t)row * TOP_K + k) * HIDDEN + inner);
  }
  __syncthreads();  // the route weights are in shared memory now
#endif
  if (active) {
    float b[8];
#if MOE
    const uint4 sh = load4(shared + (size_t)row * HIDDEN + inner);
    const float gate_logit = lo(shared_gate[row]);
#else
    const uint4 plain = load4(block + (size_t)row * HIDDEN + inner);
#endif
    const float inj = lo(inject[row * inject_stride + stream]);
#if MOE
    copy16_wait();
    float acc[8] = {}, f[8];
#pragma unroll 1
    for (int k = 0; k < TOP_K; ++k) {
      const float take = s.route_w[row][k];
      // An unused route's row is unwritten memory and may hold NaN.
      if (take == 0.f) continue;
      unpack(s.routed[k][tid], f);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] += f[i] * take;
    }
    unpack(sh, f);
    const float gate = sigmoid(gate_logit);
#pragma unroll
    for (int i = 0; i < 8; ++i) b[i] = lo(bf16(acc[i])) + gate * f[i];
#else
    unpack(plain, b);
#endif
    const float scale = 2.f * sigmoid(inj / HC);
    float r[8], n[8], ssq = 0.f;
    unpack(res, r);
    unpack(nw, n);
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
  __syncthreads();  // the barrier is set up by now, and `routed` is read
  bulk_wait(&s.bar);
#ifdef LATE
  GRID_TRIGGER();
#endif

#pragma unroll 1
  for (int item = warp; item < TILES * GROUPS; item += threads / LANES) {
    const int tile = item % TILES, g = item / TILES;
    float acc[4] = {};
#pragma unroll
    for (int k = 0; k < DOWN_K; ++k)
      mma(acc, s.w[tile][k][lane],
          reinterpret_cast<const uint2*>(s.x[8 * g + group])[4 * k + quad]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = tile * 16 + group + 8 * (i >> 1);
      if (c != SSQ) s.sums[8 * g + 2 * quad + (i & 1)][c] = acc[i];
    }
  }
  if (tid < rows) {
    float v = 0.f;
#pragma unroll 1
    for (int j = 0; j < VECS; ++j) v += s.ssq[tid][j];
    s.sums[tid][SSQ] = v;
  }
  __syncthreads();
  CLUSTER_WAIT();
#pragma unroll 1
  for (int item = tid; item < rows * OUT_VECS; item += threads) {
    const int m = item / OUT_VECS, v = item % OUT_VECS;
    put(&s.inbox[rank][m][v % OWN], v / OWN,
        *reinterpret_cast<const uint4*>(&s.sums[m][4 * v]));
  }
  CLUSTER_ARRIVE();
  CLUSTER_WAIT();
  const int m = tid / OWN, v = rank * OWN + tid % OWN;
  if (m < rows && v < OUT_VECS) {
    float4 t;
    t.x = t.y = t.z = t.w = 0.f;
#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
      const float4 p = *reinterpret_cast<const float4*>(&s.inbox[j][m][tid % OWN]);
      t.x += p.x, t.y += p.y, t.z += p.z, t.w += p.w;
    }
    *reinterpret_cast<float4*>(sums + (m * CLUSTERS + chunk / 8) * OUTPUTS + 4 * v) = t;
  }
}

#define UP_COLS 16             // hidden columns per CTA of the up kernel, all streams
#define UP_K (RANK / 16)
#define SHARE (RANK / 32)      // vectors of 4 ranks each CTA of a cluster finishes
#define PER_STREAM (CLUSTERS / HC)

struct UpSmem {
  uint4 w[HC][UP_K][LANES];
  uint2 low[ROWS][RANK / 4];
  float rrms[ROWS][HC];
  float gated[HC][ROWS][UP_COLS];
  unsigned long long bar;
};

extern "C" __global__ void qwen4_exp_hc_up(
    const float* __restrict__ sums, const unsigned short* __restrict__ scaled,
    const unsigned short* __restrict__ w_up, unsigned short* __restrict__ mixed,
    unsigned short* __restrict__ inject, int rows) {
  SMEM(UpSmem, s);
  const int tid = threadIdx.x;
  const int warp = tid / LANES, lane = tid % LANES;
  const int stream = warp % HC, g = warp / HC;  // a warp per stream and eight rows
  const int group = lane / 4, quad = lane % 4;
  const int first = blockIdx.x * UP_COLS, rank = blockIdx.x % 8;
  if (tid == 0)
    bulk_load(s.w, w_up + (size_t)blockIdx.x * sizeof(s.w) / 2, sizeof(s.w), &s.bar);
  CLUSTER_ARRIVE();
  GRID_TRIGGER();
  GRID_WAIT();

  unsigned short x[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = 8 * g + 2 * quad + (i & 1);
    if (row < rows)
      x[i] = scaled[(size_t)row * WIDTH + stream * HIDDEN + first + group +
                    8 * (i >> 1)];
  }
  // The first CTA also finishes the injection logits, one vector after the ranks.
  const int row = tid / (SHARE + 1), vec = tid % (SHARE + 1);
  const bool logits = vec == SHARE;
  const bool active = row < rows && (!logits || blockIdx.x == 0);
  float4 part[CLUSTERS];
  if (active) {
    const float4* at = reinterpret_cast<const float4*>(
        sums + row * CLUSTERS * OUTPUTS + (logits ? RANK : 4 * (rank * SHARE + vec)));
#pragma unroll
    for (int c = 0; c < CLUSTERS; ++c) part[c] = at[c * OUT_VECS];
  }
  if (tid < rows * HC) {
    const float* at =
        sums + (tid / HC * CLUSTERS + tid % HC * PER_STREAM) * OUTPUTS + SSQ;
    float ssq[PER_STREAM], total = 0.f;
#pragma unroll
    for (int c = 0; c < PER_STREAM; ++c) ssq[c] = at[c * OUTPUTS];
#pragma unroll
    for (int c = 0; c < PER_STREAM; ++c) total += ssq[c];
    s.rrms[tid / HC][tid % HC] = rsqrt(total * (1.f / HIDDEN) + EPS);
  }
  __syncthreads();
  CLUSTER_WAIT();
  if (active) {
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
#pragma unroll 1
      for (int j = 0; j < 8; ++j) put(&s.low[row][rank * SHARE + vec], j, packed);
    }
  }
  CLUSTER_ARRIVE();
  bulk_wait(&s.bar);
  CLUSTER_WAIT();

  float acc[4] = {};
#pragma unroll 1
  for (int k = 0; k < UP_K; k += 4)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      mma(acc, s.w[stream][k + j][lane], s.low[8 * g + group][4 * (k + j) + quad]);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int m = 8 * g + 2 * quad + (i & 1);
    if (m < rows)
      s.gated[stream][m][group + 8 * (i >> 1)] =
          sigmoid(acc[i]) * (lo(x[i]) * s.rrms[m][stream]);
  }
  __syncthreads();
  if (tid < rows * UP_COLS) {
    const int m = tid / UP_COLS, col = tid % UP_COLS;
    float v = s.gated[0][m][col];
#pragma unroll
    for (int st = 1; st < HC; ++st) v += s.gated[st][m][col];
    mixed[(size_t)m * HIDDEN + first + col] = bf16(v * (1.f / HC));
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
        "-maxrregcount=64",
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


def pack_down(weight: torch.Tensor) -> torch.Tensor:
    """`[336, 4 * hidden]` reordered so that a CTA of the down kernel copies one run
    of bytes: chunk of 80 columns, tile of 16 rows, MMA, lane, two rows of four."""
    w = weight.contiguous().view(21, 2, 8, -1, 5, 4, 4)
    return w.permute(3, 0, 4, 2, 5, 1, 6).contiguous()


def pack_up(weight: torch.Tensor) -> torch.Tensor:
    """`[4 * hidden, rank]` in the up kernel's order: CTA, stream, MMA, lane, two
    hidden columns of four ranks."""
    w = weight.contiguous().view(HC, -1, 2, 8, weight.shape[1] // 16, 4, 4)
    return w.permute(1, 0, 4, 3, 5, 2, 6).contiguous()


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
    split = cu.CUlaunchAttribute()
    split.id = kinds.CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
    split.value.sharedMemCarveout = 100
    config = cu.CUlaunchConfig()
    config.gridDimX, config.gridDimY, config.gridDimZ = grid, 1, 1
    config.blockDimX, config.blockDimY, config.blockDimZ = block, 1, 1
    config.sharedMemBytes = 0
    config.hStream = cu.CUstream(stream)
    config.attrs, config.numAttrs = [pdl, cluster, split], 3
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
        w_down: `pack_down` of `[336, 4 * hidden]`: rank 320, 4 injection rows, 12
            unused.
        w_up: `pack_up` of `[4 * hidden, 320]`.
        eps: The RMSNorm's epsilon.

    Returns:
        The combined residual, the block input `[M, hidden]` and new injection
        logits `[M, 4]`.

    """
    rows, width = residual.shape
    hidden, rank = width // HC, 16 * w_up.shape[2]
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
    _launch(down, width // 80, DOWN_THREADS, stream, args)
    args = (sums, scaled, w_up, mixed, logits, rows)
    _launch(up, hidden // 16, 128 * key[1], stream, args)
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
