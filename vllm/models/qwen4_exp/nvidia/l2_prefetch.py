# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""L2 weight prefetch for Qwen4Exp decode on Hopper (SM90, TP1).

At decode row counts a step alternates between kernels bound by HBM (the GDN
projections) and kernels that leave it idle (recurrence, HyperConnection glue,
routing). At fixed points of a layer this module launches a small kernel on a
side stream that asks for the next kernels' weights to be brought into L2. A
prefetch only reads static weights, so it cannot change a result.

Same idea as `kimi_k3/nvidia/specialized_decode/runtime/prefetch.py`; kept
apart because that one is tied to Kimi's runtime and to Blackwell.
"""

import ctypes
from collections.abc import Iterable
from functools import partial
from typing import Any

import torch
from torch import nn

# (first row count, last row count, {point: [(weight, MiB, None for all)]}).
# Points, each at the end of a kernel, and what runs until the weights are read:
#   combine  the attention boundary's combine+norm; its down and up projection
#   in_proj  the GDN input projection; conv and recurrence
#   core     the recurrence; the output projection
#   experts  the routed activation; the routed down projection, and the next
#            layer's combine+norm. Weights are the next layer's.
# Empty until `layer_bench` has measured a plan on the device.
L2_PLANS: list[tuple[int, int, dict[str, list[tuple[str, float | None]]]]] = []

# One range is `rows` segments of `bytes` each, `stride` bytes apart. Segments
# go round-robin over the threads, so all of a range's rows start together.
SRC = r"""
extern "C" __global__ void qwen4_exp_l2_prefetch(
    const long long* __restrict__ ranges, int num_ranges) {
  const long long workers = static_cast<long long>(gridDim.x) * blockDim.x;
  const long long worker =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  long long phase = 0;
  for (int r = 0; r < num_ranges; ++r) {
    const long long base = ranges[4 * r], bytes = ranges[4 * r + 1];
    const long long stride = ranges[4 * r + 2], rows = ranges[4 * r + 3];
    long long row = worker - phase % workers;
    if (row < 0) row += workers;
    for (; row < rows; row += workers) {
      const long long address = base + row * stride;
      const unsigned size = static_cast<unsigned>(bytes);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                   :: "l"(address), "r"(size));
    }
    phase += rows;
  }
}
"""
_NAME = "qwen4_exp_l2_prefetch"
_SEGMENT = 16384
_functions: dict[int, tuple[Any, Any]] = {}


def load_prefetch_kernel(device: torch.device) -> None:
    """Compile and load the kernel; a CUDA graph capture may not do it."""
    if device.index not in _functions:
        from vllm.models.nemotron_shortcut.nvidia.gdp_recur import load_kernels

        (_functions[device.index],) = load_kernels(
            device, SRC, f"{_NAME}.cu", [], (_NAME,)
        )


def whole(weight: torch.Tensor) -> tuple[int, int, int, int]:
    """The range of a contiguous weight, less a tail under one segment."""
    assert weight.is_contiguous() and weight.data_ptr() % 16 == 0
    size = weight.numel() * weight.element_size()
    return weight.data_ptr(), _SEGMENT, _SEGMENT, size // _SEGMENT


def leading_columns(weight: torch.Tensor, mib: float) -> tuple[int, int, int, int]:
    """The first columns of every row, `mib` MiB in all.

    A GEMM's blocks each take some rows and read them from the first column on,
    so this is the part they all need first.
    """
    assert weight.dim() == 2 and weight.is_contiguous()
    row_bytes = weight.shape[1] * weight.element_size()
    size = min(int(mib * 2**20) // weight.shape[0], row_bytes) // 128 * 128
    return weight.data_ptr(), size, row_bytes, weight.shape[0] if size else 0


class WeightPrefetch:
    """One prefetch point: its ranges, and a launch on a side stream.

    The caller keeps the weights and this object alive while a captured graph
    can replay.
    """

    def __init__(
        self,
        ranges: list[tuple[int, int, int, int]],
        stream: torch.cuda.Stream,
        device: torch.device,
        grid: int = 32,
    ) -> None:
        self.ranges = [r for r in ranges if r[3] > 0]
        self.table = torch.tensor(self.ranges, dtype=torch.int64, device=device)
        self.stream, self.device, self.grid = stream, device, grid
        self.event = torch.cuda.Event()

    def launch(self) -> None:
        """Start once everything launched so far on the current stream is done."""
        from cuda.bindings import driver as cu

        if not self.ranges:
            return
        self.event.record(torch.cuda.current_stream(self.device))
        self.stream.wait_event(self.event)
        fn, _ = _functions[self.device.index]
        table = ctypes.c_void_p(self.table.data_ptr())
        count = ctypes.c_int(len(self.ranges))
        addresses = (ctypes.c_void_p * 2)(
            ctypes.addressof(table), ctypes.addressof(count)
        )
        config = cu.CUlaunchConfig()
        config.gridDimX, config.gridDimY, config.gridDimZ = self.grid, 1, 1
        config.blockDimX, config.blockDimY, config.blockDimZ = 32, 1, 1
        config.sharedMemBytes = 0
        config.hStream = cu.CUstream(self.stream.cuda_stream)
        config.numAttrs = 0
        (err,) = cu.cuLaunchKernelEx(config, fn, ctypes.addressof(addresses), 0)
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"{_NAME} launch failed: {err}")


def layer_weights(layer: nn.Module) -> dict[str, torch.Tensor]:
    """The weights a plan can name, as far as this decoder layer has them."""
    gdn, mlp = getattr(layer, "linear_attn", None), layer.mlp
    shared = getattr(mlp, "shared_expert", None)
    modules = {
        "qkvz": getattr(gdn, "in_proj_qkvz", None),
        "out": getattr(gdn, "out_proj", None),
        "down": layer.attn_hyper_connection.input_mix_weight_down_block_inject,
        "up": layer.attn_hyper_connection.input_mix_weight_up,
        "down2": layer.mlp_hyper_connection.input_mix_weight_down_block_inject,
        "up2": layer.mlp_hyper_connection.input_mix_weight_up,
        "gate": getattr(mlp, "gate", None),
        "shared_up": getattr(shared, "gate_up_proj", None),
        "shared_down": getattr(shared, "down_proj", None),
    }
    found = {name: getattr(module, "weight", None) for name, module in modules.items()}
    return {name: w for name, w in found.items() if isinstance(w, torch.Tensor)}


class LayerPrefetch:
    """The prefetch points of a model's decoder layers, installed as hooks.

    Build it outside a CUDA graph capture, once the weights are in place.
    """

    def __init__(self, layers: Iterable[nn.Module], plans: list = L2_PLANS) -> None:
        layers = list(layers)
        self.device = next(layers[0].parameters()).device
        self.stream = torch.cuda.Stream(device=self.device)
        self.forked = False
        self.points: dict[tuple[str, int, int], WeightPrefetch] = {}
        load_prefetch_kernel(self.device)
        weights = [layer_weights(layer) for layer in layers]
        for first, last, plan in plans:
            for point, wants in plan.items():
                for i in range(len(layers)):
                    at = i + 1 if point == "experts" else i
                    if at == len(layers):
                        continue
                    ranges = [
                        whole(weights[at][name])
                        if mib is None
                        else leading_columns(weights[at][name], mib)
                        for name, mib in wants
                        if name in weights[at]
                    ]
                    made = WeightPrefetch(ranges, self.stream, self.device)
                    if made.ranges:
                        for rows in range(first, last + 1):
                            self.points[point, i, rows] = made
        for i, layer in enumerate(layers):
            self._hook(i, layer)

    def _hook(self, i: int, layer: nn.Module) -> None:
        layer.attn_hyper_connection.after_combine = partial(self.fork, "combine", i)
        gdn = getattr(layer, "linear_attn", None)
        if gdn is not None:
            gdn.in_proj_qkvz.register_forward_hook(
                lambda module, args, output: self.fork("in_proj", i, args[0].shape[0])
            )
            gdn.out_proj.register_forward_pre_hook(
                lambda module, args: self.fork("core", i, args[0].shape[0])
            )
        experts = getattr(layer.mlp, "_humming_experts", None)
        if experts is not None:
            experts.after_activation = partial(self.fork, "experts", i)

    def fork(self, point: str, layer: int, rows: int) -> None:
        made = self.points.get((point, layer, rows))
        if made is not None:
            made.launch()
            self.forked = True

    def join(self) -> None:
        """Rejoin the side stream, which a CUDA graph capture needs at its end."""
        if self.forked:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
            self.forked = False
