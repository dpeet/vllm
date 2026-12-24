# SPDX-License-Identifier: Apache-2.0
"""CPU test: the Qwen GDN warmup compiles the post-conv variant that serving runs.

Usage (in the image under test):
    python3 -m pytest tests/gb10/test_qwen_triton_warmup_cpu.py
"""

import inspect
import re
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv as ops
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn
from vllm.model_executor.warmup.qwen_triton_warmup import (
    _qwen_gdn_warmup_config,
    _warm_fused_post_conv_kernel,
)


def _gdn_layer(backend):
    h, hv, k, v, conv = 2, 4, 16, 16, 4
    conv_dim = 2 * h * k + hv * v
    return SimpleNamespace(
        num_k_heads=h,
        num_v_heads=hv,
        head_k_dim=k,
        head_v_dim=v,
        conv_kernel_size=conv,
        tp_size=1,
        kv_cache=(torch.zeros(2, conv_dim, conv - 1), torch.zeros(2, hv, v, k)),
        norm=SimpleNamespace(
            weight=torch.ones(v), norm_before_gate=True, activation="silu"
        ),
        A_log=torch.zeros(hv),
        dt_bias=torch.zeros(hv),
        conv1d=torch.nn.Conv1d(conv_dim, conv_dim, conv, groups=conv_dim, bias=False),
        activation="silu",
        gdn_prefill_backend=backend,
    )


@pytest.mark.parametrize("backend", ["flashinfer", "cutedsl", "triton"])
def test_warmup_uses_the_serving_gate_convention(backend):
    """OUTPUT_G_EXP is a constexpr, so a different value compiles another kernel
    and leaves the served one to the first request."""
    source = inspect.getsource(qwen_gdn_linear_attn)
    served = set(re.findall(r"output_g_exp=(\w+)", source))

    config = _qwen_gdn_warmup_config({"0": _gdn_layer(backend)})
    with mock.patch.object(ops, "fused_post_conv_prep") as prep:
        _warm_fused_post_conv_kernel(torch.device("cpu"), config)
    warmed = {str(call.kwargs["output_g_exp"]) for call in prep.call_args_list}

    assert warmed == served == {"False"}
