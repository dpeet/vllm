# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the state layouts of the recurrent GDN kernels, run by Triton's
interpreter and compared with a plain loop.

Usage (in the image under test):
    TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= \
        python3 -m pytest tests/gb10/test_fla_state_layout_cpu.py
"""

import os
import sys

import pytest
import torch
import torch.nn.functional as F

from vllm.third_party.flash_linear_attention.ops import (
    fused_recurrent_gated_delta_rule,
    fused_sigmoid_gating_delta_rule_update,
)
from vllm.triton_utils import tl

pytestmark = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1", reason="needs TRITON_INTERPRET=1"
)

H, HV, K, V = 1, 2, 4, 4


@pytest.fixture(autouse=True)
def interpretable_exp(monkeypatch):
    # The interpreter cannot run the libdevice fast_expf that op.exp is on CUDA.
    module = sys.modules[fused_recurrent_gated_delta_rule.__module__]
    monkeypatch.setattr(module, "exp", lambda x: tl.exp(x))


class Inputs:
    """One set of raw inputs, `[B, T, ...]`, for both kernels and the reference."""

    def __init__(self, batch: int, num_tokens: int):
        torch.manual_seed(0)
        shape = (batch, num_tokens)
        self.q = torch.rand(*shape, H, K)
        self.k = F.normalize(torch.rand(*shape, H, K), dim=-1)
        self.v = torch.rand(*shape, HV, V)
        self.a = torch.rand(*shape, HV)
        self.b = torch.rand(*shape, HV)
        self.A_log = torch.rand(HV)
        self.dt_bias = torch.rand(HV)

    def run(self, name: str, **kwargs):
        qkv = dict(q=self.q, k=self.k, v=self.v)
        if name == "sigmoid":
            gate = dict(a=self.a, b=self.b, A_log=self.A_log, dt_bias=self.dt_bias)
            return fused_sigmoid_gating_delta_rule_update(**qkv, **gate, **kwargs)
        g = -self.A_log.exp() * F.softplus(self.a + self.dt_bias)
        return fused_recurrent_gated_delta_rule(
            **qkv, g=g, beta=self.b.sigmoid(), **kwargs
        )

    def reference(self, state: torch.Tensor, start: int, end: int):
        """Outputs and per-token states of one sequence of the flattened batch."""
        q, k, v, a, b = (
            x.flatten(0, 1) for x in (self.q, self.k, self.v, self.a, self.b)
        )
        outs, states = [], []
        for t in range(start, end):
            decay = (-self.A_log.exp() * F.softplus(a[t] + self.dt_bias)).exp()
            state = state * decay[:, None, None]
            delta = (v[t] - state @ k[t, 0]) * b[t].sigmoid()[:, None]
            state = state + delta[:, :, None] * k[t, 0]
            outs.append(state @ q[t, 0] * K**-0.5)
            states.append(state)
        return outs, states


@pytest.mark.parametrize("name", ["recurrent", "sigmoid"])
@pytest.mark.parametrize("packed", [False, True])
def test_non_inplace_keeps_one_state_per_token(name, packed):
    """Without in-place storage, sequence i starts from initial_state[i] and the
    result holds exactly one state per token."""
    if packed:
        batch, num_tokens, bounds = 1, 6, [0, 1, 4, 6]
        cu_seqlens = torch.tensor(bounds, dtype=torch.int32)
    else:
        batch, num_tokens, bounds, cu_seqlens = 3, 2, [0, 2, 4, 6], None
    inputs = Inputs(batch, num_tokens)
    initial_state = torch.rand(3, HV, V, K)
    before = initial_state.clone()

    out, states = inputs.run(
        name,
        initial_state=initial_state,
        inplace_final_state=False,
        cu_seqlens=cu_seqlens,
    )

    outs_ref, states_ref = [], []
    for i in range(3):
        o, s = inputs.reference(before[i], bounds[i], bounds[i + 1])
        outs_ref += o
        states_ref += s
    assert states.shape == (6, HV, V, K)
    torch.testing.assert_close(out.flatten(0, 1), torch.stack(outs_ref))
    torch.testing.assert_close(states, torch.stack(states_ref))
    torch.testing.assert_close(initial_state, before, rtol=0, atol=0)


@pytest.mark.parametrize("name", ["recurrent", "sigmoid"])
@pytest.mark.parametrize("num_accepted", [1, 2, 3, 4])
def test_accepted_count_selects_a_slot_of_a_strided_row(name, num_accepted):
    """The slots of a sequence are the logical row of ssm_state_indices, whatever
    its strides. A count past that row reads no slot and zeroes the output."""
    num_tokens = 3
    inputs = Inputs(1, 2 * num_tokens)
    # Every second column of a wider table; the others hold a slot that exists,
    # so that reading one changes the result instead of crashing.
    table = torch.full((2, 8), 7, dtype=torch.int32)
    slots = table[:, 1:7:2]
    slots.copy_(torch.arange(1, 7).view(2, num_tokens))
    state = torch.rand(8, HV, V, K)
    before = state.clone()

    out, _ = inputs.run(
        name,
        initial_state=state,
        cu_seqlens=torch.tensor([0, num_tokens, 2 * num_tokens], dtype=torch.int32),
        ssm_state_indices=slots,
        num_accepted_tokens=torch.tensor([1, num_accepted], dtype=torch.int32),
    )

    expected = before.clone()
    outs_ref = []
    for i, accepted in enumerate((1, num_accepted)):
        if accepted > num_tokens:
            outs_ref += [torch.zeros(HV, V)] * num_tokens
            continue
        start = i * num_tokens
        o, s = inputs.reference(
            before[slots[i, accepted - 1]], start, start + num_tokens
        )
        outs_ref += o
        expected[slots[i].long()] = torch.stack(s)
    torch.testing.assert_close(out.flatten(0, 1), torch.stack(outs_ref))
    torch.testing.assert_close(state, expected)
