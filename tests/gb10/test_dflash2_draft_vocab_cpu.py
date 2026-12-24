# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the [GB10] reduced draft vocabulary of DFlash2.

Usage (in the image under test):
    python3 -m pytest tests/gb10/test_dflash2_draft_vocab_cpu.py
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.model_executor.models import qwen3_dflash2 as dflash2
from vllm.model_executor.models.draft_vocab_tables import frequent_ids

VOCAB, HIDDEN = 256, 8


@pytest.mark.parametrize("size", [49152, 65536])
def test_table_is_ascending_and_on_the_cpu(size):
    with torch.device("meta"):  # models are built under a default device
        ids = frequent_ids(size)
    assert ids.device.type == "cpu"
    assert abs(len(ids) - size) < 40
    assert (ids.diff() > 0).all()
    assert set(range(248044, 248077)) <= set(ids.tolist())  # the special tokens


def test_other_sizes_have_no_table():
    assert frequent_ids(0) is None
    assert frequent_ids(1024) is None


@pytest.mark.parametrize(
    "model_type, capability, expected",
    [("qwen4_exp", 90, 65536), ("qwen4_exp", 121, 0), ("qwen3_5", 90, 0)],
)
def test_default_is_on_only_for_flash_next_on_hopper(
    monkeypatch, model_type, capability, expected
):
    platform = SimpleNamespace(is_device_capability=lambda c: c == capability)
    monkeypatch.setattr(dflash2, "current_platform", platform)
    target = SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(target_model_config=target)
    )
    assert dflash2.default_draft_vocab(config) == expected


def drafter(limit: int, ids: torch.Tensor | None, *, requested: bool, tp_size: int = 1):
    model = object.__new__(dflash2.DFlash2Qwen3ForCausalLM)
    nn.Module.__init__(model)
    model.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)
    model.lm_head.tp_size = tp_size
    model.model = nn.Module()
    model.model.candidate_selector = SimpleNamespace(top_k=4)
    model.candidate_logits_processor = SimpleNamespace(
        get_top_k_tokens=lambda head, h, k: (h @ head.weight.T).topk(k)[::-1]
    )
    model._draft_vocab_limit, model._draft_ids = limit, ids
    model._draft_vocab_requested, model._draft_weight = requested, None
    return model


def test_frequent_ids_give_the_full_head_s_best_among_them():
    torch.manual_seed(0)
    ids = torch.randperm(VOCAB)[:64].sort().values
    model = drafter(64, ids, requested=True)
    hidden = torch.randn(3, HIDDEN)
    scores = hidden @ model.lm_head.weight.T
    outside = torch.ones(VOCAB, dtype=torch.bool)
    outside[ids] = False
    want = scores.masked_fill(outside, -torch.inf).topk(4).indices
    assert torch.equal(model.compute_candidates(hidden)[0], want)


def test_a_head_on_two_gpus_falls_back_by_default_and_raises_when_asked():
    ids = torch.arange(64)
    model = drafter(64, ids, requested=False, tp_size=2)
    hidden = torch.randn(3, HIDDEN)
    want = (hidden @ model.lm_head.weight.T).topk(4).indices
    assert torch.equal(model.compute_candidates(hidden)[0], want)
    with pytest.raises(ValueError, match="QWEN4EXP_DRAFT_VOCAB"):
        drafter(64, ids, requested=True, tp_size=2).compute_candidates(hidden)
