# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the [GB10] QWEN4EXP_EXTRA_GEMM_PLANS hook (low_latency_gemm.py).

Usage (in the image under test):
    python3 -m pytest tests/gb10/test_extra_gemm_plans_cpu.py
"""

import json
from unittest import mock

import pytest
import torch
from torch import nn

from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import SkinnyGemmConfig
from vllm.models.qwen4_exp.nvidia import hopper_plans
from vllm.models.qwen4_exp.nvidia import low_latency_gemm as gemm

SM90 = (9, 0)
NEW = dict(n=512, k=2560, m=4, block_size=160, outputs_per_block=1, k_unroll=2)
OVERRIDE = dict(
    n=320, k=10240, m=1, block_size=128, outputs_per_block=2, static_k=10240
)


@pytest.fixture(autouse=True)
def hopper(monkeypatch):
    monkeypatch.setattr(gemm.current_platform, "get_device_capability", lambda: SM90)
    monkeypatch.setattr(hopper_plans, "_file_settings", dict)
    monkeypatch.delenv(gemm.EXTRA_GEMM_PLANS_ENV, raising=False)
    gemm._extra_gemm_plans.cache_clear()
    gemm._merge_extra_gemm_plans.cache_clear()
    yield
    gemm._extra_gemm_plans.cache_clear()
    gemm._merge_extra_gemm_plans.cache_clear()


def _set(monkeypatch, entries):
    monkeypatch.setenv(gemm.EXTRA_GEMM_PLANS_ENV, json.dumps(entries))


@pytest.mark.parametrize("raw", [None, "", "  "])
def test_unset_returns_the_table_itself(monkeypatch, raw):
    if raw is not None:
        monkeypatch.setenv(gemm.EXTRA_GEMM_PLANS_ENV, raw)
    with mock.patch.object(gemm.logger, "info") as info:
        assert gemm._device_gemm_plans() is gemm.QWEN4_EXP_SM90_GEMM_PLANS
    info.assert_not_called()


def test_merge_adds_overrides_and_leaves_the_table_alone(monkeypatch):
    before = {shape: dict(p) for shape, p in gemm.QWEN4_EXP_SM90_GEMM_PLANS.items()}
    _set(monkeypatch, [NEW, OVERRIDE])
    with mock.patch.object(gemm.logger, "info") as info:
        plans = gemm._device_gemm_plans()
        assert gemm._device_gemm_plans() is plans
    assert info.call_count == 1
    assert info.call_args.args[2] == 2  # the number of entries

    assert plans[(512, 2560)] == {4: SkinnyGemmConfig(4, 160, 1, k_unroll=2)}
    assert plans[(320, 10240)][1] == SkinnyGemmConfig(1, 128, 2, static_k=10240)
    # The other token counts of an overridden shape, and other shapes, stay.
    assert plans[(320, 10240)][2] == before[(320, 10240)][2]
    assert before == gemm.QWEN4_EXP_SM90_GEMM_PLANS
    assert all(plans[s] == p for s, p in before.items() if s != (320, 10240))


def test_device_without_a_table_gets_the_extra_plans(monkeypatch):
    monkeypatch.setattr(gemm.current_platform, "get_device_capability", lambda: (8, 6))
    _set(monkeypatch, [NEW])
    assert list(gemm._device_gemm_plans()) == [(512, 2560)]


@pytest.mark.parametrize(
    "raw,match",
    [
        ("{", "not valid JSON"),
        ('{"n": 1}', "expected a JSON list"),
        ("[1]", "not an object"),
        ('[{"n": 1, "n": 2}]', "duplicate key"),
        (json.dumps([NEW | {"warps": 4}]), "unknown fields"),
        (json.dumps([{k: v for k, v in NEW.items() if k != "m"}]), "lacks"),
        (json.dumps([NEW | {"m": 17}]), "m must be an integer in"),
        (json.dumps([NEW | {"m": True}]), "m must be an integer in"),
        (json.dumps([NEW | {"m": 4.0}]), "m must be an integer in"),
        (json.dumps([NEW | {"m": "4"}]), "m must be an integer in"),
        (json.dumps([NEW | {"static_k": None}]), "static_k must be an integer in"),
        (json.dumps([NEW | {"k_unroll": 0}]), "k_unroll must be an integer in"),
        (json.dumps([NEW | {"block_size": 100}]), "multiple of 32"),
        (json.dumps([NEW | {"vector_width": 3}]), "vector_width must be"),
        (json.dumps([NEW | {"outputs_per_block": 3}]), "outputs_per_block"),
        (json.dumps([NEW | {"block_size": 128}]), "k must be divisible"),
        (json.dumps([NEW | {"static_k": 1280}]), "static_k must equal k"),
        (
            json.dumps([NEW | {"block_size": 320, "static_k": 2560}]),
            "at least two tiles",
        ),
        (json.dumps([NEW, NEW]), "repeats"),
    ],
)
def test_bad_values_raise_at_model_init(monkeypatch, raw, match):
    monkeypatch.setenv(gemm.EXTRA_GEMM_PLANS_ENV, raw)
    with pytest.raises(ValueError, match=match):
        gemm.enable_qwen4_exp_low_latency_gemm(nn.Module(), torch.bfloat16)


def test_every_shipped_plan_is_expressible():
    """The schema covers what the tables use, so a sweep winner always fits."""
    for (n, k), plans in gemm.QWEN4_EXP_SM90_GEMM_PLANS.items():
        for m, config in plans.items():
            entry = dict(
                n=n,
                k=k,
                m=m,
                block_size=config.block_size,
                outputs_per_block=config.outputs_per_block,
                k_unroll=config.k_unroll,
                vector_width=config.vector_width,
            )
            if config.static_k is not None:
                entry["static_k"] = config.static_k
            assert gemm.parse_extra_gemm_plans(json.dumps([entry])) == {
                (n, k): {m: config}
            }


@pytest.mark.parametrize("extra", [False, True])
def test_installation_and_dispatch_follow_the_extra_plans(monkeypatch, extra):
    class FakeLinear(gemm.LinearBase):
        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.quant_method = gemm.UnquantizedLinearMethod()
            self.weight = nn.Parameter(torch.empty(512, 2560, dtype=torch.bfloat16))

    if extra:
        _set(monkeypatch, [NEW])
    model = nn.Module()
    model.gate = FakeLinear()
    kernel = mock.Mock(return_value="skinny")
    kernel.is_available.return_value = True
    monkeypatch.setattr(gemm, "shape_dynamic_skinny_gemm", kernel)
    monkeypatch.setattr(gemm, "_runtime_ok", lambda x, weight, config: True)

    gemm.enable_qwen4_exp_low_latency_gemm(model, torch.bfloat16)
    installed = isinstance(model.gate.quant_method, gemm.Qwen4ExpLowLatencyLinearMethod)
    assert installed == extra
    assert kernel.request_warmup_configs.called == extra
    if extra:
        config = SkinnyGemmConfig(4, 160, 1, k_unroll=2)
        assert kernel.request_warmup_configs.call_args.args[1] == {config}

    x = torch.zeros(4, 2560, dtype=torch.bfloat16)
    out = gemm._qwen4_exp_low_latency_gemm(x, model.gate.weight)
    assert (out == "skinny") if extra else (out.shape == (4, 512))
