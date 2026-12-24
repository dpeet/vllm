# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the [GB10] SM90 fusions around the routed experts (hopper_moe.py)
and the down projection's plans: tables, switches, hooks. The kernels need a GPU.

Usage (in the image under test):
    python3 -m pytest tests/gb10/test_hopper_moe_cpu.py
"""

import json
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    HummingIndexedExperts,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
)
from vllm.models.qwen4_exp.nvidia import hopper_moe
from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu import parse_sm90_plans

PLAN = {"block_shape": [8, 128, 128], "warp_shape": [8, 32, 64], "num_stages": 3}
SMALL, LARGE = {"block_shape": [8, 1, 1]}, {"block_shape": [16, 1, 1]}
TABLE = [[0, 20, SMALL], [20, 65536, LARGE]]
FMA = {"kind": "fma", "threads": 128, "ahead": 5, "regs": 128, "early": True}
MMA = {"kind": "mma", "split": 8, "stages": 5, "tile_n": 32, "early": True}


def test_merge_replaces_our_rows_and_leaves_no_gap():
    ours = [(4, 5, PLAN), (20, 20, PLAN)]
    merged = hopper_moe.merge_tiles(ours, TABLE)
    assert merged[0][0] == 0 and merged[-1][1] == 65536
    assert all(a[1] == b[0] for a, b in zip(merged, merged[1:]))
    for rows in range(1, 40):
        want = PLAN if rows in (4, 5, 20) else SMALL if rows <= 2 else LARGE
        got = next(p for lo, hi, p in merged if lo < rows * 10 <= hi)
        assert got is want, rows
    assert hopper_moe.merge_tiles([], TABLE) == TABLE


def test_early_launch_stops_at_16_rows_and_yields_to_a_plan():
    late = [[0, 40, SMALL | {"use_pdl": False}], [40, 65536, LARGE]]
    early = hopper_moe.launch_early(late)
    assert [entry[:2] for entry in early] == [[0, 40], [40, 160], [160, 65536]]
    assert [entry[2].get("use_pdl") for entry in early] == [False, True, None]


@pytest.mark.parametrize(
    "tiles",
    [
        "x",
        [],
        {},
        {"w1": []},
        {"w13": [[4, 3, PLAN]]},
        {"w13": [[4, 5, PLAN], [5, 6, PLAN]]},
        {"w2": [[1, 70000, PLAN]]},
        {"w2": [[4, 4, SMALL]]},
        {"w2": [[4, PLAN]]},
    ],
)
def test_bad_expert_tiles_raise(tiles):
    raw = tiles if isinstance(tiles, str) else json.dumps(tiles)
    with pytest.raises(ValueError, match="QWEN4EXP_EXPERT_TILE_PLANS"):
        hopper_moe.parse_expert_tiles(raw)


def test_down_plans_become_compile_keys():
    plans = parse_sm90_plans(json.dumps({"4": FMA, "5": MMA}))
    assert plans == {
        4: ("fma", 4, 10240, 128, 5, 128, True),
        5: ("mma", 8, 5, 32, True),
    }


@pytest.mark.parametrize(
    "plans",
    [
        "x",
        [],
        {"4": {}},
        {"4": FMA | {"rows": 4}},
        {"4": FMA | {"early": 1}},
        {"0": FMA},
        {"99": FMA},
        {"4": {"kind": "mma"}},
        {"4": 7},
    ],
)
def test_bad_down_plans_raise(plans):
    raw = plans if isinstance(plans, str) else json.dumps(plans)
    with pytest.raises(ValueError, match="QWEN4EXP_HC_DOWN_PLANS"):
        parse_sm90_plans(raw)


@pytest.fixture
def layer(monkeypatch):
    """A fake MoE layer on SM90 without a plan file."""
    platform = SimpleNamespace(is_device_capability=lambda c: c == 90)
    monkeypatch.setattr(hopper_moe, "current_platform", platform)
    monkeypatch.setattr(hopper_moe, "plan_setting", lambda name: "")
    monkeypatch.setattr(hopper_moe, "load_route_kernel", lambda device, size: None)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    for name in hopper_moe._DEFAULTS:
        monkeypatch.delenv(name, raising=False)
    experts = HummingIndexedExperts.__new__(HummingIndexedExperts)
    experts.moe_config = SimpleNamespace(
        num_experts=512,
        num_local_experts=512,
        experts_per_token=10,
        is_lora_enabled=False,
    )
    experts.w13_tuning_config = experts.w2_tuning_config = TABLE
    quant_method = SimpleNamespace(moe_kernel=SimpleNamespace(fused_experts=experts))
    return SimpleNamespace(
        routed_experts=SimpleNamespace(quant_method=quant_method),
        router=FusedTopKRouter(10, 512),
        experts=experts,
        platform=platform,
    )


def test_every_fusion_is_on_by_default_on_sm90(layer):
    experts = layer.experts
    assert hopper_moe.enable_hopper_moe(layer) is experts
    assert experts.defer_reduce_max_rows == 32
    assert experts.activation_early_max_rows == 160
    sizes = layer.router.small_batch_router.block_sizes
    assert (sizes[2], sizes[3], sizes[32]) == (8, 16, 16)
    # No plan file: Humming's own tiles, with the early launch.
    tiles = [(lo, hi, p["block_shape"]) for lo, hi, p in experts.w13_tuning_config]
    assert tiles == [
        (0, 20, [8, 1, 1]),
        (20, 160, [16, 1, 1]),
        (160, 65536, [16, 1, 1]),
    ]
    # A weight reload runs this again.
    before = json.loads(experts.w13_tuning_config_str)
    hopper_moe.enable_hopper_moe(layer)
    assert json.loads(experts.w13_tuning_config_str) == before


def test_other_gpus_are_left_alone(layer):
    layer.platform.is_device_capability = lambda c: False
    assert hopper_moe.enable_hopper_moe(layer) is None
    assert layer.router.small_batch_router is None
    assert layer.experts.w13_tuning_config is TABLE


def test_all_switches_off_changes_nothing(layer, monkeypatch):
    for name in hopper_moe._DEFAULTS:
        monkeypatch.setenv(name, "0")
    assert hopper_moe.enable_hopper_moe(layer) is None
    assert layer.router.small_batch_router is None
    assert layer.experts.w13_tuning_config is TABLE


@pytest.mark.parametrize("value", ["2", "", "true"])
def test_a_switch_takes_only_0_and_1(monkeypatch, value):
    monkeypatch.setenv("QWEN4EXP_FUSED_ROUTE", value)
    with pytest.raises(ValueError, match="QWEN4EXP_FUSED_ROUTE"):
        hopper_moe.switch("QWEN4EXP_FUSED_ROUTE")


def test_the_router_s_alignment_is_used_only_where_it_fits():
    weights = torch.rand(4, 10)
    ids = torch.zeros(4, 10, dtype=torch.int32)
    aligned = tuple(torch.zeros(1) for _ in range(3))
    ids.precomputed_alignment = (8, 512, aligned)
    router = FusedTopKRouter(10, 512)
    router.small_batch_router = lambda logits, dtype: (weights, ids)
    logits = torch.zeros(4, 512, dtype=torch.bfloat16)
    _, routed = router.select_experts(torch.zeros(4, 2560), logits, torch.int32)
    assert routed is ids
    got = moe_align_block_size(routed, 8, 512, ignore_invalid_experts=True)
    assert got is aligned


def test_the_route_kernel_declines_batches_it_does_not_take():
    router = hopper_moe.SmallBatchRouter({4: 8})
    bf16 = {"dtype": torch.bfloat16}
    assert router(torch.zeros(5, 512, **bf16), None) is None
    assert router(torch.zeros(4, 512), None) is None
    assert router(torch.zeros(4, 512, **bf16), torch.int64) is None


def test_deferred_routes_are_taken_once(layer):
    layer.experts._deferred_routes = (1, 2, 3)
    assert layer.experts.take_deferred_routes() == (1, 2, 3)
    assert layer.experts.take_deferred_routes() is None
