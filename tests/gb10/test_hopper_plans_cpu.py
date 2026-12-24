# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the [GB10] QWEN4EXP_HOPPER_PLANS file (hopper_plans.py).

Usage (in the image under test):
    python3 -m pytest tests/gb10/test_hopper_plans_cpu.py
"""

import json
from types import SimpleNamespace
from unittest import mock

import pytest

from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import SkinnyGemmConfig
from vllm.models.qwen4_exp.nvidia import hopper_moe, hopper_plans, hyperconnection
from vllm.models.qwen4_exp.nvidia import low_latency_gemm as gemm
from vllm.models.qwen4_exp.nvidia.ops.cute_dsl import hc_down_silu

TILE = {"block_shape": [8, 128, 128], "warp_shape": [8, 32, 64], "num_stages": 4}
FILE = {
    "gpus": ["NVIDIA H200"],
    "QWEN4EXP_EXPERT_TILE_PLANS": {"w13": [[7, 7, TILE]]},
    "QWEN4EXP_HC_DOWN_PLANS": {
        "7": {"kind": "mma", "split": 8, "stages": 5, "tile_n": 32, "early": True}
    },
    "QWEN4EXP_HC_UP_FUSED_MAX_ROWS": 28,
    "QWEN4EXP_EXTRA_GEMM_PLANS": [
        {"n": 512, "k": 2560, "m": 7, "block_size": 64, "outputs_per_block": 2}
    ],
}
CACHES = (
    hopper_plans._file_settings,
    gemm._extra_gemm_plans,
    gemm._merge_extra_gemm_plans,
    hyperconnection.sm90_up_fused_max_rows,
)


@pytest.fixture(autouse=True)
def h200(monkeypatch):
    platform = SimpleNamespace(
        is_device_capability=lambda c: c in (90, (9, 0)),
        is_device_capability_family=lambda c: c == 90,
        get_device_capability=lambda: (9, 0),
        get_device_name=lambda: "NVIDIA H200",
    )
    for module in (hopper_moe, hopper_plans, gemm, hc_down_silu):
        monkeypatch.setattr(module, "current_platform", platform)
    for name in (hopper_plans.PLAN_FILE_ENV, *hopper_plans.PLAN_SETTINGS):
        monkeypatch.delenv(name, raising=False)
    for cached in CACHES:
        cached.cache_clear()
    yield platform
    for cached in CACHES:
        cached.cache_clear()


@pytest.fixture
def plan_file(monkeypatch, tmp_path):
    def write(content):
        path = tmp_path / "plans.json"
        raw = content if isinstance(content, str) else json.dumps(content)
        path.write_text(raw)
        monkeypatch.setenv(hopper_plans.PLAN_FILE_ENV, str(path))

    return write


def in_effect() -> tuple:
    """What each reader of a setting ends up with: expert tiles at 7 rows, the
    down projection at 7, the fused up limit, the router GEMM at 7."""
    table = [[0, 65536, {"block_shape": [16, 1, 1]}]]
    experts = SimpleNamespace(
        **{f"{n}_tuning_config": [list(e) for e in table] for n in ("w13", "w2")}
    )
    hopper_moe._install_tuning(experts, ["QWEN4EXP_EXPERT_TILES"])
    tiles = json.loads(experts.w13_tuning_config_str)
    return (
        next(plan for lo, hi, plan in tiles if lo < 70 <= hi),
        hc_down_silu.HcDownSiluGemm(320, 4, 10240).dispatch(7),
        hyperconnection.sm90_up_fused_max_rows(),
        gemm._device_gemm_plans().get((512, 2560), {}).get(7),
    )


DEFAULT = ({"block_shape": [16, 1, 1]}, ("mma", 6, 5, 8), 16, None)
PLANNED = (TILE, ("mma", 8, 5, 32, True), 28, SkinnyGemmConfig(7, 64, 2))


def test_no_file_keeps_the_defaults_and_says_so():
    with mock.patch.object(hopper_plans.logger, "info") as info:
        assert in_effect() == DEFAULT
    info.assert_called_once()
    assert info.call_args.args[2] == "NVIDIA H200"


def test_file_for_this_gpu_reaches_every_reader(plan_file):
    plan_file(FILE)
    assert in_effect() == PLANNED


def test_file_for_another_gpu_is_not_used_and_warns(plan_file, h200):
    plan_file(FILE)
    h200.get_device_name = lambda: "NVIDIA GH200 480GB"
    with mock.patch.object(hopper_plans.logger, "warning") as warning:
        assert in_effect() == DEFAULT
    warning.assert_called_once()
    assert "NVIDIA GH200 480GB" in warning.call_args.args


def test_the_environment_wins_over_the_file(plan_file, monkeypatch):
    plan_file(FILE)
    monkeypatch.setenv("QWEN4EXP_HC_UP_FUSED_MAX_ROWS", "20")
    assert in_effect() == (*PLANNED[:2], 20, PLANNED[3])


@pytest.mark.parametrize(
    "content",
    [
        "{",
        "[]",
        {k: v for k, v in FILE.items() if k != "gpus"},
        FILE | {"gpus": []},
        FILE | {"gpus": "NVIDIA H200"},
        FILE | {"QWEN4EXP_HC_DOWN_PLAN": {}},
    ],
)
def test_a_bad_file_raises(plan_file, content):
    plan_file(content)
    with pytest.raises(ValueError, match=hopper_plans.PLAN_FILE_ENV):
        hopper_plans.plan_setting("QWEN4EXP_HC_DOWN_PLANS")


def test_a_missing_file_raises(monkeypatch, tmp_path):
    monkeypatch.setenv(hopper_plans.PLAN_FILE_ENV, str(tmp_path / "none.json"))
    with pytest.raises(FileNotFoundError):
        hopper_plans.plan_setting("QWEN4EXP_HC_DOWN_PLANS")
