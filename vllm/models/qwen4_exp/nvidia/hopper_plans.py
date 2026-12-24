# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel plans measured on one Hopper GPU type, from a file the operator names.

The fastest tiles differ between an H100, an H200 and a GH200, so no table is
built in. `QWEN4EXP_HOPPER_PLANS` is the path of a JSON object. Its `gpus` lists
the device names the plans were measured on, and each other key is one of
`PLAN_SETTINGS` with the value that setting takes. A setting that is also in the
environment wins over the file. On a GPU the file does not list, none of its
plans apply and the log says so; a file that cannot be read stops the boot.
"""

import functools
import json
import os
from pathlib import Path

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

PLAN_FILE_ENV = "QWEN4EXP_HOPPER_PLANS"
PLAN_SETTINGS = (
    "QWEN4EXP_EXPERT_TILE_PLANS",
    "QWEN4EXP_HC_DOWN_PLANS",
    "QWEN4EXP_HC_UP_FUSED_MAX_ROWS",
    "QWEN4EXP_EXTRA_GEMM_PLANS",
)


def parse_plan_file(raw: str) -> tuple[list[str], dict[str, str]]:
    """The device names and `{setting: its value as JSON}` of a plan file."""
    try:
        content = json.loads(raw)
    except ValueError as e:
        raise ValueError(f"{PLAN_FILE_ENV}: not valid JSON: {e}") from None
    if not isinstance(content, dict):
        raise ValueError(f"{PLAN_FILE_ENV}: expected a JSON object")
    gpus = content.pop("gpus", None)
    if (
        not isinstance(gpus, list)
        or not gpus
        or not all(isinstance(name, str) and name for name in gpus)
    ):
        raise ValueError(f"{PLAN_FILE_ENV}: `gpus` must list device names")
    if unknown := sorted(set(content) - set(PLAN_SETTINGS)):
        raise ValueError(f"{PLAN_FILE_ENV}: unknown settings {unknown}")
    return gpus, {name: json.dumps(value) for name, value in content.items()}


@functools.cache
def _file_settings() -> dict[str, str]:
    """The plan file's settings if it is for this GPU; read once per process."""
    path = os.environ.get(PLAN_FILE_ENV, "").strip()
    if not path:
        if current_platform.is_device_capability(90):
            logger.info(
                "%s is unset: default kernel plans on %s",
                PLAN_FILE_ENV,
                current_platform.get_device_name(),
            )
        return {}
    gpus, settings = parse_plan_file(Path(path).read_text())
    device = current_platform.get_device_name()
    if device not in gpus:
        logger.warning(
            "%s: %s has plans for %s, not for %s: default kernel plans",
            PLAN_FILE_ENV,
            path,
            gpus,
            device,
        )
        return {}
    logger.info("%s: %s sets %s on %s", PLAN_FILE_ENV, path, sorted(settings), device)
    return settings


def plan_setting(name: str) -> str:
    """The raw value of one of `PLAN_SETTINGS`; empty when nothing sets it."""
    return os.environ.get(name, "").strip() or _file_settings().get(name, "")
