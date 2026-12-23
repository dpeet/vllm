# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the [GB10] disk-backed PLE table (ple_disk.py) on a small
synthetic checkpoint."""

import pytest
import torch
from safetensors.torch import save_file

from vllm.config import VllmConfig
from vllm.model_executor.model_loader.reload.inplace import reload_weights
from vllm.models.qwen4_exp.nvidia.ple_disk import Qwen4ExpPLEDiskEmbedding
from vllm.utils.torch_utils import set_default_torch_dtype

PREFIX = "model.layers.1.ple.ple_embedding.ngram_embedding"
SCALE = torch.tensor(0.1, dtype=torch.float32)  # not representable in BF16


@pytest.fixture
def embedding(tmp_path):
    shards = {
        f"{PREFIX}.shard_{i}.weight": torch.ones(4, 8).to(torch.float8_e4m3fn)
        for i in range(2)
    }
    save_file(
        shards | {f"{PREFIX}.weight_scale": SCALE}, tmp_path / "model.safetensors"
    )
    # The model loader builds modules under the model's dtype.
    with set_default_torch_dtype(torch.bfloat16):
        return Qwen4ExpPLEDiskEmbedding(
            8,
            8,
            prefix=PREFIX,
            model_dir=str(tmp_path),
            split_parts=2,
            expected_dtype=torch.float8_e4m3fn,
        )


def test_fp32_scale_survives_a_bf16_model(embedding):
    embedding.load_scale(SCALE)
    embedding.verify_loaded()
    assert embedding.weight_scale == SCALE


@pytest.mark.parametrize("is_checkpoint_format", [True, False])
def test_reload_is_refused_before_any_weight_is_written(
    embedding, is_checkpoint_format
):
    """The rows stay in the old checkpoint's files whichever format reloads."""
    model = torch.nn.Module()
    model.ple = embedding
    model.norm = torch.nn.Linear(2, 2, bias=False).requires_grad_(False)
    before = model.norm.weight.clone()

    with pytest.raises(RuntimeError, match="in-place weight reload"):
        reload_weights(
            VllmConfig(),
            model,
            iter([("norm.weight", before + 1)]),
            None,
            is_checkpoint_format,
        )
    assert torch.equal(model.norm.weight, before)
