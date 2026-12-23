# SPDX-License-Identifier: Apache-2.0
"""CPU test for the [GB10] clone of lazily read safetensors tensors."""

import pytest
import torch
from safetensors.torch import save_file

from vllm.config import LoadConfig
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.models.qwen4_exp.nvidia.ngram_embedding import _maps_entry


@pytest.mark.parametrize(
    ("load_format", "lazily"),
    [
        ("safetensors", True),
        ("safetensors", False),
        # Whole-file formats fall back to the lazy iterator for such a source.
        ("fastsafetensors", True),
        ("instanttensor", True),
    ],
)
def test_only_a_lazy_filtered_source_is_cloned(tmp_path, load_format, lazily):
    """Other filtered loads keep the mmap view, which the target's full
    checkpoint does not need copied and engram disk offload binds to a file."""
    save_file(
        {"used": torch.ones(4096), "unused": torch.ones(4)},
        tmp_path / "model.safetensors",
    )
    source = DefaultModelLoader.Source(
        str(tmp_path),
        revision=None,
        is_unused_weight=lambda name: name == "unused",
        load_filtered_weights_lazily=lazily,
    )
    loader = DefaultModelLoader(LoadConfig(load_format=load_format))

    [(name, tensor)] = loader._get_weights_iterator(source)
    path, _ = _maps_entry(tensor.data_ptr())
    assert name == "used"
    assert path.endswith("model.safetensors") is not lazily
