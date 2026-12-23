# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Full-sequence admission on hybrid models: it must not admit a request whose
first speculative decode step the pool cannot hold, nor refuse one that fits."""

import pytest

from tests.v1.core.test_prefix_caching import (
    _make_hybrid_kv_cache_config,
    _replace_group,
    make_kv_cache_manager,
    make_request,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash


@pytest.mark.parametrize(
    ("num_prompt", "num_output"),
    [
        # The step computes tokens 17-20, so the state at 16 stays the input.
        pytest.param(16, 0, id="crosses-block"),
        pytest.param(12, 4, id="resumed"),
        pytest.param(20, 0, id="same-block"),
        pytest.param(31, 0, id="retained-checkpoint"),
    ],
)
def test_one_chunk_prefill_is_admitted_iff_its_first_decode_step_fits(
    num_prompt, num_output
):
    init_none_hash(sha256)
    num_spec, num_lookahead = 3, 2
    step_tokens = 1 + num_spec

    def run(num_blocks, checked):
        """Prefill in one chunk, then allocate the first decode step."""
        config = _make_hybrid_kv_cache_config(16, num_blocks + 1, ["full", "mamba"])
        _replace_group(
            config,
            1,
            num_speculative_blocks=num_spec,
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=16,
        )
        manager = make_kv_cache_manager(
            config,
            max_model_len=1024,
            enable_caching=True,
            hash_block_size=16,
            retention_interval=0,
        )
        request = make_request("0", list(range(num_prompt)), 16, sha256)
        request.append_output_token_ids(list(range(num_output)))
        prefill = manager.allocate_slots(
            request,
            request.num_tokens,
            num_lookahead_tokens=num_lookahead,
            full_sequence_must_fit=checked,
            num_decode_step_tokens=step_tokens + num_lookahead,
            num_decode_step_main_tokens=step_tokens,
        )
        if prefill is None:
            return False, False
        request.num_computed_tokens = request.num_tokens
        pool = manager.block_pool
        pool.free_blocks(manager.take_mamba_prefill_checkpoints()[1])
        manager.new_step_starts()
        request.append_output_token_ids(7)
        decode = manager.allocate_slots(
            request, step_tokens, num_lookahead_tokens=num_lookahead
        )
        return True, decode is not None

    for num_blocks in range(4, 14):
        fits = all(run(num_blocks, checked=False))
        assert run(num_blocks, checked=True) == (fits, fits), num_blocks
