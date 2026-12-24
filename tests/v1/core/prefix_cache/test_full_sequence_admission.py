# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Full-sequence admission on hybrid models: it must not refuse what an idle
engine can run, nor admit a request whose first speculative decode step the
pool cannot hold."""

import pytest

from tests.v1.core.test_prefix_caching import (
    _make_hybrid_kv_cache_config,
    _replace_group,
    make_kv_cache_manager,
    make_request,
)
from tests.v1.kv_connector.unit.utils import (
    create_scheduler,
    create_vllm_config,
    set_mtp_config,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request

BLOCK_SIZE, MAX_LEN = 128, 384


def _make_scheduler(groups, hash_block_size, num_spec, num_checkpoints, budget):
    """A scheduler with the smallest pool that startup accepts for `groups`."""
    config = create_vllm_config(
        block_size=BLOCK_SIZE,
        max_num_batched_tokens=budget,
        max_model_len=MAX_LEN,
        hf_overrides={"max_position_embeddings": MAX_LEN},
    )
    config.kv_transfer_config = None
    config.scheduler_config.async_scheduling = False
    config.cache_config.prefix_match_unit = hash_block_size
    config.cache_config.prefix_cache_retention_interval = 0
    config.cache_config.scheduler_block_size = BLOCK_SIZE
    if num_spec:
        set_mtp_config(config)  # One MTP module, run num_spec times.
        config.speculative_config.num_speculative_tokens = num_spec
    cache = _make_hybrid_kv_cache_config(BLOCK_SIZE, 1, groups)
    cache.prefix_cache_retention_interval = 0
    for i, group in enumerate(groups):
        if group == "mamba":
            _replace_group(
                cache,
                i,
                num_speculative_blocks=num_spec,
                num_prefill_checkpoint_blocks=num_checkpoints,
                prefill_checkpoint_alignment=hash_block_size,
            )
    cache.num_blocks = 1 + sum(
        group.max_allocated_blocks_per_request(config)
        for group in cache.kv_cache_groups
    )
    return create_scheduler(config, cache.num_blocks, cache, hash_block_size)


def _run_alone(scheduler, request, num_spec):
    """Run `request` to its end and return whether the engine kept moving."""
    scheduler.add_request(request)
    num_idle_steps = 0
    while not request.is_finished():
        output = scheduler.schedule()
        num_idle_steps = 0 if output.num_scheduled_tokens else num_idle_steps + 1
        if num_idle_steps > 2:
            return False
        req_ids = list(output.num_scheduled_tokens)
        sampled = [request.num_computed_tokens >= request.num_tokens for _ in req_ids]
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=req_ids, sampled_token_ids=[[7] if s else [] for s in sampled]
            ),
        )
        if num_spec and not request.is_finished():
            scheduler.update_draft_token_ids(
                DraftTokenIds(req_ids, [[8] * num_spec if s else [] for s in sampled])
            )
    return True


@pytest.mark.parametrize("budget", [128, 1024])
@pytest.mark.parametrize("num_checkpoints", [0, 1])
@pytest.mark.parametrize("num_spec", [0, 3])
@pytest.mark.parametrize("hash_block_size", [64, 128])
def test_idle_engine_runs_every_request_startup_accepts(
    hash_block_size, num_spec, num_checkpoints, budget, request
):
    """In the smallest pool that startup accepts, no block will ever free up for
    a refused request, whatever prefix it hits."""
    init_none_hash(sha256)
    scheduler = _make_scheduler(
        ["full", "mamba"], hash_block_size, num_spec, num_checkpoints, budget
    )
    request.addfinalizer(scheduler.shutdown)
    pool = scheduler.kv_cache_manager.block_pool
    tokens = list(range(1000, 1000 + MAX_LEN))

    def run(name, prompt, max_tokens):
        req = Request(
            request_id=name,
            prompt_token_ids=prompt,
            mm_features=None,
            sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
            pooling_params=None,
            block_hasher=get_request_block_hasher(hash_block_size, sha256),
        )
        moved = _run_alone(scheduler, req, num_spec)
        assert moved, f"{name}: {len(prompt)} tokens never admitted"
        assert req.num_preemptions == 0, name
        assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1

    lengths = [n + d for n in range(64, MAX_LEN, 64) for d in (-4, 0, 1, 60)]
    for prefix in (0, 68, 132, 196, 260):
        for length in lengths:
            if length >= MAX_LEN - 1 or length < prefix:
                continue
            assert scheduler.reset_prefix_cache()
            if prefix:
                run(f"seed-{prefix}-{length}", tokens[:prefix], 1)
            suffix = [t + 10**6 for t in tokens[prefix:length]]
            run(f"req-{prefix}-{length}", tokens[:prefix] + suffix, 6)


@pytest.mark.parametrize("prefix_len, whole_block_hit", [(68, 0), (196, 128)])
def test_whole_block_fallback_bounds_only_the_local_hit_until_admission(
    prefix_len, whole_block_hit, request
):
    """The fallback must not turn off the request's external KV reads, nor bound
    its lookup after a later preemption."""
    init_none_hash(sha256)
    hash_block_size = 64
    scheduler = _make_scheduler(["full", "mamba"], hash_block_size, 0, 1, 1024)
    request.addfinalizer(scheduler.shutdown)
    tokens = list(range(1000, 1300))
    seed, req = (
        Request(
            request_id=name,
            prompt_token_ids=prompt,
            mm_features=None,
            sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
            pooling_params=None,
            block_hasher=get_request_block_hasher(hash_block_size, sha256),
        )
        for name, prompt, max_tokens in (
            ("seed", tokens[:prefix_len], 1),
            ("req", tokens[:prefix_len] + [t + 10**6 for t in tokens[prefix_len:]], 6),
        )
    )
    assert _run_alone(scheduler, seed, 0)

    scheduler.add_request(req)
    assert not scheduler.schedule().num_scheduled_tokens
    assert req.get_max_cache_hit_length() == whole_block_hit
    assert not req.skip_reading_external_kv

    assert scheduler.schedule().num_scheduled_tokens
    assert req.get_max_cache_hit_length() == req.num_tokens - 1
    assert not req.skip_reading_external_kv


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
