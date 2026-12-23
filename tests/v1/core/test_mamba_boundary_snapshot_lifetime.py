# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lifetime of a hybrid request's reusable Mamba prompt-boundary state.

A hybrid (attention + Mamba "align") prefix-cache hit is the minimum over
groups, and the Mamba side of it is a single state block. That block must stay
out of the free queue for as long as the request's attention blocks do;
otherwise the next turn finds every attention block and no state, and misses
the whole prompt.
"""

import itertools

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    get_group_id,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    MambaSpec,
)
from vllm.v1.request import Request

HASH_BLOCK_SIZE = 16
NUM_BLOCKS = 32
CHURN_PROMPT_LEN = 8 * HASH_BLOCK_SIZE
CHURN_REQUESTS = 12  # cycles the pool several times

_token_ids = itertools.count(1000)


@pytest.fixture(autouse=True)
def _none_hash():
    init_none_hash(sha256)


def _group(name: str, layer: KVCacheLayerConfig) -> KVCacheGroup:
    return KVCacheGroup.from_layers({name: layer})


def _make_config(
    mamba_block_size: int, retention_interval: int | None
) -> KVCacheConfig:
    attn = _group(
        "attn",
        FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=HASH_BLOCK_SIZE,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            )
        ),
    )
    mamba = _group(
        "mamba",
        MambaManager.layer_config(
            MambaSpec(
                block_size=mamba_block_size,
                shapes=((1, 1),),
                dtypes=(torch.float32,),
            ),
            enable_prefix_caching=True,
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=HASH_BLOCK_SIZE,
        ),
    )
    return KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[attn, mamba],
        prefix_cache_retention_interval=retention_interval,
    )


def _make_manager(
    mamba_block_size: int, retention_interval: int | None = None
) -> KVCacheManager:
    config = _make_config(mamba_block_size, retention_interval)
    return KVCacheManager(
        config,
        max_model_len=4096,
        scheduler_block_size=max(group.block_size for group in config.kv_cache_groups),
        hash_block_size=HASH_BLOCK_SIZE,
        enable_caching=True,
    )


def _make_request(request_id: str, prompt: list[int]) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt,
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=64),
        pooling_params=None,
        block_hasher=get_request_block_hasher(HASH_BLOCK_SIZE, sha256),
    )


def _finish_step(manager: KVCacheManager) -> None:
    """The scheduler's release of CoW endpoints and detached checkpoints once
    the step has run."""
    manager.block_pool.free_blocks(manager.take_kv_cache_block_copies()[1])
    manager.block_pool.free_blocks(manager.take_mamba_prefill_checkpoints()[1])
    manager.coordinator.new_step_starts()


def _prefill(manager: KVCacheManager, request: Request, chunks: list[int]) -> None:
    computed, num_computed, _ = manager.get_computed_blocks(request)
    for i, chunk in enumerate(chunks):
        blocks = manager.allocate_slots(
            request,
            chunk,
            num_computed if i == 0 else 0,
            computed if i == 0 else None,
        )
        assert blocks is not None
        # The scheduler commits the hit together with the first chunk.
        request.num_computed_tokens += chunk + (num_computed if i == 0 else 0)
        _finish_step(manager)


def _decode(manager: KVCacheManager, request: Request, num_steps: int) -> None:
    for _ in range(num_steps):
        request.append_output_token_ids(next(_token_ids))
        assert manager.allocate_slots(request, 1) is not None
        request.num_computed_tokens += 1
        _finish_step(manager)


def _churn(manager: KVCacheManager) -> None:
    """Admit and finish unrelated requests; each allocation pops the head of
    the free queue, so anything parked there is recycled."""
    for i in range(CHURN_REQUESTS):
        prompt = [next(_token_ids) for _ in range(CHURN_PROMPT_LEN)]
        other = _make_request(f"other-{i}", prompt)
        _prefill(manager, other, [CHURN_PROMPT_LEN])
        manager.free(other)


def _group_id(manager: KVCacheManager, spec_type: type) -> int:
    for group_id, group in enumerate(manager.kv_cache_config.kv_cache_groups):
        if all(isinstance(spec, spec_type) for spec in group.kv_cache_specs.values()):
            return group_id
    raise AssertionError(spec_type)


def _cached_blocks(manager: KVCacheManager, group_id: int):
    return [
        block
        for block in manager.block_pool.blocks
        if block.block_hash is not None and get_group_id(block.block_hash) == group_id
    ]


def _boundary_state(manager: KVCacheManager, group_id: int, num_tokens: int):
    [block] = [
        block
        for block in _cached_blocks(manager, group_id)
        if block.block_hash_num_tokens == num_tokens
    ]
    return block


def _follow_up(request: Request, num_new_tokens: int) -> Request:
    tokens = list(request.all_token_ids)
    tokens += [next(_token_ids) for _ in range(num_new_tokens)]
    return _make_request(f"{request.request_id}-next", tokens)


# (mamba block size, prompt length, chunks, reusable boundary)
BOUNDARY_CASES = [
    # The boundary state ends a chunk in the block table and is retired by
    # ``remove_skipped_blocks`` at the first decode step.
    pytest.param(HASH_BLOCK_SIZE, 65, [64, 1], 64, id="table"),
    # The boundary lies inside the only chunk and is exported to a detached
    # block, which the request drops after the step.
    pytest.param(HASH_BLOCK_SIZE, 85, [85], 80, id="detached"),
    pytest.param(2 * HASH_BLOCK_SIZE, 49, [49], 48, id="detached-sub-block"),
]


# ``None`` keeps every state (dense); ``0`` keeps only the reusable boundary.
RETENTION = [pytest.param(None, id="dense"), pytest.param(0, id="sparse")]


@pytest.mark.parametrize("retention_interval", RETENTION)
@pytest.mark.parametrize(
    "mamba_block_size, prompt_len, chunks, boundary", BOUNDARY_CASES
)
def test_boundary_state_outlives_decode(
    mamba_block_size, prompt_len, chunks, boundary, retention_interval
):
    manager = _make_manager(mamba_block_size, retention_interval=retention_interval)
    pool = manager.block_pool
    mamba_group = _group_id(manager, MambaSpec)

    request = _make_request("req", [next(_token_ids) for _ in range(prompt_len)])
    _prefill(manager, request, chunks)
    snapshot = _boundary_state(manager, mamba_group, boundary)
    key = snapshot.block_hash

    _decode(manager, request, 2)
    # Held on the request's behalf: not in the free queue, hash intact.
    assert snapshot.ref_cnt >= 1
    assert snapshot.block_hash == key
    # ...at a bounded cost: the running state and the boundary state.
    held = [
        block
        for block in manager.get_blocks(request.request_id).blocks[mamba_group]
        if not block.is_null
    ]
    assert len(held) <= 2

    _churn(manager)
    assert snapshot.block_hash == key, "boundary state recycled mid-request"

    _decode(manager, request, 2)
    manager.free(request)
    # The hold is released with the request: nothing leaks.
    assert pool.get_num_free_blocks() == NUM_BLOCKS - 1
    assert snapshot.ref_cnt == 0
    assert snapshot.block_hash == key

    follow_up = _follow_up(request, 32)
    _, hit_lengths = manager.coordinator.find_longest_cache_hit_per_group(
        follow_up.block_hashes, follow_up.num_tokens - 1
    )
    assert hit_lengths[mamba_group] == boundary
    _, num_computed, _ = manager.get_computed_blocks(follow_up)
    assert num_computed == boundary


@pytest.mark.parametrize("retention_interval", RETENTION)
@pytest.mark.parametrize("resume", ["preempted", "sibling"])
@pytest.mark.parametrize(
    # A state inside a Mamba block is not retained by the request that hits it.
    "mamba_block_size, prompt_len, chunks, boundary",
    BOUNDARY_CASES[:2],
)
def test_boundary_state_held_after_cache_hit(
    mamba_block_size, prompt_len, chunks, boundary, resume, retention_interval
):
    """A request that takes the boundary state over from the cache (resumed
    after preemption, or a sibling with the same prompt) holds it too."""
    manager = _make_manager(mamba_block_size, retention_interval=retention_interval)
    pool = manager.block_pool
    mamba_group = _group_id(manager, MambaSpec)

    prompt = [next(_token_ids) for _ in range(prompt_len)]
    producer = _make_request("producer", prompt)
    _prefill(manager, producer, chunks)
    _decode(manager, producer, 1)
    snapshot = _boundary_state(manager, mamba_group, boundary)
    key = snapshot.block_hash
    if resume == "preempted":
        manager.free(producer)

    request = _make_request("req", prompt)
    _, num_computed, _ = manager.get_computed_blocks(request)
    assert num_computed == boundary
    _prefill(manager, request, [prompt_len - num_computed])
    _decode(manager, request, 2)
    if resume == "sibling":
        manager.free(producer)

    assert snapshot.ref_cnt >= 1
    _churn(manager)
    assert snapshot.block_hash == key, "boundary state recycled mid-request"

    manager.free(request)
    assert pool.get_num_free_blocks() == NUM_BLOCKS - 1
    assert snapshot.ref_cnt == 0
    follow_up = _follow_up(request, 32)
    _, num_computed, _ = manager.get_computed_blocks(follow_up)
    assert num_computed == boundary
