# SPDX-License-Identifier: Apache-2.0
"""[GB10] The message token cache gives the tokenizer's ids, or None."""

import pytest
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from vllm.renderers import segment_cache
from vllm.renderers.segment_cache import MESSAGE_START, MessageTokenCache

PLAIN = {"add_special_tokens": False}


@pytest.fixture
def tokenizer():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {char: i for i, char in enumerate(alphabet)}
    vocab |= {"he": len(vocab), "ll": len(vocab) + 1}
    bpe = Tokenizer(models.BPE(vocab=vocab, merges=[("h", "e"), ("l", "l")]))
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.add_special_tokens(
        [AddedToken(t, normalized=False) for t in (MESSAGE_START, "<|im_end|>")]
    )
    return PreTrainedTokenizerFast(tokenizer_object=bpe)


def chat(turns: int) -> str:
    return "".join(
        f"{MESSAGE_START}user\nhello {i} – hé<|im_end|>\n" for i in range(turns)
    )


def test_off_unless_switched_on(monkeypatch, tokenizer):
    monkeypatch.delenv("VLLM_MESSAGE_TOKEN_CACHE", raising=False)
    assert MessageTokenCache().encode(tokenizer, chat(3), PLAIN) is None


@pytest.fixture
def cache(monkeypatch):
    monkeypatch.setenv("VLLM_MESSAGE_TOKEN_CACHE", "1")
    return MessageTokenCache()


def test_a_growing_chat_has_the_tokenizer_s_ids(cache, tokenizer):
    for turns in range(2, 12):
        text = chat(turns)
        assert cache.encode(tokenizer, text, PLAIN) == tokenizer.encode(text, **PLAIN)
    assert cache._usable and len(cache._ids) == 11


def test_old_messages_leave_a_full_cache(cache, tokenizer, monkeypatch):
    monkeypatch.setattr(segment_cache, "MAX_CACHED_TOKENS", 60)
    for turns in range(2, 12):
        text = chat(turns)
        assert cache.encode(tokenizer, text, PLAIN) == tokenizer.encode(text, **PLAIN)
    assert cache._num_tokens == sum(map(len, cache._ids.values())) <= 60


@pytest.mark.parametrize(
    "turns, kwargs",
    [
        (1, PLAIN),
        (3, {}),
        (3, PLAIN | {"return_offsets_mapping": True}),
        (3, PLAIN | {"truncation": True, "max_length": 5}),
    ],
)
def test_leaves_other_prompts_to_the_tokenizer(cache, tokenizer, turns, kwargs):
    assert cache.encode(tokenizer, chat(turns), kwargs) is None


def test_turns_itself_off_when_the_ids_differ(cache, tokenizer):
    text = chat(3)
    cache.encode(tokenizer, text, PLAIN)
    first = next(iter(cache._ids))
    cache._ids[first][0] += 1
    assert cache.encode(tokenizer, text, PLAIN) is None
    assert cache._usable is False


def test_a_token_that_could_overlap_the_start_keeps_the_cache_off(cache, tokenizer):
    tokenizer.add_special_tokens(
        {"additional_special_tokens": [AddedToken("x<|", normalized=False)]}
    )
    assert cache.encode(tokenizer, chat(3), PLAIN) is None
