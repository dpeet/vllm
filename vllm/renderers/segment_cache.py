# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token ids of a chat prompt's messages, kept from one turn to the next.

An agent session sends its whole conversation every turn, and tokenizing it
takes about 1 ms per 1,000 tokens, although all but the last messages were
tokenized the turn before. A tokenizer splits text at its added tokens before
anything else, so the messages of a ChatML prompt tokenize independently.

Off unless `VLLM_MESSAGE_TOKEN_CACHE=1`, read once per server at its first chat.
"""

import os
from array import array
from collections import OrderedDict
from collections.abc import Callable
from threading import Lock
from typing import Any

from transformers import TokenizersBackend

from vllm.logger import init_logger

logger = init_logger(__name__)

MESSAGE_START = "<|im_start|>"
# About 80 MB: 4 bytes a token here and about 5 bytes of key text.
MAX_CACHED_TOKENS = 8 << 20


def _splits_cleanly(tokenizer: Any) -> bool:
    """Whether every `MESSAGE_START` in a text is matched as its own token,
    whatever stands beside it."""
    if not isinstance(tokenizer, TokenizersBackend):
        return False
    added = tokenizer.added_tokens_decoder.values()
    if not any(t.content == MESSAGE_START for t in added):
        return False
    if any(t.lstrip or t.rstrip or t.single_word or t.normalized for t in added):
        return False
    prefixes = tuple(MESSAGE_START[:n] for n in range(1, len(MESSAGE_START)))
    others = [t.content for t in added if t.content != MESSAGE_START]
    return not any(MESSAGE_START in t or t.endswith(prefixes) for t in others)


class MessageTokenCache:
    """Tokenizes a prompt message by message, with an LRU over the messages."""

    def __init__(self) -> None:
        self._ids: OrderedDict[str, array] = OrderedDict()
        self._num_tokens = 0
        self._lock = Lock()
        self._usable: bool | None = None
        self._checked = False

    def encode(
        self, tokenizer: Any, text: str, kwargs: dict[str, Any]
    ) -> list[int] | None:
        """The ids `tokenizer(text, **kwargs)` gives, or None if the caller has
        to ask the tokenizer itself."""
        if self._usable is None:
            enabled = os.environ.get("VLLM_MESSAGE_TOKEN_CACHE", "0") == "1"
            self._usable = enabled and _splits_cleanly(tokenizer)
        if (
            not self._usable
            or kwargs.get("add_special_tokens", True)
            or set(kwargs) - {"add_special_tokens", "truncation", "max_length"}
        ):
            return None
        head, *rest = text.split(MESSAGE_START)
        if len(rest) < 2:
            return None

        def tokenize(part: str) -> list[int]:
            return tokenizer(part, add_special_tokens=False)["input_ids"]

        ids: list[int] = tokenize(head) if head else []
        hits = 0
        for body in rest:
            hits += self._extend(ids, MESSAGE_START + body, tokenize)
        if kwargs.get("truncation") and len(ids) > kwargs["max_length"]:
            return None
        if hits and not self._checked:
            # The reasoning above holds for the tokenizers library as it is
            # today, so the first prompt with a hit is compared once.
            self._checked = True
            if ids != tokenize(text):
                self._usable = False
                logger.warning("Message token cache off: the ids differ.")
                return None
            logger.info("Message token cache on: checked on a real prompt.")
        return ids

    def _extend(
        self, ids: list[int], part: str, tokenize: Callable[[str], list[int]]
    ) -> bool:
        with self._lock:
            known = self._ids.get(part)
            if known is not None:
                self._ids.move_to_end(part)
        if known is not None:
            ids.extend(known)
            return True
        new = tokenize(part)
        ids.extend(new)
        with self._lock:
            if part not in self._ids:
                self._ids[part] = array("I", new)
                self._num_tokens += len(new)
            while self._num_tokens > MAX_CACHED_TOKENS:
                self._num_tokens -= len(self._ids.popitem(last=False)[1])
        return False


__all__ = ["MessageTokenCache"]
