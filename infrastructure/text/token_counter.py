from __future__ import annotations

import tiktoken

_ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_ENCODING.encode(text))


def count_tokens_batch(texts: list[str]) -> int:
    total = 0
    for t in texts:
        total += count_tokens(t)
    return total


__all__ = ["count_tokens", "count_tokens_batch"]
