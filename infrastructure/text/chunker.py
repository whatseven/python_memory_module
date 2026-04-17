from __future__ import annotations

import re
from typing import List

import tiktoken


class TextChunker:
    """Text chunker aligned with original memory module behavior."""

    def __init__(self, max_tokens: int = 6800, overlap_tokens: int = 680) -> None:
        self.max_tokens = max_tokens
        self.overlap_tokens = min(overlap_tokens, max(0, max_tokens - 1))
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def chunk_text(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []

        sentences = re.split(r"(?<=[。？！.!?\n])", text)
        chunks: list[str] = []
        current_parts: list[str] = []
        current_tokens = 0

        for idx, sentence in enumerate(sentences):
            if not sentence:
                continue
            sentence_tokens = self._token_len(sentence)
            if sentence_tokens > self.max_tokens:
                if current_parts:
                    chunks.append("".join(current_parts).strip())
                    current_parts = []
                    current_tokens = 0
                chunks.extend(self._force_split_long_text(sentence))
                continue

            if current_parts and (current_tokens + sentence_tokens > self.max_tokens):
                chunks.append("".join(current_parts).strip())

                overlap_parts: list[str] = []
                overlap_count = 0
                for prev_idx in range(idx - 1, -1, -1):
                    prev_sentence = sentences[prev_idx]
                    if not prev_sentence:
                        continue
                    prev_tokens = self._token_len(prev_sentence)
                    if overlap_count + prev_tokens > self.overlap_tokens:
                        break
                    overlap_parts.insert(0, prev_sentence)
                    overlap_count += prev_tokens

                current_parts = overlap_parts
                current_tokens = overlap_count

            current_parts.append(sentence)
            current_tokens += sentence_tokens

        if current_parts:
            chunks.append("".join(current_parts).strip())

        return [c for c in chunks if c]

    def _force_split_long_text(self, text: str) -> List[str]:
        token_ids = self.encoding.encode(text)
        parts: list[str] = []
        start = 0
        break_chars = {"\n", "。", "！", "？", "，", "；", "：", " ", "\t"}

        while start < len(token_ids):
            end = min(start + self.max_tokens, len(token_ids))
            chunk_tokens = token_ids[start:end]
            chunk_text = self.encoding.decode(chunk_tokens)

            if end < len(token_ids):
                best_break = -1
                for i in range(len(chunk_text) - 1, max(-1, len(chunk_text) - 200), -1):
                    if chunk_text[i] in break_chars:
                        best_break = i + 1
                        break
                if best_break > 0:
                    candidate = chunk_text[:best_break]
                    candidate_tokens = self._token_len(candidate)
                    if candidate_tokens > self.overlap_tokens or candidate_tokens == (end - start):
                        chunk_text = candidate
                        end = start + candidate_tokens

            chunk_text = chunk_text.strip()
            if chunk_text:
                parts.append(chunk_text)

            start = max(start + 1, end - self.overlap_tokens)

        return parts

    def _token_len(self, text: str) -> int:
        return len(self.encoding.encode(text))


__all__ = ["TextChunker"]

