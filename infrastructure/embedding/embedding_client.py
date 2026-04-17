from __future__ import annotations

import time
from typing import Iterable

import httpx


class EmbeddingClient:
    """OpenAI-compatible embedding client.

    约定：`api_url` 遵循 OpenAI SDK 的 base_url 语义，通常以 `/v1` 结尾。
    调用路径为 `{api_url}/embeddings`。
    例：
      OpenAI:    https://api.openai.com/v1
      DashScope: https://dashscope.aliyuncs.com/compatible-mode/v1
    """

    def __init__(
        self,
        api_url: str,
        api_key: str,
        model: str,
        dimensions: int | None = None,
        timeout_sec: float = 30.0,
        batch_size: int = 64,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dimensions = dimensions
        self.timeout_sec = timeout_sec
        self.batch_size = batch_size

    def embed_batch(self, texts: Iterable[str]) -> list[list[float] | None]:
        items = list(texts)
        if not items:
            return []
        result: list[list[float] | None] = [None] * len(items)

        for start in range(0, len(items), self.batch_size):
            end = min(start + self.batch_size, len(items))
            batch = items[start:end]
            embeddings = self._send_with_retry(batch)
            for i, emb in enumerate(embeddings):
                result[start + i] = emb
        return result

    def embed_one(self, text: str) -> list[float]:
        vectors = self.embed_batch([text])
        vector = vectors[0]
        if vector is None:
            raise RuntimeError("embedding failed for single input")
        return vector

    def _send_with_retry(self, batch: list[str], max_retries: int = 3) -> list[list[float] | None]:
        last_error: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                return self._send(batch)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt == max_retries:
                    break
                sleep_sec = min(5, 1.5**attempt)
                time.sleep(sleep_sec)
        raise RuntimeError(f"embedding request failed: {last_error}") from last_error

    def _send(self, batch: list[str]) -> list[list[float] | None]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "input": batch}
        if self.dimensions is not None:
            # 对于支持多输出维度的 embedding 模型（如 text-embedding-v4），
            # 显式下发 dimensions，确保与 Milvus schema 一致。
            payload["dimensions"] = self.dimensions

        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(f"{self.api_url}/embeddings", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        if "error" in data:
            msg = data["error"].get("message", "unknown embedding error")
            raise RuntimeError(msg)
        if "data" not in data or not isinstance(data["data"], list):
            raise RuntimeError("invalid embedding response format")

        sorted_data = sorted(data["data"], key=lambda x: x.get("index", 0))
        return [item.get("embedding") for item in sorted_data]


__all__ = ["EmbeddingClient"]
