from __future__ import annotations

import time
from typing import Any

import httpx


class ChatClient:
    """OpenAI-compatible chat completions client.

    约定：`api_url` 以 `/v1` 结尾，调用路径为 `{api_url}/chat/completions`。
    同一实例可用于普通回复与摘要生成，通过不同 prompt 控制用途。
    """

    def __init__(
        self,
        api_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.5,
        max_tokens: int = 1024,
        timeout_sec: float = 60.0,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec

    def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        data = self._send_with_retry(payload)

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("chat response has no choices")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("chat response missing content")
        return content

    def _send_with_retry(self, payload: dict[str, Any], max_retries: int = 3) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                return self._send(payload)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt == max_retries:
                    break
                sleep_sec = min(5, 1.5**attempt)
                time.sleep(sleep_sec)
        raise RuntimeError(f"chat request failed: {last_error}") from last_error

    def _send(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(f"{self.api_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        if "error" in data:
            msg = data["error"].get("message", "unknown chat error")
            raise RuntimeError(msg)
        return data


__all__ = ["ChatClient"]
