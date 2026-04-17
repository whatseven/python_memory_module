from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _env_str(key: str, default: str) -> str:
    value = os.getenv(key)
    if value is None or value == "":
        return default
    return value


def _env_or(key: str, fallback: str) -> str:
    """环境变量取值，若为空则回落到 fallback。"""
    value = os.getenv(key)
    if value is None or value == "":
        return fallback
    return value


@dataclass
class Settings:
    """Backend runtime settings.

    统一 OpenAI 兼容层：
      - LLM_API_URL / LLM_API_KEY 是默认提供方（base_url 需包含 /v1）
      - EMBEDDING_* 统一一套
      - CHAT_* / SUMMARY_* / DIARY_* 可独立覆盖，默认回落到 LLM_*
    """

    sqlite_path: str = "memory.db"

    milvus_uri: str = "http://127.0.0.1:19530"
    milvus_token: str | None = None
    milvus_db_name: str = "default"
    tags_collection: str = "tags_collection"
    chunks_collection: str = "chunks_collection"

    llm_api_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_api_key: str = ""

    embedding_api_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-v4"
    embedding_dim: int = 2048
    embedding_batch_size: int = 64
    embedding_timeout_sec: float = 30.0

    chat_api_url: str = ""
    chat_api_key: str = ""
    chat_model: str = "qwen-plus"
    chat_temperature: float = 0.5
    chat_max_tokens: int = 1024
    chat_timeout_sec: float = 60.0

    summary_api_url: str = ""
    summary_api_key: str = ""
    summary_model: str = ""
    summary_temperature: float = 0.2
    summary_max_tokens: int = 256
    summary_timeout_sec: float = 60.0

    diary_api_url: str = ""
    diary_api_key: str = ""
    diary_model: str = ""
    diary_temperature: float = 0.3
    diary_max_tokens: int = 1536
    diary_timeout_sec: float = 90.0

    chunk_token_limit: int = 6800
    chunk_overlap_tokens: int = 680

    recent_turns_kept: int = 3
    summary_max_chars: int = 1500
    memory_search_top_k: int = 6

    # —— 新的滚动摘要配置（以 turn 为单位）——
    rolling_block_size: int = 4
    rolling_similarity_threshold: float = 0.5
    rolling_summary_token_min: int = 50
    rolling_summary_token_max: int = 100
    rolling_summary_max_turns_back: int = 40

    # —— 日记写入配置 ——
    diary_token_threshold: int = 10000
    diary_auto_diary_prefix: str = "auto"
    diary_importance_min: float = 0.55

    # —— Persona 默认值（可 None）——
    persona_default: str | None = None

    server_max_concurrency: int = 50

    rag_params_path: str | None = None
    rag_params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls, rag_params_path: str | None = None) -> "Settings":
        llm_api_url = _env_str("LLM_API_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        llm_api_key = _env_str("LLM_API_KEY", "")

        embedding_api_url = _env_or("EMBEDDING_API_URL", llm_api_url)
        embedding_api_key = _env_or("EMBEDDING_API_KEY", llm_api_key)
        chat_api_url = _env_or("CHAT_API_URL", llm_api_url)
        chat_api_key = _env_or("CHAT_API_KEY", llm_api_key)
        chat_model = _env_str("CHAT_MODEL", "qwen-plus")

        summary_api_url = _env_or("SUMMARY_API_URL", chat_api_url)
        summary_api_key = _env_or("SUMMARY_API_KEY", chat_api_key)
        summary_model = _env_or("SUMMARY_MODEL", chat_model)

        diary_api_url = _env_or("DIARY_API_URL", chat_api_url)
        diary_api_key = _env_or("DIARY_API_KEY", chat_api_key)
        diary_model = _env_or("DIARY_MODEL", chat_model)

        settings = cls(
            sqlite_path=_env_str("MEMORY_SQLITE_PATH", "memory.db"),
            milvus_uri=_env_str("MILVUS_URI", "http://127.0.0.1:19530"),
            milvus_token=os.getenv("MILVUS_TOKEN") or None,
            milvus_db_name=_env_str("MILVUS_DB_NAME", "default"),
            tags_collection=_env_str("MILVUS_TAGS_COLLECTION", "tags_collection"),
            chunks_collection=_env_str("MILVUS_CHUNKS_COLLECTION", "chunks_collection"),
            llm_api_url=llm_api_url,
            llm_api_key=llm_api_key,
            embedding_api_url=embedding_api_url,
            embedding_api_key=embedding_api_key,
            embedding_model=_env_str("EMBEDDING_MODEL", "text-embedding-v4"),
            embedding_dim=int(_env_str("VECTORDB_DIMENSION", "2048")),
            embedding_batch_size=int(_env_str("EMBEDDING_BATCH_SIZE", "64")),
            embedding_timeout_sec=float(_env_str("EMBEDDING_TIMEOUT_SEC", "30")),
            chat_api_url=chat_api_url,
            chat_api_key=chat_api_key,
            chat_model=chat_model,
            chat_temperature=float(_env_str("CHAT_TEMPERATURE", "0.5")),
            chat_max_tokens=int(_env_str("CHAT_MAX_TOKENS", "1024")),
            chat_timeout_sec=float(_env_str("CHAT_TIMEOUT_SEC", "60")),
            summary_api_url=summary_api_url,
            summary_api_key=summary_api_key,
            summary_model=summary_model,
            summary_temperature=float(_env_str("SUMMARY_TEMPERATURE", "0.2")),
            summary_max_tokens=int(_env_str("SUMMARY_MAX_TOKENS", "256")),
            summary_timeout_sec=float(_env_str("SUMMARY_TIMEOUT_SEC", "60")),
            diary_api_url=diary_api_url,
            diary_api_key=diary_api_key,
            diary_model=diary_model,
            diary_temperature=float(_env_str("DIARY_TEMPERATURE", "0.3")),
            diary_max_tokens=int(_env_str("DIARY_MAX_TOKENS", "1536")),
            diary_timeout_sec=float(_env_str("DIARY_TIMEOUT_SEC", "90")),
            chunk_token_limit=int(_env_str("CHUNK_TOKEN_LIMIT", "6800")),
            chunk_overlap_tokens=int(_env_str("CHUNK_OVERLAP_TOKENS", "680")),
            recent_turns_kept=int(_env_str("CHAT_RECENT_TURNS", "3")),
            summary_max_chars=int(_env_str("CHAT_SUMMARY_MAX_CHARS", "1500")),
            memory_search_top_k=int(_env_str("CHAT_MEMORY_TOP_K", "6")),
            rolling_block_size=int(_env_str("ROLLING_BLOCK_SIZE", "4")),
            rolling_similarity_threshold=float(_env_str("ROLLING_SIM_THRESHOLD", "0.5")),
            rolling_summary_token_min=int(_env_str("ROLLING_SUMMARY_TOKEN_MIN", "50")),
            rolling_summary_token_max=int(_env_str("ROLLING_SUMMARY_TOKEN_MAX", "100")),
            rolling_summary_max_turns_back=int(_env_str("ROLLING_MAX_TURNS_BACK", "40")),
            diary_token_threshold=int(_env_str("DIARY_TOKEN_THRESHOLD", "10000")),
            diary_auto_diary_prefix=_env_str("DIARY_AUTO_PREFIX", "auto"),
            diary_importance_min=float(_env_str("DIARY_IMPORTANCE_MIN", "0.55")),
            persona_default=(os.getenv("PERSONA_DEFAULT") or None),
            server_max_concurrency=int(_env_str("SERVER_MAX_CONCURRENCY", "50")),
            rag_params_path=rag_params_path,
        )
        settings._load_rag_params()
        return settings

    def _load_rag_params(self) -> None:
        if not self.rag_params_path:
            self.rag_params = {}
            return
        file_path = Path(self.rag_params_path)
        if not file_path.exists():
            self.rag_params = {}
            return
        self.rag_params = json.loads(file_path.read_text(encoding="utf-8"))


__all__ = ["Settings"]
