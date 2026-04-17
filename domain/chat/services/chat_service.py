from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict
from typing import Any

from app.core.config import Settings
from domain.chat.services.context_builder import ContextBuilder
from domain.chat.services.diary_pipeline import DiaryPipeline
from domain.chat.services.folding_service import ConversationFoldingService
from domain.memory.services.memory_service import MemoryService
from infrastructure.llm.chat_client import ChatClient
from infrastructure.storage.sql_store import SqlStore


class ChatService:
    """对话编排：消息落库 + 记忆检索 + Persona/滚动摘要/RAG 注入 + LLM 回复 + 日记写入。"""

    def __init__(
        self,
        settings: Settings,
        memory_service: MemoryService,
        sql_store: SqlStore,
        chat_client: ChatClient,
        folding_service: ConversationFoldingService,
        context_builder: ContextBuilder,
        diary_pipeline: DiaryPipeline,
    ) -> None:
        self.settings = settings
        self.memory = memory_service
        self.sql = sql_store
        self.chat = chat_client
        self.folding = folding_service
        self.context_builder = context_builder
        self.diary_pipeline = diary_pipeline

        self._session_locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    # ------------------------------------------------------------------
    def _get_session_lock(self, session_key: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._session_locks.get(session_key)
            if lock is None:
                lock = threading.Lock()
                self._session_locks[session_key] = lock
            return lock

    def complete(
        self,
        session_key: str | None,
        message: str,
        diary_name: str | None = None,
        core_tags: list[str] | None = None,
        top_k: int | None = None,
        persona: str | None = None,
    ) -> dict[str, Any]:
        if not message or not message.strip():
            raise ValueError("message is empty")

        session_key = session_key or f"s_{uuid.uuid4().hex}"
        lock = self._get_session_lock(session_key)

        with lock:
            ts = int(time.time())
            conversation_id, _ = self.sql.get_or_create_conversation(session_key, diary_name, ts)

            # Persona 策略：请求里显式传了就覆盖；没传则用已存值；都没有则回落到全局默认
            conv_row = self.sql.get_conversation(conversation_id)
            stored_persona = str(conv_row["persona_text"]) if conv_row and conv_row["persona_text"] else None
            effective_persona = persona if persona is not None else stored_persona
            if effective_persona is None:
                effective_persona = self.settings.persona_default
            if persona is not None and persona != stored_persona:
                self.sql.update_persona(conversation_id, persona or None, ts)

            turn_no = self.sql.get_max_turn_no(conversation_id) + 1
            self.sql.append_message(conversation_id, "user", message, turn_no, ts)

            # 1. 语义检索：query 先在 diary/tag 里做 RAG
            memory_hits = self._retrieve_memory(
                query=message,
                diary_name=diary_name,
                core_tags=core_tags or [],
                top_k=top_k or self.settings.memory_search_top_k,
            )

            # 2. 组装 messages: Persona → Rolling Summary → Memory Hits → Recent3 原文
            messages = self.context_builder.build(
                conversation_id=conversation_id,
                current_turn_no=turn_no,
                current_user_message=message,
                persona_text=effective_persona,
                memory_hits=memory_hits,
            )

            # 3. 调 LLM
            try:
                answer = self.chat.complete(messages=messages)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"chat llm failed: {exc}") from exc

            self.sql.append_message(conversation_id, "assistant", answer, turn_no, int(time.time()))

            # 4. 滚动摘要折叠（触发条件：每轮都尝试）
            try:
                fold_info = self.folding.refresh_after_turn(
                    conversation_id=conversation_id,
                    current_turn_no=turn_no,
                    current_user_input=message,
                )
            except Exception as exc:  # noqa: BLE001
                fold_info = {"error": f"folding_failed: {exc}"}

            # 5. 日记写入（触发条件：累计 token >= 阈值）
            try:
                diary_result = self.diary_pipeline.maybe_write(
                    conversation_id=conversation_id,
                    session_key=session_key,
                    current_turn_no=turn_no,
                    diary_name=diary_name,
                )
            except Exception as exc:  # noqa: BLE001
                diary_result = None
                diary_info = {"status": "error", "reason": f"diary_pipeline_failed: {exc}"}
            else:
                diary_info = asdict(diary_result) if diary_result else None

            return {
                "session_key": session_key,
                "conversation_id": conversation_id,
                "turn_no": turn_no,
                "answer": answer,
                "persona_active": bool(effective_persona),
                "memory_hits": memory_hits,
                "rolling_summary": fold_info,
                "diary_result": diary_info,
            }

    # ------------------------------------------------------------------
    def _retrieve_memory(
        self,
        query: str,
        diary_name: str | None,
        core_tags: list[str],
        top_k: int,
    ) -> dict[str, Any]:
        try:
            result = self.memory.search(
                query=query,
                top_k=top_k,
                diary_name=diary_name,
                core_tags=core_tags,
            )
        except Exception as exc:  # noqa: BLE001
            return {"error": f"memory search failed: {exc}", "results": [], "matched_tags": []}

        compact_results = []
        for item in result.get("results", []):
            compact_results.append(
                {
                    "score": round(float(item.get("score", 0.0)), 4),
                    "diary_name": item.get("diary_name"),
                    "file_id": item.get("file_id"),
                    "chunk_index": item.get("chunk_index"),
                    "content": item.get("content"),
                }
            )
        return {
            "matched_tags": result.get("matched_tags", []),
            "missing_core_tags": result.get("missing_core_tags", []),
            "results": compact_results,
        }

    # ------------------------------------------------------------------
    def memory_status(self, session_key: str) -> dict[str, Any]:
        conv = self.sql.get_conversation_by_session(session_key)
        if not conv:
            return {"session_key": session_key, "exists": False}
        conv_id = int(conv["conversation_id"])
        max_turn = self.sql.get_max_turn_no(conv_id)
        recent = self.folding.list_active_summaries(conversation_id=conv_id, current_turn_no=max_turn)
        jobs = self.sql.get_recent_diary_jobs(conv_id, limit=5)
        return {
            "session_key": session_key,
            "exists": True,
            "conversation_id": conv_id,
            "max_turn": max_turn,
            "persona_active": bool(conv and conv["persona_text"]),
            "diary_covered_until_turn": int(conv["diary_covered_until_turn"]) if conv else 0,
            "active_rolling_summaries": [
                {
                    "start_turn": item.start_turn,
                    "end_turn": item.end_turn,
                    "similarity": item.similarity,
                    "summary_text": item.summary_text,
                }
                for item in recent
            ],
            "recent_diary_jobs": [
                {
                    "job_id": int(j["job_id"]),
                    "start_turn": int(j["start_turn"]),
                    "end_turn": int(j["end_turn"]),
                    "token_count": int(j["token_count"]),
                    "should_write": bool(j["should_write"]),
                    "importance": float(j["importance"]) if j["importance"] is not None else None,
                    "reason": j["reason"],
                    "file_id": int(j["file_id"]) if j["file_id"] is not None else None,
                    "status": j["status"],
                    "created_at": int(j["created_at"]),
                }
                for j in jobs
            ],
        }


__all__ = ["ChatService"]
