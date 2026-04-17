from __future__ import annotations

from typing import Any

from app.core.config import Settings
from domain.chat.services.folding_service import ConversationFoldingService, RollingSummaryItem
from infrastructure.storage.sql_store import SqlStore


BASE_SYSTEM_PROMPT = (
    "你是一个具备长期记忆能力的助手。回答时请严格遵守以下优先级（高 → 低）：\n"
    "1. 【当前用户输入】——理解用户此刻真实意图；\n"
    "2. 【Persona】——长期稳定的人设/偏好/规则，若存在则不可违反；\n"
    "3. 【最近 3 轮原文】——短期会话连续性；\n"
    "4. 【滚动摘要】——与当前焦点相关的更早历史（已压缩）；\n"
    "5. 【长期记忆命中】——引用日记/标签片段时请指明出处；\n"
    "6. 【通用知识】——在以上信息都不覆盖时再使用。\n"
    "长期记忆与通用知识冲突时，优先长期记忆；信息缺失请坦率说明不知道，不要编造。"
)


class ContextBuilder:
    """组装发给 LLM 的消息：Persona → Rolling Summary → Memory Hits → Recent Turns。"""

    def __init__(
        self,
        settings: Settings,
        sql: SqlStore,
        folding_service: ConversationFoldingService,
    ) -> None:
        self.settings = settings
        self.sql = sql
        self.folding = folding_service

    def build(
        self,
        *,
        conversation_id: int,
        current_turn_no: int,
        current_user_message: str,
        persona_text: str | None,
        memory_hits: dict[str, Any],
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = [{"role": "system", "content": BASE_SYSTEM_PROMPT}]

        persona_block = self._format_persona(persona_text)
        if persona_block:
            messages.append({"role": "system", "content": persona_block})

        rolling_items = self.folding.list_active_summaries(
            conversation_id=conversation_id,
            current_turn_no=current_turn_no,
        )
        rolling_block = self._format_rolling_summaries(rolling_items)
        if rolling_block:
            messages.append({"role": "system", "content": rolling_block})

        mem_block = self._format_memory_block(memory_hits)
        if mem_block:
            messages.append({"role": "system", "content": mem_block})

        recent_rows = self._fetch_recent_messages(
            conversation_id=conversation_id,
            current_turn_no=current_turn_no,
        )
        for row in recent_rows:
            role = str(row["role"])
            if role not in {"user", "assistant"}:
                continue
            messages.append({"role": role, "content": str(row["content"])})

        if not messages or messages[-1].get("role") != "user":
            messages.append({"role": "user", "content": current_user_message})

        return messages

    # ------------------------------------------------------------------
    def _fetch_recent_messages(self, conversation_id: int, current_turn_no: int) -> list[Any]:
        recent_turns = self.settings.recent_turns_kept
        min_turn_exclusive = max(0, current_turn_no - recent_turns)
        return self.sql.get_messages_in_turn_range(
            conversation_id=conversation_id,
            min_turn_exclusive=min_turn_exclusive,
            max_turn_inclusive=current_turn_no,
        )

    @staticmethod
    def _format_persona(persona_text: str | None) -> str:
        if not persona_text:
            return ""
        cleaned = persona_text.strip()
        if not cleaned:
            return ""
        return f"[Persona / 长期人设]\n{cleaned}"

    @staticmethod
    def _format_rolling_summaries(items: list[RollingSummaryItem]) -> str:
        if not items:
            return ""
        lines = ["[滚动摘要 · 与当前焦点相关的早期对话]"]
        for item in items:
            lines.append(
                f"- turn {item.start_turn}-{item.end_turn} (sim={item.similarity:.2f}): {item.summary_text}"
            )
        return "\n".join(lines)

    @staticmethod
    def _format_memory_block(memory_hits: dict[str, Any]) -> str:
        results = (memory_hits or {}).get("results") or []
        matched_tags = (memory_hits or {}).get("matched_tags") or []
        if not results and not matched_tags:
            return ""

        lines = ["[长期记忆命中]"]
        if matched_tags:
            tag_names = [str(t.get("tag_name", "")) for t in matched_tags if t.get("tag_name")]
            if tag_names:
                lines.append("匹配标签: " + ", ".join(tag_names[:10]))
        for idx, item in enumerate(results[:6], start=1):
            content = str(item.get("content", "")).strip()
            if len(content) > 400:
                content = content[:400] + "…"
            lines.append(
                f"{idx}. [score={item.get('score')}] diary={item.get('diary_name')} file_id={item.get('file_id')} chunk={item.get('chunk_index')}\n   {content}"
            )
        return "\n".join(lines)


__all__ = ["ContextBuilder", "BASE_SYSTEM_PROMPT"]
