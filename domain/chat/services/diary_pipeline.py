from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from app.core.config import Settings
from domain.chat.services.tag_normalizer import TagNormalizer
from domain.memory.services.memory_service import MemoryService
from infrastructure.llm.chat_client import ChatClient
from infrastructure.storage.sql_store import SqlStore
from infrastructure.text.token_counter import count_tokens


JUDGE_SYSTEM_PROMPT = (
    "你是记忆大师。你的唯一任务：判断这段对话片段是否值得写入【长期日记】。\n"
    "值得写入的信号：\n"
    "- 包含用户长期偏好、目标、约束、重要事实；\n"
    "- 包含项目决定、学习成果、未来待办；\n"
    "- 包含稳定的人际/身份信息。\n"
    "- 包含情感表达、情绪波动、心理变化。\n"
    "- 你自己给自己设计的相关身份信息\n"
    "不值得写入：纯寒暄、重复闲聊、临时性废话。\n\n"
    "你必须只输出一个 JSON 对象，不要任何其它文字，结构：\n"
    "{\n"
    '  "should_write": true/false,\n'
    '  "importance": 0.0~1.0,\n'
    '  "reason": "简短原因"\n'
    "}"
)


DIARY_SYSTEM_PROMPT = (
    "你是日记整理大师。输入是一段对话历史。请产出结构化日记。\n"
    "严格要求：\n"
    "- 全程中文；\n"
    "- 只提炼事实、目标、偏好、待办、关键实体、结论；\n"
    "- 不要编造；\n"
    "- 标签必须是 list[...] 结构，元素为 1-6 字中文/英文短词，不要长句；\n"
    "- 最后一行必须是 `Tag: list[标签1, 标签2, ...]`。\n\n"
    "输出格式（严格遵守）：\n"
    "# {title}\n"
    "时间: {timestamp}\n"
    "会话: {session_key}\n"
    "范围: turn {start}-{end}\n\n"
    "## 事件摘要\n"
    "{一段事件摘要}\n\n"
    "## 关键事实\n"
    "- ...\n\n"
    "## 偏好与约束\n"
    "- ...\n\n"
    "## 待跟进\n"
    "- ...\n\n"
    "Tag: list[标签1, 标签2, 标签3]"
)


@dataclass
class DiaryWriteResult:
    status: str  # skipped / judged_no / written / failed
    reason: str | None = None
    file_id: int | None = None
    start_turn: int | None = None
    end_turn: int | None = None
    token_count: int | None = None
    importance: float | None = None
    tags: list[str] | None = None


class DiaryPipeline:
    """10K token 触发 → 记忆大师判断 → 日记写作 → 自动 ingest 到向量记忆。"""

    def __init__(
        self,
        settings: Settings,
        sql: SqlStore,
        memory: MemoryService,
        diary_client: ChatClient,
        judge_client: ChatClient | None = None,
    ) -> None:
        self.settings = settings
        self.sql = sql
        self.memory = memory
        self.diary_client = diary_client
        self.judge_client = judge_client or diary_client
        self.tag_normalizer = TagNormalizer()

    # ------------------------------------------------------------------
    def maybe_write(
        self,
        conversation_id: int,
        session_key: str,
        current_turn_no: int,
        diary_name: str | None = None,
    ) -> DiaryWriteResult:
        recent_keep = self.settings.recent_turns_kept
        threshold = self.settings.diary_token_threshold

        conv_row = self.sql.get_conversation(conversation_id)
        covered_until = int(conv_row["diary_covered_until_turn"]) if conv_row else 0

        start_turn = covered_until + 1
        end_turn = current_turn_no - recent_keep
        if end_turn < start_turn:
            return DiaryWriteResult(status="skipped", reason="not_enough_turns")

        rows = self.sql.get_messages_in_turn_range_inclusive(
            conversation_id=conversation_id,
            min_turn_inclusive=start_turn,
            max_turn_inclusive=end_turn,
        )
        if not rows:
            return DiaryWriteResult(status="skipped", reason="no_messages")

        pieces = [f"[turn {r['turn_no']} | {r['role']}] {r['content']}" for r in rows]
        corpus = "\n".join(pieces)
        tokens = count_tokens(corpus)
        if tokens < threshold:
            return DiaryWriteResult(status="skipped", reason="below_token_threshold", token_count=tokens)

        ts = int(time.time())
        target_diary = diary_name or (conv_row["diary_name"] if conv_row else None) \
            or f"{self.settings.diary_auto_diary_prefix}_{session_key}"

        # Stage 1: judge
        judge_info = self._judge(corpus)
        should_write = bool(judge_info.get("should_write", False))
        importance = float(judge_info.get("importance", 0.0) or 0.0)
        reason = str(judge_info.get("reason", ""))[:500]

        if not should_write or importance < self.settings.diary_importance_min:
            self.sql.insert_diary_job(
                conversation_id=conversation_id,
                start_turn=start_turn,
                end_turn=end_turn,
                token_count=tokens,
                should_write=False,
                importance=importance,
                reason=reason or "judge_rejected",
                file_id=None,
                status="judged_no",
                ts=ts,
            )
            self.sql.update_diary_covered(conversation_id, end_turn, ts)
            return DiaryWriteResult(
                status="judged_no",
                reason=reason or "not_worth",
                start_turn=start_turn,
                end_turn=end_turn,
                token_count=tokens,
                importance=importance,
            )

        # Stage 2: write
        diary_markdown, tags = self._write_diary(
            corpus=corpus,
            session_key=session_key,
            start_turn=start_turn,
            end_turn=end_turn,
        )
        if not diary_markdown:
            self.sql.insert_diary_job(
                conversation_id=conversation_id,
                start_turn=start_turn,
                end_turn=end_turn,
                token_count=tokens,
                should_write=True,
                importance=importance,
                reason="diary_writer_failed",
                file_id=None,
                status="failed",
                ts=ts,
            )
            return DiaryWriteResult(
                status="failed",
                reason="diary_writer_failed",
                start_turn=start_turn,
                end_turn=end_turn,
                token_count=tokens,
                importance=importance,
            )

        virtual_path = f"__auto_diary__/{target_diary}/conv{conversation_id}_{start_turn}_{end_turn}_{ts}.md"
        try:
            ingest = self.memory.ingest_file(
                diary_name=target_diary,
                file_path=virtual_path,
                content=diary_markdown,
                agent_id=None,
                diary_path=f"__auto_diary__/{target_diary}",
            )
            file_id = int(ingest.get("file_id") or 0) or None
        except Exception as exc:  # noqa: BLE001
            self.sql.insert_diary_job(
                conversation_id=conversation_id,
                start_turn=start_turn,
                end_turn=end_turn,
                token_count=tokens,
                should_write=True,
                importance=importance,
                reason=f"ingest_failed: {exc}",
                file_id=None,
                status="failed",
                ts=ts,
            )
            return DiaryWriteResult(
                status="failed",
                reason=f"ingest_failed: {exc}",
                start_turn=start_turn,
                end_turn=end_turn,
                token_count=tokens,
                importance=importance,
            )

        self.sql.insert_diary_job(
            conversation_id=conversation_id,
            start_turn=start_turn,
            end_turn=end_turn,
            token_count=tokens,
            should_write=True,
            importance=importance,
            reason=reason or "written",
            file_id=file_id,
            status="written",
            ts=ts,
        )
        self.sql.update_diary_covered(conversation_id, end_turn, ts)
        return DiaryWriteResult(
            status="written",
            reason=reason or None,
            file_id=file_id,
            start_turn=start_turn,
            end_turn=end_turn,
            token_count=tokens,
            importance=importance,
            tags=tags,
        )

    # ------------------------------------------------------------------
    def _judge(self, corpus: str) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": f"对话片段：\n{corpus}"},
        ]
        try:
            raw = self.judge_client.complete(
                messages=messages,
                temperature=0.1,
                max_tokens=256,
            )
        except Exception:
            return {"should_write": False, "importance": 0.0, "reason": "judge_call_failed"}

        data = self._extract_json(raw) or {}
        if not data:
            return {"should_write": False, "importance": 0.0, "reason": "judge_parse_failed"}
        data.setdefault("should_write", False)
        data.setdefault("importance", 0.0)
        data.setdefault("reason", "")
        return data

    def _write_diary(
        self,
        corpus: str,
        session_key: str,
        start_turn: int,
        end_turn: int,
    ) -> tuple[str, list[str]]:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        user_prompt = (
            f"会话标识: {session_key}\n"
            f"时间: {now_str}\n"
            f"范围: turn {start_turn}-{end_turn}\n\n"
            f"以下是需要归纳为日记的对话：\n{corpus}"
        )
        messages = [
            {"role": "system", "content": DIARY_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            raw = self.diary_client.complete(
                messages=messages,
                temperature=self.settings.diary_temperature,
                max_tokens=self.settings.diary_max_tokens,
            )
        except Exception:
            return "", []

        text = (raw or "").strip()
        if not text:
            return "", []

        tags = self.tag_normalizer.parse(text)
        if tags:
            # 统一最后一行为标准 `Tag: a, b, c`
            text = self._replace_last_tag_line(text, self.tag_normalizer.format_tag_line(tags))
        else:
            # LLM 没给 Tag 时，兜底追加一个最小 Tag 行避免入库时 tag 为空
            tags = ["日记", "对话"]
            text = self.tag_normalizer.inject_tag_line(text, tags)

        return text, tags

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any] | None:
        if not text:
            return None
        candidate = text.strip()
        # 去掉 ```json ``` 包裹
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL | re.IGNORECASE)
        if fence_match:
            candidate = fence_match.group(1)
        else:
            obj_match = re.search(r"\{.*\}", candidate, re.DOTALL)
            if obj_match:
                candidate = obj_match.group(0)
        try:
            data = json.loads(candidate)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    @staticmethod
    def _replace_last_tag_line(text: str, new_line: str) -> str:
        if not new_line:
            return text
        lines = text.splitlines()
        for i in range(len(lines) - 1, -1, -1):
            stripped = lines[i].strip()
            if re.match(r"(?i)^tag\s*[:：]", stripped):
                lines[i] = new_line
                return "\n".join(lines)
        suffix = "" if text.endswith("\n") else "\n"
        return f"{text}{suffix}{new_line}\n"


__all__ = ["DiaryPipeline", "DiaryWriteResult"]
