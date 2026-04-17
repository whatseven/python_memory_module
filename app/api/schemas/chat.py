from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatCompleteRequest(BaseModel):
    session_key: str | None = Field(default=None, description="会话标识；不传则后端生成并回显")
    message: str = Field(..., min_length=1, description="当前用户输入")
    diary_name: str | None = Field(default=None, description="用于记忆检索的分区")
    core_tags: list[str] = Field(default_factory=list)
    top_k: int | None = Field(default=None, ge=1, le=50)
    persona: str | None = Field(
        default=None,
        description="可选长期人设/偏好/规则。传了则更新，传空串等同于清空。",
    )


class ChatCompleteResponse(BaseModel):
    session_key: str
    conversation_id: int
    turn_no: int
    answer: str
    persona_active: bool
    memory_hits: dict[str, Any]
    rolling_summary: dict[str, Any] | None = None
    diary_result: dict[str, Any] | None = None


class MemoryStatusResponse(BaseModel):
    session_key: str
    exists: bool
    conversation_id: int | None = None
    max_turn: int | None = None
    persona_active: bool | None = None
    diary_covered_until_turn: int | None = None
    active_rolling_summaries: list[dict[str, Any]] | None = None
    recent_diary_jobs: list[dict[str, Any]] | None = None
