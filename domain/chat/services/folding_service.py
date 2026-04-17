from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.config import Settings
from domain.memory.ports import EmbeddingClientPort
from infrastructure.llm.chat_client import ChatClient
from infrastructure.storage.sql_store import SqlStore


SUMMARY_SYSTEM_PROMPT = (
    "你是一个专业的对话摘要助手。\n"
    "任务：对给定的一小段历史对话，生成一条极简摘要（50-100 个 token 以内）。\n"
    "要求：\n"
    "- 只保留事实、决定、关键实体、用户偏好；\n"
    "- 中文；\n"
    "- 不要虚构内容；\n"
    "- 不要带标题或列表，直接一段话；\n"
    "- 输出内容长度控制在 100 tokens 以内。"
)


@dataclass
class RollingSummaryItem:
    block_index: int
    start_turn: int
    end_turn: int
    summary_text: str
    similarity: float


class ConversationFoldingService:
    """按 4 轮一块 + 余弦相似度门控 + LLM 摘要的滚动折叠服务。"""

    def __init__(
        self,
        settings: Settings,
        sql: SqlStore,
        embedder: EmbeddingClientPort,
        summary_client: ChatClient,
    ) -> None:
        self.settings = settings
        self.sql = sql
        self.embedder = embedder
        self.summary_client = summary_client

    # ------------------------------------------------------------------ public
    def refresh_after_turn(
        self,
        conversation_id: int,
        current_turn_no: int,
        current_user_input: str,
    ) -> dict[str, Any]:
        """处理一轮对话结束后的折叠流程，返回本次处理信息。"""
        block_size = self.settings.rolling_block_size
        recent_keep = self.settings.recent_turns_kept
        max_back = self.settings.rolling_summary_max_turns_back
        threshold = self.settings.rolling_similarity_threshold

        min_start_turn = max(1, current_turn_no - max_back + 1)
        # 只处理 end_turn <= current_turn_no - recent_keep 的闭合块
        max_end_turn = current_turn_no - recent_keep
        if max_end_turn < block_size:
            return {"processed": 0, "summaries_added": 0}

        # 计算 anchor：最近两轮(完成) + 当前 user_input
        anchor_text = self._build_anchor_text(
            conversation_id=conversation_id,
            current_turn_no=current_turn_no,
            current_user_input=current_user_input,
        )
        try:
            anchor_vec = np.asarray(self.embedder.embed_one(anchor_text), dtype=np.float32)
        except Exception:
            return {"processed": 0, "summaries_added": 0, "error": "anchor_embed_failed"}

        processed = 0
        summaries_added = 0
        ts = int(time.time())

        # 计算需要覆盖的 block_index 范围
        block_indices = self._eligible_block_indices(
            min_start_turn=min_start_turn,
            max_end_turn=max_end_turn,
            block_size=block_size,
        )

        for block_index in block_indices:
            start_turn = block_index * block_size + 1
            end_turn = start_turn + block_size - 1
            if end_turn > max_end_turn or start_turn < min_start_turn:
                continue

            block_row = self.sql.get_block(conversation_id, block_index)
            if block_row and block_row["summary_text"]:
                # 已经 summary 过，仍然更新 last_similarity 以供注入端使用
                stored_vec = self._load_vector(block_row["block_vector"])
                if stored_vec is not None:
                    sim = self._cosine(anchor_vec, stored_vec)
                    self.sql.update_block_similarity(conversation_id, block_index, sim, ts)
                continue

            # 加载/组装块文本
            if block_row:
                block_text = str(block_row["block_text"])
                block_vec = self._load_vector(block_row["block_vector"])
            else:
                block_text = self._compose_block_text(
                    conversation_id=conversation_id,
                    start_turn=start_turn,
                    end_turn=end_turn,
                )
                block_vec = None
                if not block_text.strip():
                    continue

            if block_vec is None:
                try:
                    block_vec = np.asarray(self.embedder.embed_one(block_text), dtype=np.float32)
                except Exception:
                    continue

            sim = self._cosine(anchor_vec, block_vec)
            summary_text: str | None = None
            if sim >= threshold:
                summary_text = self._summarize(block_text)

            self.sql.upsert_block(
                conversation_id=conversation_id,
                block_index=block_index,
                start_turn=start_turn,
                end_turn=end_turn,
                block_text=block_text,
                block_vector=self._dump_vector(block_vec),
                summary_text=summary_text,
                last_similarity=float(sim),
                ts=ts,
            )
            processed += 1
            if summary_text:
                summaries_added += 1

        return {"processed": processed, "summaries_added": summaries_added}

    def list_active_summaries(
        self,
        conversation_id: int,
        current_turn_no: int,
    ) -> list[RollingSummaryItem]:
        """返回当前轮可注入的滚动摘要（有 summary + 相似度达阈值 + 在 40 轮窗口内）。"""
        block_size = self.settings.rolling_block_size
        recent_keep = self.settings.recent_turns_kept
        max_back = self.settings.rolling_summary_max_turns_back
        threshold = self.settings.rolling_similarity_threshold

        min_end_turn = max(block_size, current_turn_no - max_back + 1)
        max_end_turn = current_turn_no - recent_keep
        if max_end_turn < block_size:
            return []

        rows = self.sql.list_blocks(
            conversation_id=conversation_id,
            min_end_turn=min_end_turn,
            max_end_turn=max_end_turn,
        )
        out: list[RollingSummaryItem] = []
        for r in rows:
            summary = r["summary_text"]
            if not summary:
                continue
            sim = float(r["last_similarity"] or 0.0)
            if sim < threshold:
                continue
            out.append(
                RollingSummaryItem(
                    block_index=int(r["block_index"]),
                    start_turn=int(r["start_turn"]),
                    end_turn=int(r["end_turn"]),
                    summary_text=str(summary),
                    similarity=sim,
                )
            )
        return out

    # ------------------------------------------------------------------ internals
    def _eligible_block_indices(
        self,
        min_start_turn: int,
        max_end_turn: int,
        block_size: int,
    ) -> list[int]:
        first = (min_start_turn - 1) // block_size
        last = (max_end_turn - 1) // block_size
        if first < 0:
            first = 0
        if last < first:
            return []
        return list(range(first, last + 1))

    def _build_anchor_text(
        self,
        conversation_id: int,
        current_turn_no: int,
        current_user_input: str,
    ) -> str:
        lookback = 2
        min_turn = max(1, current_turn_no - lookback)
        if min_turn > current_turn_no - 1:
            recent_rows = []
        else:
            recent_rows = self.sql.get_messages_in_turn_range_inclusive(
                conversation_id=conversation_id,
                min_turn_inclusive=min_turn,
                max_turn_inclusive=current_turn_no - 1,
            )
        pieces: list[str] = []
        for row in recent_rows:
            pieces.append(f"[turn {row['turn_no']} | {row['role']}] {row['content']}")
        pieces.append(f"[current | user] {current_user_input}")
        return "\n".join(pieces)

    def _compose_block_text(
        self,
        conversation_id: int,
        start_turn: int,
        end_turn: int,
    ) -> str:
        rows = self.sql.get_messages_in_turn_range_inclusive(
            conversation_id=conversation_id,
            min_turn_inclusive=start_turn,
            max_turn_inclusive=end_turn,
        )
        pieces = [f"[turn {r['turn_no']} | {r['role']}] {r['content']}" for r in rows]
        return "\n".join(pieces)

    def _summarize(self, block_text: str) -> str:
        token_min = self.settings.rolling_summary_token_min
        token_max = self.settings.rolling_summary_token_max
        user_prompt = (
            f"请将以下对话压缩到 {token_min}-{token_max} tokens 以内的一段中文摘要：\n\n"
            f"{block_text}"
        )
        messages = [
            {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            text = self.summary_client.complete(
                messages=messages,
                temperature=self.settings.summary_temperature,
                max_tokens=min(token_max + 32, self.settings.summary_max_tokens),
            )
        except Exception:
            return ""
        return text.strip()

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    @staticmethod
    def _dump_vector(vec: np.ndarray) -> bytes:
        return np.asarray(vec, dtype=np.float32).tobytes()

    @staticmethod
    def _load_vector(raw: bytes | None) -> np.ndarray | None:
        if raw is None:
            return None
        try:
            return np.frombuffer(raw, dtype=np.float32)
        except Exception:
            return None


__all__ = ["ConversationFoldingService", "RollingSummaryItem"]
