from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass
class DiaryRow:
    diary_id: int
    diary_name: str
    agent_id: str | None
    path: str | None


@dataclass
class FileRow:
    file_id: int
    diary_id: int
    file_path: str
    checksum: str
    created_at: int
    updated_at: int


class SqlStore:
    """SQLite-backed relational storage."""

    def __init__(self, sqlite_path: str) -> None:
        Path(sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(sqlite_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._init_schema()
        self._migrate_schema()

    # ---------------------------------------------------------------- schema
    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS diaries (
                diary_id INTEGER PRIMARY KEY AUTOINCREMENT,
                diary_name TEXT NOT NULL UNIQUE,
                agent_id TEXT,
                path TEXT
            );
            CREATE TABLE IF NOT EXISTS files (
                file_id INTEGER PRIMARY KEY AUTOINCREMENT,
                diary_id INTEGER NOT NULL,
                file_path TEXT NOT NULL UNIQUE,
                checksum TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                FOREIGN KEY(diary_id) REFERENCES diaries(diary_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS tags (
                tag_id INTEGER PRIMARY KEY AUTOINCREMENT,
                tag_name TEXT NOT NULL UNIQUE
            );
            CREATE TABLE IF NOT EXISTS file_tags (
                file_id INTEGER NOT NULL,
                tag_id INTEGER NOT NULL,
                weight REAL,
                rank INTEGER,
                PRIMARY KEY (file_id, tag_id),
                FOREIGN KEY(file_id) REFERENCES files(file_id) ON DELETE CASCADE,
                FOREIGN KEY(tag_id) REFERENCES tags(tag_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS tag_intrinsic_residuals (
                tag_id INTEGER PRIMARY KEY,
                residual_energy REAL NOT NULL,
                neighbor_count INTEGER NOT NULL,
                computed_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS kv_store (
                key TEXT PRIMARY KEY,
                value TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_files_diary_id ON files(diary_id);
            CREATE INDEX IF NOT EXISTS idx_file_tags_tag_id ON file_tags(tag_id);
            CREATE INDEX IF NOT EXISTS idx_file_tags_file_id ON file_tags(file_id);

            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_key TEXT NOT NULL UNIQUE,
                diary_name TEXT,
                persona_text TEXT,
                diary_covered_until_turn INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS conversation_messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                turn_no INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                FOREIGN KEY(conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS conversation_summaries (
                conversation_id INTEGER PRIMARY KEY,
                summary_text TEXT NOT NULL,
                covered_until_turn INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                FOREIGN KEY(conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_conv_messages_conv_turn
                ON conversation_messages(conversation_id, turn_no);

            CREATE TABLE IF NOT EXISTS conversation_blocks (
                conversation_id INTEGER NOT NULL,
                block_index INTEGER NOT NULL,
                start_turn INTEGER NOT NULL,
                end_turn INTEGER NOT NULL,
                block_text TEXT NOT NULL,
                block_vector BLOB,
                summary_text TEXT,
                last_similarity REAL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                PRIMARY KEY (conversation_id, block_index),
                FOREIGN KEY(conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS diary_write_jobs (
                job_id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                start_turn INTEGER NOT NULL,
                end_turn INTEGER NOT NULL,
                token_count INTEGER NOT NULL,
                should_write INTEGER NOT NULL,
                importance REAL,
                reason TEXT,
                file_id INTEGER,
                status TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                FOREIGN KEY(conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_diary_jobs_conv
                ON diary_write_jobs(conversation_id, created_at);
            """
        )
        self.conn.commit()

    def _migrate_schema(self) -> None:
        """给历史库补上新列，兼容旧 memory.db。"""
        with self._lock:
            cur = self.conn.execute("PRAGMA table_info(conversations)")
            cols = {r["name"] for r in cur.fetchall()}
            if "persona_text" not in cols:
                self.conn.execute("ALTER TABLE conversations ADD COLUMN persona_text TEXT")
            if "diary_covered_until_turn" not in cols:
                self.conn.execute(
                    "ALTER TABLE conversations ADD COLUMN diary_covered_until_turn INTEGER NOT NULL DEFAULT 0"
                )
            self.conn.commit()

    # ---------------------------------------------------------------- diaries / files / tags
    def upsert_diary(self, diary_name: str, agent_id: str | None = None, path: str | None = None) -> int:
        existing = self.conn.execute(
            "SELECT diary_id FROM diaries WHERE diary_name = ?",
            (diary_name,),
        ).fetchone()
        if existing:
            self.conn.execute(
                "UPDATE diaries SET agent_id = COALESCE(?, agent_id), path = COALESCE(?, path) WHERE diary_id = ?",
                (agent_id, path, int(existing["diary_id"])),
            )
            self.conn.commit()
            return int(existing["diary_id"])

        cur = self.conn.execute(
            "INSERT INTO diaries (diary_name, agent_id, path) VALUES (?, ?, ?)",
            (diary_name, agent_id, path),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def upsert_file(
        self,
        diary_id: int,
        file_path: str,
        checksum: str,
        ts: int,
    ) -> tuple[int, bool]:
        row = self.conn.execute(
            "SELECT file_id, checksum FROM files WHERE file_path = ?",
            (file_path,),
        ).fetchone()
        if row:
            changed = row["checksum"] != checksum
            self.conn.execute(
                "UPDATE files SET diary_id = ?, checksum = ?, updated_at = ? WHERE file_id = ?",
                (diary_id, checksum, ts, int(row["file_id"])),
            )
            self.conn.commit()
            return int(row["file_id"]), bool(changed)

        cur = self.conn.execute(
            "INSERT INTO files (diary_id, file_path, checksum, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (diary_id, file_path, checksum, ts, ts),
        )
        self.conn.commit()
        return int(cur.lastrowid), True

    def upsert_tag(self, tag_name: str) -> int:
        row = self.conn.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (tag_name,)).fetchone()
        if row:
            return int(row["tag_id"])
        cur = self.conn.execute("INSERT INTO tags (tag_name) VALUES (?)", (tag_name,))
        self.conn.commit()
        return int(cur.lastrowid)

    def upsert_file_tag(self, file_id: int, tag_id: int, weight: float | None, rank: int | None) -> None:
        self.conn.execute(
            """
            INSERT INTO file_tags (file_id, tag_id, weight, rank)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(file_id, tag_id)
            DO UPDATE SET weight = excluded.weight, rank = excluded.rank
            """,
            (file_id, tag_id, weight, rank),
        )
        self.conn.commit()

    def replace_file_tags(self, file_id: int, items: Iterable[tuple[int, float | None, int | None]]) -> None:
        self.conn.execute("DELETE FROM file_tags WHERE file_id = ?", (file_id,))
        self.conn.executemany(
            """
            INSERT INTO file_tags (file_id, tag_id, weight, rank)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(file_id, tag_id)
            DO UPDATE SET weight = excluded.weight, rank = excluded.rank
            """,
            ((file_id, tag_id, weight, rank) for tag_id, weight, rank in items),
        )
        self.conn.commit()

    def get_tag_by_name(self, tag_name: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT tag_id, tag_name FROM tags WHERE tag_name = ?", (tag_name,)).fetchone()

    def get_tags_by_ids(self, tag_ids: Iterable[int]) -> dict[int, str]:
        ids = list(tag_ids)
        if not ids:
            return {}
        placeholders = ",".join(["?"] * len(ids))
        rows = self.conn.execute(
            f"SELECT tag_id, tag_name FROM tags WHERE tag_id IN ({placeholders})",
            ids,
        ).fetchall()
        return {int(r["tag_id"]): str(r["tag_name"]) for r in rows}

    def get_file_tag_ids_map(self, file_ids: Iterable[int]) -> dict[int, set[int]]:
        ids = list(file_ids)
        if not ids:
            return {}
        placeholders = ",".join(["?"] * len(ids))
        rows = self.conn.execute(
            f"SELECT file_id, tag_id FROM file_tags WHERE file_id IN ({placeholders})",
            ids,
        ).fetchall()
        out: dict[int, set[int]] = {}
        for r in rows:
            fid = int(r["file_id"])
            out.setdefault(fid, set()).add(int(r["tag_id"]))
        return out

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ---------------------------------------------------------------- conversations
    def get_or_create_conversation(
        self,
        session_key: str,
        diary_name: str | None,
        ts: int,
    ) -> tuple[int, bool]:
        with self._lock:
            row = self.conn.execute(
                "SELECT conversation_id FROM conversations WHERE session_key = ?",
                (session_key,),
            ).fetchone()
            if row:
                self.conn.execute(
                    "UPDATE conversations SET diary_name = COALESCE(?, diary_name), updated_at = ? WHERE conversation_id = ?",
                    (diary_name, ts, int(row["conversation_id"])),
                )
                self.conn.commit()
                return int(row["conversation_id"]), False
            cur = self.conn.execute(
                "INSERT INTO conversations (session_key, diary_name, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (session_key, diary_name, ts, ts),
            )
            self.conn.commit()
            return int(cur.lastrowid), True

    def get_conversation(self, conversation_id: int) -> sqlite3.Row | None:
        with self._lock:
            return self.conn.execute(
                "SELECT conversation_id, session_key, diary_name, persona_text, diary_covered_until_turn, created_at, updated_at FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()

    def get_conversation_by_session(self, session_key: str) -> sqlite3.Row | None:
        with self._lock:
            return self.conn.execute(
                "SELECT conversation_id, session_key, diary_name, persona_text, diary_covered_until_turn, created_at, updated_at FROM conversations WHERE session_key = ?",
                (session_key,),
            ).fetchone()

    def update_persona(self, conversation_id: int, persona_text: str | None, ts: int) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE conversations SET persona_text = ?, updated_at = ? WHERE conversation_id = ?",
                (persona_text, ts, conversation_id),
            )
            self.conn.commit()

    def update_diary_covered(self, conversation_id: int, covered_until_turn: int, ts: int) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE conversations SET diary_covered_until_turn = ?, updated_at = ? WHERE conversation_id = ?",
                (covered_until_turn, ts, conversation_id),
            )
            self.conn.commit()

    def get_max_turn_no(self, conversation_id: int) -> int:
        with self._lock:
            row = self.conn.execute(
                "SELECT COALESCE(MAX(turn_no), 0) AS mx FROM conversation_messages WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        return int(row["mx"]) if row else 0

    def append_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        turn_no: int,
        ts: int,
    ) -> int:
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO conversation_messages (conversation_id, role, content, turn_no, created_at) VALUES (?, ?, ?, ?, ?)",
                (conversation_id, role, content, turn_no, ts),
            )
            self.conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                (ts, conversation_id),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def get_messages_in_turn_range(
        self,
        conversation_id: int,
        min_turn_exclusive: int,
        max_turn_inclusive: int,
    ) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(
                """
                SELECT role, content, turn_no, created_at
                FROM conversation_messages
                WHERE conversation_id = ? AND turn_no > ? AND turn_no <= ?
                ORDER BY turn_no ASC, message_id ASC
                """,
                (conversation_id, min_turn_exclusive, max_turn_inclusive),
            ).fetchall()

    def get_messages_in_turn_range_inclusive(
        self,
        conversation_id: int,
        min_turn_inclusive: int,
        max_turn_inclusive: int,
    ) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(
                """
                SELECT role, content, turn_no, created_at
                FROM conversation_messages
                WHERE conversation_id = ? AND turn_no >= ? AND turn_no <= ?
                ORDER BY turn_no ASC, message_id ASC
                """,
                (conversation_id, min_turn_inclusive, max_turn_inclusive),
            ).fetchall()

    def get_recent_messages_by_turn(
        self,
        conversation_id: int,
        turns: int,
    ) -> list[sqlite3.Row]:
        max_turn = self.get_max_turn_no(conversation_id)
        min_turn_exclusive = max(0, max_turn - turns)
        return self.get_messages_in_turn_range(conversation_id, min_turn_exclusive, max_turn)

    def get_conversation_summary(self, conversation_id: int) -> sqlite3.Row | None:
        with self._lock:
            return self.conn.execute(
                "SELECT summary_text, covered_until_turn, updated_at FROM conversation_summaries WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()

    def upsert_conversation_summary(
        self,
        conversation_id: int,
        summary_text: str,
        covered_until_turn: int,
        ts: int,
    ) -> None:
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO conversation_summaries (conversation_id, summary_text, covered_until_turn, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(conversation_id)
                DO UPDATE SET summary_text = excluded.summary_text,
                              covered_until_turn = excluded.covered_until_turn,
                              updated_at = excluded.updated_at
                """,
                (conversation_id, summary_text, covered_until_turn, ts),
            )
            self.conn.commit()

    # ---------------------------------------------------------------- rolling blocks
    def get_block(self, conversation_id: int, block_index: int) -> sqlite3.Row | None:
        with self._lock:
            return self.conn.execute(
                """
                SELECT conversation_id, block_index, start_turn, end_turn, block_text,
                       block_vector, summary_text, last_similarity, created_at, updated_at
                FROM conversation_blocks
                WHERE conversation_id = ? AND block_index = ?
                """,
                (conversation_id, block_index),
            ).fetchone()

    def list_blocks(
        self,
        conversation_id: int,
        min_end_turn: int,
        max_end_turn: int,
    ) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(
                """
                SELECT conversation_id, block_index, start_turn, end_turn, block_text,
                       block_vector, summary_text, last_similarity, created_at, updated_at
                FROM conversation_blocks
                WHERE conversation_id = ? AND end_turn >= ? AND end_turn <= ?
                ORDER BY start_turn ASC
                """,
                (conversation_id, min_end_turn, max_end_turn),
            ).fetchall()

    def upsert_block(
        self,
        *,
        conversation_id: int,
        block_index: int,
        start_turn: int,
        end_turn: int,
        block_text: str,
        block_vector: bytes | None,
        summary_text: str | None,
        last_similarity: float | None,
        ts: int,
    ) -> None:
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO conversation_blocks (
                    conversation_id, block_index, start_turn, end_turn,
                    block_text, block_vector, summary_text, last_similarity,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id, block_index) DO UPDATE SET
                    start_turn = excluded.start_turn,
                    end_turn = excluded.end_turn,
                    block_text = excluded.block_text,
                    block_vector = COALESCE(excluded.block_vector, conversation_blocks.block_vector),
                    summary_text = COALESCE(excluded.summary_text, conversation_blocks.summary_text),
                    last_similarity = excluded.last_similarity,
                    updated_at = excluded.updated_at
                """,
                (
                    conversation_id,
                    block_index,
                    start_turn,
                    end_turn,
                    block_text,
                    block_vector,
                    summary_text,
                    last_similarity,
                    ts,
                    ts,
                ),
            )
            self.conn.commit()

    def update_block_similarity(
        self,
        conversation_id: int,
        block_index: int,
        last_similarity: float,
        ts: int,
    ) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE conversation_blocks SET last_similarity = ?, updated_at = ? WHERE conversation_id = ? AND block_index = ?",
                (last_similarity, ts, conversation_id, block_index),
            )
            self.conn.commit()

    def update_block_summary(
        self,
        conversation_id: int,
        block_index: int,
        summary_text: str,
        ts: int,
    ) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE conversation_blocks SET summary_text = ?, updated_at = ? WHERE conversation_id = ? AND block_index = ?",
                (summary_text, ts, conversation_id, block_index),
            )
            self.conn.commit()

    # ---------------------------------------------------------------- diary jobs
    def insert_diary_job(
        self,
        *,
        conversation_id: int,
        start_turn: int,
        end_turn: int,
        token_count: int,
        should_write: bool,
        importance: float | None,
        reason: str | None,
        file_id: int | None,
        status: str,
        ts: int,
    ) -> int:
        with self._lock:
            cur = self.conn.execute(
                """
                INSERT INTO diary_write_jobs (
                    conversation_id, start_turn, end_turn, token_count,
                    should_write, importance, reason, file_id, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    start_turn,
                    end_turn,
                    token_count,
                    1 if should_write else 0,
                    importance,
                    reason,
                    file_id,
                    status,
                    ts,
                ),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def get_recent_diary_jobs(self, conversation_id: int, limit: int = 5) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(
                """
                SELECT job_id, start_turn, end_turn, token_count, should_write,
                       importance, reason, file_id, status, created_at
                FROM diary_write_jobs
                WHERE conversation_id = ?
                ORDER BY job_id DESC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()

    # ---------------------------------------------------------------- tag helpers
    def list_tags(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT tag_id, tag_name FROM tags ORDER BY tag_id ASC").fetchall()

    def list_tag_ids(self) -> list[int]:
        rows = self.conn.execute("SELECT tag_id FROM tags ORDER BY tag_id ASC").fetchall()
        return [int(r["tag_id"]) for r in rows]

    def get_file_tag_rows(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT file_id, tag_id, rank FROM file_tags ORDER BY file_id ASC, COALESCE(rank, 0) ASC"
        ).fetchall()

    def get_files_with_diary(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            """
            SELECT f.file_id, f.file_path, f.diary_id, d.diary_name
            FROM files f
            JOIN diaries d ON d.diary_id = f.diary_id
            """
        ).fetchall()

    def get_file_by_path(self, file_path: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM files WHERE file_path = ?", (file_path,)).fetchone()

    def get_diary_name_by_id(self, diary_id: int) -> str | None:
        row = self.conn.execute("SELECT diary_name FROM diaries WHERE diary_id = ?", (diary_id,)).fetchone()
        if not row:
            return None
        return str(row["diary_name"])

    def delete_file(self, file_id: int) -> None:
        self.conn.execute("DELETE FROM files WHERE file_id = ?", (file_id,))
        self.conn.commit()

    def get_kv(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM kv_store WHERE key = ?", (key,)).fetchone()
        if not row:
            return None
        return str(row["value"]) if row["value"] is not None else None

    def set_kv(self, key: str, value: str) -> None:
        self.conn.execute(
            """
            INSERT INTO kv_store (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )
        self.conn.commit()

    def get_json_kv(self, key: str) -> dict[str, Any] | None:
        raw = self.get_kv(key)
        if not raw:
            return None
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
            return None
        except json.JSONDecodeError:
            return None

    def set_json_kv(self, key: str, value: dict[str, Any]) -> None:
        self.set_kv(key, json.dumps(value, ensure_ascii=False))

    def replace_intrinsic_residuals(self, rows: Iterable[tuple[int, float, int, int]]) -> None:
        self.conn.execute("DELETE FROM tag_intrinsic_residuals")
        self.conn.executemany(
            """
            INSERT INTO tag_intrinsic_residuals (tag_id, residual_energy, neighbor_count, computed_at)
            VALUES (?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()

    def get_intrinsic_residuals(self) -> dict[int, float]:
        rows = self.conn.execute("SELECT tag_id, residual_energy FROM tag_intrinsic_residuals").fetchall()
        return {int(r["tag_id"]): float(r["residual_energy"]) for r in rows}


__all__ = ["SqlStore", "DiaryRow", "FileRow"]
