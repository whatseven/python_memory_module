from __future__ import annotations

import hashlib
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from domain.chat.services.tag_normalizer import TagNormalizer
from domain.memory.algorithms.result_deduplicator import ResultDeduplicator
from domain.memory.algorithms.tagmemo_engine import TagMemoEngine
from domain.memory.ports import (
    ChunkerPort,
    EmbeddingClientPort,
    MilvusStorePort,
    SettingsPort,
    SqlStorePort,
)
from infrastructure.embedding.embedding_client import EmbeddingClient
from infrastructure.storage.milvus_store import MilvusStore
from infrastructure.storage.sql_store import SqlStore
from infrastructure.text.chunker import TextChunker


class MemoryService:
    """Core memory service for indexing and retrieval."""

    def __init__(
        self,
        settings: SettingsPort,
        sql_store: SqlStorePort | None = None,
        milvus_store: MilvusStorePort | None = None,
        embedder: EmbeddingClientPort | None = None,
        chunker: ChunkerPort | None = None,
    ) -> None:
        self.settings = settings
        self.sql: SqlStorePort = sql_store or SqlStore(settings.sqlite_path)
        self.milvus: MilvusStorePort = milvus_store or MilvusStore(
            uri=settings.milvus_uri,
            token=settings.milvus_token,
            db_name=settings.milvus_db_name,
            tags_collection=settings.tags_collection,
            chunks_collection=settings.chunks_collection,
            dim=settings.embedding_dim,
        )
        self.embedder: EmbeddingClientPort = embedder or EmbeddingClient(
            api_url=settings.embedding_api_url,
            api_key=settings.embedding_api_key,
            model=settings.embedding_model,
            dimensions=settings.embedding_dim,
            timeout_sec=settings.embedding_timeout_sec,
            batch_size=settings.embedding_batch_size,
        )
        self.chunker: ChunkerPort = chunker or TextChunker(
            max_tokens=settings.chunk_token_limit,
            overlap_tokens=settings.chunk_overlap_tokens,
        )

        self.tagmemo_engine = TagMemoEngine(
            self.sql,
            self.milvus,
            {
                "dimension": settings.embedding_dim,
                "langConfidenceEnabled": True,
                "langPenaltyUnknown": 0.05,
                "langPenaltyCrossDomain": 0.1,
            },
            settings.rag_params,
        )
        self.tagmemo_engine.initialize()
        self.result_deduplicator = ResultDeduplicator(self.sql, self.milvus, {"dimension": settings.embedding_dim})
        self.tag_normalizer = TagNormalizer()

    def ingest_file(
        self,
        diary_name: str,
        file_path: str,
        content: str,
        agent_id: str | None = None,
        diary_path: str | None = None,
    ) -> dict[str, Any]:
        ts = int(time.time())
        checksum = hashlib.md5(content.encode("utf-8")).hexdigest()

        diary_id = self.sql.upsert_diary(diary_name=diary_name, agent_id=agent_id, path=diary_path)
        file_id, changed = self.sql.upsert_file(
            diary_id=diary_id,
            file_path=file_path,
            checksum=checksum,
            ts=ts,
        )
        if not changed:
            return {"file_id": file_id, "status": "skipped", "reason": "checksum_not_changed"}

        tags = self._extract_tags(content)
        chunks = self.chunker.chunk_text(content)

        tag_vectors = self.embedder.embed_batch(tags) if tags else []
        chunk_vectors = self.embedder.embed_batch(chunks) if chunks else []

        tag_rows = []
        file_tag_items: list[tuple[int, float | None, int | None]] = []
        for idx, tag_name in enumerate(tags):
            tag_id = self.sql.upsert_tag(tag_name)
            vector = tag_vectors[idx] if idx < len(tag_vectors) else None
            if vector is not None:
                tag_rows.append({"tag_id": tag_id, "tag_name": tag_name, "tag_vector": vector})
            file_tag_items.append((tag_id, None, idx + 1))
        self.sql.replace_file_tags(file_id=file_id, items=file_tag_items)
        self.milvus.upsert_tags(tag_rows)

        self.milvus.delete_chunks_by_file(file_id=file_id, diary_name=diary_name)
        chunk_rows = []
        for idx, chunk_text in enumerate(chunks):
            vector = chunk_vectors[idx] if idx < len(chunk_vectors) else None
            if vector is None:
                continue
            chunk_id = self._chunk_id(file_id=file_id, chunk_index=idx, checksum=checksum)
            chunk_rows.append(
                {
                    "chunk_id": chunk_id,
                    "diary_id": diary_id,
                    "diary_name": diary_name,
                    "file_id": file_id,
                    "chunk_index": idx,
                    "content": chunk_text,
                    "created_at": ts,
                    "chunk_vector": vector,
                }
            )
        self.milvus.upsert_chunks(rows=chunk_rows, diary_name=diary_name)
        self.tagmemo_engine.schedule_matrix_rebuild(change_count=len(file_tag_items))

        return {
            "file_id": file_id,
            "status": "indexed",
            "chunks_indexed": len(chunk_rows),
            "tags_indexed": len(tag_rows),
        }

    def search(
        self,
        query: str,
        top_k: int = 10,
        tag_top_k: int = 20,
        diary_name: str | None = None,
        core_tags: list[str] | None = None,
        tag_boost: float = 0.35,
        core_boost: float = 1.33,
    ) -> dict[str, Any]:
        core_tags = core_tags or []
        query_vec = np.asarray(self.embedder.embed_one(query), dtype=np.float32)

        boost_result = self.tagmemo_engine.apply_tag_boost(
            query_vec,
            base_tag_boost=tag_boost,
            core_tags=core_tags,
            core_boost_factor=core_boost,
        )
        fused_query = boost_result.vector
        tag_info = boost_result.info or {}

        candidates = self.milvus.search_chunks(
            query_vector=fused_query.tolist(),
            top_k=max(top_k * 4, top_k),
            diary_name=diary_name,
        )

        geo_cfg = self.settings.rag_params.get("KnowledgeBaseManager", {}).get("geodesicRerank", {})
        candidates = self.tagmemo_engine.geodesic_rerank(candidates, geo_cfg)

        matched_tag_ids = set()
        for name in tag_info.get("matchedTags", []):
            row = self.sql.get_tag_by_name(name)
            if row:
                matched_tag_ids.add(int(row["tag_id"]))

        reranked = self._rerank_with_tag_overlap(candidates, matched_tag_ids)
        deduped = self.result_deduplicator.deduplicate(reranked, query_vec)
        deduped = self._dedup_results(deduped)
        final_items = deduped[:top_k]

        return {
            "query": query,
            "diary_filter": diary_name,
            "missing_core_tags": [t for t in core_tags if t not in set(tag_info.get("coreTagsMatched", []))],
            "matched_tags": [{"tag_name": t} for t in tag_info.get("matchedTags", [])[:tag_top_k]],
            "tagmemo": tag_info,
            "results": final_items,
        }

    def close(self) -> None:
        self.sql.close()

    def delete_by_file_path(self, file_path: str) -> dict[str, Any]:
        row = self.sql.get_file_by_path(file_path)
        if not row:
            return {"status": "skipped", "reason": "file_not_found", "file_path": file_path}
        file_id = int(row["file_id"])
        diary_id = int(row["diary_id"])
        diary_name = self.sql.get_diary_name_by_id(diary_id)
        self.milvus.delete_chunks_by_file(file_id=file_id, diary_name=diary_name)
        self.sql.delete_file(file_id)
        return {"status": "deleted", "file_path": file_path, "file_id": file_id}

    def index_directory(
        self,
        diary_name: str,
        dir_path: str,
        agent_id: str | None = None,
        recursive: bool = True,
        allowed_exts: tuple[str, ...] = (".md", ".txt"),
    ) -> dict[str, Any]:
        root = Path(dir_path)
        if not root.exists() or not root.is_dir():
            return {"status": "error", "reason": "invalid_directory", "dir_path": dir_path}
        files: list[Path] = []
        if recursive:
            for p in root.rglob("*"):
                if p.is_file() and p.suffix.lower() in allowed_exts:
                    files.append(p)
        else:
            for p in root.glob("*"):
                if p.is_file() and p.suffix.lower() in allowed_exts:
                    files.append(p)

        indexed = 0
        skipped = 0
        failed = 0
        errors: list[dict[str, str]] = []
        for p in files:
            try:
                content = p.read_text(encoding="utf-8")
                result = self.ingest_file(
                    diary_name=diary_name,
                    file_path=str(p),
                    content=content,
                    agent_id=agent_id,
                    diary_path=str(root),
                )
                if result.get("status") == "indexed":
                    indexed += 1
                else:
                    skipped += 1
            except Exception as exc:  # noqa: BLE001
                failed += 1
                errors.append({"file_path": str(p), "error": str(exc)})
        return {
            "status": "ok",
            "dir_path": str(root),
            "total_files": len(files),
            "indexed": indexed,
            "skipped": skipped,
            "failed": failed,
            "errors": errors[:50],
        }

    def sync_directory(
        self,
        diary_name: str,
        dir_path: str,
        agent_id: str | None = None,
        recursive: bool = True,
        allowed_exts: tuple[str, ...] = (".md", ".txt"),
    ) -> dict[str, Any]:
        index_result = self.index_directory(
            diary_name=diary_name,
            dir_path=dir_path,
            agent_id=agent_id,
            recursive=recursive,
            allowed_exts=allowed_exts,
        )
        if index_result.get("status") != "ok":
            return index_result

        root = Path(dir_path).resolve()
        on_disk_paths: set[str] = set()
        if recursive:
            iter_files = root.rglob("*")
        else:
            iter_files = root.glob("*")
        for p in iter_files:
            if p.is_file() and p.suffix.lower() in allowed_exts:
                on_disk_paths.add(str(p.resolve()))

        db_rows = self.sql.get_files_with_diary()
        to_delete: list[str] = []
        for row in db_rows:
            if str(row["diary_name"]) != diary_name:
                continue
            fp = Path(str(row["file_path"])).resolve()
            try:
                inside = fp.is_relative_to(root)
            except AttributeError:
                inside = str(fp).startswith(str(root))
            if not inside:
                continue
            if str(fp) not in on_disk_paths:
                to_delete.append(str(fp))

        delete_results = [self.delete_by_file_path(p) for p in to_delete]
        return {
            **index_result,
            "deleted": len(to_delete),
            "deleted_items": delete_results[:50],
        }

    def apply_tag_boost(
        self, vector: list[float] | np.ndarray, tag_boost: float, core_tags: list[Any] | None = None, core_boost: float = 1.33
    ) -> dict[str, Any]:
        result = self.tagmemo_engine.apply_tag_boost(vector, tag_boost, core_tags or [], core_boost)
        return {"vector": result.vector.tolist(), "info": result.info}

    def geodesic_rerank(self, candidates: list[dict[str, Any]], options: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        return self.tagmemo_engine.geodesic_rerank(candidates, options)

    def get_epa_analysis(self, vector: list[float] | np.ndarray) -> dict[str, Any]:
        return self.tagmemo_engine.get_epa_analysis(vector)

    def _build_context_vector(
        self,
        selected_tags: dict[int, float],
        core_tags: list[str],
        core_boost: float,
    ) -> list[float] | None:
        if not selected_tags:
            return None
        tag_ids = list(selected_tags.keys())
        vectors = self.milvus.get_tag_vectors(tag_ids)
        if not vectors:
            return None

        id_to_name = self.sql.get_tags_by_ids(tag_ids)
        core_set = {t.strip().lower() for t in core_tags if t.strip()}

        weights = []
        matrix = []
        for tag_id, base_score in selected_tags.items():
            vec = vectors.get(tag_id)
            if not vec:
                continue
            name = id_to_name.get(tag_id, "").lower()
            boost = core_boost if name in core_set else 1.0
            matrix.append(vec)
            weights.append(base_score * boost)

        if not matrix:
            return None

        norm_weights = self._softmax(weights)
        dim = len(matrix[0])
        out = [0.0] * dim
        for row, w in zip(matrix, norm_weights, strict=True):
            for i in range(dim):
                out[i] += row[i] * w
        return self._l2_normalize(out)

    def _fuse_query(self, query_vec: list[float], context_vec: list[float] | None, tag_boost: float) -> list[float]:
        if not context_vec:
            return self._l2_normalize(query_vec)
        alpha = max(0.0, min(1.0, float(tag_boost)))

        kb_cfg = self.settings.rag_params.get("KnowledgeBaseManager", {})
        dynamic_range = kb_cfg.get("dynamicBoostRange", [0.3, 2.0])
        if isinstance(dynamic_range, list) and len(dynamic_range) == 2:
            alpha = max(dynamic_range[0], min(dynamic_range[1], alpha))
            alpha = min(1.0, alpha)

        fused = [(1.0 - alpha) * q + alpha * c for q, c in zip(query_vec, context_vec, strict=True)]
        return self._l2_normalize(fused)

    def _rerank_with_tag_overlap(self, candidates: list[dict[str, Any]], selected_tag_ids: set[int]) -> list[dict[str, Any]]:
        if not candidates or not selected_tag_ids:
            return candidates
        file_ids = [int(x["file_id"]) for x in candidates]
        file_tag_map = self.sql.get_file_tag_ids_map(file_ids)

        reranked = []
        for item in candidates:
            file_id = int(item["file_id"])
            file_tags = file_tag_map.get(file_id, set())
            overlap = len(file_tags.intersection(selected_tag_ids))
            overlap_ratio = overlap / max(1, len(selected_tag_ids))
            final_score = 0.85 * float(item["score"]) + 0.15 * overlap_ratio
            new_item = dict(item)
            new_item["ann_score"] = float(item["score"])
            new_item["overlap_ratio"] = overlap_ratio
            new_item["score"] = final_score
            reranked.append(new_item)
        reranked.sort(key=lambda x: x["score"], reverse=True)
        return reranked

    def _dedup_results(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen_content = set()
        seen_chunk = set()
        out = []
        for it in items:
            chunk_key = (it.get("file_id"), it.get("chunk_index"))
            content_key = re.sub(r"\s+", " ", str(it.get("content", "")).strip().lower())
            if chunk_key in seen_chunk:
                continue
            if content_key and content_key in seen_content:
                continue
            seen_chunk.add(chunk_key)
            if content_key:
                seen_content.add(content_key)
            out.append(it)
        return out

    @staticmethod
    def _chunk_id(file_id: int, chunk_index: int, checksum: str) -> int:
        raw = f"{file_id}:{chunk_index}:{checksum}".encode("utf-8")
        digest = hashlib.md5(raw).hexdigest()[:15]
        return int(digest, 16)

    def _extract_tags(self, content: str) -> list[str]:
        return self.tag_normalizer.parse(content)

    @staticmethod
    def _l2_normalize(v: list[float]) -> list[float]:
        norm = math.sqrt(sum(x * x for x in v))
        if norm < 1e-12:
            return v
        return [x / norm for x in v]

    @staticmethod
    def _softmax(values: list[float]) -> list[float]:
        if not values:
            return []
        max_v = max(values)
        exps = [math.exp(v - max_v) for v in values]
        s = sum(exps)
        if s < 1e-12:
            return [1 / len(values)] * len(values)
        return [x / s for x in exps]


__all__ = ["MemoryService"]

