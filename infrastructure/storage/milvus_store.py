from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable

from pymilvus import (  # type: ignore[import-not-found]
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)


class MilvusStore:
    """Milvus store for tag/chunk vectors."""

    def __init__(
        self,
        uri: str,
        db_name: str,
        tags_collection: str,
        chunks_collection: str,
        dim: int,
        token: str | None = None,
    ) -> None:
        self.uri = uri
        self.token = token
        self.db_name = db_name
        self.tags_collection_name = tags_collection
        self.chunks_collection_name = chunks_collection
        self.dim = dim

        self._connect()
        self._ensure_collections()

    def _connect(self) -> None:
        connections.connect(alias="default", uri=self.uri, token=self.token, db_name=self.db_name)

    def _ensure_collections(self) -> None:
        if not utility.has_collection(self.tags_collection_name):
            schema = CollectionSchema(
                fields=[
                    FieldSchema(name="tag_id", dtype=DataType.INT64, is_primary=True, auto_id=False),
                    FieldSchema(name="tag_name", dtype=DataType.VARCHAR, max_length=512),
                    FieldSchema(name="tag_vector", dtype=DataType.FLOAT_VECTOR, dim=self.dim),
                ],
                enable_dynamic_field=False,
            )
            col = Collection(self.tags_collection_name, schema=schema, consistency_level="Strong")
            col.create_index(
                field_name="tag_vector",
                index_params={"index_type": "HNSW", "metric_type": "COSINE", "params": {"M": 16, "efConstruction": 200}},
            )
        if not utility.has_collection(self.chunks_collection_name):
            schema = CollectionSchema(
                fields=[
                    FieldSchema(name="chunk_id", dtype=DataType.INT64, is_primary=True, auto_id=False),
                    FieldSchema(name="diary_id", dtype=DataType.INT64),
                    FieldSchema(name="diary_name", dtype=DataType.VARCHAR, max_length=512),
                    FieldSchema(name="file_id", dtype=DataType.INT64),
                    FieldSchema(name="chunk_index", dtype=DataType.INT64),
                    FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
                    FieldSchema(name="created_at", dtype=DataType.INT64),
                    FieldSchema(name="chunk_vector", dtype=DataType.FLOAT_VECTOR, dim=self.dim),
                ],
                enable_dynamic_field=False,
            )
            col = Collection(self.chunks_collection_name, schema=schema, consistency_level="Strong")
            col.create_index(
                field_name="chunk_vector",
                index_params={"index_type": "HNSW", "metric_type": "COSINE", "params": {"M": 16, "efConstruction": 200}},
            )

    @property
    def tags_collection(self) -> Collection:
        col = Collection(self.tags_collection_name)
        col.load()
        return col

    @property
    def chunks_collection(self) -> Collection:
        col = Collection(self.chunks_collection_name)
        col.load()
        return col

    def upsert_tags(self, rows: list[dict]) -> None:
        if not rows:
            return
        col = self.tags_collection
        try:
            col.upsert(rows)
        except Exception:
            ids = [r["tag_id"] for r in rows]
            col.delete(expr=f"tag_id in [{','.join(map(str, ids))}]")
            col.insert(rows)
        col.flush()

    def upsert_chunks(self, rows: list[dict], diary_name: str) -> None:
        if not rows:
            return
        col = self.chunks_collection
        partition_name = self.partition_name(diary_name)
        if not utility.has_partition(self.chunks_collection_name, partition_name):
            col.create_partition(partition_name=partition_name)
        try:
            col.upsert(rows, partition_name=partition_name)
        except Exception:
            ids = [r["chunk_id"] for r in rows]
            col.delete(expr=f"chunk_id in [{','.join(map(str, ids))}]")
            col.insert(rows, partition_name=partition_name)
        col.flush()

    def delete_chunks_by_file(self, file_id: int, diary_name: str | None = None) -> None:
        col = self.chunks_collection
        expr = f"file_id == {file_id}"
        if diary_name:
            pname = self.partition_name(diary_name)
            if utility.has_partition(self.chunks_collection_name, pname):
                col.delete(expr=expr, partition_name=pname)
                col.flush()
                return
        col.delete(expr=expr)
        col.flush()

    def search_tags(self, query_vector: list[float], top_k: int = 20) -> list[dict]:
        col = self.tags_collection
        result = col.search(
            data=[query_vector],
            anns_field="tag_vector",
            param={"metric_type": "COSINE", "params": {"ef": max(64, top_k * 4)}},
            limit=top_k,
            output_fields=["tag_name"],
        )[0]
        return [
            {
                "tag_id": int(hit.id),
                "score": float(hit.score),
                "tag_name": hit.entity.get("tag_name"),
            }
            for hit in result
        ]

    def get_tag_vectors(self, tag_ids: Iterable[int]) -> dict[int, list[float]]:
        ids = list(dict.fromkeys(int(i) for i in tag_ids))
        if not ids:
            return {}
        col = self.tags_collection
        expr = f"tag_id in [{','.join(map(str, ids))}]"
        rows = col.query(expr=expr, output_fields=["tag_id", "tag_vector"])
        return {int(row["tag_id"]): row["tag_vector"] for row in rows}

    def get_chunks_by_ids(self, chunk_ids: Iterable[int], output_fields: list[str] | None = None) -> list[dict[str, Any]]:
        ids = list(dict.fromkeys(int(i) for i in chunk_ids))
        if not ids:
            return []
        fields = output_fields or ["chunk_id", "file_id", "chunk_index", "content", "chunk_vector", "diary_name"]
        col = self.chunks_collection
        expr = f"chunk_id in [{','.join(map(str, ids))}]"
        rows = col.query(expr=expr, output_fields=fields)
        return rows

    def search_chunks(self, query_vector: list[float], top_k: int, diary_name: str | None = None) -> list[dict]:
        col = self.chunks_collection
        kwargs = {}
        if diary_name:
            pname = self.partition_name(diary_name)
            if utility.has_partition(self.chunks_collection_name, pname):
                kwargs["partition_names"] = [pname]
        result = col.search(
            data=[query_vector],
            anns_field="chunk_vector",
            param={"metric_type": "COSINE", "params": {"ef": max(128, top_k * 8)}},
            limit=top_k,
            output_fields=["diary_id", "diary_name", "file_id", "chunk_index", "content", "created_at", "chunk_vector"],
            **kwargs,
        )[0]
        return [
            {
                "chunk_id": int(hit.id),
                "score": float(hit.score),
                "diary_id": int(hit.entity.get("diary_id")),
                "diary_name": hit.entity.get("diary_name"),
                "file_id": int(hit.entity.get("file_id")),
                "chunk_index": int(hit.entity.get("chunk_index")),
                "content": hit.entity.get("content"),
                "created_at": int(hit.entity.get("created_at")),
                "chunk_vector": hit.entity.get("chunk_vector"),
            }
            for hit in result
        ]

    @staticmethod
    def partition_name(diary_name: str) -> str:
        normalized = diary_name.strip()
        if normalized and re.fullmatch(r"[A-Za-z0-9_]{1,255}", normalized):
            return normalized
        digest = hashlib.md5(normalized.encode("utf-8")).hexdigest()[:24]
        return f"d_{digest}"


__all__ = ["MilvusStore"]

