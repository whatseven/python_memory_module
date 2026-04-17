from __future__ import annotations

from typing import Any

import numpy as np

from domain.memory.ports import MilvusStorePort, SqlStorePort

from .epa import EPAModule
from .residual_pyramid import ResidualPyramid


class ResultDeduplicator:
    """SVD + residual-based result deduplicator."""

    def __init__(self, sql: SqlStorePort, milvus: MilvusStorePort, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.sql = sql
        self.milvus = milvus
        self.dimension = int(cfg.get("dimension", 3072))
        self.max_results = int(cfg.get("maxResults", 20))
        self.topic_count = int(cfg.get("topicCount", 8))
        self.redundancy_threshold = float(cfg.get("redundancyThreshold", 0.85))

        self.epa = EPAModule(sql, milvus, {"dimension": self.dimension, "maxBasisDim": self.topic_count, "clusterCount": 16})
        self.epa.initialize()
        self.residual_calculator = ResidualPyramid(milvus, sql, {"dimension": self.dimension})

    def deduplicate(self, candidates: list[dict[str, Any]], query_vector: np.ndarray | list[float]) -> list[dict[str, Any]]:
        if not candidates:
            return []
        valid = [c for c in candidates if c.get("chunk_vector") is not None]
        if len(valid) <= 5:
            return candidates
        vectors = [np.asarray(c["chunk_vector"], dtype=np.float32) for c in valid]
        cluster_data = {"vectors": vectors, "weights": [1.0] * len(vectors), "labels": ["candidate"] * len(vectors)}
        svd = self.epa._compute_weighted_pca(cluster_data)
        topics = svd["U"]
        energies = svd["S"]

        total_energy = float(sum(energies)) if energies else 0.0
        significant = []
        cum = 0.0
        for i, t in enumerate(topics):
            significant.append(t)
            if i < len(energies):
                cum += float(energies[i])
            if total_energy > 0 and (cum / total_energy) > 0.95:
                break

        selected_indices: set[int] = set()
        selected: list[dict[str, Any]] = []
        q = self._normalize(np.asarray(query_vector, dtype=np.float32))
        best_idx = -1
        best_sim = -1.0
        for i, v in enumerate(vectors):
            sim = float(np.dot(self._normalize(v), q))
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        if best_idx == -1:
            return candidates
        selected_indices.add(best_idx)
        selected.append(valid[best_idx])
        current_basis = [vectors[best_idx]]

        max_rounds = min(self.max_results - 1, len(valid) - 1)
        for _ in range(max_rounds):
            max_score = -1.0
            next_idx = -1
            for i, v in enumerate(vectors):
                if i in selected_indices:
                    continue
                proj = self.residual_calculator._compute_orthogonal_projection(v, [{"vector": b} for b in current_basis])
                residual = proj["residual"]
                novelty_energy = float(np.dot(residual, residual))
                original_score = float(valid[i].get("score", 0.5))
                score = novelty_energy * (original_score + 0.5)
                if score > max_score:
                    max_score = score
                    next_idx = i
            if next_idx == -1 or max_score < 0.01:
                break
            selected_indices.add(next_idx)
            selected.append(valid[next_idx])
            current_basis.append(vectors[next_idx])
        return selected

    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(v))
        if norm < 1e-9:
            return v
        return v / norm


__all__ = ["ResultDeduplicator"]

