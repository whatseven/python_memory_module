from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from domain.memory.ports import MilvusStorePort, SqlStorePort


class EPAModule:
    """Embedding Projection Analysis module."""

    CACHE_KEY = "epa_basis_cache"

    def __init__(self, sql: SqlStorePort, milvus: MilvusStorePort, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.sql = sql
        self.milvus = milvus
        self.max_basis_dim = int(cfg.get("maxBasisDim", 64))
        self.min_variance_ratio = float(cfg.get("minVarianceRatio", 0.01))
        self.cluster_count = int(cfg.get("clusterCount", 32))
        self.dimension = int(cfg.get("dimension", 3072))
        self.strict_orthogonalization = bool(cfg.get("strictOrthogonalization", True))

        self.ortho_basis: list[np.ndarray] | None = None
        self.basis_mean: np.ndarray | None = None
        self.basis_labels: list[str] | None = None
        self.basis_energies: list[float] | None = None
        self.initialized = False

    def initialize(self) -> bool:
        if self._load_from_cache():
            self.initialized = True
            return True

        tag_rows = self.sql.list_tags()
        if len(tag_rows) < 8:
            return False
        tag_ids = [int(r["tag_id"]) for r in tag_rows]
        id_to_name = {int(r["tag_id"]): str(r["tag_name"]) for r in tag_rows}
        vectors_map = self.milvus.get_tag_vectors(tag_ids)

        tags = []
        for tid in tag_ids:
            vec = vectors_map.get(tid)
            if vec is None:
                continue
            arr = np.asarray(vec, dtype=np.float32)
            if arr.shape[0] != self.dimension:
                continue
            tags.append({"id": tid, "name": id_to_name[tid], "vector": arr})
        if len(tags) < 8:
            return False

        cluster_data = self._cluster_tags(tags, min(len(tags), self.cluster_count))
        svd_result = self._compute_weighted_pca(cluster_data)
        U = svd_result["U"]
        S = svd_result["S"]
        mean_vector = svd_result["meanVector"]
        labels = svd_result["labels"]
        K = self._select_basis_dimension(S)

        self.ortho_basis = U[:K]
        self.basis_energies = S[:K]
        self.basis_mean = mean_vector
        self.basis_labels = labels[:K]
        self._save_to_cache()
        self.initialized = True
        return True

    def project(self, vector: np.ndarray | list[float]) -> dict[str, Any]:
        if not self.initialized or not self.ortho_basis or self.basis_mean is None or not self.basis_labels:
            return self._empty_result()
        vec = np.asarray(vector, dtype=np.float32)
        centered = vec - self.basis_mean
        basis_matrix = np.stack(self.ortho_basis, axis=0)
        projections = basis_matrix @ centered
        energies = projections * projections
        total_energy = float(np.sum(energies))
        if total_energy < 1e-12:
            return self._empty_result()

        probabilities = energies / total_energy
        entropy = 0.0
        for p in probabilities:
            if p > 1e-9:
                entropy -= float(p) * math.log2(float(p))
        K = len(probabilities)
        normalized_entropy = entropy / math.log2(K) if K > 1 else 0.0

        dominant_axes = []
        for i, p in enumerate(probabilities):
            if float(p) > 0.05:
                dominant_axes.append(
                    {
                        "index": i,
                        "label": self.basis_labels[i],
                        "energy": float(p),
                        "projection": float(projections[i]),
                    }
                )
        dominant_axes.sort(key=lambda x: x["energy"], reverse=True)
        return {
            "projections": projections.astype(np.float32),
            "probabilities": probabilities.astype(np.float32),
            "entropy": float(normalized_entropy),
            "logicDepth": float(1.0 - normalized_entropy),
            "dominantAxes": dominant_axes,
        }

    def detect_cross_domain_resonance(self, vector: np.ndarray | list[float]) -> dict[str, Any]:
        projection = self.project(vector)
        dominant = projection["dominantAxes"]
        if len(dominant) < 2:
            return {"resonance": 0.0, "bridges": []}
        top_axis = dominant[0]
        bridges = []
        for sec in dominant[1:]:
            co_activation = math.sqrt(top_axis["energy"] * sec["energy"])
            if co_activation > 0.15:
                bridges.append(
                    {
                        "from": top_axis["label"],
                        "to": sec["label"],
                        "strength": co_activation,
                        "balance": min(top_axis["energy"], sec["energy"]) / max(top_axis["energy"], sec["energy"]),
                    }
                )
        resonance = sum(float(b["strength"]) for b in bridges)
        return {"resonance": float(resonance), "bridges": bridges}

    def _cluster_tags(self, tags: list[dict[str, Any]], k: int) -> dict[str, Any]:
        vectors = [t["vector"] for t in tags]
        n = len(vectors)
        if n <= k:
            return {"vectors": vectors, "labels": [t["name"] for t in tags], "weights": [1.0] * n}

        sample_indices = random.sample(range(n), k)
        centroids = [vectors[i].copy() for i in sample_indices]
        max_iter = 50
        tolerance = 1e-4
        cluster_sizes = [1.0] * k

        for _ in range(max_iter):
            clusters: list[list[np.ndarray]] = [[] for _ in range(k)]
            movement = 0.0
            for v in vectors:
                sims = [float(np.dot(v, c)) for c in centroids]
                best_idx = int(np.argmax(sims))
                clusters[best_idx].append(v)

            new_centroids: list[np.ndarray] = []
            for i, cvs in enumerate(clusters):
                if not cvs:
                    new_centroids.append(centroids[i])
                    continue
                c = np.mean(np.stack(cvs, axis=0), axis=0)
                mag = float(np.linalg.norm(c))
                if mag > 1e-9:
                    c = c / mag
                movement += float(np.sum((c - centroids[i]) ** 2))
                new_centroids.append(c.astype(np.float32))
                cluster_sizes[i] = float(len(cvs))
            centroids = new_centroids
            if movement < tolerance:
                break

        labels = []
        for c in centroids:
            sims = [float(np.dot(c, v)) for v in vectors]
            best_idx = int(np.argmax(sims))
            labels.append(tags[best_idx]["name"])
        return {"vectors": centroids, "labels": labels, "weights": cluster_sizes}

    def _compute_weighted_pca(self, cluster_data: dict[str, Any]) -> dict[str, Any]:
        vectors: list[np.ndarray] = cluster_data["vectors"]
        labels: list[str] = cluster_data["labels"]
        weights = np.asarray(cluster_data["weights"], dtype=np.float64)
        n = len(vectors)
        X = np.stack(vectors, axis=0).astype(np.float64)
        total_weight = float(np.sum(weights))
        mean_vector = (X * weights[:, None]).sum(axis=0) / max(total_weight, 1e-9)
        centered = (X - mean_vector) * np.sqrt(weights[:, None])
        gram = centered @ centered.T

        eigenvectors: list[np.ndarray] = []
        eigenvalues: list[float] = []
        gram_copy = gram.copy()
        max_basis = min(n, self.max_basis_dim)
        for _ in range(max_basis):
            vec, val = self._power_iteration(gram_copy, eigenvectors)
            if val < 1e-6:
                break
            eigenvectors.append(vec)
            eigenvalues.append(val)
            gram_copy = gram_copy - val * np.outer(vec, vec)

        U = []
        for ev in eigenvectors:
            basis = centered.T @ ev
            mag = np.linalg.norm(basis)
            if mag > 1e-9:
                basis = basis / mag
            U.append(basis.astype(np.float32))

        return {
            "U": U,
            "S": [float(v) for v in eigenvalues],
            "meanVector": mean_vector.astype(np.float32),
            "labels": labels,
        }

    def _power_iteration(self, matrix: np.ndarray, existing_basis: list[np.ndarray]) -> tuple[np.ndarray, float]:
        n = matrix.shape[0]
        v = np.random.uniform(-0.5, 0.5, size=n).astype(np.float64)
        norm = np.linalg.norm(v)
        if norm > 1e-9:
            v /= norm
        last_val = 0.0
        for _ in range(100):
            w = matrix @ v
            if self.strict_orthogonalization and existing_basis:
                for prev in existing_basis:
                    w -= float(np.dot(w, prev)) * prev
            val = float(np.dot(v, w))
            mag = float(np.linalg.norm(w))
            if mag < 1e-9:
                break
            v = w / mag
            if abs(val - last_val) < 1e-6:
                last_val = val
                break
            last_val = val
        return v.astype(np.float64), float(last_val)

    def _select_basis_dimension(self, S: list[float]) -> int:
        if not S:
            return 0
        total = sum(S)
        if total < 1e-9:
            return min(len(S), 8)
        cum = 0.0
        for i, s in enumerate(S):
            cum += s
            if cum / total > 0.95:
                return max(i + 1, 8)
        return len(S)

    def _save_to_cache(self) -> None:
        if self.ortho_basis is None or self.basis_mean is None or self.basis_energies is None or self.basis_labels is None:
            return
        data = {
            "basis": [b.tolist() for b in self.ortho_basis],
            "mean": self.basis_mean.tolist(),
            "energies": self.basis_energies,
            "labels": self.basis_labels,
        }
        self.sql.set_json_kv(self.CACHE_KEY, data)

    def _load_from_cache(self) -> bool:
        data = self.sql.get_json_kv(self.CACHE_KEY)
        if not data:
            return False
        basis = data.get("basis")
        mean = data.get("mean")
        energies = data.get("energies")
        labels = data.get("labels")
        if not isinstance(basis, list) or not isinstance(mean, list) or not isinstance(energies, list) or not isinstance(labels, list):
            return False
        self.ortho_basis = [np.asarray(b, dtype=np.float32) for b in basis]
        self.basis_mean = np.asarray(mean, dtype=np.float32)
        self.basis_energies = [float(x) for x in energies]
        self.basis_labels = [str(x) for x in labels]
        return True

    @staticmethod
    def _empty_result() -> dict[str, Any]:
        return {"projections": None, "probabilities": None, "entropy": 1.0, "logicDepth": 0.0, "dominantAxes": []}


__all__ = ["EPAModule"]

