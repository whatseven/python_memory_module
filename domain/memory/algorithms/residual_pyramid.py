from __future__ import annotations

from typing import Any

import numpy as np

from domain.memory.ports import MilvusStorePort, SqlStorePort


class ResidualPyramid:
    """Residual pyramid algorithm."""

    def __init__(self, milvus: MilvusStorePort, sql: SqlStorePort, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.milvus = milvus
        self.sql = sql
        self.max_levels = int(cfg.get("maxLevels", 3))
        self.top_k = int(cfg.get("topK", 10))
        self.min_energy_ratio = float(cfg.get("minEnergyRatio", 0.1))
        self.dimension = int(cfg.get("dimension", 3072))

    def analyze(self, query_vector: np.ndarray | list[float]) -> dict[str, Any]:
        vec = np.asarray(query_vector, dtype=np.float32)
        original_energy = float(np.dot(vec, vec))
        if original_energy < 1e-12:
            return self._empty_result()

        pyramid: dict[str, Any] = {
            "levels": [],
            "totalExplainedEnergy": 0.0,
            "finalResidual": None,
            "features": {},
        }

        current_residual = vec.copy()
        for level in range(self.max_levels):
            tag_results = self.milvus.search_tags(current_residual.tolist(), self.top_k)
            if not tag_results:
                break
            tag_ids = [int(r["tag_id"]) for r in tag_results]
            tag_vectors = self.milvus.get_tag_vectors(tag_ids)
            tag_names = self.sql.get_tags_by_ids(tag_ids)
            raw_tags = []
            for tid in tag_ids:
                v = tag_vectors.get(tid)
                if v is None:
                    continue
                raw_tags.append({"id": tid, "name": tag_names.get(tid, ""), "vector": np.asarray(v, dtype=np.float32)})
            if not raw_tags:
                break

            projection_data = self._compute_orthogonal_projection(current_residual, raw_tags)
            projection = projection_data["projection"]
            residual = projection_data["residual"]
            basis_coeff = projection_data["basisCoefficients"]

            residual_energy = float(np.dot(residual, residual))
            current_energy = float(np.dot(current_residual, current_residual))
            energy_explained = max(0.0, current_energy - residual_energy) / max(original_energy, 1e-9)
            handshakes = self._compute_handshakes(current_residual, raw_tags)

            tag_infos = []
            for i, t in enumerate(raw_tags):
                score = 0.0
                for r in tag_results:
                    if int(r["tag_id"]) == t["id"]:
                        score = float(r["score"])
                        break
                tag_infos.append(
                    {
                        "id": t["id"],
                        "name": t["name"],
                        "similarity": score,
                        "contribution": float(basis_coeff[i]) if i < len(basis_coeff) else 0.0,
                        "handshakeMagnitude": float(handshakes["magnitudes"][i]) if i < len(handshakes["magnitudes"]) else 0.0,
                    }
                )

            level_data = {
                "level": level,
                "tags": tag_infos,
                "projectionMagnitude": float(np.linalg.norm(projection)),
                "residualMagnitude": float(np.linalg.norm(residual)),
                "residualEnergyRatio": residual_energy / max(original_energy, 1e-9),
                "energyExplained": energy_explained,
                "handshakeFeatures": self._analyze_handshakes(handshakes),
            }
            pyramid["levels"].append(level_data)
            pyramid["totalExplainedEnergy"] += energy_explained
            current_residual = residual

            if (residual_energy / original_energy) < self.min_energy_ratio:
                break

        pyramid["finalResidual"] = current_residual
        pyramid["features"] = self._extract_pyramid_features(pyramid)
        return pyramid

    def _compute_orthogonal_projection(self, vector: np.ndarray, tags: list[dict[str, Any]]) -> dict[str, Any]:
        basis: list[np.ndarray] = []
        n = len(tags)
        coeffs = np.zeros(n, dtype=np.float32)

        for i, t in enumerate(tags):
            v = np.asarray(t["vector"], dtype=np.float32).copy()
            for u in basis:
                v -= float(np.dot(v, u)) * u
            mag = float(np.linalg.norm(v))
            if mag > 1e-6:
                v = v / mag
                basis.append(v)
                coeffs[i] = abs(float(np.dot(vector, v)))

        projection = np.zeros_like(vector, dtype=np.float32)
        for u in basis:
            projection += float(np.dot(vector, u)) * u
        residual = vector - projection
        return {"projection": projection, "residual": residual, "basisCoefficients": coeffs}

    def _compute_handshakes(self, query: np.ndarray, tags: list[dict[str, Any]]) -> dict[str, Any]:
        magnitudes = []
        directions = []
        for t in tags:
            delta = query - np.asarray(t["vector"], dtype=np.float32)
            mag = float(np.linalg.norm(delta))
            magnitudes.append(mag)
            if mag > 1e-9:
                directions.append(delta / mag)
            else:
                directions.append(np.zeros_like(delta))
        return {"magnitudes": magnitudes, "directions": directions}

    def _analyze_handshakes(self, handshakes: dict[str, Any]) -> dict[str, float] | None:
        mags = handshakes["magnitudes"]
        dirs = handshakes["directions"]
        n = len(mags)
        if n == 0:
            return None

        avg_direction = np.mean(np.stack(dirs, axis=0), axis=0)
        direction_coherence = float(np.linalg.norm(avg_direction))

        pairwise_sum = 0.0
        pair_count = 0
        limit = min(n, 5)
        for i in range(limit):
            for j in range(i + 1, limit):
                pairwise_sum += abs(float(np.dot(dirs[i], dirs[j])))
                pair_count += 1
        avg_pair = pairwise_sum / pair_count if pair_count > 0 else 0.0
        noise = (1 - direction_coherence) * (1 - avg_pair)
        return {
            "directionCoherence": direction_coherence,
            "patternStrength": avg_pair,
            "noveltySignal": direction_coherence,
            "noiseSignal": noise,
        }

    def _extract_pyramid_features(self, pyramid: dict[str, Any]) -> dict[str, float]:
        levels = pyramid["levels"]
        if not levels:
            return {"depth": 0.0, "coverage": 0.0, "novelty": 1.0, "coherence": 0.0, "tagMemoActivation": 0.0}
        level0 = levels[0]
        handshake = level0.get("handshakeFeatures")
        coverage = min(1.0, float(pyramid["totalExplainedEnergy"]))
        coherence = float(handshake["patternStrength"]) if handshake else 0.0
        residual_ratio = 1.0 - coverage
        directional_novelty = float(handshake["noveltySignal"]) if handshake else 0.0
        novelty = residual_ratio * 0.7 + directional_novelty * 0.3
        noise = float(handshake["noiseSignal"]) if handshake else 0.0
        return {
            "depth": float(len(levels)),
            "coverage": coverage,
            "novelty": novelty,
            "coherence": coherence,
            "tagMemoActivation": coverage * coherence * (1 - noise),
            "expansionSignal": novelty,
        }

    def _empty_result(self) -> dict[str, Any]:
        return {
            "levels": [],
            "totalExplainedEnergy": 0.0,
            "finalResidual": np.zeros(self.dimension, dtype=np.float32),
            "features": {"depth": 0.0, "coverage": 0.0, "novelty": 1.0, "coherence": 0.0, "tagMemoActivation": 0.0},
        }


__all__ = ["ResidualPyramid"]

