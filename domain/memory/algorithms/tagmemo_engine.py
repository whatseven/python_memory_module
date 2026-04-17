from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from domain.memory.ports import MilvusStorePort, SqlStorePort

from .epa import EPAModule
from .residual_pyramid import ResidualPyramid


@dataclass
class TagMemoBoostResult:
    vector: np.ndarray
    info: dict[str, Any] | None


class TagMemoEngine:
    """TagMemo engine implementation."""

    def __init__(
        self, sql: SqlStorePort, milvus: MilvusStorePort, config: dict[str, Any], rag_params: dict[str, Any]
    ) -> None:
        self.sql = sql
        self.milvus = milvus
        self.config = config
        self.rag_params = rag_params
        self.dimension = int(config.get("dimension", 3072))

        self.epa: EPAModule | None = None
        self.residual_pyramid: ResidualPyramid | None = None
        self.tag_cooccurrence_matrix: dict[int, dict[int, float]] = {}
        self.tag_intrinsic_residuals: dict[int, float] = {}

        self._accumulated_tag_changes = 0
        self.last_energy_field: dict[int, float] | None = None

    def initialize(self) -> None:
        self.epa = EPAModule(
            self.sql,
            self.milvus,
            {
                "dimension": self.dimension,
                "clusterCount": 32,
                "maxBasisDim": 64,
                "strictOrthogonalization": True,
            },
        )
        self.epa.initialize()
        self.residual_pyramid = ResidualPyramid(self.milvus, self.sql, {"dimension": self.dimension})
        self.build_directed_cooccurrence_matrix()
        self.load_intrinsic_residuals()

    def update_rag_params(self, params: dict[str, Any]) -> None:
        self.rag_params = params

    def apply_tag_boost(
        self,
        vector: np.ndarray | list[float],
        base_tag_boost: float,
        core_tags: list[Any] | None = None,
        core_boost_factor: float = 1.33,
    ) -> TagMemoBoostResult:
        core_tags = core_tags or []
        original = np.asarray(vector, dtype=np.float32)
        dim = original.shape[0]
        self.last_energy_field = None

        if self.epa is None or self.residual_pyramid is None:
            return TagMemoBoostResult(vector=self._normalize(original), info=None)

        try:
            epa_result = self.epa.project(original)
            resonance = self.epa.detect_cross_domain_resonance(original)
            query_world = epa_result["dominantAxes"][0]["label"] if epa_result["dominantAxes"] else "Unknown"
            pyramid = self.residual_pyramid.analyze(original)
            features = pyramid["features"]
            cfg = self.rag_params.get("KnowledgeBaseManager", {})

            logic_depth = float(epa_result.get("logicDepth", 0.5))
            entropy_penalty = float(epa_result.get("entropy", 0.5))
            resonance_boost = math.log(1 + float(resonance.get("resonance", 0.0)))
            act_range = cfg.get("activationMultiplier", [0.5, 1.5])
            activation_multiplier = act_range[0] + features.get("tagMemoActivation", 0.0) * (act_range[1] - act_range[0])
            dynamic_boost_factor = (logic_depth * (1 + resonance_boost) / (1 + entropy_penalty * 0.5)) * activation_multiplier
            boost_range = cfg.get("dynamicBoostRange", [0.3, 2.0])
            effective_tag_boost = float(base_tag_boost) * max(boost_range[0], min(boost_range[1], dynamic_boost_factor))

            core_metric = (logic_depth * 0.5) + ((1 - float(features.get("coverage", 0.0))) * 0.5)
            core_range = cfg.get("coreBoostRange", [1.2, 1.4])
            dynamic_core_boost = core_range[0] + core_metric * (core_range[1] - core_range[0])

            core_tag_strings: list[str] = []
            hard_ghosts: list[dict[str, Any]] = []
            soft_ghosts: list[dict[str, Any]] = []
            for t in core_tags:
                if isinstance(t, str):
                    core_tag_strings.append(t.strip().lower())
                elif isinstance(t, dict) and "name" in t and "vector" in t:
                    if t.get("isCore"):
                        hard_ghosts.append(t)
                    else:
                        soft_ghosts.append(t)
            core_tag_set = set(core_tag_strings)

            all_tags: list[dict[str, Any]] = []
            seen_ids: set[int] = set()
            for level in pyramid.get("levels", []):
                for t in level.get("tags", []):
                    tid = int(t["id"])
                    if tid in seen_ids:
                        continue
                    name = str(t.get("name", ""))
                    is_core = name.lower() in core_tag_set
                    individual_rel = float(t.get("similarity", 0.5))
                    core_boost = dynamic_core_boost * (0.95 + individual_rel * 0.1) if is_core else 1.0

                    lang_penalty = 1.0
                    if bool(self.config.get("langConfidenceEnabled", True)):
                        is_tech_noise = (not any("\u4e00" <= ch <= "\u9fff" for ch in name)) and len(name) > 3
                        is_tech_world = query_world != "Unknown" and query_world.replace("_", "").replace("-", "").isalnum()
                        if is_tech_noise and not is_tech_world:
                            comp = cfg.get("languageCompensator", {})
                            base_pen = (
                                float(comp.get("penaltyUnknown", self.config.get("langPenaltyUnknown", 0.05)))
                                if query_world == "Unknown"
                                else float(comp.get("penaltyCrossDomain", self.config.get("langPenaltyCrossDomain", 0.1)))
                            )
                            is_social_world = any(
                                x in query_world.lower() for x in ["politics", "society", "history", "economics", "culture"]
                            )
                            lang_penalty = math.sqrt(base_pen) if is_social_world else base_pen

                    layer_decay = math.pow(0.7, int(level["level"]))
                    all_tags.append(
                        {
                            **t,
                            "adjustedWeight": float(t.get("contribution", 0.0)) * layer_decay * lang_penalty * core_boost,
                            "isCore": is_core,
                        }
                    )
                    seen_ids.add(tid)

            if all_tags and self.tag_cooccurrence_matrix:
                self._spike_propagation(all_tags, cfg)

            if core_tag_set:
                existing_name_set = {str(t.get("name", "")).lower() for t in all_tags if t.get("name")}
                missing = [ct for ct in core_tag_set if ct not in existing_name_set]
                if missing:
                    max_base_weight = max([float(t["adjustedWeight"]) / 1.33 for t in all_tags], default=1.0)
                    for tag in self.sql.list_tags():
                        name = str(tag["tag_name"])
                        tid = int(tag["tag_id"])
                        if name.lower() in missing and tid not in seen_ids:
                            all_tags.append(
                                {
                                    "id": tid,
                                    "name": name,
                                    "adjustedWeight": max_base_weight * dynamic_core_boost,
                                    "isCore": True,
                                    "isVirtual": True,
                                }
                            )
                            seen_ids.add(tid)

            ghost_id_counter = -1
            ghost_vector_map: dict[int, np.ndarray] = {}
            max_base_weight = max([float(t.get("adjustedWeight", 0.0)) / 1.33 for t in all_tags], default=1.0)
            for ghost, is_core in [(g, True) for g in hard_ghosts] + [(g, False) for g in soft_ghosts]:
                gid = ghost_id_counter
                ghost_id_counter -= 1
                all_tags.append(
                    {
                        "id": gid,
                        "name": str(ghost["name"]),
                        "adjustedWeight": max_base_weight * (dynamic_core_boost if is_core else 1.0),
                        "isCore": is_core,
                        "isVirtual": True,
                    }
                )
                ghost_vector_map[gid] = np.asarray(ghost["vector"], dtype=np.float32)

            if not all_tags:
                return TagMemoBoostResult(vector=self._normalize(original), info=None)

            db_tag_ids = [int(t["id"]) for t in all_tags if int(t["id"]) > 0]
            vectors_map = self.milvus.get_tag_vectors(db_tag_ids) if db_tag_ids else {}
            names_map = self.sql.get_tags_by_ids(db_tag_ids) if db_tag_ids else {}
            for gid, gvec in ghost_vector_map.items():
                vectors_map[gid] = gvec.tolist()
                names_map[gid] = next((str(t["name"]) for t in all_tags if int(t["id"]) == gid), f"ghost_{abs(gid)}")

            deduped_tags = self._semantic_deduplicate(all_tags, vectors_map, cfg)

            context_vec = np.zeros(dim, dtype=np.float32)
            total_weight = 0.0
            for t in deduped_tags:
                tid = int(t["id"])
                vec = vectors_map.get(tid)
                if vec is None:
                    continue
                arr = np.asarray(vec, dtype=np.float32)
                w = float(t.get("adjustedWeight", 0.0))
                context_vec += arr * w
                total_weight += w
            if total_weight <= 1e-9:
                return TagMemoBoostResult(vector=self._normalize(original), info=None)

            context_vec = context_vec / total_weight
            context_vec = self._normalize(context_vec)
            alpha = min(1.0, max(0.0, effective_tag_boost))
            fused = (1 - alpha) * original + alpha * context_vec
            fused = self._normalize(fused)

            max_weight = max((float(t.get("adjustedWeight", 0.0)) for t in deduped_tags), default=1.0)
            tech_threshold = float(cfg.get("techTagThreshold", 0.08))
            normal_threshold = float(cfg.get("normalTagThreshold", 0.015))
            matched_tags: list[str] = []
            core_matched: list[str] = []
            for t in deduped_tags:
                name = str(t.get("name", ""))
                if not name:
                    continue
                if t.get("isCore"):
                    core_matched.append(name)
                    matched_tags.append(name)
                    continue
                is_tech = (not any("\u4e00" <= ch <= "\u9fff" for ch in name)) and all(
                    c.isalnum() or c in "-_. " for c in name
                )
                ratio = float(t.get("adjustedWeight", 0.0)) / max(max_weight, 1e-9)
                if is_tech and ratio > tech_threshold:
                    matched_tags.append(name)
                elif (not is_tech) and ratio > normal_threshold:
                    matched_tags.append(name)

            return TagMemoBoostResult(
                vector=fused,
                info={
                    "coreTagsMatched": core_matched,
                    "matchedTags": matched_tags,
                    "boostFactor": effective_tag_boost,
                    "epa": {
                        "logicDepth": logic_depth,
                        "entropy": entropy_penalty,
                        "resonance": float(resonance.get("resonance", 0.0)),
                    },
                    "pyramid": {
                        "coverage": float(features.get("coverage", 0.0)),
                        "novelty": float(features.get("novelty", 1.0)),
                        "depth": float(features.get("depth", 0.0)),
                    },
                },
            )
        except Exception:
            return TagMemoBoostResult(vector=self._normalize(original), info=None)

    def get_epa_analysis(self, vector: np.ndarray | list[float]) -> dict[str, Any]:
        if self.epa is None or not self.epa.initialized:
            return {"logicDepth": 0.5, "resonance": 0.0, "entropy": 0.5, "dominantAxes": []}
        vec = np.asarray(vector, dtype=np.float32)
        proj = self.epa.project(vec)
        resonance = self.epa.detect_cross_domain_resonance(vec)
        return {
            "logicDepth": proj.get("logicDepth", 0.5),
            "entropy": proj.get("entropy", 0.5),
            "resonance": resonance.get("resonance", 0.0),
            "dominantAxes": proj.get("dominantAxes", []),
        }

    def geodesic_rerank(self, candidates: list[dict[str, Any]], options: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        options = options or {}
        energy_field = self.last_energy_field or {}
        if not candidates or not energy_field:
            return candidates
        alpha = float(options.get("alpha", 0.3))
        alpha = max(0.0, min(1.0, alpha))
        min_samples = int(options.get("minGeoSamples", 4))
        file_ids = [int(c["file_id"]) for c in candidates]
        file_tags = self.sql.get_file_tag_ids_map(file_ids)

        max_geo = 0.0
        rows = []
        for c in candidates:
            fid = int(c["file_id"])
            tset = file_tags.get(fid, set())
            total_energy = 0.0
            hit_count = 0
            for tid in tset:
                e = energy_field.get(tid)
                if e is not None:
                    total_energy += float(e)
                    hit_count += 1
            geo = total_energy / hit_count if hit_count >= min_samples and hit_count > 0 else 0.0
            max_geo = max(max_geo, geo)
            rows.append((c, geo, hit_count))
        if max_geo <= 0:
            return candidates

        reranked = []
        for c, geo, hit in rows:
            norm_geo = geo / max_geo
            knn = float(c.get("score", 0.0))
            final = (1 - alpha) * knn + alpha * norm_geo
            obj = dict(c)
            obj["score"] = final
            obj["original_knn_score"] = knn
            obj["geo_score"] = geo
            obj["normalized_geo"] = norm_geo
            obj["geo_hit_count"] = hit
            reranked.append(obj)
        reranked.sort(key=lambda x: x["score"], reverse=True)
        return reranked

    def build_directed_cooccurrence_matrix(self) -> None:
        matrix: dict[int, dict[int, float]] = {}
        phi_max = 0.9
        phi_min = 0.5
        rows = self.sql.get_file_tag_rows()
        grouped: dict[int, list[tuple[int, int]]] = {}
        for row in rows:
            grouped.setdefault(int(row["file_id"]), []).append((int(row["tag_id"]), int(row["rank"] or 0)))

        for _, tags in grouped.items():
            tags_sorted = sorted(tags, key=lambda x: x[1] if x[1] > 0 else 10_000)
            n = len(tags_sorted)
            if n < 2 or n > 100:
                continue
            for i in range(n):
                for j in range(i + 1, n):
                    t1, p1 = tags_sorted[i]
                    t2, p2 = tags_sorted[j]
                    pos1 = p1 if p1 > 0 else i + 1
                    pos2 = p2 if p2 > 0 else j + 1
                    phi1 = phi_max - (phi_max - phi_min) * (pos1 - 1) / max(1, n - 1)
                    phi2 = phi_max - (phi_max - phi_min) * (pos2 - 1) / max(1, n - 1)
                    w = phi1 * phi2
                    matrix.setdefault(t1, {})
                    matrix[t1][t2] = matrix[t1].get(t2, 0.0) + w
        self.tag_cooccurrence_matrix = matrix

    def load_intrinsic_residuals(self) -> None:
        raw = self.sql.get_intrinsic_residuals()
        out: dict[int, float] = {}
        for tid, val in raw.items():
            out[int(tid)] = max(0.5, min(2.0, float(val)))
        self.tag_intrinsic_residuals = out

    def schedule_matrix_rebuild(self, change_count: int = 1) -> None:
        if change_count <= 0:
            return
        self._accumulated_tag_changes += change_count
        total_tags = max(1, len(self.sql.list_tag_ids()))
        threshold = max(10, min(200, int(total_tags * 0.01)))
        if self._accumulated_tag_changes >= threshold:
            self.do_matrix_rebuild()

    def do_matrix_rebuild(self) -> None:
        self._accumulated_tag_changes = 0
        self.build_directed_cooccurrence_matrix()
        self.recompute_intrinsic_residuals()

    def recompute_intrinsic_residuals(self) -> None:
        now = int(time.time())
        rows: list[tuple[int, float, int, int]] = []
        for tid, neighbors in self.tag_cooccurrence_matrix.items():
            if not neighbors:
                continue
            vals = np.asarray(list(neighbors.values()), dtype=np.float32)
            mean = float(np.mean(vals))
            std = float(np.std(vals))
            residual_energy = max(0.5, min(2.0, 1.0 + std / max(mean, 1e-6)))
            rows.append((int(tid), residual_energy, int(len(neighbors)), now))
        self.sql.replace_intrinsic_residuals(rows)
        self.load_intrinsic_residuals()

    def _spike_propagation(self, all_tags: list[dict[str, Any]], cfg: dict[str, Any]) -> None:
        sr = cfg.get("spikeRouting", {})
        max_hops = int(sr.get("maxSafeHops", 4))
        base_momentum = float(sr.get("baseMomentum", 2.0))
        firing_threshold = float(sr.get("firingThreshold", 0.10))
        base_decay = float(sr.get("baseDecay", 0.25))
        wormhole_decay = float(sr.get("wormholeDecay", 0.70))
        tension_threshold = float(sr.get("tensionThreshold", 1.0))
        max_emergent_nodes = int(sr.get("maxEmergentNodes", 50))
        max_neighbors = int(sr.get("maxNeighborsPerNode", 20))

        active: dict[int, tuple[float, float]] = {}
        accumulated: dict[int, float] = {}
        for t in all_tags:
            tid = int(t["id"])
            e = float(t.get("adjustedWeight", 0.0))
            active[tid] = (e, base_momentum)
            accumulated[tid] = accumulated.get(tid, 0.0) + e

        for _ in range(max_hops):
            next_spikes: dict[int, tuple[float, float]] = {}
            propagated = False
            for node_id, (energy, momentum) in active.items():
                if energy < firing_threshold or momentum < 0:
                    continue
                synapses = self.tag_cooccurrence_matrix.get(node_id)
                if not synapses:
                    continue
                sorted_edges = sorted(synapses.items(), key=lambda x: x[1], reverse=True)[:max_neighbors]
                for neighbor_id, cooc_weight in sorted_edges:
                    neighbor_residual = self.tag_intrinsic_residuals.get(neighbor_id, 1.0)
                    tension = cooc_weight * neighbor_residual
                    is_wormhole = tension >= tension_threshold
                    decay = wormhole_decay if is_wormhole else base_decay
                    momentum_cost = 0.0 if is_wormhole else 1.0
                    injected = energy * cooc_weight * decay
                    if injected < 0.01:
                        continue
                    next_momentum = momentum - momentum_cost
                    if next_momentum < 0 and not is_wormhole:
                        continue
                    prev = next_spikes.get(neighbor_id)
                    if prev:
                        next_spikes[neighbor_id] = (prev[0] + injected, max(prev[1], next_momentum))
                    else:
                        next_spikes[neighbor_id] = (injected, next_momentum)
            for nid, (new_e, _) in next_spikes.items():
                accumulated[nid] = accumulated.get(nid, 0.0) + new_e
                if new_e > 0.01:
                    propagated = True
            if not propagated:
                break
            active = next_spikes

        self.last_energy_field = accumulated

        existing_map = {int(t["id"]): t for t in all_tags}
        emergent: list[dict[str, Any]] = []
        new_all_tags: list[dict[str, Any]] = []
        for tid, energy in accumulated.items():
            if tid in existing_map:
                obj = existing_map[tid]
                obj["adjustedWeight"] = max(float(obj.get("adjustedWeight", 0.0)), float(energy))
                new_all_tags.append(obj)
            else:
                emergent.append({"id": tid, "adjustedWeight": float(energy), "isPullback": True})
        emergent.sort(key=lambda x: x["adjustedWeight"], reverse=True)
        new_all_tags.extend(emergent[:max_emergent_nodes])
        all_tags.clear()
        all_tags.extend(new_all_tags)

    def _semantic_deduplicate(
        self, all_tags: list[dict[str, Any]], vectors_map: dict[int, Any], cfg: dict[str, Any]
    ) -> list[dict[str, Any]]:
        sorted_tags = sorted(all_tags, key=lambda x: float(x.get("adjustedWeight", 0.0)), reverse=True)
        deduped: list[dict[str, Any]] = []
        threshold = float(cfg.get("deduplicationThreshold", 0.88))
        for tag in sorted_tags:
            tid = int(tag["id"])
            vec = vectors_map.get(tid)
            if vec is None:
                continue
            arr = self._normalize(np.asarray(vec, dtype=np.float32))
            redundant = False
            for existing in deduped:
                evec_raw = vectors_map.get(int(existing["id"]))
                if evec_raw is None:
                    continue
                evec = self._normalize(np.asarray(evec_raw, dtype=np.float32))
                similarity = float(np.dot(arr, evec))
                if similarity > threshold:
                    redundant = True
                    existing["adjustedWeight"] = float(existing.get("adjustedWeight", 0.0)) + float(
                        tag.get("adjustedWeight", 0.0)
                    ) * 0.2
                    if tag.get("isCore"):
                        existing["isCore"] = True
                    break
            if not redundant:
                deduped.append(tag)
        return deduped

    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(v))
        if norm < 1e-9:
            return v
        return v / norm


__all__ = ["TagMemoEngine", "TagMemoBoostResult"]

