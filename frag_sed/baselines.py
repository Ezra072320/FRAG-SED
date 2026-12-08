"""Internal verification baselines and Dev-set threshold calibrator for FRAG-SED.

Provides:
  - `CosineThresholdClient` + `make_cosine_prompt_builder`: zero-model prototype
    cosine threshold merger/splitter under the unified Step-0/1/2 pipeline.
  - `OracleDecisionClient` + `make_oracle_prompt_builder`: non-deployable
    ground-truth majority-label upper bound under the exact same pipeline & budget.
  - `calibrate_prob_thresholds_on_dev`: automatic Dev-block threshold calibration
    supporting the aligned primary `(AMI + NMI + ARI) / 3` objective.
"""

from __future__ import annotations

from collections import Counter
import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from frag_sed.data import SocialDataset
from frag_sed.summary import ClusterSummary

DEV_OBJECTIVES: Tuple[str, ...] = ("ami_nmi_ari", "legacy_5metric")


def _majority_label(labels: np.ndarray, members: Sequence[int]) -> int:
    counts = Counter(int(labels[int(idx)]) for idx in members)
    max_cnt = max(counts.values())
    winners = [lbl for lbl, cnt in counts.items() if cnt == max_cnt]
    return int(min(winners))


def _ensure_unit(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-12 else v


def make_cosine_prompt_builder(
    embeddings: Optional[np.ndarray] = None,
) -> Callable[[str, str, ClusterSummary, Sequence[ClusterSummary], SocialDataset], Tuple[str, str]]:
    """Build a prompt callback encoding exact fragment prototype cosine similarities."""

    def _proto(summ: ClusterSummary) -> np.ndarray:
        if embeddings is not None and summ.members:
            return _ensure_unit(embeddings[np.asarray(summ.members, dtype=np.int64)].mean(axis=0))
        return _ensure_unit(summ.prototype)

    def _builder(
        request_id: str,
        query_type: str,
        anchor_summ: ClusterSummary,
        cand_summs: Sequence[ClusterSummary],
        ds: SocialDataset,
    ) -> Tuple[str, str]:
        _ = (request_id, query_type, ds)
        a_proto = _proto(anchor_summ)
        sims = {
            str(idx): round(float(np.dot(a_proto, _proto(cs))), 6)
            for idx, cs in enumerate(cand_summs, start=1)
        }
        payload = {"kind": "cosine_baseline", "sims": sims}
        return "cosine_threshold_internal_baseline", json.dumps(payload, separators=(",", ":"))

    return _builder


class CosineThresholdClient:
    """Zero-model prototype cosine threshold decision client (`0` verification tokens)."""

    def __init__(
        self,
        match_threshold: float = 0.70,
        split_threshold: Optional[float] = None,
        simulated_tokens_per_call: int = 0,
    ) -> None:
        self.match_threshold = float(match_threshold)
        self.split_threshold: Optional[float] = float(split_threshold) if split_threshold is not None else None
        self.simulated_tokens_per_call = max(0, int(simulated_tokens_per_call))
        self.model = f"cosine_threshold::{self.match_threshold:.2f}"
        self.sim_samples: List[float] = []

    def call_json(
        self,
        request_id: str,
        block_id: int,
        strategy: str,
        query_type: str,
        sys_msg: str,
        user_msg: str,
        bucket: Optional[Any] = None,
        est_completion_tokens: int = 90,
        **_: Any,
    ) -> Optional[Tuple[Dict[str, Any], int, int, float, str]]:
        _ = (request_id, block_id, strategy, sys_msg, est_completion_tokens)
        payload = json.loads(user_msg)
        if payload.get("kind") != "cosine_baseline" or "sims" not in payload:
            raise ValueError("CosineThresholdClient requires `make_cosine_prompt_builder()` payloads.")
        eff_thr = (
            self.split_threshold
            if (query_type == "frag_split" and self.split_threshold is not None)
            else self.match_threshold
        )
        sims: Dict[str, float] = {str(k): float(v) for k, v in payload["sims"].items()}
        matched_ids: List[int] = []
        for idx_str, sim in sorted(sims.items(), key=lambda kv: int(kv[0])):
            self.sim_samples.append(sim)
            if sim >= eff_thr:
                matched_ids.append(int(idx_str))

        pt = self.simulated_tokens_per_call
        ct = 0
        if bucket is not None:
            bucket.record_spend(pt, ct)
        return {"matches": matched_ids, "sims": sims}, pt, ct, 0.0, "OK"


def make_oracle_prompt_builder() -> Callable[
    [str, str, ClusterSummary, Sequence[ClusterSummary], SocialDataset], Tuple[str, str]
]:
    """Build a non-deployable ground-truth majority-label payload for upper-bound auditing."""

    def _builder(
        request_id: str,
        query_type: str,
        anchor_summ: ClusterSummary,
        cand_summs: Sequence[ClusterSummary],
        ds: SocialDataset,
    ) -> Tuple[str, str]:
        _ = (request_id, query_type)
        labels = np.asarray(ds.labels, dtype=np.int64)
        anchor_lbl = _majority_label(labels, anchor_summ.members)
        cand_lbls = {
            str(idx): _majority_label(labels, cs.members)
            for idx, cs in enumerate(cand_summs, start=1)
        }
        payload = {
            "kind": "oracle_baseline",
            "is_deployable": False,
            "anchor_label": anchor_lbl,
            "cand_labels": cand_lbls,
        }
        return "oracle_non_deployable_upper_bound", json.dumps(payload, separators=(",", ":"))

    return _builder


class OracleDecisionClient:
    """Non-deployable gold majority-label decision oracle (`is_deployable=False`)."""

    is_deployable: bool = False

    def __init__(self, simulated_tokens_per_call: int = 0) -> None:
        self.simulated_tokens_per_call = max(0, int(simulated_tokens_per_call))
        self.model = "oracle_gold_majority::non_deployable"

    def call_json(
        self,
        request_id: str,
        block_id: int,
        strategy: str,
        query_type: str,
        sys_msg: str,
        user_msg: str,
        bucket: Optional[Any] = None,
        est_completion_tokens: int = 90,
        **_: Any,
    ) -> Optional[Tuple[Dict[str, Any], int, int, float, str]]:
        _ = (request_id, block_id, strategy, query_type, sys_msg, est_completion_tokens)
        payload = json.loads(user_msg)
        if payload.get("kind") != "oracle_baseline" or "anchor_label" not in payload:
            raise ValueError("OracleDecisionClient requires `make_oracle_prompt_builder()` payloads.")
        anchor_lbl = int(payload["anchor_label"])
        cand_lbls = {str(k): int(v) for k, v in payload["cand_labels"].items()}
        matched_ids = [
            int(idx_str)
            for idx_str, lbl in sorted(cand_lbls.items(), key=lambda kv: int(kv[0]))
            if lbl == anchor_lbl
        ]
        pt = self.simulated_tokens_per_call
        ct = 0
        if bucket is not None:
            bucket.record_spend(pt, ct)
        return {"matches": matched_ids, "is_deployable": False}, pt, ct, 0.0, "OK"


def score_dev_metrics(metrics: Dict[str, float], dev_objective: str = "ami_nmi_ari") -> float:
    """Compute scalar Dev selection score from block-averaged metrics."""
    if dev_objective not in DEV_OBJECTIVES:
        raise ValueError(f"Unsupported dev_objective={dev_objective!r}; expected one of {DEV_OBJECTIVES}")
    ami = float(metrics["ami"])
    nmi = float(metrics["nmi"])
    ari = float(metrics["ari"])
    if dev_objective == "ami_nmi_ari":
        return (ami + nmi + ari) / 3.0
    mic = float(metrics.get("micro_b3", metrics.get("micro_b3_f1", 0.0)))
    mac = float(metrics.get("macro_b3", metrics.get("macro_b3_f1", 0.0)))
    return (ami + nmi + ari + mic + mac) / 5.0


def calibrate_prob_thresholds_on_dev(
    eval_fn: Callable[[float], Dict[str, float]],
    threshold_grid: Sequence[float],
    *,
    dev_objective: str = "ami_nmi_ari",
) -> Dict[str, Any]:
    """Select optimal probability threshold strictly by Dev performance."""
    if not threshold_grid:
        raise ValueError("threshold_grid must not be empty")
    if dev_objective not in DEV_OBJECTIVES:
        raise ValueError(f"Unsupported dev_objective={dev_objective!r}; expected one of {DEV_OBJECTIVES}")

    curve: List[Dict[str, Any]] = []
    best_thr: Optional[float] = None
    best_score = -float("inf")
    best_metrics: Dict[str, float] = {}

    for raw_thr in threshold_grid:
        thr = float(raw_thr)
        metrics = dict(eval_fn(thr))
        score = score_dev_metrics(metrics, dev_objective=dev_objective)
        entry = {"threshold": thr, "dev_score": round(score, 4), "metrics": metrics}
        curve.append(entry)
        if score > best_score + 1e-12 or (abs(score - best_score) <= 1e-12 and (best_thr is None or thr < best_thr)):
            best_score = score
            best_thr = thr
            best_metrics = metrics

    assert best_thr is not None
    return {
        "best_threshold": float(best_thr),
        "best_score": round(float(best_score), 4),
        "best_metrics": best_metrics,
        "dev_objective": dev_objective,
        "curve": curve,
    }
