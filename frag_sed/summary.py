"""Compact fragment summary representation and cluster-level TF-IDF utilities."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

import numpy as np

from frag_sed.data import SocialDataset


@dataclass
class ClusterSummary:
    cluster_id: int
    members: List[int]
    size: int
    prototype: np.ndarray            # L2-normalized centroid
    medoids: List[int]               # Representative posts closest to centroid
    top_keywords: List[str]          # Up to max_keywords entities/hashtags/lemmas
    mean_timestamp: float


def _compute_cluster_idf(
    ds: SocialDataset,
    comm_to_members: Dict[int, List[int]],
) -> Dict[str, float]:
    """Compute fragment-level IDF across all fragments in a block so generic words do not drown discriminative cues."""
    n_clusters = max(1, len(comm_to_members))
    cluster_df: Dict[str, int] = defaultdict(int)
    for members in comm_to_members.values():
        seen_terms: Set[str] = set()
        for m in members:
            for e in ds.entities[m]:
                seen_terms.add(e)
            for h in ds.hashtags[m]:
                seen_terms.add(f"#{h}")
            for tok in ds.tokens_lemma[m]:
                if len(tok) >= 3:
                    seen_terms.add(tok)
        for t in seen_terms:
            cluster_df[t] += 1
    return {
        t: math.log((1.0 + n_clusters) / (1.0 + df)) + 1.0
        for t, df in cluster_df.items()
    }


def _summarize_members(
    cid: int,
    members: List[int],
    ds: SocialDataset,
    embeddings: np.ndarray,
    term_idf: Optional[Dict[str, float]] = None,
    max_medoids: int = 2,
    max_keywords: int = 5,
    text_override: Optional[Dict[int, str]] = None,
) -> ClusterSummary:
    """Build or refresh a ClusterSummary from a member index list using fragment-level TF-IDF keywords."""
    idx = np.asarray(members, dtype=np.int64)
    sub_emb = embeddings[idx]
    proto = sub_emb.mean(axis=0)
    norm = float(np.linalg.norm(proto))
    if norm > 1e-12:
        proto = proto / norm

    eff_max_medoids = max(0, int(max_medoids))
    eff_max_keywords = max(0, int(max_keywords))

    sims = sub_emb @ proto
    ranked_local = np.argsort(-sims)
    medoids: List[int] = []
    if eff_max_medoids > 0:
        seen_texts: Set[str] = set()
        for k in ranked_local:
            mi = int(idx[int(k)])
            raw_txt = text_override.get(mi, ds.texts[mi]) if text_override is not None else ds.texts[mi]
            norm_txt = " ".join(raw_txt.strip().lower().split())
            if norm_txt in seen_texts:
                continue
            seen_texts.add(norm_txt)
            medoids.append(mi)
            if len(medoids) >= eff_max_medoids:
                break
        if not medoids and len(ranked_local) > 0:
            medoids = [int(idx[int(ranked_local[0])])]

    top_kw: List[str] = []
    if eff_max_keywords > 0:
        kw_counts: Dict[str, int] = defaultdict(int)
        for m in members:
            for e in ds.entities[m]:
                kw_counts[e] += 2
            for h in ds.hashtags[m]:
                kw_counts[f"#{h}"] += 2
            for tok in ds.tokens_lemma[m]:
                if len(tok) >= 3:
                    kw_counts[tok] += 1

        if term_idf is not None:
            scored_kw = sorted(
                kw_counts.items(),
                key=lambda kv: (-(1.0 + math.log(max(1, kv[1]))) * term_idf.get(kv[0], 1.0), -kv[1], kv[0]),
            )
        else:
            scored_kw = sorted(kw_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        top_kw = [k for k, _ in scored_kw[:eff_max_keywords]]

    ts_vals = ds.timestamps[idx]
    valid_ts = ts_vals[~np.isnan(ts_vals)]
    mean_ts = float(np.mean(valid_ts)) if len(valid_ts) > 0 else float("nan")

    return ClusterSummary(
        cluster_id=cid,
        members=list(members),
        size=len(members),
        prototype=proto.astype(np.float32),
        medoids=medoids,
        top_keywords=top_kw,
        mean_timestamp=mean_ts,
    )


def build_cluster_summaries(
    ds: SocialDataset,
    embeddings: np.ndarray,
    labels: np.ndarray,
    max_medoids: int = 2,
    max_keywords: int = 5,
) -> Dict[int, ClusterSummary]:
    """Summarize each fragment by normalized prototype, representative medoids, and IDF-weighted keywords."""
    comm_to_members: Dict[int, List[int]] = defaultdict(list)
    for i, c in enumerate(np.asarray(labels).tolist()):
        comm_to_members[int(c)].append(i)

    term_idf = _compute_cluster_idf(ds, comm_to_members)
    summaries: Dict[int, ClusterSummary] = {}
    for cid, members in comm_to_members.items():
        summaries[cid] = _summarize_members(
            cid,
            members,
            ds,
            embeddings,
            term_idf=term_idf,
            max_medoids=max_medoids,
            max_keywords=max_keywords,
        )
    return summaries
