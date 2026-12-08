"""Pluggable Step-0 base partitioner dispatcher for FRAG-SED.

Supports:
  - `"2d_se"`: default sparse semantic+attribute graph + 2D Structural Entropy.
  - `"spherical_kmeans"`: deterministic over-fragmented unit-sphere k-means.
  - `"hdbscan"`: cosine-monotonic HDBSCAN with noise `-1` isolated into singletons.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from frag_sed.data import SocialDataset
from frag_sed.graph import build_message_graph
from frag_sed.structural_entropy import solve_2d_se

SUPPORTED_BASE_METHODS: Tuple[str, ...] = ("2d_se", "spherical_kmeans", "hdbscan")


def _contiguous_relabel(raw_labels: np.ndarray) -> np.ndarray:
    mapping = {}
    out = np.empty(len(raw_labels), dtype=np.int64)
    for i, val in enumerate(raw_labels.tolist()):
        iv = int(val)
        cid = mapping.get(iv)
        if cid is None:
            cid = len(mapping)
            mapping[iv] = cid
        out[i] = cid
    return out


def _normalize_rows(embeddings: np.ndarray) -> np.ndarray:
    emb = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return np.divide(emb, np.maximum(norms, 1e-12))


def build_base_partition(
    method: str,
    ds: SocialDataset,
    embeddings: np.ndarray,
    *,
    knn_k: int = 15,
    knn_sim_threshold: float = 0.50,
    attr_alpha: float = 0.5,
    refine_moves: bool = True,
    n_clusters: Optional[int] = None,
    min_cluster_size: int = 5,
    min_samples: Optional[int] = None,
    seed: int = 42,
) -> np.ndarray:
    """Construct an unsupervised Step-0 fragment partition using the requested method."""
    if method not in SUPPORTED_BASE_METHODS:
        raise ValueError(f"Unsupported base partition method={method!r}; expected one of {SUPPORTED_BASE_METHODS}")

    n = len(ds)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if n == 1:
        return np.zeros(1, dtype=np.int64)

    unit_emb = _normalize_rows(embeddings)

    if method == "2d_se":
        g = build_message_graph(
            ds,
            unit_emb,
            knn_k=knn_k,
            knn_sim_threshold=knn_sim_threshold,
            attr_alpha=attr_alpha,
            compute_non_entity_tfidf=False,
        )
        labels, _ = solve_2d_se(g.adj, refine_moves=refine_moves)
        return _contiguous_relabel(np.asarray(labels, dtype=np.int64))

    if method == "spherical_kmeans":
        from sklearn.cluster import KMeans

        if n_clusters is None:
            # Over-fragmentation prior scaling ~2.5*sqrt(N) without ground-truth K*.
            k_eff = max(2, min(n, int(round(2.5 * math.sqrt(n)))))
        else:
            k_eff = max(1, min(n, int(n_clusters)))
        if k_eff >= n:
            return np.arange(n, dtype=np.int64)
        km = KMeans(n_clusters=k_eff, n_init=10, random_state=int(seed))
        raw = km.fit_predict(unit_emb)
        return _contiguous_relabel(np.asarray(raw, dtype=np.int64))

    # method == "hdbscan"
    try:
        from sklearn.cluster import HDBSCAN
    except ImportError as exc:
        raise RuntimeError(
            "HDBSCAN base partitioner requires scikit-learn>=1.3 (sklearn.cluster.HDBSCAN)."
        ) from exc

    mcs = max(2, min(n, int(min_cluster_size)))
    ms = None if min_samples is None else max(1, min(n, int(min_samples)))
    hdb = HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric="euclidean")
    raw = np.asarray(hdb.fit_predict(unit_emb), dtype=np.int64)
    # Assign each noise point (-1) its own singleton cluster so unrelated outliers never merge.
    next_id = int(raw.max()) + 1 if np.any(raw >= 0) else 0
    for idx in range(n):
        if raw[idx] < 0:
            raw[idx] = next_id
            next_id += 1
    return _contiguous_relabel(raw)
