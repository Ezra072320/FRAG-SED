"""Matched-budget post-pair active constraint clustering baseline for FRAG-SED.

Implements a boundary-prioritized pairwise LLM / reranker verifier operating at the
individual post-pair level `(u, v)` rather than FRAG-SED's fragment level `(C_a, C_c)`:
  1. Constructs the identical Step-0 sparse semantic+attribute graph `G` (`build_message_graph`).
  2. Prioritizes candidate semantic k-NN post pairs `(u, v)` with `cos(u, v) >= tau_lo`:
       - Tier 1 (False-Split boundary): `labels_init[u] != labels_init[v]`, descending similarity;
       - Tier 2 (Weak intra-cluster bridge): `labels_init[u] == labels_init[v]`, ascending similarity.
  3. Queries `client.call_json(...)` per pair within the exact block token budget `total_budget`,
     applying positive verdicts as reinforced must-link edge weights and negative verdicts as
     cannot-link edge deletions before re-solving `solve_2d_se(...)`.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from frag_sed.data import SocialDataset
from frag_sed.graph import _ensure_l2_normalized, build_message_graph
from frag_sed.llm_client import build_frag_select_prompt
from frag_sed.structural_entropy import solve_2d_se
from frag_sed.summary import ClusterSummary

PromptBuilderFn = Callable[
    [str, str, ClusterSummary, Sequence[ClusterSummary], SocialDataset],
    Tuple[str, str],
]


def _contiguous_relabel(labels: np.ndarray) -> np.ndarray:
    mapping: Dict[int, int] = {}
    out = np.empty(len(labels), dtype=np.int64)
    for i, val in enumerate(labels.tolist()):
        iv = int(val)
        cid = mapping.get(iv)
        if cid is None:
            cid = len(mapping)
            mapping[iv] = cid
        out[i] = cid
    return out


def _single_post_summary(idx: int, unit_emb: np.ndarray, ts: np.ndarray) -> ClusterSummary:
    t_val = float(ts[idx]) if idx < len(ts) and not np.isnan(ts[idx]) else float("nan")
    return ClusterSummary(
        cluster_id=int(idx),
        members=[int(idx)],
        size=1,
        prototype=unit_emb[idx],
        medoids=[int(idx)],
        top_keywords=[],
        mean_timestamp=t_val,
    )


def run_post_pair_active_baseline(
    block_id: int,
    ds: SocialDataset,
    embeddings: np.ndarray,
    labels_init: np.ndarray,
    client: Any,
    *,
    total_budget: Optional[int],
    tau_lo: float = 0.50,
    knn_k: int = 15,
    knn_sim_threshold: float = 0.50,
    attr_alpha: float = 0.50,
    must_link_weight: float = 5.0,
    strategy_tag: str = "post_pair_active",
    prompt_builder: Optional[PromptBuilderFn] = None,
    max_queries: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run boundary-prioritized post-pair verification under a matched token budget."""
    t0 = time.perf_counter()
    n = len(ds)
    lbl0 = np.asarray(labels_init, dtype=np.int64)
    shown_mask = np.zeros(n, dtype=bool)
    eff_budget: Optional[int] = None if total_budget is None else max(0, int(total_budget))

    if n <= 1 or eff_budget == 0:
        return _contiguous_relabel(lbl0), shown_mask, {
            "total_calls": 0,
            "must_links": 0,
            "cannot_links": 0,
            "parse_errors": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "shown_posts": 0,
            "shown_pct": 0.0,
            "stopped_by_budget": False,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    unit_emb = _ensure_l2_normalized(embeddings)
    g = build_message_graph(
        ds,
        unit_emb,
        knn_k=knn_k,
        knn_sim_threshold=knn_sim_threshold,
        attr_alpha=attr_alpha,
        compute_non_entity_tfidf=False,
    )

    coo = g.sem_adj.tocoo()
    cross_pairs: List[Tuple[float, int, int]] = []
    intra_pairs: List[Tuple[float, int, int]] = []
    for u_raw, v_raw in zip(coo.row.tolist(), coo.col.tolist()):
        if u_raw >= v_raw:
            continue
        u, v = int(u_raw), int(v_raw)
        sim = float(np.dot(unit_emb[u], unit_emb[v]))
        if sim < float(tau_lo):
            continue
        if lbl0[u] != lbl0[v]:
            cross_pairs.append((sim, u, v))
        else:
            intra_pairs.append((sim, u, v))

    # Tier 1: likely false-split boundary pairs (highest cosine across different clusters);
    # Tier 2: weak intra-cluster bridges (lowest cosine inside the same initial cluster).
    cross_pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    intra_pairs.sort(key=lambda x: (x[0], x[1], x[2]))
    candidates: List[Tuple[float, int, int]] = cross_pairs + intra_pairs

    adj_lil = g.adj.tolil()
    rem: Optional[int] = eff_budget
    queries = 0
    must_links = 0
    cannot_links = 0
    parse_errors = 0
    pt_total = 0
    ct_total = 0
    stopped_by_budget = False
    ts = np.asarray(ds.timestamps, dtype=np.float64)

    for _sim, u, v in candidates:
        if rem is not None and rem <= 0:
            stopped_by_budget = True
            break
        if max_queries is not None and queries >= int(max_queries):
            break

        queries += 1
        req_id = f"{strategy_tag}_b{int(block_id):02d}_q{queries:05d}_{u}_{v}"
        summ_u = _single_post_summary(u, unit_emb, ts)
        summ_v = _single_post_summary(v, unit_emb, ts)
        if prompt_builder is not None:
            sys_msg, user_msg = prompt_builder(req_id, "post_pair", summ_u, [summ_v], ds)
        else:
            sys_msg, user_msg = build_frag_select_prompt(
                summ_u, [summ_v], ds, max_medoids=1, max_keywords=0
            )

        res = client.call_json(
            request_id=req_id,
            block_id=int(block_id),
            strategy=strategy_tag,
            query_type="post_pair",
            sys_msg=sys_msg,
            user_msg=user_msg,
            bucket=None,
        )
        shown_mask[u] = True
        shown_mask[v] = True
        if res is None:
            parse_errors += 1
            continue
        parsed, pt, ct, _lat, status = res
        pt_total += int(pt)
        ct_total += int(ct)
        if rem is not None:
            rem -= int(pt) + int(ct)

        if not isinstance(parsed, dict) or "matches" not in parsed or not status.startswith(("OK", "CACHED_REPLAY")):
            parse_errors += 1
        else:
            raw_m = parsed.get("matches", [])
            if 1 in raw_m:
                cur_w = float(adj_lil[u, v])
                new_w = max(cur_w, float(must_link_weight))
                adj_lil[u, v] = new_w
                adj_lil[v, u] = new_w
                must_links += 1
            else:
                adj_lil[u, v] = 0.0
                adj_lil[v, u] = 0.0
                cannot_links += 1

        if rem is not None and rem <= 0:
            stopped_by_budget = True
            break

    adj_csr = adj_lil.tocsr()
    adj_csr.setdiag(0.0)
    adj_csr.eliminate_zeros()
    final_labels, _ = solve_2d_se(adj_csr, refine_moves=True)
    shown_posts = int(np.sum(shown_mask))

    return _contiguous_relabel(final_labels), shown_mask, {
        "total_calls": int(queries),
        "must_links": int(must_links),
        "cannot_links": int(cannot_links),
        "parse_errors": int(parse_errors),
        "prompt_tokens": int(pt_total),
        "completion_tokens": int(ct_total),
        "total_tokens": int(pt_total + ct_total),
        "shown_posts": shown_posts,
        "shown_pct": round(100.0 * shown_posts / max(1, n), 2),
        "stopped_by_budget": bool(stopped_by_budget),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def run_post_pair_cluster_dsu_baseline(
    block_id: int,
    ds: SocialDataset,
    embeddings: np.ndarray,
    labels_init: np.ndarray,
    client: Any,
    *,
    total_budget: Optional[int],
    tau_lo: float = 0.50,
    knn_k: int = 15,
    knn_sim_threshold: float = 0.50,
    attr_alpha: float = 0.50,
    cluster_cannot_link: bool = True,
    strategy_tag: str = "post_pair_dsu",
    prompt_builder: Optional[PromptBuilderFn] = None,
    max_queries: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run post-pair evidence verification paired with cluster-level DSU merging.

    Separates evidence granularity (individual post pair `(u, v)`) from merge action
    granularity (`CleanConstraintDSU` union of the parent Step-0 fragments).
    """
    from frag_sed.algorithm import CleanConstraintDSU

    t0 = time.perf_counter()
    n = len(ds)
    lbl0 = np.asarray(labels_init, dtype=np.int64)
    shown_mask = np.zeros(n, dtype=bool)
    eff_budget: Optional[int] = None if total_budget is None else max(0, int(total_budget))

    if n <= 1 or eff_budget == 0:
        return _contiguous_relabel(lbl0), shown_mask, {
            "total_calls": 0,
            "must_links": 0,
            "cannot_links": 0,
            "merge_ops": 0,
            "blocked_by_cl": 0,
            "parse_errors": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "shown_posts": 0,
            "shown_pct": 0.0,
            "stopped_by_budget": False,
            "cluster_cannot_link": bool(cluster_cannot_link),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    unit_emb = _ensure_l2_normalized(embeddings)
    g = build_message_graph(
        ds,
        unit_emb,
        knn_k=knn_k,
        knn_sim_threshold=knn_sim_threshold,
        attr_alpha=attr_alpha,
        compute_non_entity_tfidf=False,
    )

    _, inv0 = np.unique(lbl0, return_inverse=True)
    frag_to_members: Dict[int, List[int]] = {}
    post_to_fid: List[int] = [int(f) for f in inv0.tolist()]
    for idx, fid in enumerate(post_to_fid):
        frag_to_members.setdefault(fid, []).append(idx)

    coo = g.sem_adj.tocoo()
    cross_pairs: List[Tuple[float, int, int]] = []
    for u_raw, v_raw in zip(coo.row.tolist(), coo.col.tolist()):
        if u_raw >= v_raw:
            continue
        u, v = int(u_raw), int(v_raw)
        if post_to_fid[u] == post_to_fid[v]:
            continue
        sim = float(np.dot(unit_emb[u], unit_emb[v]))
        if sim < float(tau_lo):
            continue
        cross_pairs.append((sim, u, v))
    cross_pairs.sort(key=lambda x: (-x[0], x[1], x[2]))

    dsu = CleanConstraintDSU(frag_to_members, unit_emb)
    queried_post_pairs: set[Tuple[int, int]] = set()
    rem: Optional[int] = eff_budget
    queries = 0
    must_links = 0
    cannot_links = 0
    merge_ops = 0
    parse_errors = 0
    pt_total = 0
    ct_total = 0
    stopped_by_budget = False
    ts = np.asarray(ds.timestamps, dtype=np.float64)

    for _sim, u, v in cross_pairs:
        if rem is not None and rem <= 0:
            stopped_by_budget = True
            break
        if max_queries is not None and queries >= int(max_queries):
            break

        pk = (u, v) if u < v else (v, u)
        if pk in queried_post_pairs:
            continue
        ra = dsu.find(post_to_fid[u])
        rb = dsu.find(post_to_fid[v])
        if ra == rb or not dsu.can_merge(ra, rb):
            if ra != rb:
                dsu.blocked_by_cl += 1
            continue
        if cluster_cannot_link and rb in dsu.N_Q[ra]:
            continue

        queries += 1
        req_id = f"{strategy_tag}_b{int(block_id):02d}_q{queries:05d}_{u}_{v}"
        summ_u = _single_post_summary(u, unit_emb, ts)
        summ_v = _single_post_summary(v, unit_emb, ts)
        if prompt_builder is not None:
            sys_msg, user_msg = prompt_builder(req_id, "post_pair", summ_u, [summ_v], ds)
        else:
            sys_msg, user_msg = build_frag_select_prompt(
                summ_u, [summ_v], ds, max_medoids=1, max_keywords=0
            )

        res = client.call_json(
            request_id=req_id,
            block_id=int(block_id),
            strategy=strategy_tag,
            query_type="post_pair",
            sys_msg=sys_msg,
            user_msg=user_msg,
            bucket=None,
        )
        shown_mask[u] = True
        shown_mask[v] = True
        queried_post_pairs.add(pk)
        if res is None:
            parse_errors += 1
            continue
        parsed, pt, ct, _lat, status = res
        pt_total += int(pt)
        ct_total += int(ct)
        if rem is not None:
            rem -= int(pt) + int(ct)

        if not isinstance(parsed, dict) or "matches" not in parsed or not status.startswith(("OK", "CACHED_REPLAY")):
            parse_errors += 1
        else:
            raw_m = parsed.get("matches", [])
            if 1 in raw_m:
                must_links += 1
                ra2 = dsu.find(post_to_fid[u])
                rb2 = dsu.find(post_to_fid[v])
                if ra2 != rb2 and dsu.can_merge(ra2, rb2):
                    r_new = dsu.union(ra2, rb2)
                    if r_new is not None:
                        merge_ops += 1
            else:
                cannot_links += 1
                if cluster_cannot_link:
                    dsu.add_cannot_link(ra, rb)
                    dsu.add_queried(ra, rb)

        if rem is not None and rem <= 0:
            stopped_by_budget = True
            break

    raw_out = np.empty(n, dtype=np.int64)
    for r in dsu.active_roots:
        for post_i in dsu.comp_members_post[r]:
            raw_out[post_i] = r
    shown_posts = int(np.sum(shown_mask))

    return _contiguous_relabel(raw_out), shown_mask, {
        "total_calls": int(queries),
        "must_links": int(must_links),
        "cannot_links": int(cannot_links),
        "merge_ops": int(merge_ops),
        "blocked_by_cl": int(dsu.blocked_by_cl),
        "parse_errors": int(parse_errors),
        "prompt_tokens": int(pt_total),
        "completion_tokens": int(ct_total),
        "total_tokens": int(pt_total + ct_total),
        "shown_posts": shown_posts,
        "shown_pct": round(100.0 * shown_posts / max(1, n), 2),
        "stopped_by_budget": bool(stopped_by_budget),
        "cluster_cannot_link": bool(cluster_cannot_link),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
