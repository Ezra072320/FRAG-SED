"""FRAG-SED: Fragment-Level Selective LLM Verification for Budget-Constrained Streaming SED.

Implements the clean 3-step intra-block framework specified in docs/FRAG_SED_Design.md (§5):
  - Step 0: Plug-and-play unsupervised base partition (default: HISEvent-style 2D-SE).
  - Step 1: Total-budget-driven Split Verification (default 20% of total_budget via `split_ratio=0.20`,
            or unbounded when `total_budget=None`), traversing all splittable initial fragments
            (`size >= 2`) via deterministic spherical 2-means ordered by descending suspicion score
            and unified operator Q(R, {P}) (m = 1).
  - Step 2: Utility-guided k-way Merge Verification (using remaining budget within `total_budget`,
            or unbounded when `total_budget=None`), evaluating top-k active neighbors without a
            hard cosine cutoff via unified operator Q(a, B_k(a)) (m <= k) and CleanConstraintDSU.
  - Step 3: Output contiguous partition labels y_hat_t and strict prompt exposure mask all_shown.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from frag_sed.data import SocialDataset
from frag_sed.graph import _ensure_l2_normalized
from frag_sed.llm_client import BudgetedLLMClient, build_frag_select_prompt
from frag_sed.summary import (
    ClusterSummary,
    _compute_cluster_idf,
    _summarize_members,
    build_cluster_summaries,
)


def deterministic_spherical_2means(
    sub_emb: np.ndarray,
    max_iters: int = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic farthest-point spherical 2-means on unit-normalized embeddings.

    Returns (R_local, P_local) where |P_local| <= |R_local|.
    """
    m = len(sub_emb)
    if m < 2:
        return np.arange(m, dtype=np.int64), np.array([], dtype=np.int64)

    mean_vec = sub_emb.sum(axis=0, dtype=np.float64)
    i1 = int(np.argmax(sub_emb @ mean_vec))
    c1 = sub_emb[i1].astype(np.float64)
    c1 = c1 / max(float(np.linalg.norm(c1)), 1e-12)

    i2 = int(np.argmin(sub_emb @ c1))
    if i2 == i1:
        i2 = 1 if i1 == 0 else 0
    c2 = sub_emb[i2].astype(np.float64)
    c2 = c2 / max(float(np.linalg.norm(c2)), 1e-12)

    assign = np.zeros(m, dtype=np.int64)
    for it in range(max_iters):
        s1 = sub_emb @ c1
        s2 = sub_emb @ c2
        new_assign = (s2 > s1).astype(np.int64)
        if np.array_equal(new_assign, assign) and it > 0:
            break
        assign = new_assign
        m0 = assign == 0
        m1 = ~m0
        if not np.any(m0) or not np.any(m1):
            break
        v1 = sub_emb[m0].sum(axis=0, dtype=np.float64)
        v2 = sub_emb[m1].sum(axis=0, dtype=np.float64)
        c1 = v1 / max(float(np.linalg.norm(v1)), 1e-12)
        c2 = v2 / max(float(np.linalg.norm(v2)), 1e-12)

    idx0 = np.where(assign == 0)[0]
    idx1 = np.where(assign == 1)[0]
    if len(idx1) <= len(idx0):
        return idx0.astype(np.int64), idx1.astype(np.int64)
    return idx1.astype(np.int64), idx0.astype(np.int64)


class CleanConstraintDSU:
    """Clean Disjoint-Set Union with exact member embedding sums and symmetric cannot-link / queried tracking."""

    def __init__(
        self,
        frag_to_members: Dict[int, List[int]],
        embeddings: np.ndarray,
        initial_cannot_links: Sequence[Tuple[int, int]] = (),
    ) -> None:
        self.active_roots: Set[int] = set(frag_to_members.keys())
        self.parent: Dict[int, int] = {fid: fid for fid in frag_to_members}
        self.comp_members_post: Dict[int, List[int]] = {
            fid: list(members) for fid, members in frag_to_members.items()
        }
        self.comp_vec: Dict[int, np.ndarray] = {
            fid: embeddings[np.asarray(members, dtype=np.int64)].sum(axis=0, dtype=np.float64)
            for fid, members in frag_to_members.items()
        }
        self.N_CL: Dict[int, Set[int]] = {fid: set() for fid in frag_to_members}
        self.N_Q: Dict[int, Set[int]] = {fid: set() for fid in frag_to_members}
        self.cannot_pairs: Set[Tuple[int, int]] = set()
        self.blocked_by_cl: int = 0

        for u, v in initial_cannot_links:
            self.add_cannot_link(int(u), int(v))

    def find(self, x: int) -> int:
        r = x
        while self.parent[r] != r:
            r = self.parent[r]
        while self.parent[x] != r:
            nxt = self.parent[x]
            self.parent[x] = r
            x = nxt
        return r

    def comp_proto(self, r: int) -> np.ndarray:
        v = self.comp_vec[r]
        nrm = float(np.linalg.norm(v))
        return (v / nrm) if nrm > 1e-12 else v

    def comp_size(self, r: int) -> int:
        return len(self.comp_members_post[r])

    def add_cannot_link(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        ek = (ra, rb) if ra < rb else (rb, ra)
        self.cannot_pairs.add(ek)
        if ra == rb:
            return
        self.N_CL[ra].add(rb)
        self.N_CL[rb].add(ra)

    def add_queried(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        self.N_Q[ra].add(rb)
        self.N_Q[rb].add(ra)

    def can_merge(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        return rb not in self.N_CL[ra]

    def union(self, a: int, b: int) -> Optional[int]:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return None
        if rb in self.N_CL[ra]:
            self.blocked_by_cl += 1
            return None

        if len(self.comp_members_post[ra]) < len(self.comp_members_post[rb]):
            ra, rb = rb, ra

        self.parent[rb] = ra
        self.active_roots.discard(rb)
        self.comp_members_post[ra].extend(self.comp_members_post.pop(rb))
        self.comp_vec[ra] = self.comp_vec[ra] + self.comp_vec.pop(rb)

        # Remap symmetric N_CL pointers excluding {ra, rb}
        cl_rb = self.N_CL.pop(rb)
        self.N_CL[ra].discard(rb)
        self.N_CL[ra].discard(ra)
        for u in cl_rb:
            if u == ra or u == rb:
                continue
            self.N_CL[u].discard(rb)
            self.N_CL[u].add(ra)
            self.N_CL[ra].add(u)

        # Remap symmetric N_Q pointers excluding {ra, rb}
        q_rb = self.N_Q.pop(rb)
        self.N_Q[ra].discard(rb)
        self.N_Q[ra].discard(ra)
        for v in q_rb:
            if v == ra or v == rb:
                continue
            self.N_Q[v].discard(rb)
            self.N_Q[v].add(ra)
            self.N_Q[ra].add(v)

        return ra


def _validate_matches(parsed: Dict[str, Any], n_cands: int) -> Optional[List[int]]:
    """Strictly validate JSON {"matches": [1..n_cands]} without coercing invalid payloads."""
    if not isinstance(parsed, dict) or "error" in parsed:
        return None
    raw_m = parsed.get("matches")
    if not isinstance(raw_m, list):
        return None
    out: List[int] = []
    seen: Set[int] = set()
    for item in raw_m:
        if not isinstance(item, int) or isinstance(item, bool):
            return None
        if item < 1 or item > n_cands:
            return None
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _mark_displayed_medoids(
    all_shown: np.ndarray,
    anchor_summ: ClusterSummary,
    cand_summs: Sequence[ClusterSummary],
    max_medoids: int = 2,
) -> None:
    for m in anchor_summ.medoids[:max_medoids]:
        all_shown[int(m)] = True
    for cs in cand_summs:
        for m in cs.medoids[:max_medoids]:
            all_shown[int(m)] = True


def _rank_split_candidates(
    emb: np.ndarray,
    summs0: Dict[int, ClusterSummary],
    m_split: int = 8,
    delta: float = 0.12,
) -> List[Tuple[float, int, List[int], List[int]]]:
    """Generate and rank split proposals across eligible fragments (`size >= m_split` and `sep >= delta`)."""
    eff_m = max(2, int(m_split))
    eff_delta = float(delta)
    candidates: List[Tuple[float, int, List[int], List[int]]] = []
    for cid, summ in summs0.items():
        if summ.size < eff_m:
            continue
        members = summ.members
        r_loc, p_loc = deterministic_spherical_2means(emb[np.asarray(members, dtype=np.int64)])
        if len(p_loc) == 0 or len(r_loc) == 0:
            continue
        r_idx = [members[int(i)] for i in r_loc]
        p_idx = [members[int(i)] for i in p_loc]
        v_r = emb[np.asarray(r_idx, dtype=np.int64)].sum(axis=0, dtype=np.float64)
        v_p = emb[np.asarray(p_idx, dtype=np.int64)].sum(axis=0, dtype=np.float64)
        mu_r = v_r / max(float(np.linalg.norm(v_r)), 1e-12)
        mu_p = v_p / max(float(np.linalg.norm(v_p)), 1e-12)
        intra_p = float(np.mean(emb[np.asarray(p_idx, dtype=np.int64)] @ mu_p))
        sep = intra_p - float(np.dot(mu_r, mu_p))
        if sep < eff_delta:
            continue
        score = sep * math.log1p(len(p_idx))
        candidates.append((score, cid, r_idx, p_idx))
    candidates.sort(key=lambda x: (-x[0], x[1]))
    return candidates


def estimate_strict_call_upper_bound(
    sys_msg: str,
    user_msg: str,
    reserve_completion_tokens: int = 32,
) -> int:
    """Conservative UTF-8 byte heuristic pre-call token estimate for budget gating.

    Note: Because server-side chat-template overhead and remote tokenizers are opaque and
    upstream API calls may permit `max_tokens > reserve_completion_tokens`, this serves as
    an empirical pre-call budget guard (0/37 recorded overshoots on real benchmarks) rather
    than a provable mathematical worst-case bound under adversarial server outputs.
    """
    n_bytes = len((sys_msg + "\n" + user_msg).encode("utf-8"))
    return math.ceil(n_bytes / 2.0) + 48 + max(0, int(reserve_completion_tokens))


def _select_step2_evidence_views(
    a_summ: ClusterSummary,
    c_summs: Sequence[ClusterSummary],
    evidence_mode: str,
    emb: np.ndarray,
    rng: np.random.Generator,
    default_max_medoids: int,
) -> Tuple[ClusterSummary, List[ClusterSummary], int]:
    """Select Step-2 fragment or single-post evidence views while holding scheduler & DSU fixed."""
    if evidence_mode == "medoid":
        return a_summ, list(c_summs), default_max_medoids
    if evidence_mode == "boundary_post":
        a_mem = sorted(a_summ.members)
        c0 = c_summs[0]
        c_mem = sorted(c0.members)
        sims = emb[np.asarray(a_mem, dtype=np.int64)] @ emb[np.asarray(c_mem, dtype=np.int64)].T
        ia, ic = np.unravel_index(int(np.argmax(sims)), sims.shape)
        u_star = int(a_mem[int(ia)])
        v_star = int(c_mem[int(ic)])
        a_view = ClusterSummary(
            cluster_id=a_summ.cluster_id,
            members=a_summ.members,
            size=a_summ.size,
            prototype=a_summ.prototype,
            medoids=[u_star],
            top_keywords=a_summ.top_keywords,
            mean_timestamp=a_summ.mean_timestamp,
        )
        c_view = ClusterSummary(
            cluster_id=c0.cluster_id,
            members=c0.members,
            size=c0.size,
            prototype=c0.prototype,
            medoids=[v_star],
            top_keywords=c0.top_keywords,
            mean_timestamp=c0.mean_timestamp,
        )
        return a_view, [c_view], 1
    # "random_post": uniformly sample one post from anchor and each candidate fragment
    u_r = int(a_summ.members[int(rng.integers(0, len(a_summ.members)))])
    a_view = ClusterSummary(
        cluster_id=a_summ.cluster_id,
        members=a_summ.members,
        size=a_summ.size,
        prototype=a_summ.prototype,
        medoids=[u_r],
        top_keywords=a_summ.top_keywords,
        mean_timestamp=a_summ.mean_timestamp,
    )
    c_views: List[ClusterSummary] = []
    for cs in c_summs:
        v_r = int(cs.members[int(rng.integers(0, len(cs.members)))])
        c_views.append(
            ClusterSummary(
                cluster_id=cs.cluster_id,
                members=cs.members,
                size=cs.size,
                prototype=cs.prototype,
                medoids=[v_r],
                top_keywords=cs.top_keywords,
                mean_timestamp=cs.mean_timestamp,
            )
        )
    return a_view, c_views, 1


def run_frag_sed(
    block_id: int,
    ds: SocialDataset,
    embeddings: np.ndarray,
    labels_init: np.ndarray,
    client: BudgetedLLMClient,
    total_budget: Optional[int] = None,
    split_ratio: float = 0.20,
    k: int = 4,
    tau_lo: Optional[float] = 0.50,
    m_split: int = 8,
    delta: float = 0.12,
    max_iters: Optional[int] = None,
    strategy_tag: str = "frag_sed",
    text_override: Optional[Dict[int, str]] = None,
    bucket: Optional[Any] = None,
    *,
    enable_split: bool = True,
    enable_merge: bool = True,
    use_cannot_link: bool = True,
    merge_order: str = "utility",
    split_order: str = "suspicion",
    order_seed: int = 42,
    max_medoids: int = 2,
    max_keywords: int = 5,
    use_idf_keywords: bool = True,
    rollover_unused_split: bool = True,
    candidate_order: str = "sim_desc",
    prompt_builder: Optional[
        Callable[[str, str, ClusterSummary, Sequence[ClusterSummary], SocialDataset], Tuple[str, str]]
    ] = None,
    strict_budget_cap: bool = False,
    reserve_completion_tokens: int = 32,
    evidence_mode: str = "medoid",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run total-budget-driven (or unbounded when `total_budget=None`) 3-step FRAG-SED.

    Under bounded mode (`total_budget >= 0`), Step 1 inspects candidate fragments with
    `size >= m_split` and semantic separation `sep >= delta`, spending up to
    `round(total_budget * split_ratio)` tokens (default `split_ratio=0.20`, i.e. 2:8
    split:merge ratio); when `rollover_unused_split=True` (default), any unused split
    tokens remain in `total_budget` for Step 2, which evaluates neighbor pairs with
    `s_ac >= tau_lo` (default `0.50`; `None` disables).
    Under unbounded mode (`total_budget=None`), both Step 1 and Step 2 execute full LLM
    verification over all eligible candidates without token truncation.

    Keyword-only ablation switches (defaults match canonical FRAG-SED exactly):
      - `enable_split`: Enable Step 1 split verification (False = merge-only ablation).
      - `enable_merge`: Enable Step 2 merge verification (False = split-only ablation).
      - `use_cannot_link`: Enforce hard cannot-link constraints & propagation in DSU.
      - `merge_order`: Step 2 anchor scheduling (`"utility"`, `"cosine"`, `"cosine_sum"`, `"size_only"`, `"random"`).
      - `split_order`: Step 1 candidate scheduling (`"suspicion"`, `"random"`).
      - `order_seed`: Deterministic RNG seed used when `merge_order`, `split_order`, or `candidate_order` uses RNG.
      - `rollover_unused_split`: Roll unused Step-1 split budget into Step-2 merge budget.
      - `candidate_order`: Order of candidates inside each k-way merge prompt (`"sim_desc"`, `"sim_asc"`, `"shuffle"`).
      - `max_medoids`: Representative medoid posts per fragment summary (`0` = keywords-only).
      - `max_keywords`: Top keywords per fragment summary (`0` = medoids-only).
      - `use_idf_keywords`: Use cluster-level IDF keyword weighting (False = raw TF).
      - `prompt_builder`: Optional custom prompt callback `(request_id, query_type, anchor_summ, cand_summs, ds) -> (sys_msg, user_msg)`.
    """
    if not (0.0 <= float(split_ratio) <= 1.0):
        raise ValueError(f"split_ratio must be in [0.0, 1.0], got {split_ratio}")
    if int(k) < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if int(m_split) < 2:
        raise ValueError(f"m_split must be >= 2, got {m_split}")
    if total_budget is not None and int(total_budget) < 0:
        raise ValueError(f"total_budget must be >= 0 or None, got {total_budget}")
    if merge_order not in {"utility", "cosine", "cosine_sum", "size_only", "random"}:
        raise ValueError(f"Unsupported merge_order: {merge_order!r}")
    if split_order not in {"suspicion", "random"}:
        raise ValueError(f"Unsupported split_order: {split_order!r}")
    if candidate_order not in {"sim_desc", "sim_asc", "shuffle"}:
        raise ValueError(f"Unsupported candidate_order: {candidate_order!r}")
    if evidence_mode not in {"medoid", "boundary_post", "random_post"}:
        raise ValueError(f"Unsupported evidence_mode: {evidence_mode!r}")
    if evidence_mode == "boundary_post" and int(k) != 1:
        raise ValueError("evidence_mode='boundary_post' requires k=1.")
    if int(reserve_completion_tokens) < 0:
        raise ValueError(f"reserve_completion_tokens must be >= 0, got {reserve_completion_tokens}")

    t0 = time.perf_counter()
    t_thread0 = time.thread_time()
    emb = _ensure_l2_normalized(embeddings)
    n = len(ds)
    eff_k = int(k)
    eff_tau_lo: Optional[float] = float(tau_lo) if tau_lo is not None else None
    eff_m_split = int(m_split)
    eff_delta = float(delta)
    eff_ratio = float(split_ratio)
    eff_total_budget = int(total_budget) if total_budget is not None else None
    split_budget = int(round(eff_total_budget * eff_ratio)) if eff_total_budget is not None else None
    merge_budget = (eff_total_budget - split_budget) if (eff_total_budget is not None and split_budget is not None) else None
    eff_max_medoids = max(0, int(max_medoids))
    eff_max_keywords = max(0, int(max_keywords))
    rng = np.random.default_rng(int(order_seed) + int(block_id) * 1009)

    def _build_prompt(
        req_id: str,
        q_type: str,
        a_summ: ClusterSummary,
        c_summs: Sequence[ClusterSummary],
    ) -> Tuple[str, str]:
        if prompt_builder is not None:
            return prompt_builder(req_id, q_type, a_summ, c_summs, ds)
        return build_frag_select_prompt(
            a_summ,
            c_summs,
            ds,
            text_override=text_override,
            max_medoids=eff_max_medoids,
            max_keywords=eff_max_keywords,
        )

    if n == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=bool), {
            "cannot_pairs": [],
            "total_budget": eff_total_budget,
            "split_ratio": eff_ratio,
            "tau_lo": eff_tau_lo,
            "m_split": eff_m_split,
            "delta": eff_delta,
            "split_budget": split_budget,
            "merge_budget": merge_budget,
            "enable_split": bool(enable_split),
            "enable_merge": bool(enable_merge),
            "use_cannot_link": bool(use_cannot_link),
            "merge_order": merge_order,
            "split_order": split_order,
            "max_medoids": eff_max_medoids,
            "max_keywords": eff_max_keywords,
            "use_idf_keywords": bool(use_idf_keywords),
            "rollover_unused_split": bool(rollover_unused_split),
            "candidate_order": candidate_order,
            "budget_cap_mode": "strict_precall" if strict_budget_cap else "soft_postcall",
            "reserve_completion_tokens": int(reserve_completion_tokens),
            "evidence_mode": evidence_mode,
            "budget_overshoot": 0,
            "total_calls": 0,
            "split_calls": 0,
            "split_accepted": 0,
            "merge_calls": 0,
            "merge_ops": 0,
            "blocked_by_cl": 0,
            "split_tokens": 0,
            "merge_tokens": 0,
            "total_tokens": 0,
            "remaining_tokens": eff_total_budget,
            "stopped_by_budget": False,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "shown_posts": 0,
            "shown_pct": 0.0,
            "parse_errors": 0,
            "n_init_frags": 0,
            "n_final_clusters": 0,
            "router_cpu_sec": 0.0,
            "api_wall_sec": 0.0,
            "llm_api_sec": 0.0,
            "total_wall_sec": 0.0,
        }

    # Canonicalize initial fragment IDs to 0..K0-1
    _, inv0 = np.unique(np.asarray(labels_init, dtype=np.int64), return_inverse=True)
    frag_to_members: Dict[int, List[int]] = defaultdict(list)
    for idx, fid in enumerate(inv0.tolist()):
        frag_to_members[int(fid)].append(idx)

    summs0 = build_cluster_summaries(
        ds, emb, inv0, max_medoids=eff_max_medoids, max_keywords=eff_max_keywords
    )
    all_shown = np.zeros(n, dtype=bool)
    calls = pt_sum = ct_sum = errs = 0
    split_tokens = merge_tokens = 0
    split_calls = split_accepted = merge_calls = merge_ops = 0
    llm_sec = api_wall_sec = 0.0
    stopped_by_budget = False

    total_remaining: Optional[int] = eff_total_budget
    split_remaining: Optional[int] = split_budget
    initial_cl: List[Tuple[int, int]] = []
    initial_queried: List[Tuple[int, int]] = []

    if eff_total_budget == 0:
        stopped_by_budget = True
    elif enable_split:
        # --- Step 1: Budget-Ratio / Unbounded Split Verification across fragments >= m_split ---
        split_candidates = _rank_split_candidates(emb, summs0, m_split=eff_m_split, delta=eff_delta)
        if split_order == "random" and len(split_candidates) > 1:
            perm = rng.permutation(len(split_candidates)).tolist()
            split_candidates = [split_candidates[i] for i in perm]
        next_fid = max(frag_to_members.keys()) + 1
        term_idf0 = _compute_cluster_idf(ds, frag_to_members) if use_idf_keywords else None

        for _sc, cid, r_idx, p_idx in split_candidates:
            if split_remaining is not None and (split_remaining <= 0 or total_remaining <= 0):  # type: ignore[operator]
                if total_remaining is not None and total_remaining <= 0:
                    stopped_by_budget = True
                break

            r_summ = _summarize_members(
                cid,
                r_idx,
                ds,
                emb,
                term_idf=term_idf0,
                max_medoids=eff_max_medoids,
                max_keywords=eff_max_keywords,
                text_override=text_override,
            )
            p_summ = _summarize_members(
                next_fid,
                p_idx,
                ds,
                emb,
                term_idf=term_idf0,
                max_medoids=eff_max_medoids,
                max_keywords=eff_max_keywords,
                text_override=text_override,
            )
            req_id = f"fragsed_split_M{block_id:02d}_c{cid}"
            sys_msg, user_msg = _build_prompt(req_id, "frag_split", r_summ, [p_summ])
            if strict_budget_cap and total_remaining is not None:
                est_u = estimate_strict_call_upper_bound(
                    sys_msg, user_msg, reserve_completion_tokens
                )
                if (split_remaining is not None and est_u > split_remaining) or est_u > total_remaining:
                    if est_u > total_remaining:
                        stopped_by_budget = True
                    break

            t_api0 = time.perf_counter()
            res = client.call_json(
                request_id=req_id,
                block_id=block_id,
                strategy=strategy_tag,
                query_type="frag_split",
                sys_msg=sys_msg,
                user_msg=user_msg,
                bucket=None,
                est_completion_tokens=64,
            )
            api_wall_sec += time.perf_counter() - t_api0
            if res is None:
                stopped_by_budget = True
                break
            parsed, pt, ct, lat, _ = res
            spent = int(pt) + int(ct)
            pt_sum += int(pt)
            ct_sum += int(ct)
            split_tokens += spent
            llm_sec += float(lat)
            calls += 1
            split_calls += 1
            if bucket is not None:
                bucket.record_spend(pt, ct)
            if split_remaining is not None:
                split_remaining -= spent
            if total_remaining is not None:
                total_remaining -= spent

            _mark_displayed_medoids(all_shown, r_summ, [p_summ], max_medoids=eff_max_medoids)

            matches = _validate_matches(parsed, n_cands=1)
            if matches is None:
                errs += 1
                continue
            if 1 not in matches:
                frag_to_members[cid] = r_idx
                frag_to_members[next_fid] = p_idx
                if use_cannot_link:
                    initial_cl.append((cid, next_fid))
                else:
                    initial_queried.append((cid, next_fid))
                next_fid += 1
                split_accepted += 1

    # --- Step 2: Utility-Guided k-Way Merge Verification (remaining budget or unbounded) ---
    dsu = CleanConstraintDSU(frag_to_members, emb, initial_cannot_links=initial_cl)
    for u, v in initial_queried:
        dsu.add_queried(u, v)
    if total_remaining is None:
        merge_remaining: Optional[int] = None
    elif rollover_unused_split:
        merge_remaining = max(0, total_remaining)
    else:
        eff_mb = int(merge_budget) if merge_budget is not None else total_remaining
        merge_remaining = max(0, min(eff_mb, int(total_remaining)))

    if enable_merge and eff_total_budget != 0 and (merge_remaining is None or merge_remaining > 0):
        term_idf = _compute_cluster_idf(ds, frag_to_members) if use_idf_keywords else None
        all_cids = sorted(dsu.active_roots)
        cid_to_pos = {c: i for i, c in enumerate(all_cids)}
        summs: Dict[int, ClusterSummary] = {
            c: _summarize_members(
                c,
                dsu.comp_members_post[c],
                ds,
                emb,
                term_idf=term_idf,
                max_medoids=eff_max_medoids,
                max_keywords=eff_max_keywords,
                text_override=text_override,
            )
            for c in all_cids
        }
        protos = np.vstack([dsu.comp_proto(c) for c in all_cids]).astype(np.float64)
        sim_mat = protos @ protos.T
        np.fill_diagonal(sim_mat, -2.0)

        failed_pairs: Set[Tuple[int, int]] = set()
        it = 0
        while max_iters is None or it < int(max_iters):
            it += 1
            if merge_remaining is not None and merge_remaining <= 0:
                stopped_by_budget = True
                break

            active_list = sorted(dsu.active_roots)
            if len(active_list) < 2:
                break

            best_key: Optional[Tuple[float, float]] = None
            best_a: Optional[int] = None
            best_pack: List[int] = []
            random_eligible: List[Tuple[int, List[Tuple[float, int]]]] = []

            for a in active_list:
                if dsu.comp_size(a) < 2:
                    continue
                pa = cid_to_pos[a]
                row = sim_mat[pa]
                cand_pairs: List[Tuple[float, int]] = []
                for c in active_list:
                    if c == a:
                        continue
                    s_ac = float(row[cid_to_pos[c]])
                    if eff_tau_lo is not None and s_ac < eff_tau_lo:
                        continue
                    if c in dsu.N_CL[a] or c in dsu.N_Q[a]:
                        continue
                    ek = (a, c) if a < c else (c, a)
                    if ek in failed_pairs:
                        continue
                    cand_pairs.append((s_ac, c))
                if not cand_pairs:
                    continue

                if merge_order == "random":
                    random_eligible.append((a, cand_pairs))
                    continue

                cand_pairs.sort(key=lambda x: (-x[0], x[1]))
                pack = cand_pairs[:eff_k]
                if merge_order == "utility":
                    sz_a = dsu.comp_size(a)
                    primary_u = sum(
                        max(0.0, s_ac) * math.log1p(min(sz_a, dsu.comp_size(c))) for s_ac, c in pack
                    )
                    sum_s = sum(s_ac for s_ac, _ in pack)
                    key = (primary_u, sum_s)
                elif merge_order == "cosine":
                    max_s = pack[0][0]
                    mean_s = sum(s_ac for s_ac, _ in pack) / float(len(pack))
                    key = (max_s, mean_s)
                elif merge_order == "size_only":
                    sz_a = dsu.comp_size(a)
                    primary_sz = sum(math.log1p(min(sz_a, dsu.comp_size(c))) for _s, c in pack)
                    sum_s = sum(s_ac for s_ac, _ in pack)
                    key = (primary_sz, sum_s)
                else:  # "cosine_sum" (utility without size-leverage factor)
                    pos_sum = sum(max(0.0, s_ac) for s_ac, _ in pack)
                    sum_s = sum(s_ac for s_ac, _ in pack)
                    key = (pos_sum, sum_s)

                if best_key is None or key > best_key:
                    best_key = key
                    best_a = a
                    best_pack = [c for _s, c in pack]

            if merge_order == "random":
                if not random_eligible:
                    break
                pick_idx = int(rng.integers(0, len(random_eligible)))
                best_a, cand_pairs = random_eligible[pick_idx]
                if len(cand_pairs) <= eff_k:
                    chosen = list(cand_pairs)
                else:
                    sub_idx = rng.choice(len(cand_pairs), size=eff_k, replace=False).tolist()
                    chosen = [cand_pairs[i] for i in sub_idx]
                chosen.sort(key=lambda x: (-x[0], x[1]))
                best_pack = [c for _s, c in chosen]

            if best_a is None or not best_pack:
                break

            if len(best_pack) > 1:
                if candidate_order == "sim_asc":
                    best_pack = list(reversed(best_pack))
                elif candidate_order == "shuffle":
                    perm = rng.permutation(len(best_pack)).tolist()
                    best_pack = [best_pack[i] for i in perm]

            a_summ = summs[best_a]
            c_summs = [summs[c] for c in best_pack]
            a_view, c_views, view_med_cap = _select_step2_evidence_views(
                a_summ, c_summs, evidence_mode, emb, rng, eff_max_medoids
            )
            req_id = f"fragsed_merge_M{block_id:02d}_it{merge_calls}_a{best_a}"
            sys_msg, user_msg = _build_prompt(req_id, "frag_merge", a_view, c_views)
            if strict_budget_cap and merge_remaining is not None:
                est_u = estimate_strict_call_upper_bound(
                    sys_msg, user_msg, reserve_completion_tokens
                )
                if est_u > merge_remaining:
                    stopped_by_budget = True
                    break
            t_api0 = time.perf_counter()
            res = client.call_json(
                request_id=req_id,
                block_id=block_id,
                strategy=strategy_tag,
                query_type="frag_merge",
                sys_msg=sys_msg,
                user_msg=user_msg,
                bucket=None,
                est_completion_tokens=75,
            )
            api_wall_sec += time.perf_counter() - t_api0
            if res is None:
                stopped_by_budget = True
                break
            parsed, pt, ct, lat, _ = res
            spent = int(pt) + int(ct)
            pt_sum += int(pt)
            ct_sum += int(ct)
            merge_tokens += spent
            llm_sec += float(lat)
            calls += 1
            merge_calls += 1
            if bucket is not None:
                bucket.record_spend(pt, ct)
            if merge_remaining is not None:
                merge_remaining -= spent
            if total_remaining is not None:
                total_remaining -= spent

            _mark_displayed_medoids(all_shown, a_view, c_views, max_medoids=view_med_cap)

            matches = _validate_matches(parsed, n_cands=len(best_pack))
            if matches is None:
                errs += 1
                for c in best_pack:
                    ek = (best_a, c) if best_a < c else (c, best_a)
                    failed_pairs.add(ek)
                if merge_remaining is not None and merge_remaining <= 0:
                    stopped_by_budget = True
                    break
                continue

            for c in best_pack:
                dsu.add_queried(best_a, c)

            match_set = set(matches)
            if use_cannot_link:
                for j_idx, c in enumerate(best_pack, start=1):
                    if j_idx not in match_set:
                        dsu.add_cannot_link(best_a, c)

            # Apply accepted unions (descending similarity order for stability when candidate_order is reordered)
            accepted_c = [c for j_idx, c in enumerate(best_pack, start=1) if j_idx in match_set]
            if candidate_order != "sim_desc" and len(accepted_c) > 1:
                pa_cur = cid_to_pos[dsu.find(best_a)]
                accepted_c.sort(key=lambda c: (-float(sim_mat[pa_cur, cid_to_pos[dsu.find(c)]]), c))
            for c in accepted_c:
                ra = dsu.find(best_a)
                rc = dsu.find(c)
                if ra == rc or not dsu.can_merge(ra, rc):
                    if ra != rc:
                        dsu.blocked_by_cl += 1
                    continue
                r_new = dsu.union(ra, rc)
                if r_new is None:
                    continue
                merge_ops += 1
                r_old = rc if r_new == ra else ra

                summs.pop(r_old, None)
                summs[r_new] = _summarize_members(
                    r_new,
                    dsu.comp_members_post[r_new],
                    ds,
                    emb,
                    term_idf=term_idf,
                    max_medoids=eff_max_medoids,
                    max_keywords=eff_max_keywords,
                    text_override=text_override,
                )
                p_new = cid_to_pos[r_new]
                p_old = cid_to_pos[r_old]
                mu_new = dsu.comp_proto(r_new)
                protos[p_new] = mu_new
                new_row = protos @ mu_new
                sim_mat[p_new, :] = new_row
                sim_mat[:, p_new] = new_row
                sim_mat[p_new, p_new] = -2.0
                sim_mat[p_old, :] = -2.0
                sim_mat[:, p_old] = -2.0

                failed_pairs = {
                    ek for ek in failed_pairs if ek[0] not in (ra, rc) and ek[1] not in (ra, rc)
                }

            if merge_remaining is not None and merge_remaining <= 0:
                stopped_by_budget = True
                break
    elif enable_merge and eff_total_budget is not None:
        stopped_by_budget = True

    # --- Step 3: Output contiguous partition labels ---
    raw_out = np.empty(n, dtype=np.int64)
    for r in dsu.active_roots:
        for post_i in dsu.comp_members_post[r]:
            raw_out[post_i] = r
    uniq_roots, clean_labels = np.unique(raw_out, return_inverse=True)
    root_to_final = {int(r): int(cid) for cid, r in enumerate(uniq_roots.tolist())}
    final_cannot_pairs = sorted(
        {
            (min(root_to_final[r1], root_to_final[r2]), max(root_to_final[r1], root_to_final[r2]))
            for r1 in dsu.active_roots
            for r2 in dsu.N_CL[r1]
            if r2 in root_to_final and root_to_final[r1] != root_to_final[r2]
        }
    )

    total_wall = time.perf_counter() - t0
    router_cpu = min(max(0.0, total_wall - api_wall_sec), max(0.0, time.thread_time() - t_thread0))
    return clean_labels.astype(np.int64), all_shown, {
        "cannot_pairs": final_cannot_pairs,
        "total_budget": eff_total_budget,
        "split_ratio": eff_ratio,
        "tau_lo": eff_tau_lo,
        "m_split": eff_m_split,
        "delta": eff_delta,
        "split_budget": split_budget,
        "merge_budget": merge_budget,
        "enable_split": bool(enable_split),
        "enable_merge": bool(enable_merge),
        "use_cannot_link": bool(use_cannot_link),
        "merge_order": merge_order,
        "split_order": split_order,
        "max_medoids": eff_max_medoids,
        "max_keywords": eff_max_keywords,
        "use_idf_keywords": bool(use_idf_keywords),
        "rollover_unused_split": bool(rollover_unused_split),
        "candidate_order": candidate_order,
        "budget_cap_mode": "strict_precall" if strict_budget_cap else "soft_postcall",
        "reserve_completion_tokens": int(reserve_completion_tokens),
        "evidence_mode": evidence_mode,
        "budget_overshoot": (
            max(0, (pt_sum + ct_sum) - eff_total_budget) if eff_total_budget is not None else 0
        ),
        "total_calls": calls,
        "split_calls": split_calls,
        "split_accepted": split_accepted,
        "merge_calls": merge_calls,
        "merge_ops": merge_ops,
        "blocked_by_cl": dsu.blocked_by_cl,
        "split_tokens": split_tokens,
        "merge_tokens": merge_tokens,
        "total_tokens": pt_sum + ct_sum,
        "remaining_tokens": max(0, total_remaining) if total_remaining is not None else None,
        "stopped_by_budget": stopped_by_budget,
        "prompt_tokens": pt_sum,
        "completion_tokens": ct_sum,
        "shown_posts": int(all_shown.sum()),
        "shown_pct": float(all_shown.sum() * 100.0 / max(1, n)),
        "parse_errors": errs,
        "n_init_frags": len(summs0),
        "n_final_clusters": int(clean_labels.max() + 1) if n > 0 else 0,
        "router_cpu_sec": round(router_cpu, 4),
        "api_wall_sec": round(api_wall_sec, 4),
        "llm_api_sec": round(llm_sec, 4),
        "total_wall_sec": round(total_wall, 4),
    }
