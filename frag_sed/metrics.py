"""O(N) exact clustering & SED partition auditing metrics.

Computes:
  - NMI, AMI, ARI
  - Exact O(N) Micro (item-average) B-cubed and Event Macro B-cubed (P, R, F1)
  - Exact O(N) Pairwise Error Decomposition (False Merges, False Splits,
    and Before-vs-After Resolved vs. Newly Introduced False Merges & False Splits)
  - Unqueried-Post Net Gain (delta B-cubed strictly on posts NOT queried by LLM,
    evaluated within the full partition contingency table)
  - Stratified Head / Medium / Tail Event Macro-B3 & Tail Discovery Recall
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)


def _comb2(n: int) -> int:
    return n * (n - 1) // 2


def item_bcubed_scores(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact per-item B-cubed Precision, Recall, and F1 in O(N)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty

    true_counts = Counter(y_true.tolist())
    pred_counts = Counter(y_pred.tolist())
    joint_counts = Counter(zip(y_true.tolist(), y_pred.tolist()))

    p = np.empty(n, dtype=np.float64)
    r = np.empty(n, dtype=np.float64)
    for idx, (yt, yp) in enumerate(zip(y_true.tolist(), y_pred.tolist())):
        jc = joint_counts[(yt, yp)]
        p[idx] = jc / pred_counts[yp]
        r[idx] = jc / true_counts[yt]
    denom = p + r
    f1 = np.where(denom > 0, 2.0 * p * r / denom, 0.0)
    return p, r, f1


def event_macro_bcubed(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subset_mask: Optional[np.ndarray] = None,
    _precomputed_b3: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Dict[str, float]:
    """Compute Micro B-cubed and Event Macro B-cubed using full-partition counts.

    When `subset_mask` is given (e.g. unqueried posts only), item-level B-cubed
    scores are STILL computed against the full partition contingency table, and
    then averaged across the masked subset (and per-event within that subset).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    p_item, r_item, f1_item = (
        _precomputed_b3 if _precomputed_b3 is not None else item_bcubed_scores(y_true, y_pred)
    )

    if subset_mask is not None:
        mask = np.asarray(subset_mask, dtype=bool)
        if mask.sum() == 0:
            return {
                "micro_b3_p": 0.0,
                "micro_b3_r": 0.0,
                "micro_b3_f1": 0.0,
                "macro_b3_p": 0.0,
                "macro_b3_r": 0.0,
                "macro_b3_f1": 0.0,
                "macro_b3_item_f1": 0.0,
                "num_items": 0,
                "num_events": 0,
            }
        y_eval = y_true[mask]
        p_eval = p_item[mask]
        r_eval = r_item[mask]
        f1_eval = f1_item[mask]
    else:
        y_eval, p_eval, r_eval, f1_eval = y_true, p_item, r_item, f1_item

    micro_p = float(np.mean(p_eval))
    micro_r = float(np.mean(r_eval))
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    # Group by true event
    event_indices: Dict[Any, list[int]] = defaultdict(list)
    for idx, yt in enumerate(y_eval.tolist()):
        event_indices[yt].append(idx)

    ev_ps, ev_rs, ev_f1s, ev_item_f1s = [], [], [], []
    for idxs in event_indices.values():
        ep = float(np.mean(p_eval[idxs]))
        er = float(np.mean(r_eval[idxs]))
        ef1 = (2.0 * ep * er / (ep + er)) if (ep + er) > 0 else 0.0
        ev_ps.append(ep)
        ev_rs.append(er)
        ev_f1s.append(ef1)
        ev_item_f1s.append(float(np.mean(f1_eval[idxs])))

    return {
        "micro_b3_p": micro_p,
        "micro_b3_r": micro_r,
        "micro_b3_f1": micro_f1,
        "macro_b3_p": float(np.mean(ev_ps)),
        "macro_b3_r": float(np.mean(ev_rs)),
        "macro_b3_f1": float(np.mean(ev_f1s)),
        "macro_b3_item_f1": float(np.mean(ev_item_f1s)),
        "num_items": int(len(y_eval)),
        "num_events": int(len(event_indices)),
    }


def pairwise_error_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    """Compute exact TP, False Merge pairs, and False Split pairs in O(N)."""
    y_true = np.asarray(y_true).tolist()
    y_pred = np.asarray(y_pred).tolist()

    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    joint_counts = Counter(zip(y_true, y_pred))

    total_true_pairs = sum(_comb2(c) for c in true_counts.values())
    total_pred_pairs = sum(_comb2(c) for c in pred_counts.values())
    tp = sum(_comb2(c) for c in joint_counts.values())

    false_merges = total_pred_pairs - tp
    false_splits = total_true_pairs - tp
    return {
        "total_true_pairs": int(total_true_pairs),
        "total_pred_pairs": int(total_pred_pairs),
        "tp_pairs": int(tp),
        "false_merge_pairs": int(false_merges),
        "false_split_pairs": int(false_splits),
    }


def pairwise_error_transition(
    y_true: np.ndarray, y_before: np.ndarray, y_after: np.ndarray
) -> Dict[str, int]:
    """Exact O(N) decomposition of resolved vs. newly introduced false merges & splits."""
    yt = np.asarray(y_true).tolist()
    yb = np.asarray(y_before).tolist()
    ya = np.asarray(y_after).tolist()

    before = pairwise_error_counts(y_true, y_before)
    after = pairwise_error_counts(y_true, y_after)

    both_pred_counts = Counter(zip(yb, ya))
    both_joint_counts = Counter(zip(yt, yb, ya))

    both_pred_pairs = sum(_comb2(c) for c in both_pred_counts.values())
    tp_both = sum(_comb2(c) for c in both_joint_counts.values())
    fm_both = both_pred_pairs - tp_both

    resolved_fm = before["false_merge_pairs"] - fm_both
    introduced_fm = after["false_merge_pairs"] - fm_both
    resolved_fs = after["tp_pairs"] - tp_both
    introduced_fs = before["tp_pairs"] - tp_both

    return {
        "before_false_merges": before["false_merge_pairs"],
        "after_false_merges": after["false_merge_pairs"],
        "resolved_false_merges": int(resolved_fm),
        "introduced_false_merges": int(introduced_fm),
        "net_false_merge_reduction": int(resolved_fm - introduced_fm),
        "before_false_splits": before["false_split_pairs"],
        "after_false_splits": after["false_split_pairs"],
        "resolved_false_splits": int(resolved_fs),
        "introduced_false_splits": int(introduced_fs),
        "net_false_split_reduction": int(resolved_fs - introduced_fs),
    }


def stratified_tail_audit(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tail_max_size: int = 10,
    head_min_size: int = 50,
    _precomputed_b3: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Evaluate Head / Medium / Tail events separately plus Tail Discovery Recall."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    true_counts = Counter(y_true.tolist())
    pred_counts = Counter(y_pred.tolist())
    joint_counts = Counter(zip(y_true.tolist(), y_pred.tolist()))

    p_item, r_item, _ = (
        _precomputed_b3 if _precomputed_b3 is not None else item_bcubed_scores(y_true, y_pred)
    )

    strata_events: Dict[str, list[Any]] = {"tail": [], "medium": [], "head": []}
    for ev, cnt in true_counts.items():
        if cnt <= tail_max_size:
            strata_events["tail"].append(ev)
        elif cnt >= head_min_size:
            strata_events["head"].append(ev)
        else:
            strata_events["medium"].append(ev)

    # Map event -> item indices
    ev_to_idx: Dict[Any, list[int]] = defaultdict(list)
    for idx, yt in enumerate(y_true.tolist()):
        ev_to_idx[yt].append(idx)

    # Best matching cluster per event for discovery recall (purity >= 0.5 & recall >= 0.5)
    ev_best_match: Dict[Any, Tuple[float, float]] = {}
    for (yt, yp), jc in joint_counts.items():
        pur = jc / pred_counts[yp]
        rec = jc / true_counts[yt]
        prev = ev_best_match.get(yt, (0.0, 0.0))
        if min(pur, rec) > min(prev[0], prev[1]):
            ev_best_match[yt] = (pur, rec)

    out: Dict[str, Any] = {}
    for name, evs in strata_events.items():
        if not evs:
            out[name] = {"num_events": 0, "macro_b3_f1": 0.0, "discovery_recall": 0.0}
            continue
        f1s = []
        discovered = 0
        for ev in evs:
            idxs = ev_to_idx[ev]
            ep = float(np.mean(p_item[idxs]))
            er = float(np.mean(r_item[idxs]))
            f1s.append((2.0 * ep * er / (ep + er)) if (ep + er) > 0 else 0.0)
            pur, rec = ev_best_match.get(ev, (0.0, 0.0))
            if pur >= 0.5 and rec >= 0.5:
                discovered += 1
        out[name] = {
            "num_events": len(evs),
            "macro_b3_f1": float(np.mean(f1s)),
            "discovery_recall": discovered / len(evs),
        }
    return out


def full_partition_audit(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    y_before: Optional[Sequence[Any]] = None,
    queried_mask: Optional[Sequence[bool]] = None,
    tail_max_size: int = 10,
    head_min_size: int = 50,
) -> Dict[str, Any]:
    """Comprehensive partition audit report."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    b3_after = item_bcubed_scores(yt, yp)

    report: Dict[str, Any] = {
        "n_posts": int(len(yt)),
        "n_true_events": int(len(set(yt.tolist()))),
        "n_pred_clusters": int(len(set(yp.tolist()))),
        "nmi": float(normalized_mutual_info_score(yt, yp)),
        "ami": float(adjusted_mutual_info_score(yt, yp)),
        "ari": float(adjusted_rand_score(yt, yp)),
        "bcubed_full": event_macro_bcubed(yt, yp, _precomputed_b3=b3_after),
        "pairwise_errors": pairwise_error_counts(yt, yp),
        "stratified": stratified_tail_audit(yt, yp, tail_max_size, head_min_size, _precomputed_b3=b3_after),
    }

    if y_before is not None:
        yb = np.asarray(y_before)
        b3_before = item_bcubed_scores(yt, yb)
        report["delta_ami"] = report["ami"] - float(adjusted_mutual_info_score(yt, yb))
        before_b3 = event_macro_bcubed(yt, yb, _precomputed_b3=b3_before)
        report["delta_macro_b3_f1"] = report["bcubed_full"]["macro_b3_f1"] - before_b3["macro_b3_f1"]
        report["delta_micro_b3_f1"] = report["bcubed_full"]["micro_b3_f1"] - before_b3["micro_b3_f1"]
        report["error_transition"] = pairwise_error_transition(yt, yb, yp)

        if queried_mask is not None:
            qmask = np.asarray(queried_mask, dtype=bool)
            unq_mask = ~qmask
            f1_b = b3_before[2]
            f1_a = b3_after[2]

            unq_before = event_macro_bcubed(yt, yb, subset_mask=unq_mask, _precomputed_b3=b3_before)
            unq_after = event_macro_bcubed(yt, yp, subset_mask=unq_mask, _precomputed_b3=b3_after)
            q_before = event_macro_bcubed(yt, yb, subset_mask=qmask, _precomputed_b3=b3_before)
            q_after = event_macro_bcubed(yt, yp, subset_mask=qmask, _precomputed_b3=b3_after)

            diff_unq = f1_a[unq_mask] - f1_b[unq_mask]
            diff_q = f1_a[qmask] - f1_b[qmask]
            tol = 1e-9

            report["propagation_audit"] = {
                "n_queried": int(qmask.sum()),
                "n_unqueried": int(unq_mask.sum()),
                "queried_delta_micro_b3_f1": q_after["micro_b3_f1"] - q_before["micro_b3_f1"],
                "queried_delta_macro_b3_f1": q_after["macro_b3_f1"] - q_before["macro_b3_f1"],
                "queried_improved_posts": int(np.sum(diff_q > tol)),
                "queried_degraded_posts": int(np.sum(diff_q < -tol)),
                "unqueried_delta_micro_b3_f1": unq_after["micro_b3_f1"] - unq_before["micro_b3_f1"],
                "unqueried_delta_macro_b3_f1": unq_after["macro_b3_f1"] - unq_before["macro_b3_f1"],
                "unqueried_improved_posts": int(np.sum(diff_unq > tol)),
                "unqueried_degraded_posts": int(np.sum(diff_unq < -tol)),
                "unqueried_net_improved_posts": int(
                    np.sum(diff_unq > tol) - np.sum(diff_unq < -tol)
                ),
            }

    return report


def paired_wilcoxon_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    alternative: str = "two-sided",
) -> Dict[str, Any]:
    """Paired two-sample Wilcoxon signed-rank test with rank-biserial r and Cohen's dz effect sizes."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or len(a) == 0:
        raise ValueError("scores_a and scores_b must be non-empty 1D sequences of equal length.")

    diffs = a - b
    nz_mask = np.abs(diffs) > 1e-12
    n_nonzero = int(np.sum(nz_mask))
    n_ties = int(len(a) - n_nonzero)
    n_pos = int(np.sum(diffs > 1e-12))
    n_neg = int(np.sum(diffs < -1e-12))
    mean_diff = float(np.mean(diffs))
    median_diff = float(np.median(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    cohen_dz = round(float(mean_diff / std_diff), 4) if std_diff > 1e-12 else 0.0

    if n_nonzero == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "mean_diff": 0.0,
            "median_diff": 0.0,
            "rank_biserial_r": 0.0,
            "cohen_dz": 0.0,
            "n_pairs": int(len(a)),
            "n_nonzero": 0,
            "n_ties": n_ties,
            "n_pos": 0,
            "n_neg": 0,
        }

    from scipy.stats import rankdata, wilcoxon

    nz_diffs = diffs[nz_mask]
    ranks = rankdata(np.abs(nz_diffs), method="average")
    w_pos = float(np.sum(ranks[nz_diffs > 0]))
    w_neg = float(np.sum(ranks[nz_diffs < 0]))
    total_rank_sum = 0.5 * float(n_nonzero) * float(n_nonzero + 1)
    rank_biserial_r = round((w_pos - w_neg) / max(1e-12, total_rank_sum), 4)

    res = wilcoxon(diffs, alternative=alternative, zero_method="wilcox")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "mean_diff": round(mean_diff, 4),
        "median_diff": round(median_diff, 4),
        "rank_biserial_r": rank_biserial_r,
        "cohen_dz": cohen_dz,
        "n_pairs": int(len(a)),
        "n_nonzero": n_nonzero,
        "n_ties": n_ties,
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def holm_bonferroni_correction(p_values: Sequence[float]) -> List[float]:
    """Return step-down Holm-Bonferroni family-wise adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, pval) in enumerate(indexed):
        cand = min(1.0, max(0.0, float(pval) * float(m - rank_idx)))
        running_max = max(running_max, cand)
        adj[orig_idx] = running_max
    return adj


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Deterministic paired bootstrap confidence interval for mean block difference (A - B)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or len(a) == 0:
        raise ValueError("scores_a and scores_b must be non-empty 1D sequences of equal length.")
    if not (0.0 < float(ci) < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci!r}")

    diffs = a - b
    n = len(diffs)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(max(1, int(n_boot)), n))
    boot_means = diffs[idx].mean(axis=1)
    alpha = 0.5 * (1.0 - float(ci))
    lo = float(np.quantile(boot_means, alpha))
    hi = float(np.quantile(boot_means, 1.0 - alpha))
    return {
        "mean_diff": round(float(np.mean(diffs)), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "ci_level": float(ci),
        "n_boot": int(n_boot),
        "n_pairs": int(n),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def moving_block_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    stream_lengths: Sequence[int] = (16, 11),
    block_len: int = 3,
    n_boot: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Within-stream circular moving-block bootstrap CI robust to adjacent-day autocorrelation."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or len(a) == 0:
        raise ValueError("scores_a and scores_b must be non-empty 1D sequences of equal length.")
    if sum(int(L) for L in stream_lengths) != len(a) or any(int(L) < 1 for L in stream_lengths):
        raise ValueError(f"stream_lengths={stream_lengths!r} must sum to len(scores)={len(a)}.")
    if int(block_len) < 1:
        raise ValueError(f"block_len must be >= 1, got {block_len!r}")
    if not (0.0 < float(ci) < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci!r}")

    diffs = a - b
    n_b = max(1, int(n_boot))
    rng = np.random.default_rng(int(seed))
    boot_parts: List[np.ndarray] = []
    offset = 0
    for L_raw in stream_lengths:
        L_s = int(L_raw)
        seg = diffs[offset : offset + L_s]
        offset += L_s
        w = min(int(block_len), L_s)
        blk_starts = np.arange(L_s)[:, None]
        blk_offs = np.arange(w)[None, :]
        blocks = seg[(blk_starts + blk_offs) % L_s]
        n_pick = (L_s + w - 1) // w
        pick = rng.integers(0, L_s, size=(n_b, n_pick))
        sampled = blocks[pick].reshape(n_b, n_pick * w)[:, :L_s]
        boot_parts.append(sampled)

    pooled = np.concatenate(boot_parts, axis=1)
    boot_means = pooled.mean(axis=1)
    alpha = 0.5 * (1.0 - float(ci))
    lo = float(np.quantile(boot_means, alpha))
    hi = float(np.quantile(boot_means, 1.0 - alpha))
    return {
        "mean_diff": round(float(np.mean(diffs)), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "ci_level": float(ci),
        "block_len": int(block_len),
        "stream_lengths": [int(L) for L in stream_lengths],
        "n_boot": n_b,
        "n_pairs": int(len(diffs)),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def leave_contiguous_window_out_sensitivity(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    stream_lengths: Sequence[int] = (16, 11),
    window_len: int = 3,
) -> Dict[str, Any]:
    """Leave every contiguous `window_len`-day slice out within each stream and re-run Wilcoxon."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or len(a) == 0:
        raise ValueError("scores_a and scores_b must be non-empty 1D sequences of equal length.")
    if sum(int(L) for L in stream_lengths) != len(a) or any(int(L) < 1 for L in stream_lengths):
        raise ValueError(f"stream_lengths={stream_lengths!r} must sum to len(scores)={len(a)}.")
    if int(window_len) < 1:
        raise ValueError(f"window_len must be >= 1, got {window_len!r}")

    windows: List[Dict[str, Any]] = []
    offset = 0
    for s_idx, L_raw in enumerate(stream_lengths):
        L_s = int(L_raw)
        w = min(int(window_len), L_s)
        for start in range(0, L_s - w + 1):
            keep = np.ones(len(a), dtype=bool)
            keep[offset + start : offset + start + w] = False
            if not np.any(keep):
                continue
            wr = paired_wilcoxon_test(a[keep], b[keep])
            windows.append({
                "stream_index": int(s_idx),
                "window_start_in_stream": int(start),
                "window_len": int(w),
                "n_kept": int(np.sum(keep)),
                "mean_diff": float(wr["mean_diff"]),
                "p_value": float(wr["p_value"]),
            })
        offset += L_s

    worst_p = max(windows, key=lambda r: (r["p_value"], -r["mean_diff"]))
    worst_diff = min(windows, key=lambda r: r["mean_diff"])
    return {
        "full_mean_diff": round(float(np.mean(a - b)), 4),
        "n_windows_tested": len(windows),
        "window_len": int(window_len),
        "min_mean_diff": float(worst_diff["mean_diff"]),
        "max_wilcoxon_p": float(worst_p["p_value"]),
        "worst_window": worst_p,
        "all_p_lt_0p05": bool(all(r["p_value"] < 0.05 for r in windows)),
        "all_diff_positive": bool(all(r["mean_diff"] > 0.0 for r in windows)),
    }


def weighted_block_average(
    per_block: Dict[str, Dict[str, Any]],
    keys: Optional[Sequence[str]] = None,
    metric_keys: Sequence[str] = ("ami", "nmi", "ari"),
) -> Dict[str, Any]:
    """Compute both block-macro and post-count-weighted micro averages across blocks."""
    use_keys: List[str] = list(keys) if keys is not None else sorted(per_block.keys())
    if not use_keys:
        raise ValueError("No block keys provided for weighted_block_average.")

    weights = np.array(
        [
            float(
                per_block[k].get("n_posts")
                or per_block[k].get("audit", {}).get("n_posts")
                or 1
            )
            for k in use_keys
        ],
        dtype=np.float64,
    )
    total_posts = int(np.sum(weights))
    macro: Dict[str, float] = {}
    micro: Dict[str, float] = {}

    for mk in metric_keys:
        vals: List[float] = []
        for k in use_keys:
            rec = per_block[k]
            if mk in rec:
                vals.append(float(rec[mk]))
            elif mk in rec.get("audit", {}):
                vals.append(float(rec["audit"][mk]) * 100.0)
            else:
                raise KeyError(f"Metric {mk!r} missing from block {k!r}.")
        arr = np.asarray(vals, dtype=np.float64)
        macro[mk] = round(float(np.mean(arr)), 2)
        micro[mk] = round(float(np.sum(arr * weights) / max(1.0, float(np.sum(weights)))), 2)

    return {
        "n_blocks": len(use_keys),
        "total_posts": total_posts,
        "macro": macro,
        "micro_weighted": micro,
    }


def summarize_backend_cost(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    cold_wall_sec: Optional[float] = None,
    call_latencies_sec: Optional[Sequence[float]] = None,
    input_usd_per_1m: float = 0.0,
    output_usd_per_1m: float = 0.0,
    gpu_usd_per_hour: float = 0.0,
    tokenizer_name: str = "unspecified",
    is_cached_replay: bool = False,
) -> Dict[str, Any]:
    """Summarize backend monetary cost and latency while guarding against cached-replay bias."""
    pt = max(0, int(prompt_tokens))
    ct = max(0, int(completion_tokens))
    api_usd = (pt / 1_000_000.0) * float(input_usd_per_1m) + (ct / 1_000_000.0) * float(output_usd_per_1m)

    eff_cold_wall: Optional[float] = None if is_cached_replay else (float(cold_wall_sec) if cold_wall_sec is not None else None)
    gpu_hours = (eff_cold_wall / 3600.0) if eff_cold_wall is not None else 0.0
    gpu_usd = gpu_hours * float(gpu_usd_per_hour)

    lat_p50: Optional[float] = None
    lat_p95: Optional[float] = None
    lat_mean: Optional[float] = None
    if not is_cached_replay and call_latencies_sec:
        lats = np.asarray(call_latencies_sec, dtype=np.float64)
        if len(lats) > 0:
            lat_p50 = round(float(np.percentile(lats, 50)), 4)
            lat_p95 = round(float(np.percentile(lats, 95)), 4)
            lat_mean = round(float(np.mean(lats)), 4)

    return {
        "tokenizer_name": tokenizer_name,
        "tokens_cross_tokenizer_comparable": False,
        "is_cached_replay": bool(is_cached_replay),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_tokens": pt + ct,
        "api_usd": round(float(api_usd), 4),
        "gpu_hours": round(float(gpu_hours), 4),
        "gpu_usd": round(float(gpu_usd), 4),
        "total_usd": round(float(api_usd + gpu_usd), 4),
        "cold_wall_sec": round(float(eff_cold_wall), 2) if eff_cold_wall is not None else None,
        "latency_p50_sec": lat_p50,
        "latency_p95_sec": lat_p95,
        "mean_latency_sec": lat_mean,
    }
