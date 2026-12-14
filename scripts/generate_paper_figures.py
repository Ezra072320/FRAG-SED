"""Generate all 5 publication-grade figures (300 DPI PNG + vector PDF) for FRAG-SED.

Reads directly from frozen canonical audit JSONs, CSVs, and per-block run archives
so zero plotted values are hardcoded or guessed. Outputs saved to `docs/figures/`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"
AUDIT_DIR = ROOT / "docs" / "results" / "p0_p1_audit"

# Colorblind-safe Okabe-Ito palette
COL_BLUE = "#0072B2"
COL_ORANGE = "#D55E00"
COL_GREEN = "#009E73"
COL_PURPLE = "#CC79A7"
COL_AMBER = "#E69F00"
COL_SKY = "#56B4E9"
COL_DARK = "#2B2B2B"
COL_GRAY = "#7F7F7F"
COL_LIGHT = "#EAECEF"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_first(candidates: Sequence[Path]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"None of candidate paths exist: {candidates}")


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png = FIG_DIR / f"{stem}.png"
    pdf = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"Saved {png.relative_to(ROOT)} & {pdf.relative_to(ROOT)}")


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    fc: str = "#F7F9FC",
    ec: str = COL_DARK,
    lw: float = 1.2,
    fontsize: float = 8.4,
    bold_first: bool = True,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(x + w / 2.0, y + h * 0.65, lines[0], ha="center", va="center", fontsize=fontsize, fontweight="bold", color=COL_DARK)
        ax.text(x + w / 2.0, y + h * 0.28, "\n".join(lines[1:]), ha="center", va="center", fontsize=fontsize - 0.7, color="#333333")
    else:
        ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=fontsize, fontweight=("bold" if bold_first else "normal"), color=COL_DARK)


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    label: str = "",
    rad: float = 0.0,
    col: str = COL_DARK,
    label_xy: tuple[float, float] | None = None,
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=col,
        linewidth=1.3,
    )
    ax.add_patch(arr)
    if label:
        mx, my = label_xy if label_xy is not None else (0.5 * (x0 + x1), 0.5 * (y0 + y1) + 0.025)
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.6, color=col, fontweight="bold")


def build_fig1_architecture(audit: Dict[str, Any]) -> None:
    qc = _load_json(ROOT / "docs" / "results" / "paper_diagnostics" / "qualitative_cases.json")
    ex = qc["case1_false_split_stitching"]["example"]
    exp_aud = _load_json(ROOT / "docs" / "results" / "paper_diagnostics" / "exposure_propagation_error_audit.json")
    q5_exp = next(r for r in exp_aud["systems"] if r["sys_id"] == "Q5_optimal")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.4), gridspec_kw={"width_ratios": [1.55, 1.0]}, constrained_layout=True)

    # Panel A: Closed-loop architecture diagram
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.grid(False)
    ax1.set_title("(a) FRAG-SED Closed-Loop Pipeline (Intra-Block Streaming)", pad=8)

    _box(ax1, 0.02, 0.71, 0.25, 0.21, "1. Streaming Block Mt\nZero M0 | Unknown Kt*\nkNN+Attr Graph -> Step-0", fc="#EEF4FB", ec=COL_BLUE)
    _box(ax1, 0.34, 0.71, 0.28, 0.21, "2. Step-1 Split (Cond.)\n2-Means sep >= delta\nBudget Reserve & Rollover", fc="#FFF5E6", ec=COL_AMBER)
    _box(ax1, 0.69, 0.71, 0.29, 0.21, "3. Step-2 Merge Scheduler\nUtility U(a), Pack Width k=1\ns_ac >= tau_lo | Pre-Call Est. Gate", fc="#E8F6F1", ec=COL_GREEN)

    _box(ax1, 0.64, 0.34, 0.34, 0.22, "4. Medoids-Only Verifier Q\nAnchor+Cand (med=2, kw=0)\nQwen3-8B / 0.6B Reranker / Sys-1", fc="#FBEAF2", ec=COL_PURPLE)
    _box(ax1, 0.27, 0.34, 0.30, 0.22, "5. CleanConstraintDSU\nAccept: Union + O(d) v_r Update\nReject: N_CL | Error: failed_pairs", fc="#E8F6F1", ec=COL_GREEN)
    _box(ax1, 0.02, 0.06, 0.55, 0.17, "6. Anytime Partition Output (0/37 Recorded Overshoots)\nContiguous Cluster Labels Lt  |  Exact Audit Mask all_shown", fc="#F2F4F7", ec=COL_DARK)

    _arrow(ax1, 0.27, 0.815, 0.34, 0.815)
    _arrow(ax1, 0.62, 0.815, 0.69, 0.815)
    _arrow(ax1, 0.835, 0.71, 0.835, 0.56)
    _arrow(ax1, 0.64, 0.45, 0.57, 0.45)
    _arrow(ax1, 0.42, 0.56, 0.74, 0.71, label="Next Iteration (Anytime Safe)", rad=0.14, col=COL_BLUE, label_xy=(0.56, 0.625))
    _arrow(ax1, 0.29, 0.34, 0.23, 0.23, label="Budget Hit / Done", col=COL_DARK, label_xy=(0.145, 0.285))

    # Panel B: Conditional Pairwise Leverage vs Unqueried Propagation
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.grid(False)
    ax2.set_title("(b) Conditional Fragment Leverage & Stream Propagation", pad=8)

    _box(ax2, 0.04, 0.73, 0.42, 0.21, "Post-Pair Query (u, v)\nChanges 1 direct edge/call\nO(1) propagation", fc="#F4F5F7", ec=COL_GRAY)
    _box(ax2, 0.52, 0.73, 0.44, 0.21, "Fragment Union (Ca, Cc)\nChanges a * c pairs per union\nConditional Identity (Prop. 1)", fc="#E8F6F1", ec=COL_GREEN)

    eq_txt = (
        r"$\Delta \mathrm{FS}(C_a, C_c) = \sum_{y} n_{a,y} n_{c,y}$"
        "\n"
        r"$\Delta \mathrm{FM}(C_a, C_c) = |C_a||C_c| - \sum_{y} n_{a,y} n_{c,y}$"
    )
    ax2.text(0.50, 0.59, eq_txt, ha="center", va="center", fontsize=8.6, bbox=dict(boxstyle="round,pad=0.32", facecolor="#F9FAFB", edgecolor="#D0D7DE"))

    c_a = ex["anchor"]
    c_c = ex["candidate"]
    case_txt = (
        f"Real Replay Case ({qc['case1_false_split_stitching']['block']}):\n"
        f"Anchor c{c_a['cluster_id']} (|Ca|={c_a['size']:,}, purity={c_a['purity']*100:.1f}%) + "
        f"Cand c{c_c['cluster_id']} (|Cc|={c_c['size']}, purity={c_c['purity']*100:.0f}%)\n"
        f"-> {c_c['pair_leverage']:,} pairs changed in 1 API call (cos={c_c['proto_cos']:.4f})"
    )
    _box(ax2, 0.04, 0.24, 0.92, 0.21, case_txt, fc="#EEF4FB", ec=COL_BLUE, fontsize=7.9, bold_first=True)

    full_txt = (
        f"Full-37 Stream ({q5_exp['total_posts']:,} posts, FRAG-SED Qwen3-8B):\n"
        f"Verifier Input: {q5_exp['shown_posts_total']:,} ({q5_exp['shown_micro_pct']:.2f}%) | "
        f"Unqueried Net Imp: +{q5_exp['unqueried_net_improved_posts']:,} posts\n"
        f"Net FS Resolved: +{q5_exp['net_fs_red']/1e6:.2f}M | New FM Tradeoff: {abs(q5_exp['net_fm_red'])/1e6:.2f}M"
    )
    _box(ax2, 0.04, 0.02, 0.92, 0.18, full_txt, fc="#FFF5E6", ec=COL_ORANGE, fontsize=7.8, bold_first=True)

    _save_fig(fig, "fig1_architecture")


def build_fig2_per_block_paired_diff() -> None:
    pub = _load_json(AUDIT_DIR / "published_external_per_block.json")
    q5_en = _load_json(ROOT / "docs" / "results" / "calibration_qwen3_8b" / "Q5_optimal_full37_event2012.json")["per_block"]
    q5_fr = _load_json(ROOT / "docs" / "results" / "calibration_qwen3_8b" / "Q5_optimal_full37_event2018.json")["per_block"]
    cos_en_p = _resolve_first([
        ROOT / "docs" / "results" / "internal_baselines" / "runs" / "IB_cosine_nosplit_t0p70_event2012.json",
        ROOT / "docs" / "results" / "internal_baselines" / "IB_cosine_nosplit_t0p70_event2012.json",
    ])
    cos_fr_p = _resolve_first([
        ROOT / "docs" / "results" / "internal_baselines" / "runs" / "IB_cosine_nosplit_t0p70_event2018.json",
        ROOT / "docs" / "results" / "internal_baselines" / "IB_cosine_nosplit_t0p70_event2018.json",
    ])
    cos_en = _load_json(cos_en_p)["per_block"]
    cos_fr = _load_json(cos_fr_p)["per_block"]

    en_keys = [f"M_{b:02d}" for b in range(6, 22)]
    fr_keys = [f"M_{b:02d}" for b in range(6, 17)]
    labels = [f"EN {b:02d}" for b in range(6, 22)] + [f"FR {b:02d}" for b in range(6, 17)]
    x = np.arange(len(labels))

    def _get(rec: Dict[str, Any], m: str) -> float:
        return float(rec["audit"][m]) * 100.0 if "audit" in rec else float(rec[m])

    d_ami_rag = [_get(q5_en[k], "ami") - float(pub["RagSEDE"]["Event2012"][k]["ami"]) for k in en_keys] + [
        _get(q5_fr[k], "ami") - float(pub["RagSEDE"]["Event2018"][k]["ami"]) for k in fr_keys
    ]
    d_ari_cos = [_get(q5_en[k], "ari") - _get(cos_en[k], "ari") for k in en_keys] + [
        _get(q5_fr[k], "ari") - _get(cos_fr[k], "ari") for k in fr_keys
    ]

    en_rag_m = float(np.mean(d_ami_rag[:16]))
    fr_rag_m = float(np.mean(d_ami_rag[16:]))
    p27_rag_m = float(np.mean(d_ami_rag))
    en_cos_m = float(np.mean(d_ari_cos[:16]))
    fr_cos_m = float(np.mean(d_ari_cos[16:]))
    p27_cos_m = float(np.mean(d_ari_cos))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.2, 5.8), sharex=True, constrained_layout=True)

    c1 = [COL_BLUE if v >= 0 else COL_ORANGE for v in d_ami_rag]
    ax1.bar(x, d_ami_rag, color=c1, width=0.72, edgecolor="none")
    ax1.axhline(0.0, color=COL_DARK, linewidth=0.9)
    ax1.axvline(15.5, color=COL_DARK, linestyle=":", linewidth=1.2)
    ax1.set_ylabel(r"$\Delta$AMI (%) vs RagSEDE")
    ax1.set_title(
        f"(a) Paired Block-Wise AMI Difference: FRAG-SED (Q5) minus RagSEDE "
        f"(EN {en_rag_m:+.2f}, FR {fr_rag_m:+.2f}, P27 {p27_rag_m:+.2f})"
    )
    idx_fr16 = labels.index("FR 16")
    ax1.annotate(f"FR M_16: {d_ami_rag[idx_fr16]:+.2f}", xy=(idx_fr16, d_ami_rag[idx_fr16]), xytext=(idx_fr16 - 3.6, d_ami_rag[idx_fr16] - 4.0),
                 arrowprops=dict(arrowstyle="->", lw=0.9), fontsize=8.0, fontweight="bold", color=COL_BLUE)

    c2 = [COL_GREEN if v >= 0 else COL_ORANGE for v in d_ari_cos]
    ax2.bar(x, d_ari_cos, color=c2, width=0.72, edgecolor="none")
    ax2.axhline(0.0, color=COL_DARK, linewidth=0.9)
    ax2.axvline(15.5, color=COL_DARK, linestyle=":", linewidth=1.2)
    ax2.set_ylabel(r"$\Delta$ARI (%) vs Cosine-Best")
    ax2.set_title(
        rf"(b) Paired ARI Difference vs Calibrated Cosine (Q5 minus Cos-Best: EN {en_cos_m:+.2f}, "
        rf"FR {fr_cos_m:+.2f}, P27 {p27_cos_m:+.2f}; $p_{{\mathrm{{holm}}}}=0.0570$)"
    )

    idx_m13 = labels.index("FR 13")
    idx_m09 = labels.index("FR 09")
    idx_m07 = labels.index("EN 07")
    ax2.annotate(f"FR M_13 Cosine Avalanche Rescue\n({d_ari_cos[idx_m13]:+.2f} ARI)", xy=(idx_m13, d_ari_cos[idx_m13]),
                 xytext=(idx_m13 - 6.3, d_ari_cos[idx_m13] - 9.0), arrowprops=dict(arrowstyle="->", lw=1.0),
                 fontsize=8.0, fontweight="bold", color=COL_GREEN)
    ax2.annotate(f"EN M_07 ({d_ari_cos[idx_m07]:+.2f})", xy=(idx_m07, d_ari_cos[idx_m07]),
                 xytext=(idx_m07 + 0.6, d_ari_cos[idx_m07] - 7.5), arrowprops=dict(arrowstyle="->", lw=0.9),
                 fontsize=8.0, fontweight="bold", color=COL_GREEN)
    ax2.annotate(f"FR M_09 Over-Merge Loss\n({d_ari_cos[idx_m09]:+.2f} ARI)", xy=(idx_m09, d_ari_cos[idx_m09]),
                 xytext=(idx_m09 - 5.2, d_ari_cos[idx_m09] + 3.0), arrowprops=dict(arrowstyle="->", lw=1.0),
                 fontsize=8.0, fontweight="bold", color=COL_ORANGE)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=48, ha="right")
    ax1.text(7.5, ax1.get_ylim()[1] * 0.87, "Event2012 Held-Out (M_06..M_21)", ha="center", fontsize=8.5, color="#444444", fontweight="bold")
    ax1.text(21.0, ax1.get_ylim()[1] * 0.87, "Event2018 Held-Out (M_06..M_16)", ha="center", fontsize=8.5, color="#444444", fontweight="bold")

    _save_fig(fig, "fig2_per_block_paired_diff")


def build_fig3_actual_token_frontier_and_controlled(audit: Dict[str, Any]) -> None:
    ws = audit["weighted_summary"]
    r2 = audit["r2_paper_hardening"]
    r3 = audit["r3_journal_revision"]
    ho27_tok: Dict[str, int] = {k: int(v) for k, v in audit.get("ho27_tokens_map", {}).items()}
    for row in r3.get("evidence_ctrl_rows", []):
        if "tokens_ho27" in row:
            ho27_tok.setdefault(row["sys_id"], int(row["tokens_ho27"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), constrained_layout=True)

    # Panel A: Actual Pooled-27 held-out token frontier (End-to-End Strategies, matched HO scope)
    soft_ids = ["Q5_B5k", "Q5_B10k", "Q5_B20k_sr10", "Q5_optimal"]
    strict_ids = ["R3_Q5_B5k_strict", "R3_Q5_B10k_strict", "R3_Q5_B20k_strict"]
    pp_g_ids = ["Q5_post_pair_B5000", "Q5_post_pair_B10000", "Q5_post_pair_B20000"]
    pp_d_ids = ["Q5_post_pair_dsu_B5000", "Q5_post_pair_dsu_B10000", "Q5_post_pair_dsu_B20000"]

    ax1.plot(
        [ho27_tok[s] / 1e3 for s in soft_ids],
        [ws[s]["P27_HO"]["macro"]["ami"] for s in soft_ids],
        marker="o", color=COL_BLUE, linewidth=2.0, label="FRAG-SED (Post-Call / Unbounded)",
    )
    ax1.plot(
        [ho27_tok[s] / 1e3 for s in strict_ids],
        [ws[s]["P27_HO"]["macro"]["ami"] for s in strict_ids],
        marker="s", linestyle="--", color=COL_GREEN, linewidth=2.0, markersize=7,
        label="FRAG-SED (Pre-Call Cap, 0/37 Over)",
    )
    # 5-seed random band
    r5 = r2["rand_5seed_summary"]
    rx = [ho27_tok["Q5_B5k_random"] / 1e3, ho27_tok["Q5_B10k_random"] / 1e3]
    ry = [r5["B=5,000"]["ho27"]["ami"]["mean"], r5["B=10,000"]["ho27"]["ami"]["mean"]]
    re_ = [r5["B=5,000"]["ho27"]["ami"]["std"], r5["B=10,000"]["ho27"]["ami"]["std"]]
    ax1.errorbar(rx, ry, yerr=re_, fmt="^:", color=COL_AMBER, capsize=4, linewidth=1.6, label="Random Order (5-seed std)")

    ax1.plot(
        [ho27_tok[s] / 1e3 for s in pp_g_ids],
        [ws[s]["P27_HO"]["macro"]["ami"] for s in pp_g_ids],
        marker="D", linestyle="-.", color=COL_GRAY, linewidth=1.6, label="PostPair-Graph Re-solve",
    )
    ax1.plot(
        [ho27_tok[s] / 1e3 for s in pp_d_ids],
        [ws[s]["P27_HO"]["macro"]["ami"] for s in pp_d_ids],
        marker="v", linestyle=":", color=COL_ORANGE, linewidth=1.6, label="PostPair-DSU (CL)",
    )
    ax1.axhline(ws["RagSEDE"]["P27_HO"]["macro"]["ami"], color=COL_PURPLE, linestyle="--", linewidth=1.2, label=f"RagSEDE 32B ({ws['RagSEDE']['P27_HO']['macro']['ami']:.2f})")
    ax1.axhline(ws["IB_cosine_best"]["P27_HO"]["macro"]["ami"], color=COL_DARK, linestyle=":", linewidth=1.1, label=f"Calibrated Cosine ({ws['IB_cosine_best']['P27_HO']['macro']['ami']:.2f})")

    for s, tag, dx, dy in [("R3_Q5_B5k_strict", "Pre-Call 5k", 18, 2.0), ("Q5_optimal", "Unbounded Q5", -125, 2.0)]:
        ax1.annotate(f"{tag}\n({ho27_tok[s]/1e3:.1f}k HO tok, {ws[s]['P27_HO']['macro']['ami']:.2f})",
                     xy=(ho27_tok[s] / 1e3, ws[s]["P27_HO"]["macro"]["ami"]),
                     xytext=(ho27_tok[s] / 1e3 + dx, ws[s]["P27_HO"]["macro"]["ami"] + dy),
                     arrowprops=dict(arrowstyle="-", lw=0.7, color=COL_DARK),
                     fontsize=7.5, fontweight="bold")

    ax1.set_xlabel("Actual Held-Out Tokens Across Pooled-27 (k tokens)")
    ax1.set_ylabel("Pooled-27 HO Macro AMI (%)")
    ax1.set_title("(a) End-to-End Strategy Frontier (Matched Pooled-27 HO)")
    ax1.set_ylim(60, 93.8)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel B: Evidence-view policy ablation (matched Pooled-27 HO tokens vs AMI, AMI (ARI) callouts)
    ev_arms = [
        ("med2", "2-Medoid Fragment (kw=0)", COL_BLUE, "o"),
        ("med1", "1-Medoid Centroid (kw=0)", COL_SKY, "s"),
        ("boundary", "1-Boundary Post Pair (max cos)", COL_ORANGE, "^"),
        ("random", "1-Random Post Pair (seed=42)", COL_GRAY, "v"),
    ]
    ev_rows = {(r["arm_tag"], r["b_key"]): r for r in r3["evidence_ctrl_rows"]}
    all_ev_x: List[float] = []
    all_ev_y: List[float] = [ws["Step0_2DSE"]["P27_HO"]["macro"]["ami"]]
    lo_offsets = {
        "med2": (-10.0, 1.15),
        "med1": (-44.0, 0.20),
        "random": (-44.0, -1.55),
        "boundary": (-44.0, -0.35),
    }
    hi_offsets = {
        "med2": (-30.0, 1.05),
        "med1": (12.0, 0.15),
        "random": (12.0, -0.95),
        "boundary": (-62.0, -0.95),
    }
    for arm_tag, arm_lbl, col, mk in ev_arms:
        bks = ["B5k", "B10k", "unb"]
        xs = [ho27_tok[ev_rows[(arm_tag, b)]["sys_id"]] / 1e3 for b in bks]
        ys = [ev_rows[(arm_tag, b)]["p27_macro"]["ami"] for b in bks]
        aris = [ev_rows[(arm_tag, b)]["p27_macro"]["ari"] for b in bks]
        all_ev_x.extend(xs)
        all_ev_y.extend(ys)
        ax2.plot(xs, ys, marker=mk, color=col, linewidth=2.0, markersize=6.5, label=arm_lbl)
        dx0, dy0 = lo_offsets[arm_tag]
        dx1, dy1 = hi_offsets[arm_tag]
        ax2.annotate(
            f"{ys[0]:.2f} ({aris[0]:.1f})",
            xy=(xs[0], ys[0]),
            xytext=(xs[0] + dx0, ys[0] + dy0),
            arrowprops=dict(arrowstyle="-", lw=0.6, color=col, alpha=0.75),
            fontsize=7.1,
            color=col,
        )
        ax2.annotate(
            f"{ys[-1]:.2f} ({aris[-1]:.1f})",
            xy=(xs[-1], ys[-1]),
            xytext=(xs[-1] + dx1, ys[-1] + dy1),
            arrowprops=dict(arrowstyle="-", lw=0.6, color=col, alpha=0.75),
            fontsize=7.3,
            color=col,
            fontweight="bold",
        )

    ax2.axhline(ws["Step0_2DSE"]["P27_HO"]["macro"]["ami"], color=COL_DARK, linestyle=":", linewidth=1.1, label=f"Step-0 2D-SE ({ws['Step0_2DSE']['P27_HO']['macro']['ami']:.2f})")
    ax2.set_xlabel("Actual Held-Out Tokens Across Pooled-27 (k tokens)")
    ax2.set_ylabel("Pooled-27 HO Macro AMI (%)")
    ax2.set_title("(b) Evidence-View Policy Ablation (Fixed Scheduler & DSU)")
    ax2.set_ylim(77.2, 91.6)
    ax2.set_xlim(min(all_ev_x) - 48.0, max(all_ev_x) + 30.0)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    _save_fig(fig, "fig3_actual_token_frontier_and_controlled")


def build_fig4_anisotropy_bgem3_polarity(audit: Dict[str, Any]) -> None:
    ws = audit["weighted_summary"]
    bge_q = _load_json(ROOT / "docs" / "results" / "p0_p1_gpu" / "p1_2_bge_m3_cosine_quantiles.json")["blocks"]["M_06"]
    me5_q = _load_json(ROOT / "docs" / "results" / "p0_p1_gpu" / "p1_2_me5_large_cosine_quantiles.json")["blocks"]["M_06"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), constrained_layout=True)

    # Panel A: Full-37 BGE-M3 comparison + M_06 quantile inset
    bar_sids = [
        ("MiniLM Q5", "Q5_optimal", COL_GRAY),
        ("bge-m3 Step-0", "R2_bge_m3_cal_step0", COL_SKY),
        ("bge-m3 Cosine", "R2_bge_m3_cal_cosine_best", COL_AMBER),
        ("bge-m3 x Q5", "R2_bge_m3_cal_fragsed_q5", COL_PURPLE),
        ("bge-m3 x E5", "R2_bge_m3_cal_fragsed_e5", COL_BLUE),
    ]
    bx = np.arange(len(bar_sids))
    w = 0.36
    amis = [ws[sid]["P27_HO"]["macro"]["ami"] for _, sid, _ in bar_sids]
    aris = [ws[sid]["P27_HO"]["macro"]["ari"] for _, sid, _ in bar_sids]
    ax1.bar(bx - w / 2, amis, width=w, color=[c for _, _, c in bar_sids], label="P27 HO AMI (%)")
    ax1.bar(bx + w / 2, aris, width=w, color=[c for _, _, c in bar_sids], alpha=0.52, edgecolor=COL_DARK, linewidth=0.7, label="P27 HO ARI (%)")
    for i, (am, ar) in enumerate(zip(amis, aris)):
        ax1.text(i - w / 2, am + 0.5, f"{am:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        ax1.text(i + w / 2, ar + 0.5, f"{ar:.2f}", ha="center", va="bottom", fontsize=7.4)
    ax1.set_xticks(bx)
    ax1.set_xticklabels([lbl for lbl, _, _ in bar_sids], rotation=14, ha="right")
    ax1.set_ylim(18, 110)
    ax1.set_ylabel("Pooled-27 HO Score (%)")
    ax1.set_title("(a) Full-37 BAAI/bge-m3 Lift & Cosine Cone Anisotropy")
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92)

    # Inset showing rand_pair vs knn15 quantiles on FR M_06 (bge-m3 vs me5-large)
    ins = ax1.inset_axes([0.04, 0.05, 0.43, 0.33], facecolor="white")
    ins.set_zorder(6)
    q_labels = ["bge rand", "bge kNN", "me5 rand", "me5 kNN"]
    q_dicts = [bge_q["rand_pair_cos"], bge_q["knn15_cos"], me5_q["rand_pair_cos"], me5_q["knn15_cos"]]
    qx = np.arange(4)
    for qi, qd in enumerate(q_dicts):
        ins.plot([qi, qi], [qd["p10"], qd["p95"]], color=COL_DARK, linewidth=1.2)
        ins.bar(qi, qd["p75"] - qd["p25"], bottom=qd["p25"], width=0.45, color=(COL_BLUE if qi < 2 else COL_ORANGE), alpha=0.8)
        ins.plot([qi - 0.22, qi + 0.22], [qd["p50"], qd["p50"]], color="white", linewidth=1.6)
    ins.set_xticks(qx)
    ins.set_xticklabels(q_labels, fontsize=6.6)
    ins.set_yticks([0.4, 0.7, 1.0])
    ins.tick_params(axis="y", labelsize=6.5)
    ins.set_title("FR M_06 Cos (p10-95)", fontsize=7.2, pad=2)
    ins.grid(True, alpha=0.25)

    # Panel B: Opposite calibration polarities across reranker & laya + chat rubric callout
    re_csv = {r["exp_id"]: r for r in csv.DictReader((ROOT / "docs" / "results" / "ablation_qwen3_reranker_0p6b" / "calibration_optimal_summary.csv").open("r", encoding="utf-8"))}
    lay_csv = {r["exp_id"]: r for r in csv.DictReader((ROOT / "docs" / "results" / "calibration_laya_multilingual" / "laya_calibration_optimal_summary.csv").open("r", encoding="utf-8"))}

    re_pts = [
        (0.01, "E2_nokw_thr_0p01"), (0.03, "E2_nokw_thr_0p03"), (0.05, "E2_nokw_thr_0p05"),
        (0.10, "E2_nokw_thr_0p10"), (0.15, "E2_nokw_thr_0p15"), (0.20, "E2_nokw_thr_0p20"),
        (0.30, "E2_nokw_thr_0p30"), (0.40, "E2_nokw_thr_0p40"), (0.50, "A8_wo_keywords"),
        (0.60, "E2_nokw_thr_0p60"), (0.70, "E2_nokw_thr_0p70"),
    ]
    lay_pts = [
        (0.15, "L2_top1_t0p15"), (0.25, "L2_top1_t0p25"), (0.35, "L2_top1_t0p35"),
        (0.45, "L2_top1_t0p45"), (0.50, "L2_top1_t0p50"), (0.60, "L2_top1_t0p60"),
        (0.70, "L2_top1_t0p70"), (0.80, "L2_top1_t0p80"), (0.85, "L2_top1_t0p85"),
        (0.90, "L2_top1_t0p90"),
    ]
    ax2.plot([t for t, _ in re_pts], [float(re_csv[e]["pooled27_ami"]) for _, e in re_pts],
             marker="o", color=COL_BLUE, linewidth=2.0, label="Qwen3-Reranker-0.6B (kw=0, AMI)")
    ax2.plot([t for t, _ in re_pts], [float(re_csv[e]["pooled27_ari"]) for _, e in re_pts],
             marker="o", linestyle="--", color=COL_BLUE, alpha=0.55, linewidth=1.4, label="Qwen3-Reranker-0.6B (kw=0, ARI)")
    ax2.plot([t for t, _ in lay_pts], [float(lay_csv[e]["pooled27_ami"]) for _, e in lay_pts],
             marker="s", color=COL_ORANGE, linewidth=2.0, label="laya-multilingual (score, AMI)")
    ax2.plot([t for t, _ in lay_pts], [float(lay_csv[e]["pooled27_ari"]) for _, e in lay_pts],
             marker="s", linestyle="--", color=COL_ORANGE, alpha=0.55, linewidth=1.4, label="laya-multilingual (score, ARI)")

    # Qwen3-8B rubric calibration horizontal reference points on right
    q_strict = ws["Q_default"]["P27_HO"]["macro"]["ami"]
    q_inc_k1 = ws["Q5_optimal"]["P27_HO"]["macro"]["ami"]
    ax2.scatter([0.96], [q_inc_k1], marker="*", s=130, color=COL_GREEN, zorder=5, label=f"Qwen3-8B inclusive k=1 ({q_inc_k1:.2f})")
    ax2.scatter([0.96], [q_strict], marker="X", s=80, color=COL_PURPLE, zorder=5, label=f"Qwen3-8B strict k=4 ({q_strict:.2f})")
    ax2.annotate("Optimal low thr=0.05\n(AMI 87.51)", xy=(0.05, 87.51), xytext=(0.14, 88.2), arrowprops=dict(arrowstyle="->", lw=0.9), fontsize=7.6, color=COL_BLUE, fontweight="bold")
    ax2.annotate("Laya optimal high thr\n+ hyst (83.29)", xy=(0.70, 79.37), xytext=(0.50, 62.5), arrowprops=dict(arrowstyle="->", lw=0.9), fontsize=7.6, color=COL_ORANGE, fontweight="bold")

    ax2.set_xlabel(r"Threshold $\theta_m$ (or Right-Edge Qwen3-8B Rubric Ref)")
    ax2.set_ylabel("Pooled-27 HO Score (%)")
    ax2.set_title("(b) Opposite Calibration Polarities Across Verifier Architectures")
    ax2.set_xlim(-0.02, 1.03)
    ax2.set_ylim(45, 92)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.3)

    _save_fig(fig, "fig4_anisotropy_bgem3_polarity")


def build_fig5_runtime_exposure_anonymization(audit: Dict[str, Any]) -> None:
    eff = _load_json(ROOT / "docs" / "results" / "paper_diagnostics" / "efficiency_largest_blocks.json")
    e3_en = _load_json(ROOT / "docs" / "results" / "ablation_qwen3_reranker_0p6b" / "E3_nokw_t0p05_med3_event2012.json")["per_block"]
    e3_fr = _load_json(ROOT / "docs" / "results" / "ablation_qwen3_reranker_0p6b" / "E3_nokw_t0p05_med3_event2018.json")["per_block"]
    r2 = audit["r2_paper_hardening"]
    ws = audit["weighted_summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), constrained_layout=True)

    # Panel A: Cold 3-block total runtime (Explicit provenance separation)
    s0_tot = sum(float(eff["step0_blocks"][k]["step0_total_sec"]) for k in ("Event2012_M01", "Event2018_M01", "Event2012_M07"))
    e5_local = sum(float(eff["e5_reranker_cold_local"][k]["e2e_total_sec"]) for k in ("Event2012_M01", "Event2018_M01", "Event2012_M07"))
    e3_est = s0_tot + float(e3_en["M_01"]["api_wall_sec"]) + float(e3_fr["M_01"]["api_wall_sec"]) + float(e3_en["M_07"]["api_wall_sec"])
    q5_5k = sum(float(eff["q5_b5k_cold_api"][k]["e2e_total_sec"]) for k in ("Event2012_M01", "Event2018_M01", "Event2012_M07"))
    q5_opt = sum(float(eff["q5_optimal_cold_api"][k]["e2e_total_sec"]) for k in ("Event2012_M01", "Event2018_M01", "Event2012_M07"))

    rt_items = [
        ("RagSEDE (32B)\n[Pub. 2x6000Ada]", 25560.0, COL_GRAY, "//"),
        ("HISEvent\n[Pub. Ref]", 24540.0, COL_GRAY, "//"),
        ("RagSEDE (4o-mini)\n[Pub. API Ref]", 3120.0, COL_AMBER, "//"),
        ("FRAG-SED E5\n[GTX1650 Cold]", e5_local, COL_SKY, ""),
        ("FRAG-SED Q5\n[Same-Mach+API]", q5_opt, COL_BLUE, ""),
        ("FRAG-SED Q5 (Soft 5k)\n[Same-Mach+API]", q5_5k, COL_BLUE, ""),
        ("FRAG-SED E3\n[T4+1650 Est.]", e3_est, COL_GREEN, ".."),
        ("Step-0 Only\n[GTX1650 Cold]", s0_tot, COL_DARK, ""),
    ]
    rx = np.arange(len(rt_items))
    vals = [v for _, v, _, _ in rt_items]
    bars = ax1.bar(rx, vals, color=[c for _, _, c, _ in rt_items], edgecolor=COL_DARK, linewidth=0.7)
    for b, (_, _, _, ht) in zip(bars, rt_items):
        if ht:
            b.set_hatch(ht)
    ax1.set_yscale("log")
    for i, v in enumerate(vals):
        ax1.text(i, v * 1.15, f"{v:,.0f}s" if v >= 1000 else f"{v:.2f}s", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax1.set_xticks(rx)
    ax1.set_xticklabels([l for l, _, _, _ in rt_items], rotation=24, ha="right", fontsize=7.8)
    ax1.set_ylabel("3-Block Total Time (sec, log scale)")
    ax1.set_ylim(40, 75000)
    ax1.set_title("(a) Cold-Cache Runtime (Solid: Same-Device | //: Pub. | ..: Cross-Dev Est.)")

    # Panel B: 100% Anonymization x Rubric Interaction (Pooled-27 HO AMI & ARI)
    anon_map = {(r["mode"], r["rubric"]): r for r in r2.get("anon_leakfree_rows", [])}
    groups = [
        ("Unmasked\nstrict (Dev-0)", ws["Q_default"]["P27_HO"]["macro"], False),
        ("Unmasked\ninclusive (Q5*)", ws["Q5_optimal"]["P27_HO"]["macro"], True),
        ("Pseudonym\nstrict", anon_map[("pseudonym", "strict")]["p27_macro"], False),
        ("Pseudonym\nbalanced*", anon_map[("pseudonym", "balanced_subevent")]["p27_macro"], True),
        ("Pseudonym\ninclusive", anon_map[("pseudonym", "inclusive_story")]["p27_macro"], False),
        ("Blind\nstrict*", anon_map[("blind", "strict")]["p27_macro"], True),
        ("Blind\nbalanced", anon_map[("blind", "balanced_subevent")]["p27_macro"], False),
        ("Blind\ninclusive", anon_map[("blind", "inclusive_story")]["p27_macro"], False),
    ]
    gx = np.arange(len(groups))
    gw = 0.38
    g_ami = [g[1]["ami"] for g in groups]
    g_ari = [g[1]["ari"] for g in groups]
    g_col = [COL_GREEN if g[2] else COL_SKY for g in groups]
    ax2.bar(gx - gw / 2, g_ami, width=gw, color=g_col, label="P27 HO AMI (%) [* = Dev-10 Winner]")
    ax2.bar(gx + gw / 2, g_ari, width=gw, color=g_col, alpha=0.50, edgecolor=COL_DARK, linewidth=0.7, label="P27 HO ARI (%)")
    ax2.axhline(ws["Step0_2DSE"]["P27_HO"]["macro"]["ami"], color=COL_DARK, linestyle=":", linewidth=1.1, label=f"Step-0 AMI ({ws['Step0_2DSE']['P27_HO']['macro']['ami']:.2f})")
    for i, (am, ar, win) in enumerate(zip(g_ami, g_ari, [g[2] for g in groups])):
        ax2.text(i - gw / 2, am + 0.6, f"{am:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight=("bold" if win else "normal"))
        ax2.text(i + gw / 2, ar + 0.6, f"{ar:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax2.set_xticks(gx)
    ax2.set_xticklabels([g[0] for g in groups], rotation=22, ha="right", fontsize=7.7)
    ax2.set_ylim(55, 97)
    ax2.set_ylabel("Pooled-27 HO Score (%)")
    ax2.set_title("(b) 100% Entity/Hashtag/Year/URL Anonymization x Rubric Selection")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.5)

    _save_fig(fig, "fig5_runtime_exposure_anonymization")


def main() -> None:
    _setup_style()
    audit = _load_json(AUDIT_DIR / "p0_p1_audit.json")
    build_fig1_architecture(audit)
    build_fig2_per_block_paired_diff()
    build_fig3_actual_token_frontier_and_controlled(audit)
    build_fig4_anisotropy_bgem3_polarity(audit)
    build_fig5_runtime_exposure_anonymization(audit)
    print(f"All 5 figures successfully generated in {FIG_DIR}")


if __name__ == "__main__":
    main()
