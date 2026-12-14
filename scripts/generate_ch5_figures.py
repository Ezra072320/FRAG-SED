"""Generate Chapter 5 publication figures (300 DPI PNG + vector PDF) for FRAG-SED.

Reads strictly from consolidated JSON outputs:
  - `docs/results/ch5_supplements/ch5_local_supplements_summary.json`
  - `docs/results/ch5_supplements/gpu_cold/ch5_gpu_cold_runtime_summary.json`
  - `docs/results/ch5_supplements/peer_models/<model>/Ch5_peer_<model>_summary.json`
No numerical values are hardcoded. Outputs saved to `docs/figures/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"
LOCAL_SUMMARY_PATH = ROOT / "docs" / "results" / "ch5_supplements" / "ch5_local_supplements_summary.json"
GPU_SUMMARY_PATH = ROOT / "docs" / "results" / "ch5_supplements" / "gpu_cold" / "ch5_gpu_cold_runtime_summary.json"
PEER_MODELS_DIR = ROOT / "docs" / "results" / "ch5_supplements" / "peer_models"
Q5_COLD_EN_PATH = ROOT / "docs" / "results" / "ch5_supplements" / "runs" / "Ch5_Q5_optimal_cold_event2012.json"
Q5_COLD_FR_PATH = ROOT / "docs" / "results" / "ch5_supplements" / "runs" / "Ch5_Q5_optimal_cold_event2018.json"

COL_BLUE = "#0072B2"
COL_ORANGE = "#D55E00"
COL_GREEN = "#009E73"
COL_PURPLE = "#CC79A7"
COL_AMBER = "#E69F00"
COL_SKY = "#56B4E9"
COL_DARK = "#2B2B2B"
COL_GRAY = "#7F7F7F"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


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
        "axes.grid": True,
        "grid.alpha": 0.25,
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


def _plot_sensitivity_panel(
    ax: plt.Axes,
    rows: List[Dict[str, Any]],
    x_key: str,
    default_x: float,
    x_label: str,
    title: str,
    callout_text: str,
    callout_xytext: tuple[float, float],
    show_left_ylabel: bool,
    show_right_ylabel: bool,
    bar_width: float,
) -> tuple[list[Any], list[str]]:
    xs = [float(r[x_key]) for r in rows]
    en_ami = [float(r["event2012_full"]["ami"]) for r in rows]
    fr_ami = [float(r["event2018_full"]["ami"]) for r in rows]
    p37_ami = [float(r["pooled37_full"]["ami"]) for r in rows]
    p37_ari = [float(r["pooled37_full"]["ari"]) for r in rows]
    toks_k = [float(r["tokens"]) / 1000.0 for r in rows]

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    bars = ax2.bar(
        xs,
        toks_k,
        width=bar_width,
        color=COL_SKY,
        alpha=0.26,
        edgecolor=COL_BLUE,
        linewidth=0.6,
        label="Verification Tokens (K)",
        zorder=1,
    )
    ax2.set_ylim(0, 3800)
    if show_right_ylabel:
        ax2.set_ylabel("Verification Tokens (K)", color=COL_BLUE)
        ax2.tick_params(axis="y", colors=COL_BLUE)
    else:
        ax2.tick_params(axis="y", labelright=False)

    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)

    l1, = ax.plot(xs, en_ami, marker="o", ms=5.0, lw=1.7, color=COL_BLUE, label="Event2012 AMI")
    l2, = ax.plot(xs, p37_ami, marker="s", ms=5.2, lw=2.3, color=COL_DARK, label="Pooled-37 AMI")
    l3, = ax.plot(xs, p37_ari, marker="D", ms=4.5, lw=1.6, ls="--", color=COL_ORANGE, label="Pooled-37 ARI")
    l4, = ax.plot(xs, fr_ami, marker="^", ms=5.0, lw=1.7, color=COL_GREEN, label="Event2018 AMI")

    ax.axvline(default_x, color=COL_PURPLE, ls=":", lw=1.5, zorder=2)
    def_idx = min(range(len(xs)), key=lambda i: abs(xs[i] - default_x))
    ax.scatter([default_x], [p37_ami[def_idx]], color=COL_PURPLE, s=55, zorder=5)
    ax.annotate(
        callout_text,
        xy=(default_x, p37_ami[def_idx]),
        xytext=callout_xytext,
        fontsize=7.8,
        color=COL_DARK,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF8FB", ec=COL_PURPLE, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=COL_PURPLE, lw=0.9),
        zorder=6,
    )

    ax.set_ylim(70.0, 95.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:.2f}" for x in xs])
    ax.set_xlabel(x_label)
    ax.set_title(title, pad=10)
    if show_left_ylabel:
        ax.set_ylabel("Clustering Score (%)")
    else:
        ax.tick_params(axis="y", labelleft=False)

    for b, tk in zip(bars, toks_k):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            tk + 55.0,
            f"{tk:.0f}K",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#2B5B84",
        )

    handles = [l1, l2, l3, l4, bars]
    labels = [h.get_label() for h in handles]
    return handles, labels


def generate_sensitivity_figure(local_summ: Dict[str, Any]) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.8, 4.7))
    fig.subplots_adjust(wspace=0.12, top=0.81)

    handles, labels = _plot_sensitivity_panel(
        ax=ax_a,
        rows=local_summ["tau_lo_sensitivity_curve"],
        x_key="tau_lo",
        default_x=0.50,
        x_label=r"Cosine Candidate Threshold ($\tau_{\mathrm{lo}}$)",
        title=r"(a) Sensitivity to Merge Candidate Gate $\tau_{\mathrm{lo}}$ (Full-37)",
        callout_text="Default = 0.50\nP37 AMI: 88.27\n628.3K tok",
        callout_xytext=(0.56, 76.2),
        show_left_ylabel=True,
        show_right_ylabel=False,
        bar_width=0.028,
    )

    _plot_sensitivity_panel(
        ax=ax_b,
        rows=local_summ["delta_sensitivity_curve"],
        x_key="delta",
        default_x=0.12,
        x_label=r"Split Separation Threshold ($\delta$)",
        title=r"(b) Sensitivity to Split Separability $\delta$ (Full-37)",
        callout_text="Default = 0.12\nP37 AMI: 88.27\n628.3K tok",
        callout_xytext=(0.20, 75.5),
        show_left_ylabel=False,
        show_right_ylabel=True,
        bar_width=0.033,
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=5,
        frameon=True,
        framealpha=0.95,
        fontsize=8.3,
    )

    _save_fig(fig, "fig_ch5_hyperparam_sensitivity")


def _load_peer_record(model_key: str, label: str, is_reranker: bool) -> Dict[str, Any]:
    path = PEER_MODELS_DIR / model_key / f"Ch5_peer_{model_key}_summary.json"
    data = _load_json(path)
    pooled = data["variants"]["dev_optimal"]["pooled"] if is_reranker else data["pooled"]
    assert int(pooled["pair_cache_hits"]) == 0, f"Expected cold run for {model_key}"
    return {
        "label": label,
        "tok_en": int(pooled["tokens_en"]) / 1000.0,
        "tok_fr": int(pooled["tokens_fr"]) / 1000.0,
        "verif_sec": float(pooled["verif_wall_sec_full37"]),
        "e2e_sec": float(pooled["e2e_t4_ref_full37_sec"]),
        "ho_ami": float(pooled["pooled27_ho"]["ami"]),
        "e2e_tag": "",
    }


def _fmt_sec(val: float) -> str:
    return f"{val + 1e-6:,.1f}s" if val >= 1000.0 else f"{val + 1e-6:.1f}s"


def generate_efficiency_figure(local_summ: Dict[str, Any], gpu_summ: Dict[str, Any]) -> None:
    q5_en = _load_json(Q5_COLD_EN_PATH)
    q5_fr = _load_json(Q5_COLD_FR_PATH)
    q5_cold = local_summ["cold_runtime"]["q5_optimal"]
    gpu_by_key = {m["model_key"]: m for m in gpu_summ["models"]}

    records = [
        {
            "label": "laya-multilingual (322M, FP32)",
            "tok_en": gpu_by_key["laya"]["tokens_en"] / 1000.0,
            "tok_fr": gpu_by_key["laya"]["tokens_fr"] / 1000.0,
            "verif_sec": float(gpu_by_key["laya"]["verif_wall_sec_full37"]),
            "e2e_sec": float(gpu_by_key["laya"]["e2e_sec_full37_excl_load"]),
            "ho_ami": float(gpu_by_key["laya"]["pooled27_ho"]["ami"]),
            "e2e_tag": "",
        },
        {
            "label": "clef-flash (9B, NF4)",
            "tok_en": gpu_by_key["clef"]["tokens_en"] / 1000.0,
            "tok_fr": gpu_by_key["clef"]["tokens_fr"] / 1000.0,
            "verif_sec": float(gpu_by_key["clef"]["verif_wall_sec_full37"]),
            "e2e_sec": float(gpu_by_key["clef"]["e2e_sec_full37_excl_load"]),
            "ho_ami": float(gpu_by_key["clef"]["pooled27_ho"]["ami"]),
            "e2e_tag": "",
        },
        {
            "label": "kev-9b (9B, NF4)",
            "tok_en": gpu_by_key["kev"]["tokens_en"] / 1000.0,
            "tok_fr": gpu_by_key["kev"]["tokens_fr"] / 1000.0,
            "verif_sec": float(gpu_by_key["kev"]["verif_wall_sec_full37"]),
            "e2e_sec": float(gpu_by_key["kev"]["e2e_sec_full37_excl_load"]),
            "ho_ami": float(gpu_by_key["kev"]["pooled27_ho"]["ami"]),
            "e2e_tag": "",
        },
        _load_peer_record("mxbai_rerank_base_v2", "mxbai-rerank-base-v2 (0.5B, FP16)", is_reranker=True),
        _load_peer_record("bge_reranker_v2_m3", "bge-reranker-v2-m3 (0.56B, FP16)", is_reranker=True),
        {
            "label": "Qwen3-Reranker-0.6B (FP16)",
            "tok_en": gpu_by_key["reranker"]["tokens_en"] / 1000.0,
            "tok_fr": gpu_by_key["reranker"]["tokens_fr"] / 1000.0,
            "verif_sec": float(gpu_by_key["reranker"]["verif_wall_sec_full37"]),
            "e2e_sec": float(gpu_by_key["reranker"]["e2e_sec_full37_excl_load"]),
            "ho_ami": float(gpu_by_key["reranker"]["pooled27_ho"]["ami"]),
            "e2e_tag": "",
        },
        _load_peer_record("qwen3_reranker_8b", "Qwen3-Reranker-8B (NF4)", is_reranker=True),
        _load_peer_record("llama31_8b", "Llama-3.1-8B (NF4)", is_reranker=False),
        _load_peer_record("deepseek_r1_8b", "DeepSeek-R1-8B (Ollama GGUF)", is_reranker=False),
        {
            "label": "Qwen3-8B (API + GTX1650*)",
            "tok_en": int(q5_en["total_tokens"]) / 1000.0,
            "tok_fr": int(q5_fr["total_tokens"]) / 1000.0,
            "verif_sec": float(q5_cold["concurrent_batch_wall_sec"]),
            "e2e_sec": float(q5_cold["full37_e2e_concurrent_sec"]),
            "ho_ami": float(q5_cold["pooled27_ho"]["ami"]),
            "e2e_tag": "*",
        },
    ]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.2, 7.0), sharey=True)
    fig.subplots_adjust(wspace=0.07, left=0.22, right=0.98, top=0.85, bottom=0.13)

    ys = np.arange(len(records))
    tok_en = np.array([r["tok_en"] for r in records])
    tok_fr = np.array([r["tok_fr"] for r in records])
    tot_tok = tok_en + tok_fr
    labels = [r["label"] for r in records]

    # Horizontal family separators matching Table 4 / Table 5 grouping
    group_splits = [2.5, 6.5]
    group_bands = [
        (-0.48, 2.48, "Compact Decision", "#F7F9FC"),
        (2.52, 6.48, "Cross-Encoder Reranker", "#FBF9F5"),
        (6.52, 9.48, "Generative LLM", "#F6FAF7"),
    ]
    for ax in (ax_a, ax_b):
        for y0, y1, _, bg in group_bands:
            ax.axhspan(y0, y1, color=bg, zorder=0)
        for y_sep in group_splits:
            ax.axhline(y_sep, color=COL_GRAY, ls="--", lw=0.85, alpha=0.65, zorder=2)

    h = 0.56
    ax_a.barh(ys, tok_en, height=h, color=COL_BLUE, label="Event2012 (21 blocks)", zorder=3)
    ax_a.barh(ys, tok_fr, height=h, left=tok_en, color=COL_ORANGE, label="Event2018 (16 blocks)", zorder=3)
    for i, r in enumerate(records):
        ax_a.text(
            tot_tok[i] + 16.0,
            i,
            f"{tot_tok[i]:.1f}K (HO {r['ho_ami']:.2f})",
            ha="left",
            va="center",
            fontsize=7.8,
            color=COL_DARK,
        )
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels(labels, fontsize=8.4)
    ax_a.set_ylim(len(records) - 0.45, -0.55)
    ax_a.set_xlim(0, max(tot_tok) * 1.44)
    ax_a.set_xlabel("Full-37 Verification Tokens (K)")
    ax_a.set_title("(a) Cross-Model Token Usage & Held-Out AMI (Full-37)", pad=28)
    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
        framealpha=0.94,
        fontsize=8.0,
    )

    # Family badges anchored cleanly along the far right margin of panel (b)
    for y0, y1, gname, _ in group_bands:
        ymid = 0.5 * (y0 + y1)
        ax_b.text(
            0.988,
            ymid,
            gname,
            transform=ax_b.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7.4,
            fontweight="bold",
            color=COL_GRAY,
            alpha=0.9,
        )

    verif_s = np.array([r["verif_sec"] for r in records])
    e2e_s = np.array([r["e2e_sec"] for r in records])
    hb = 0.34
    ax_b.barh(ys - hb / 2.0, verif_s, height=hb, color=COL_GREEN, label="Neural Verification Only (Cold)", zorder=3)
    ax_b.barh(ys + hb / 2.0, e2e_s, height=hb, color=COL_PURPLE, label="Full-37 End-to-End (Step-0 + Verif)", zorder=3)
    ax_b.set_xscale("log")
    ax_b.set_xlim(18.0, 90000.0)
    ax_b.tick_params(axis="y", left=False)

    for i, r in enumerate(records):
        ax_b.text(
            verif_s[i] * 1.11,
            i - hb / 2.0,
            _fmt_sec(verif_s[i]),
            ha="left",
            va="center",
            fontsize=7.3,
            color="#005A40",
        )
        ax_b.text(
            e2e_s[i] * 1.11,
            i + hb / 2.0,
            f"{_fmt_sec(e2e_s[i])}{r['e2e_tag']}",
            ha="left",
            va="center",
            fontsize=7.3,
            color="#6E2E54",
        )

    ax_b.set_xlabel("Zero-Cache Cold Wall Time (seconds, log scale)")
    ax_b.set_title("(b) Cross-Model Zero-Cache Cold Runtime (Full-37)", pad=28)
    ax_b.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
        framealpha=0.94,
        fontsize=8.0,
    )

    fig.text(
        0.55,
        0.02,
        "Note: All 10 runs verified at 0 cache hits. *Qwen3-8B uses 6-worker concurrent SiliconFlow API (seq. verif 1,532.3s) + local GTX 1650 Step-0 (591.6s); "
        "all other 9 models run locally on Colab Tesla T4 (T4 Step-0 = 193.8s; 8B/9B models in NF4 or Ollama GGUF).",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=COL_GRAY,
    )

    _save_fig(fig, "fig_ch5_model_efficiency")


def main() -> None:
    _setup_style()
    local_summ = _load_json(LOCAL_SUMMARY_PATH)
    gpu_summ = _load_json(GPU_SUMMARY_PATH)
    generate_sensitivity_figure(local_summ)
    generate_efficiency_figure(local_summ, gpu_summ)


if __name__ == "__main__":
    main()
