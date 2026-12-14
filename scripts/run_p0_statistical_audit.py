"""Offline P0/P1 statistical significance, weighted micro-avg, cost, Dev-objective, Step-0 & hard-block audit.

Reads existing archived JSON/CSV results under `docs/results/` plus locally executed
`results/internal_baselines/` and `results/p0_p1_qwen3_8b/` (when available) without
making any GPU, HF, dataset-encoding, or external API calls.

Outputs:
  - `docs/results/p0_p1_audit/p0_p1_audit.json`
  - `docs/results/p0_p1_audit/wilcoxon_bootstrap_summary.csv`
  - `docs/results/p0_p1_audit/weighted_micro_macro_summary.csv`
  - `docs/results/p0_p1_audit/backend_cost_latency_summary.csv`
  - `docs/P0_P1_AUDIT_REPORT.md`
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frag_sed.baselines import score_dev_metrics
from frag_sed.metrics import (
    holm_bonferroni_correction,
    leave_contiguous_window_out_sensitivity,
    moving_block_bootstrap_ci,
    paired_bootstrap_ci,
    paired_wilcoxon_test,
    summarize_backend_cost,
    weighted_block_average,
)
from frag_sed.partition_cache import canonical_partition_hash

OUT_DIR = ROOT / "docs" / "results" / "p0_p1_audit"
REPORT_MD = ROOT / "docs" / "P0_P1_AUDIT_REPORT.md"

EN_HO_KEYS = [f"M_{b:02d}" for b in range(6, 22)]
EN_FULL_KEYS = [f"M_{b:02d}" for b in range(1, 22)]
FR_HO_KEYS = [f"M_{b:02d}" for b in range(6, 17)]
FR_FULL_KEYS = [f"M_{b:02d}" for b in range(1, 17)]

# Fallback per-block post counts from SocialED splits (used only for external papers lacking n_posts field)
EVENT2012_N_POSTS: Dict[str, int] = {
    "M_01": 8722, "M_02": 1491, "M_03": 1835, "M_04": 2010, "M_05": 1834,
    "M_06": 1276, "M_07": 5278, "M_08": 1560, "M_09": 1363, "M_10": 1096,
    "M_11": 1232, "M_12": 3237, "M_13": 1972, "M_14": 2956, "M_15": 2549,
    "M_16": 910, "M_17": 2676, "M_18": 1887, "M_19": 1399, "M_20": 893,
    "M_21": 2411,
}
EVENT2018_N_POSTS: Dict[str, int] = {
    "M_01": 5356, "M_02": 3186, "M_03": 2644, "M_04": 3179, "M_05": 2662,
    "M_06": 4200, "M_07": 3454, "M_08": 2257, "M_09": 3669, "M_10": 2385,
    "M_11": 2802, "M_12": 2927, "M_13": 4884, "M_14": 3065, "M_15": 2411,
    "M_16": 1107,
}


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_per_block(dname: str, per_block: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    n_map = EVENT2012_N_POSTS if dname == "Event2012" else EVENT2018_N_POSTS
    out: Dict[str, Dict[str, Any]] = {}
    for bkey, rec in sorted(per_block.items()):
        aud = rec.get("audit", {})
        n_posts = rec.get("n_posts") or aud.get("n_posts") or n_map[bkey]
        out[bkey] = {
            "n_posts": int(n_posts),
            "ami": float(aud["ami"]) * 100.0 if "ami" in aud else float(rec["ami"]),
            "nmi": float(aud["nmi"]) * 100.0 if "nmi" in aud else float(rec["nmi"]),
            "ari": float(aud["ari"]) * 100.0 if "ari" in aud else float(rec["ari"]),
            "raw": rec,
        }
    return out


def _pooled_block_dict(entry: Dict[str, Dict[str, Dict[str, Any]]], ho_only: bool = False) -> Dict[str, Dict[str, Any]]:
    pooled: Dict[str, Dict[str, Any]] = {}
    en_keys = EN_HO_KEYS if ho_only else EN_FULL_KEYS
    fr_keys = FR_HO_KEYS if ho_only else FR_FULL_KEYS
    for bk in en_keys:
        if bk in entry.get("Event2012", {}):
            pooled[f"EN_{bk}"] = entry["Event2012"][bk]
    for bk in fr_keys:
        if bk in entry.get("Event2018", {}):
            pooled[f"FR_{bk}"] = entry["Event2018"][bk]
    return pooled


def _block_vector(entry: Dict[str, Dict[str, Dict[str, Any]]], metric: str, ho_only: bool = True) -> List[float]:
    p = _pooled_block_dict(entry, ho_only=ho_only)
    return [float(p[k][metric]) for k in sorted(p.keys())]


def load_system_catalog() -> Dict[str, Dict[str, Any]]:
    """Load all archived, published-external, internal-baseline, and local-P0/P1 run pairs."""
    systems: Dict[str, Dict[str, Any]] = {}

    def _add_pair(sys_id: str, label: str, track: str, p_en: Path, p_fr: Path, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        j_en = _load_json(p_en)
        j_fr = _load_json(p_fr)
        if j_en is None or j_fr is None:
            return
        systems[sys_id] = {
            "label": label,
            "track": track,
            "Event2012": _normalize_per_block("Event2012", j_en["per_block"]),
            "Event2018": _normalize_per_block("Event2018", j_fr["per_block"]),
            "meta_en": j_en,
            "meta_fr": j_fr,
            "extra": extra_meta or {},
        }

    dr = ROOT / "docs" / "results"
    _add_pair(
        "Step0_2DSE", "Step 0 Only (2D-SE, B=0)", "Ref",
        dr / "ablation_qwen3_reranker_0p6b" / "A0_step0_2dse_event2012.json",
        dr / "ablation_qwen3_reranker_0p6b" / "A0_step0_2dse_event2018.json",
        {"tokenizer": "none", "precision": "CPU", "cold_wall_sec": 7.4, "is_cached_replay": False},
    )
    _add_pair(
        "Q5_optimal", "Qwen3-8B (Q5_optimal_full37)", "Track_A",
        dr / "calibration_qwen3_8b" / "Q5_optimal_full37_event2012.json",
        dr / "calibration_qwen3_8b" / "Q5_optimal_full37_event2018.json",
        {"tokenizer": "qwen3_bpe", "precision": "API", "cold_wall_sec": 529.7, "is_cached_replay": False},
    )
    _add_pair(
        "Q5_B20k_sr10", "Qwen3-8B (Q5_opt_B20000_sr10)", "Track_A",
        dr / "calibration_qwen3_8b" / "Q5_opt_B20000_sr10_event2012.json",
        dr / "calibration_qwen3_8b" / "Q5_opt_B20000_sr10_event2018.json",
        {"tokenizer": "qwen3_bpe", "precision": "API", "cold_wall_sec": None, "is_cached_replay": True},
    )
    _add_pair(
        "Q5_B10k", "Qwen3-8B (Q5_opt_B10000)", "Track_A",
        dr / "calibration_qwen3_8b" / "Q5_opt_B10000_event2012.json",
        dr / "calibration_qwen3_8b" / "Q5_opt_B10000_event2018.json",
        {"tokenizer": "qwen3_bpe", "precision": "API", "cold_wall_sec": None, "is_cached_replay": True},
    )
    _add_pair(
        "Q5_B5k", "Qwen3-8B (Q5_opt_B5000)", "Track_A",
        dr / "calibration_qwen3_8b" / "Q5_opt_B5000_event2012.json",
        dr / "calibration_qwen3_8b" / "Q5_opt_B5000_event2018.json",
        {"tokenizer": "qwen3_bpe", "precision": "API", "cold_wall_sec": None, "is_cached_replay": True},
    )
    _add_pair(
        "Q_default", "Qwen3-8B Default (strict, med=2, kw=5)", "Track_A",
        dr / "event2012_frag_sed_unbounded_t0p5_ms8_d0p12_results.json",
        dr / "event2018_frag_sed_unbounded_t0p5_ms8_d0p12_results.json",
        {"tokenizer": "qwen3_bpe", "precision": "API", "cold_wall_sec": 2544.5, "is_cached_replay": False},
    )
    _add_pair(
        "E5_reranker", "Qwen3-Reranker-0.6B (E5_optimal_combined)", "Track_A",
        dr / "ablation_qwen3_reranker_0p6b" / "E5_optimal_combined_event2012.json",
        dr / "ablation_qwen3_reranker_0p6b" / "E5_optimal_combined_event2018.json",
        {"tokenizer": "qwen3_bpe", "precision": "T4_FP16", "cold_wall_sec": None, "is_cached_replay": True},
    )
    _add_pair(
        "E3_reranker_med3", "Qwen3-Reranker-0.6B (E3_nokw_t0p05_med3, Sensitivity)", "Sensitivity",
        dr / "ablation_qwen3_reranker_0p6b" / "E3_nokw_t0p05_med3_event2012.json",
        dr / "ablation_qwen3_reranker_0p6b" / "E3_nokw_t0p05_med3_event2018.json",
        {"tokenizer": "qwen3_bpe", "precision": "T4_FP16", "cold_wall_sec": 140.8, "is_cached_replay": False},
    )
    _add_pair(
        "A1_reranker_def", "Qwen3-Reranker-0.6B Default (A1)", "Track_A",
        dr / "event2012_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json",
        dr / "event2018_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json",
        {"tokenizer": "qwen3_bpe", "precision": "T4_FP16", "cold_wall_sec": 165.4, "is_cached_replay": False},
    )
    _add_pair(
        "L5_hyst", "laya-multilingual (L5_optimal_hysteresis)", "Track_A",
        dr / "calibration_laya_multilingual" / "L5_optimal_hysteresis_event2012.json",
        dr / "calibration_laya_multilingual" / "L5_optimal_hysteresis_event2018.json",
        {"tokenizer": "mmbert_wp", "precision": "T4_FP32", "cold_wall_sec": None, "is_cached_replay": True},
    )
    _add_pair(
        "L5_unified", "laya-multilingual (L5_optimal_unified)", "Track_A",
        dr / "calibration_laya_multilingual" / "L5_optimal_unified_event2012.json",
        dr / "calibration_laya_multilingual" / "L5_optimal_unified_event2018.json",
        {"tokenizer": "mmbert_wp", "precision": "T4_FP32", "cold_wall_sec": None, "is_cached_replay": True},
    )
    _add_pair(
        "L4_wo_split", "laya-multilingual (L4_opt_wo_split, Sensitivity)", "Sensitivity",
        dr / "calibration_laya_multilingual" / "L4_opt_wo_split_event2012.json",
        dr / "calibration_laya_multilingual" / "L4_opt_wo_split_event2018.json",
        {"tokenizer": "mmbert_wp", "precision": "T4_FP32", "cold_wall_sec": None, "is_cached_replay": True},
    )
    _add_pair(
        "K3_kev_hyst", "jaredpalmer/kev-9b (K3_laya_opt_hysteresis)", "Track_B",
        dr / "kev_9b_laya_config" / "K3_laya_opt_hysteresis_event2012.json",
        dr / "kev_9b_laya_config" / "K3_laya_opt_hysteresis_event2018.json",
        {"tokenizer": "qwen3_5_bpe", "precision": "T4_NF4", "cold_wall_sec": None, "is_cached_replay": True},
    )
    _add_pair(
        "K1_kev_wo_split", "jaredpalmer/kev-9b (K1_laya_opt_wo_split, Sensitivity)", "Track_B",
        dr / "kev_9b_laya_config" / "K1_laya_opt_wo_split_event2012.json",
        dr / "kev_9b_laya_config" / "K1_laya_opt_wo_split_event2018.json",
        {"tokenizer": "qwen3_5_bpe", "precision": "T4_NF4", "cold_wall_sec": 499.0, "is_cached_replay": False},
    )
    _add_pair(
        "C3_clef_hyst", "Cloudflare/clef-flash (C3_laya_opt_hysteresis)", "Track_B",
        dr / "clef_flash_9b_laya_config" / "C3_laya_opt_hysteresis_event2012.json",
        dr / "clef_flash_9b_laya_config" / "C3_laya_opt_hysteresis_event2018.json",
        {"tokenizer": "qwen3_5_bpe", "precision": "T4_NF4", "cold_wall_sec": None, "is_cached_replay": True},
    )
    _add_pair(
        "C1_clef_wo_split", "Cloudflare/clef-flash (C1_laya_opt_wo_split, Sensitivity)", "Track_B",
        dr / "clef_flash_9b_laya_config" / "C1_laya_opt_wo_split_event2012.json",
        dr / "clef_flash_9b_laya_config" / "C1_laya_opt_wo_split_event2018.json",
        {"tokenizer": "qwen3_5_bpe", "precision": "T4_NF4", "cold_wall_sec": 1090.1, "is_cached_replay": False},
    )

    # Published External Baselines (37 open-set blocks)
    pub = _load_json(OUT_DIR / "published_external_per_block.json")
    if pub is not None:
        for ext_id, ext_lbl in [
            ("HISEvent", "HISEvent (AAAI '24, Unsup)"),
            ("RPLM_SED_d", "RPLM_SED^d (TOIS '24, M0-Sup)"),
            ("CP_Tuning", "CP-Tuning* (WSDM '23, via RagSEDE)"),
            ("PromptSED", "PromptSED* (NN '25, via RagSEDE)"),
            ("RagSEDE", "RagSEDE (WWW '26, deepseek-r1:32b)"),
        ]:
            if ext_id in pub:
                systems[ext_id] = {
                    "label": ext_lbl,
                    "track": "External",
                    "Event2012": _normalize_per_block("Event2012", pub[ext_id]["Event2012"]),
                    "Event2018": _normalize_per_block("Event2018", pub[ext_id]["Event2018"]),
                    "meta_en": {},
                    "meta_fr": {},
                    "extra": {},
                }

    # Internal baselines (if executed; fall back to docs/results/internal_baselines if results/ absent)
    def _resolve_ib(fname: str) -> Optional[Path]:
        for base in (
            ROOT / "results" / "internal_baselines" / "runs",
            ROOT / "docs" / "results" / "internal_baselines" / "runs",
            ROOT / "docs" / "results" / "internal_baselines",
        ):
            p = base / fname
            if p.exists():
                return p
        return None

    # Pick Dev-10 optimal Cosine baseline under strict ami_nmi_ari
    cos_cands: List[Tuple[float, str]] = []
    for thr in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
        tag = f"{thr:.2f}".replace(".", "p")
        for pfx in ("IB_cosine_t", "IB_cosine_nosplit_t"):
            eid = f"{pfx}{tag}"
            p_en = _resolve_ib(f"{eid}_event2012.json")
            p_fr = _resolve_ib(f"{eid}_event2018.json")
            if p_en and p_fr:
                j_en = _load_json(p_en)
                j_fr = _load_json(p_fr)
                if j_en and j_fr:
                    recs = [j_en["per_block"][f"M_{b:02d}"] for b in range(1, 6)] + [j_fr["per_block"][f"M_{b:02d}"] for b in range(1, 6)]
                    sc = sum((r["ami"] + r["nmi"] + r["ari"]) / 3.0 for r in recs) / len(recs)
                    cos_cands.append((sc, eid))
    if cos_cands:
        cos_cands.sort(key=lambda x: (-x[0], x[1]))
        best_cos_id = cos_cands[0][1]
        p_best_en = _resolve_ib(f"{best_cos_id}_event2012.json")
        p_best_fr = _resolve_ib(f"{best_cos_id}_event2018.json")
        if p_best_en and p_best_fr:
            _add_pair(
                "IB_cosine_best", f"Cosine-Threshold Dev-10 Best ({best_cos_id})", "Internal_Baseline",
                p_best_en, p_best_fr,
                {"selected_cos_id": best_cos_id, "dev10_ami_nmi_ari": round(cos_cands[0][0], 3), "all_cos_candidates": [(round(s, 3), e) for s, e in cos_cands]},
            )
    p_ora_en, p_ora_fr = _resolve_ib("IB_oracle_upper_event2012.json"), _resolve_ib("IB_oracle_upper_event2018.json")
    if p_ora_en and p_ora_fr:
        _add_pair(
            "IB_oracle_upper", "Oracle Gold-Majority (Non-Deployable Upper Bound)", "Internal_Baseline",
            p_ora_en, p_ora_fr, {"is_deployable": False},
        )
    for m in ("2d_se", "spherical_kmeans", "hdbscan"):
        pm_en, pm_fr = _resolve_ib(f"IB_step0_{m}_event2012.json"), _resolve_ib(f"IB_step0_{m}_event2018.json")
        if pm_en and pm_fr:
            _add_pair(
                f"IB_step0_{m}", f"Pluggable Step-0 Only ({m}, B=0)", "Internal_Baseline",
                pm_en, pm_fr,
            )

    # Local P0/P1 Qwen3-8B runs (if executed; fall back to docs/results/p0_p1_qwen3_8b)
    def _resolve_q_p0(fname: str) -> Optional[Path]:
        for base in (
            ROOT / "results" / "p0_p1_qwen3_8b" / "runs",
            ROOT / "docs" / "results" / "p0_p1_qwen3_8b" / "runs",
            ROOT / "docs" / "results" / "p0_p1_qwen3_8b",
        ):
            p = base / fname
            if p.exists():
                return p
        return None

    for eid, lbl in [
        ("Q5_wo_split", "Qwen3-8B Q5 w/o Step 1 Split (Merge Only)"),
        ("Q5_wo_cannot_link", "Qwen3-8B Q5 w/o Hard Cannot-Link"),
        ("Q5_B10k_random", "Qwen3-8B Q5 B=10k Random Schedule (seed=42)"),
        ("Q5_B5k_random", "Qwen3-8B Q5 B=5k Random Schedule (seed=42)"),
        ("Q5_anon_pseudonym", "Qwen3-8B Q5 Anti-Mem Pseudonym"),
        ("Q5_anon_blind", "Qwen3-8B Q5 Anti-Mem Blind"),
        ("Q5_post_pair_B20000", "Post-Pair Active Baseline (Qwen3-8B, B=20k)"),
        ("Q5_post_pair_B10000", "Post-Pair Active Baseline (Qwen3-8B, B=10k)"),
        ("Q5_post_pair_B5000", "Post-Pair Active Baseline (Qwen3-8B, B=5k)"),
    ]:
        p_en, p_fr = _resolve_q_p0(f"{eid}_event2012.json"), _resolve_q_p0(f"{eid}_event2018.json")
        if p_en and p_fr:
            j_en_q, j_fr_q = _load_json(p_en) or {}, _load_json(p_fr) or {}
            cw_en, cw_fr = j_en_q.get("elapsed_wall_sec"), j_fr_q.get("elapsed_wall_sec")
            tot_cw = (float(cw_en) + float(cw_fr)) if (cw_en is not None and cw_fr is not None) else None
            live_q = int(j_en_q.get("live_calls", 0)) + int(j_fr_q.get("live_calls", 0))
            cache_q = int(j_en_q.get("cached_calls", 0)) + int(j_fr_q.get("cached_calls", 0))
            is_rep = (eid in {"Q5_post_pair_B10000", "Q5_post_pair_B5000"}) or (live_q == 0 and cache_q > 0)
            _add_pair(
                eid, lbl, "P0_P1_API",
                p_en, p_fr,
                {"tokenizer": "qwen3_bpe", "precision": "API", "cold_wall_sec": None if is_rep else tot_cw, "is_cached_replay": is_rep},
            )

    # Colab GPU P0/P1 runs (archived under docs/results/p0_p1_gpu/runs)
    gpu_dir = ROOT / "docs" / "results" / "p0_p1_gpu" / "runs"
    if gpu_dir.exists():
        for m in ("2d_se", "spherical_kmeans", "hdbscan"):
            _add_pair(
                f"P0_2b_step0_{m}", f"GPU P0-2b Step-0 Only ({m}, B=0)", "P0_P1_GPU",
                gpu_dir / f"P0_2b_step0_{m}_event2012.json",
                gpu_dir / f"P0_2b_step0_{m}_event2018.json",
                {"tokenizer": "none", "precision": "CPU", "cold_wall_sec": None, "is_cached_replay": False},
            )
            p_en, p_fr = gpu_dir / f"P0_2b_fragsed_e5_{m}_event2012.json", gpu_dir / f"P0_2b_fragsed_e5_{m}_event2018.json"
            j_en_m, j_fr_m = _load_json(p_en), _load_json(p_fr)
            if j_en_m and j_fr_m:
                hits = int(j_en_m.get("extra_meta", {}).get("pair_cache_hits", 0)) + int(j_fr_m.get("extra_meta", {}).get("pair_cache_hits", 0))
                misses = int(j_en_m.get("extra_meta", {}).get("pair_cache_misses", 0)) + int(j_fr_m.get("extra_meta", {}).get("pair_cache_misses", 0))
                is_replay = (misses == 0 and hits > 0)
                cw = float(j_en_m.get("elapsed_wall_sec", 0.0)) + float(j_fr_m.get("elapsed_wall_sec", 0.0))
                _add_pair(
                    f"P0_2b_fragsed_e5_{m}", f"GPU P0-2b FRAG-SED x E5 ({m})", "P0_P1_GPU",
                    p_en, p_fr,
                    {"tokenizer": "qwen3_bpe", "precision": "T4_FP16", "cold_wall_sec": cw if not is_replay else None, "is_cached_replay": is_replay},
                )
        for b in (20000, 10000, 5000):
            p_en, p_fr = gpu_dir / f"P0_4b_post_pair_e5_B{b}_event2012.json", gpu_dir / f"P0_4b_post_pair_e5_B{b}_event2018.json"
            j_en_b, j_fr_b = _load_json(p_en), _load_json(p_fr)
            if j_en_b and j_fr_b:
                hits = int(j_en_b.get("extra_meta", {}).get("pair_cache_hits", 0)) + int(j_fr_b.get("extra_meta", {}).get("pair_cache_hits", 0))
                misses = int(j_en_b.get("extra_meta", {}).get("pair_cache_misses", 0)) + int(j_fr_b.get("extra_meta", {}).get("pair_cache_misses", 0))
                is_replay = (misses == 0 and hits > 0)
                cw = float(j_en_b.get("elapsed_wall_sec", 0.0)) + float(j_fr_b.get("elapsed_wall_sec", 0.0))
                _add_pair(
                    f"P0_4b_post_pair_e5_B{b}", f"GPU P0-4b Post-Pair Active (Reranker E5, B={b})", "P0_P1_GPU",
                    p_en, p_fr,
                    {"tokenizer": "qwen3_bpe", "precision": "T4_FP16", "cold_wall_sec": cw if not is_replay else None, "is_cached_replay": is_replay},
                )

    # Local R2 Paper-Hardening suites (Full-37 configs only; HO-27 variance runs loaded separately)
    def _resolve_r2(fname: str) -> Optional[Path]:
        for base in (
            ROOT / "results" / "r2_paper_hardening" / "runs",
            ROOT / "docs" / "results" / "r2_paper_hardening" / "runs",
        ):
            p = base / fname
            if p.exists():
                return p
        return None

    def _resolve_r2_or_p0(fname: str) -> Optional[Path]:
        return _resolve_r2(fname) or _resolve_q_p0(fname)

    r2_summary = _load_json(ROOT / "docs" / "results" / "r2_paper_hardening" / "r2_paper_hardening_summary.json")
    r2_eids: Dict[str, Tuple[str, str]] = {}
    if r2_summary and isinstance(r2_summary.get("runs"), list):
        for r in r2_summary["runs"]:
            eid = str(r.get("exp_id", ""))
            grp = str(r.get("group", ""))
            if not eid or grp == "R2_variance":
                continue
            r2_eids[eid] = (grp, str(r.get("label", eid)))
    for eid in ("Q5_anon_pseudonym_balanced", "Q5_anon_pseudonym_strict", "Q5_anon_blind_balanced", "Q5_anon_blind_strict"):
        r2_eids.setdefault(eid, ("R2_anon_leakfree", eid))

    for eid, (grp, lbl) in sorted(r2_eids.items()):
        p_en = _resolve_r2_or_p0(f"{eid}_event2012.json")
        p_fr = _resolve_r2_or_p0(f"{eid}_event2018.json")
        if p_en and p_fr:
            j_en_r, j_fr_r = _load_json(p_en) or {}, _load_json(p_fr) or {}
            # Skip any HO-only runs (e.g. blocks not spanning Full-37)
            if "M_01" not in j_en_r.get("per_block", {}) or "M_01" not in j_fr_r.get("per_block", {}):
                continue
            budget_val = (j_en_r.get("spec") or {}).get("total_budget", j_en_r.get("total_budget", 1))
            is_zero_budget = (budget_val == 0)
            live_r = int(j_en_r.get("live_calls", 0)) + int(j_fr_r.get("live_calls", 0))
            cache_r = int(j_en_r.get("cached_calls", 0)) + int(j_fr_r.get("cached_calls", 0))
            cw_en, cw_fr = j_en_r.get("elapsed_wall_sec"), j_fr_r.get("elapsed_wall_sec")
            tot_cw = (float(cw_en) + float(cw_fr)) if (cw_en is not None and cw_fr is not None) else None
            _add_pair(
                eid, lbl, "R2_CPU" if is_zero_budget else "R2_API",
                p_en, p_fr,
                {
                    "r2_group": grp,
                    "tokenizer": "none" if is_zero_budget else "qwen3_bpe",
                    "precision": "CPU" if is_zero_budget else "API",
                    "cold_wall_sec": tot_cw if (live_r > 0 or is_zero_budget) else None,
                    "is_cached_replay": (not is_zero_budget) and (live_r == 0 and cache_r > 0),
                },
            )

    # Optional Colab R2 GPU runs if unpacked under docs/results/r2_gpu/runs
    r2_gpu_runs = ROOT / "docs" / "results" / "r2_gpu" / "runs"
    if r2_gpu_runs.exists():
        seen_gpu: set = set()
        for p in sorted(r2_gpu_runs.glob("*_event2012.json")):
            eid = p.name[: -len("_event2012.json")]
            if eid in seen_gpu or eid in systems:
                continue
            p_fr = r2_gpu_runs / f"{eid}_event2018.json"
            if p_fr.exists():
                j_en_g, j_fr_g = _load_json(p) or {}, _load_json(p_fr) or {}
                if "M_01" in j_en_g.get("per_block", {}) and "M_01" in j_fr_g.get("per_block", {}):
                    seen_gpu.add(eid)
                    toks_g = int(j_en_g.get("total_tokens", 0)) + int(j_fr_g.get("total_tokens", 0))
                    is_cpu = toks_g == 0
                    cw = float(j_en_g.get("elapsed_wall_sec", 0.0)) + float(j_fr_g.get("elapsed_wall_sec", 0.0))
                    _add_pair(
                        eid, str(j_en_g.get("label", eid)), "R2_GPU",
                        p, p_fr,
                        {
                            "r2_group": str(j_en_g.get("group", "R2_GPU")),
                            "tokenizer": "none" if is_cpu else "qwen3_bpe",
                            "precision": "CPU" if is_cpu else ("API" if eid.endswith("_fragsed_q5") else "T4_FP16"),
                            "cold_wall_sec": cw,
                            "is_cached_replay": False,
                        },
                    )

    # Optional R3 Journal Revision runs under docs/results/r3_journal_revision/runs
    r3_runs = ROOT / "docs" / "results" / "r3_journal_revision" / "runs"
    if r3_runs.exists():
        for p in sorted(r3_runs.glob("*_event2012.json")):
            eid = p.name[: -len("_event2012.json")]
            if eid in systems:
                continue
            p_fr = r3_runs / f"{eid}_event2018.json"
            if p_fr.exists():
                j_en_3, j_fr_3 = _load_json(p) or {}, _load_json(p_fr) or {}
                if "M_01" in j_en_3.get("per_block", {}) and "M_01" in j_fr_3.get("per_block", {}):
                    live_3 = int(j_en_3.get("live_calls", 0)) + int(j_fr_3.get("live_calls", 0))
                    cache_3 = int(j_en_3.get("cached_calls", 0)) + int(j_fr_3.get("cached_calls", 0))
                    cw_en, cw_fr = j_en_3.get("elapsed_wall_sec"), j_fr_3.get("elapsed_wall_sec")
                    tot_cw = (float(cw_en) + float(cw_fr)) if (cw_en is not None and cw_fr is not None) else None
                    is_rep = live_3 == 0 and cache_3 > 0
                    _add_pair(
                        eid, str(j_en_3.get("label", eid)), "R3_API",
                        p, p_fr,
                        {
                            "r2_group": str(j_en_3.get("group", "R3_API")),
                            "tokenizer": "qwen3_bpe",
                            "precision": "API",
                            "cold_wall_sec": None if is_rep else tot_cw,
                            "is_cached_replay": is_rep,
                        },
                    )

    return systems


def _ho27_triple(sd: Dict[str, Any]) -> Dict[str, float]:
    p27 = _pooled_block_dict(sd, ho_only=True)
    return weighted_block_average(p27)["macro"]


def audit_dev_objective_alignment(systems: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Re-rank archived Dev-10 sweeps under strict `dev_objective='ami_nmi_ari'` and check HO-27 outcome."""
    out: Dict[str, Any] = {}
    ho_ref = {sid: _ho27_triple(sd) for sid, sd in (systems or {}).items() if sid in {"Q5_optimal", "E5_reranker", "L5_unified", "Q5_anon_pseudonym_balanced", "Q5_anon_blind_strict"}}

    # 1. Qwen3-8B (exact Dev-10 columns directly in CSV)
    p_q = ROOT / "docs" / "results" / "calibration_qwen3_8b" / "qwen3_8b_calibration_optimal_summary.csv"
    if p_q.exists():
        rows = list(csv.DictReader(p_q.open("r", encoding="utf-8")))
        dev_rows = [r for r in rows if r["scope"] == "Dev-10" and r["exp_id"] != "Q0_step0_2dse"]
        s5 = sorted(dev_rows, key=lambda r: (-float(r["dev10_score"]), r["exp_id"]))
        s3 = sorted(
            dev_rows,
            key=lambda r: (
                -score_dev_metrics({"ami": float(r["dev10_ami"]), "nmi": float(r["dev10_nmi"]), "ari": float(r["dev10_ari"])}, "ami_nmi_ari"),
                r["exp_id"],
            ),
        )
        out["Qwen3_8B_Dev10"] = {
            "legacy_5metric_top3": [(r["exp_id"], round(float(r["dev10_score"]), 3)) for r in s5[:3]],
            "aligned_3metric_top3": [
                (r["exp_id"], round(score_dev_metrics({"ami": float(r["dev10_ami"]), "nmi": float(r["dev10_nmi"]), "ari": float(r["dev10_ari"])}, "ami_nmi_ari"), 3))
                for r in s3[:3]
            ],
            "winner_unchanged": s5[0]["exp_id"] == s3[0]["exp_id"],
            "legacy_winner_ho27": ho_ref.get("Q5_optimal"),
            "aligned_winner_ho27": ho_ref.get("Q5_optimal"),
        }

    # 2. Laya (exact Dev-10 & Pooled-27 HO columns directly in CSV across Stages 1-3)
    p_l = ROOT / "docs" / "results" / "calibration_laya_multilingual" / "laya_calibration_optimal_summary.csv"
    if p_l.exists():
        rows = list(csv.DictReader(p_l.open("r", encoding="utf-8")))
        cand = [r for r in rows if not r["exp_id"].startswith("L0_")]
        by_eid_l = {r["exp_id"]: r for r in cand}
        s5 = sorted(cand, key=lambda r: (-float(r["dev10_score"]), r["exp_id"]))
        s3 = sorted(
            cand,
            key=lambda r: (
                -score_dev_metrics({"ami": float(r["dev10_ami"]), "nmi": float(r["dev10_nmi"]), "ari": float(r["dev10_ari"])}, "ami_nmi_ari"),
                r["exp_id"],
            ),
        )
        stage1 = [r for r in cand if r["group"] == "L1_calibration"]
        s1_5 = sorted(stage1, key=lambda r: (-float(r["dev10_score"]), r["exp_id"]))
        s1_3 = sorted(
            stage1,
            key=lambda r: (
                -score_dev_metrics({"ami": float(r["dev10_ami"]), "nmi": float(r["dev10_nmi"]), "ari": float(r["dev10_ari"])}, "ami_nmi_ari"),
                r["exp_id"],
            ),
        )

        def _l_ho(eid: Optional[str]) -> Optional[Dict[str, float]]:
            r = by_eid_l.get(eid or "")
            if not r:
                return None
            return {"ami": round(float(r["pooled27_ami"]), 2), "nmi": round(float(r["pooled27_nmi"]), 2), "ari": round(float(r["pooled27_ari"]), 2)}

        out["Laya_Stages1_3"] = {
            "stage1_legacy_winner": s1_5[0]["exp_id"] if s1_5 else None,
            "stage1_aligned_winner": s1_3[0]["exp_id"] if s1_3 else None,
            "stage1_legacy_ho27": _l_ho(s1_5[0]["exp_id"]) if s1_5 else None,
            "stage1_aligned_ho27": _l_ho(s1_3[0]["exp_id"]) if s1_3 else None,
            "overall_legacy_top3": [(r["exp_id"], round(float(r["dev10_score"]), 3)) for r in s5[:3]],
            "overall_aligned_top3": [
                (r["exp_id"], round(score_dev_metrics({"ami": float(r["dev10_ami"]), "nmi": float(r["dev10_nmi"]), "ari": float(r["dev10_ari"])}, "ami_nmi_ari"), 3))
                for r in s3[:3]
            ],
            "overall_legacy_ho27": _l_ho(s5[0]["exp_id"]) if s5 else None,
            "overall_aligned_ho27": _l_ho(s3[0]["exp_id"]) if s3 else None,
            "stage1_winner_unchanged": (s1_5[0]["exp_id"] == s1_3[0]["exp_id"]) if s1_5 else None,
        }

    # 3. Reranker: reconstruct exact dev10_nmi = 5*dev10_score - (ari+ami+micro_b3+macro_b3)
    p_r = ROOT / "docs" / "results" / "ablation_qwen3_reranker_0p6b" / "calibration_optimal_summary.csv"
    if p_r.exists():
        rows = list(csv.DictReader(p_r.open("r", encoding="utf-8")))
        cand = [r for r in rows if not r["exp_id"].startswith("A0_") and float(r["total_calls"]) > 0]
        by_eid_r = {r["exp_id"]: r for r in cand}
        enriched = []
        for r in cand:
            ari = float(r["dev10_ari"])
            ami = float(r["dev10_ami"])
            mic = float(r["dev10_micro_b3"])
            mac = float(r["dev10_macro_b3"])
            sc5 = float(r["dev10_score"])
            nmi = 5.0 * sc5 - (ari + ami + mic + mac)
            sc3 = (ami + nmi + ari) / 3.0
            enriched.append((sc5, sc3, r["exp_id"], ami, nmi, ari))
        s5 = sorted(enriched, key=lambda x: (-x[0], x[2]))
        s3 = sorted(enriched, key=lambda x: (-x[1], x[2]))
        stage1 = [x for x in enriched if x[2].startswith(("E1_", "E2_", "B5_", "A1_", "A8_"))]
        s1_5 = sorted(stage1, key=lambda x: (-x[0], x[2]))
        s1_3 = sorted(stage1, key=lambda x: (-x[1], x[2]))

        def _r_ho(eid: Optional[str]) -> Optional[Dict[str, float]]:
            r = by_eid_r.get(eid or "")
            if not r:
                return None
            return {"ami": round(float(r["pooled27_ami"]), 2), "nmi": round(float(r["pooled27_nmi"]), 2), "ari": round(float(r["pooled27_ari"]), 2)}

        out["Qwen3_Reranker_Dev10"] = {
            "stage1_legacy_winner": (s1_5[0][2], round(s1_5[0][0], 3)) if s1_5 else None,
            "stage1_aligned_winner": (s1_3[0][2], round(s1_3[0][1], 3)) if s1_3 else None,
            "stage1_legacy_ho27": _r_ho(s1_5[0][2]) if s1_5 else None,
            "stage1_aligned_ho27": _r_ho(s1_3[0][2]) if s1_3 else None,
            "overall_legacy_top5": [(x[2], round(x[0], 3), round(x[3], 2), round(x[4], 2), round(x[5], 2)) for x in s5[:5]],
            "overall_aligned_top5": [(x[2], round(x[1], 3), round(x[3], 2), round(x[4], 2), round(x[5], 2)) for x in s3[:5]],
            "note": "Reconstructed Dev-10 NMI cleanly via 5*dev10_score - (ari+ami+micro_b3+macro_b3); zero M_06+ peeking.",
        }

    # 4. Leak-free Anonymization Dev-10 selection (from r2_paper_hardening_summary.json)
    p_r2 = ROOT / "docs" / "results" / "r2_paper_hardening" / "r2_paper_hardening_summary.json"
    if p_r2.exists():
        r2_s = _load_json(p_r2) or {}
        anon_sel = r2_s.get("anon_dev10_leakfree_selection")
        if anon_sel:
            out["R2_Anon_Dev10"] = {}
            for mode in ("pseudonym", "blind"):
                md = anon_sel.get(mode) or {}
                cands = {c["rubric"]: c for c in md.get("candidates", [])}
                w5 = md.get("dev10_winner_5metric")
                w3 = md.get("dev10_winner_3metric")
                out["R2_Anon_Dev10"][mode] = {
                    "winner_unchanged": w5 == w3,
                    "winner_5metric": w5,
                    "winner_3metric": w3,
                    "winner_ho27": (cands.get(w3) or {}).get("ho27_means"),
                }

    return out


def audit_step0_parity(systems: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compare Colab A0 Step-0 vs local calibration_qwen3_8b Q0_step0 across all 37 blocks."""
    colab_step0 = systems.get("Step0_2DSE")
    q0_en = _load_json(ROOT / "results" / "calibration_qwen3_8b" / "runs" / "full37" / "Q0_step0_2dse_full37_event2012.json")
    q0_fr = _load_json(ROOT / "results" / "calibration_qwen3_8b" / "runs" / "full37" / "Q0_step0_2dse_full37_event2018.json")
    diffs: List[Dict[str, Any]] = []
    if colab_step0 and q0_en and q0_fr:
        for dname, j_loc in [("Event2012", q0_en), ("Event2018", q0_fr)]:
            for bkey, rec_col in sorted(colab_step0[dname].items()):
                rec_loc = j_loc["per_block"].get(bkey)
                if rec_loc is None:
                    continue
                c_ami = round(float(rec_col["ami"]), 2)
                c_ari = round(float(rec_col["ari"]), 2)
                l_ami = round(float(rec_loc["audit"]["ami"]) * 100.0 if "audit" in rec_loc else float(rec_loc["ami"]), 2)
                l_ari = round(float(rec_loc["audit"]["ari"]) * 100.0 if "audit" in rec_loc else float(rec_loc["ari"]), 2)
                if abs(c_ami - l_ami) > 1e-6 or abs(c_ari - l_ari) > 1e-6:
                    diffs.append({
                        "dataset": dname,
                        "block": bkey,
                        "colab_k0": int(rec_col["raw"]["audit"]["n_pred_clusters"]),
                        "local_k0": int(rec_loc["audit"]["n_pred_clusters"]),
                        "colab_ami": c_ami,
                        "local_ami": l_ami,
                        "colab_ari": c_ari,
                        "local_ari": l_ari,
                    })
    ho_diffs = [d for d in diffs if int(d["block"].split("_")[1]) >= 6]
    return {
        "n_blocks_compared": 37 if (colab_step0 and q0_en and q0_fr) else 0,
        "n_exact_match": 37 - len(diffs),
        "n_ho_diffs": len(ho_diffs),
        "diffs": diffs,
        "canonical_hash_check": canonical_partition_hash([0, 0, 1]) == canonical_partition_hash([5, 5, 2]),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    systems = load_system_catalog()

    # 1. Weighted micro vs macro summary & dataset manifest across all loaded systems
    ref_sys = systems.get("Q5_optimal") or next(iter(systems.values()))
    en_dev_posts = sum(int(ref_sys["Event2012"][k]["n_posts"]) for k in EN_FULL_KEYS if int(k.split("_")[1]) <= 5)
    en_ho_posts = sum(int(ref_sys["Event2012"][k]["n_posts"]) for k in EN_HO_KEYS)
    fr_dev_posts = sum(int(ref_sys["Event2018"][k]["n_posts"]) for k in FR_FULL_KEYS if int(k.split("_")[1]) <= 5)
    fr_ho_posts = sum(int(ref_sys["Event2018"][k]["n_posts"]) for k in FR_HO_KEYS)
    dataset_manifest = {
        "Event2012": {"n_blocks": len(EN_FULL_KEYS), "dev5_posts": en_dev_posts, "ho16_posts": en_ho_posts, "full21_posts": en_dev_posts + en_ho_posts},
        "Event2018": {"n_blocks": len(FR_FULL_KEYS), "dev5_posts": fr_dev_posts, "ho11_posts": fr_ho_posts, "full16_posts": fr_dev_posts + fr_ho_posts},
        "dev10_posts": en_dev_posts + fr_dev_posts,
        "ho27_posts": en_ho_posts + fr_ho_posts,
        "full37_posts": en_dev_posts + en_ho_posts + fr_dev_posts + fr_ho_posts,
    }
    ho27_tokens_map: Dict[str, int] = {}
    for sid, sd_item in systems.items():
        tok_ho = 0
        for meta in (sd_item["meta_en"], sd_item["meta_fr"]):
            for bk, rec in (meta.get("per_block") or {}).items():
                if int(bk.split("_")[1]) >= 6:
                    tok_ho += int(rec.get("tokens", rec.get("total_tokens", 0)))
        ho27_tokens_map[sid] = tok_ho

    weighted_rows: List[Dict[str, Any]] = []
    weighted_dict: Dict[str, Any] = {}
    for sid, sdata in systems.items():
        en_w = weighted_block_average(sdata["Event2012"], EN_FULL_KEYS)
        fr_w = weighted_block_average(sdata["Event2018"], FR_FULL_KEYS)
        p27 = _pooled_block_dict(sdata, ho_only=True)
        p37 = _pooled_block_dict(sdata, ho_only=False)
        p27_w = weighted_block_average(p27)
        p37_w = weighted_block_average(p37)
        weighted_dict[sid] = {"label": sdata["label"], "track": sdata["track"], "EN": en_w, "FR": fr_w, "P27_HO": p27_w, "P37_Full": p37_w}
        weighted_rows.append({
            "sys_id": sid,
            "track": sdata["track"],
            "label": sdata["label"],
            "p27_macro_ami": p27_w["macro"]["ami"], "p27_macro_nmi": p27_w["macro"]["nmi"], "p27_macro_ari": p27_w["macro"]["ari"],
            "p27_micro_ami": p27_w["micro_weighted"]["ami"], "p27_micro_nmi": p27_w["micro_weighted"]["nmi"], "p27_micro_ari": p27_w["micro_weighted"]["ari"],
            "p37_macro_ami": p37_w["macro"]["ami"], "p37_macro_ari": p37_w["macro"]["ari"],
            "p37_micro_ami": p37_w["micro_weighted"]["ami"], "p37_micro_ari": p37_w["micro_weighted"]["ari"],
        })

    # 2. Paired Wilcoxon & 10,000-Bootstrap 95% CI comparisons with Family-Wise Holm-Bonferroni & Effect Sizes
    family_pair_specs: List[Tuple[str, str, str]] = [
        # F1: Main / External Benchmark Comparisons
        ("F1_Main_External", "Q5_optimal", "Step0_2DSE"),
        ("F1_Main_External", "Q5_optimal", "HISEvent"),
        ("F1_Main_External", "Q5_optimal", "RPLM_SED_d"),
        ("F1_Main_External", "Q5_optimal", "RagSEDE"),
        ("F1_Main_External", "Q5_optimal", "IB_cosine_best"),
        ("F1_Main_External", "Q5_optimal", "E5_reranker"),
        ("F1_Main_External", "Q5_B5k", "HISEvent"),
        ("F1_Main_External", "Q5_B5k", "RPLM_SED_d"),
        ("F1_Main_External", "Q5_B5k", "RagSEDE"),
        ("F1_Main_External", "E5_reranker", "Step0_2DSE"),
        ("F1_Main_External", "E5_reranker", "HISEvent"),
        ("F1_Main_External", "E5_reranker", "RPLM_SED_d"),
        ("F1_Main_External", "E5_reranker", "RagSEDE"),
        ("F1_Main_External", "E5_reranker", "IB_cosine_best"),
        ("F1_Main_External", "L5_hyst", "Step0_2DSE"),
        ("F1_Main_External", "IB_oracle_upper", "Q5_optimal"),
        # F2: Zero-Dev Defaults vs Baselines & Calibration Uplift
        ("F2_ZeroDev_Defaults", "Q_default", "HISEvent"),
        ("F2_ZeroDev_Defaults", "Q_default", "RPLM_SED_d"),
        ("F2_ZeroDev_Defaults", "Q_default", "RagSEDE"),
        ("F2_ZeroDev_Defaults", "A1_reranker_def", "HISEvent"),
        ("F2_ZeroDev_Defaults", "A1_reranker_def", "RPLM_SED_d"),
        ("F2_ZeroDev_Defaults", "A1_reranker_def", "RagSEDE"),
        ("F2_ZeroDev_Defaults", "Q5_optimal", "Q_default"),
        ("F2_ZeroDev_Defaults", "E5_reranker", "A1_reranker_def"),
        # F3: 3-Rung Post-Pair Causal Ladder (Graph Re-solve vs Cluster-DSU vs Fragment-Level)
        ("F3_PostPair_CausalLadder", "Q5_optimal", "Q5_post_pair_B20000"),
        ("F3_PostPair_CausalLadder", "Q5_B20k_sr10", "Q5_post_pair_B20000"),
        ("F3_PostPair_CausalLadder", "Q5_B10k", "Q5_post_pair_B10000"),
        ("F3_PostPair_CausalLadder", "Q5_B5k", "Q5_post_pair_B5000"),
        ("F3_PostPair_CausalLadder", "Q5_B20k_sr10", "Q5_post_pair_dsu_B20000"),
        ("F3_PostPair_CausalLadder", "Q5_B10k", "Q5_post_pair_dsu_B10000"),
        ("F3_PostPair_CausalLadder", "Q5_B5k", "Q5_post_pair_dsu_B5000"),
        ("F3_PostPair_CausalLadder", "Q5_post_pair_dsu_B20000", "Q5_post_pair_B20000"),
        ("F3_PostPair_CausalLadder", "Q5_post_pair_dsu_B10000", "Q5_post_pair_B10000"),
        ("F3_PostPair_CausalLadder", "Q5_post_pair_dsu_B5000", "Q5_post_pair_B5000"),
        ("F3_PostPair_CausalLadder", "Q5_post_pair_dsu_B20000", "Q5_post_pair_dsu_nocl_B20000"),
        ("F3_PostPair_CausalLadder", "Q5_post_pair_dsu_B10000", "Q5_post_pair_dsu_nocl_B10000"),
        ("F3_PostPair_CausalLadder", "Q5_post_pair_dsu_B5000", "Q5_post_pair_dsu_nocl_B5000"),
        ("F3_PostPair_CausalLadder", "E5_reranker", "P0_4b_post_pair_e5_B20000"),
        ("F3_PostPair_CausalLadder", "E5_reranker", "P0_4b_post_pair_e5_B10000"),
        ("F3_PostPair_CausalLadder", "E5_reranker", "P0_4b_post_pair_e5_B5000"),
        ("F3_PostPair_CausalLadder", "E5_reranker", "R2_pair_dsu_e5_B20000"),
        ("F3_PostPair_CausalLadder", "E5_reranker", "R2_pair_dsu_e5_B10000"),
        ("F3_PostPair_CausalLadder", "E5_reranker", "R2_pair_dsu_e5_B5000"),
        ("F3_PostPair_CausalLadder", "R2_pair_dsu_e5_B20000", "P0_4b_post_pair_e5_B20000"),
        ("F3_PostPair_CausalLadder", "R2_pair_dsu_e5_B10000", "P0_4b_post_pair_e5_B10000"),
        ("F3_PostPair_CausalLadder", "R2_pair_dsu_e5_B5000", "P0_4b_post_pair_e5_B5000"),
        ("F3_PostPair_CausalLadder", "R2_pair_dsu_e5_B20000", "R2_pair_dsu_nocl_e5_B20000"),
        ("F3_PostPair_CausalLadder", "R2_pair_dsu_e5_B10000", "R2_pair_dsu_nocl_e5_B10000"),
        ("F3_PostPair_CausalLadder", "R2_pair_dsu_e5_B5000", "R2_pair_dsu_nocl_e5_B5000"),
        # F4: Component, Sensitivity, Scheduling & Rollover Ablations
        ("F4_Component_Scheduling", "Q5_optimal", "Q5_wo_split"),
        ("F4_Component_Scheduling", "Q5_optimal", "Q5_wo_cannot_link"),
        ("F4_Component_Scheduling", "Q5_optimal", "Q5_wo_merge"),
        ("F4_Component_Scheduling", "Q5_optimal", "Q5_kw5"),
        ("F4_Component_Scheduling", "Q5_optimal", "Q5_kw2"),
        ("F4_Component_Scheduling", "Q5_optimal", "Q5_med1"),
        ("F4_Component_Scheduling", "Q5_optimal", "Q5_med3"),
        ("F4_Component_Scheduling", "Q5_B5k", "Q5_B5k_random"),
        ("F4_Component_Scheduling", "Q5_B5k", "Q5_B5k_cosine"),
        ("F4_Component_Scheduling", "Q5_B5k", "Q5_B5k_size_only"),
        ("F4_Component_Scheduling", "Q5_B5k", "Q5_B5k_sr0"),
        ("F4_Component_Scheduling", "Q5_B5k", "Q5_B5k_no_rollover"),
        ("F4_Component_Scheduling", "Q5_B10k", "Q5_B10k_random"),
        ("F4_Component_Scheduling", "Q5_B10k", "Q5_B10k_cosine"),
        ("F4_Component_Scheduling", "Q5_B10k", "Q5_B10k_size_only"),
        ("F4_Component_Scheduling", "Q5_B10k", "Q5_B10k_sr0"),
        ("F4_Component_Scheduling", "Q5_B10k", "Q5_B10k_no_rollover"),
        ("F4_Component_Scheduling", "Q5_k4", "Q5_k4_sim_asc"),
        ("F4_Component_Scheduling", "Q5_k4", "Q5_k4_shuffle"),
        # F5: Coarse / Contaminated Step-0 Stress Tests
        ("F5_CoarseStress_Safety", "R2_stress_coarse_kmeans_q5_full", "R2_stress_coarse_kmeans_q5_wo_split"),
        ("F5_CoarseStress_Safety", "R2_stress_coarse_kmeans_q5_full", "R2_stress_coarse_kmeans_q5_wo_cl"),
        ("F5_CoarseStress_Safety", "R2_stress_coarse_kmeans_q5_full", "R2_stress_coarse_kmeans_step0"),
        ("F5_CoarseStress_Safety", "R2_stress_coarse_kmeans_q5bal_full", "R2_stress_coarse_kmeans_q5bal_wo_split"),
        ("F5_CoarseStress_Safety", "R2_stress_coarse_kmeans_q5bal_full", "R2_stress_coarse_kmeans_q5bal_wo_cl"),
        ("F5_CoarseStress_Safety", "R2_stress_coarse_kmeans_q5bal_full", "R2_stress_coarse_kmeans_step0"),
        ("F5_CoarseStress_Safety", "R2_stress_noisy_2dse_q5_full", "R2_stress_noisy_2dse_q5_wo_split"),
        ("F5_CoarseStress_Safety", "R2_stress_noisy_2dse_q5_full", "R2_stress_noisy_2dse_q5_wo_cl"),
        ("F5_CoarseStress_Safety", "R2_stress_noisy_2dse_q5_full", "R2_stress_noisy_2dse_step0"),
        ("F5_CoarseStress_Safety", "R2_stress_noisy_2dse_q5bal_full", "R2_stress_noisy_2dse_q5bal_wo_split"),
        ("F5_CoarseStress_Safety", "R2_stress_noisy_2dse_q5bal_full", "R2_stress_noisy_2dse_q5bal_wo_cl"),
        ("F5_CoarseStress_Safety", "R2_stress_noisy_2dse_q5bal_full", "R2_stress_noisy_2dse_step0"),
        ("F5_CoarseStress_Safety", "R2_stress_coarse_kmeans_e5_full", "R2_stress_coarse_kmeans_e5_wo_split"),
        ("F5_CoarseStress_Safety", "R2_stress_coarse_kmeans_e5_full", "R2_stress_coarse_kmeans_e5_wo_cl"),
        ("F5_CoarseStress_Safety", "R2_stress_coarse_kmeans_e5_full", "R2_stress_coarse_kmeans_step0"),
        ("F5_CoarseStress_Safety", "R2_stress_coarse_kmeans_e5_hyst", "R2_stress_coarse_kmeans_e5_wo_split"),
        ("F5_CoarseStress_Safety", "R2_stress_coarse_kmeans_e5_hyst", "R2_stress_coarse_kmeans_e5_full"),
        ("F5_CoarseStress_Safety", "R2_stress_coarse_kmeans_a1_full", "R2_stress_coarse_kmeans_a1_wo_split"),
        ("F5_CoarseStress_Safety", "R2_stress_coarse_kmeans_a1_full", "R2_stress_coarse_kmeans_step0"),
        ("F5_CoarseStress_Safety", "R2_stress_noisy_2dse_e5_full", "R2_stress_noisy_2dse_e5_wo_split"),
        ("F5_CoarseStress_Safety", "R2_stress_noisy_2dse_e5_full", "R2_stress_noisy_2dse_e5_wo_cl"),
        ("F5_CoarseStress_Safety", "R2_stress_noisy_2dse_e5_full", "R2_stress_noisy_2dse_step0"),
        ("F5_CoarseStress_Safety", "R2_stress_noisy_2dse_e5_hyst", "R2_stress_noisy_2dse_e5_wo_split"),
        ("F5_CoarseStress_Safety", "R2_stress_noisy_2dse_e5_hyst", "R2_stress_noisy_2dse_e5_full"),
        ("F5_CoarseStress_Safety", "R2_stress_noisy_2dse_a1_full", "R2_stress_noisy_2dse_a1_wo_split"),
        ("F5_CoarseStress_Safety", "R2_stress_noisy_2dse_a1_full", "R2_stress_noisy_2dse_step0"),
        # F6: Pluggable Step-0 & Track B Transfer
        ("F6_Step0Plug_Transfer", "P0_2b_fragsed_e5_2d_se", "P0_2b_step0_2d_se"),
        ("F6_Step0Plug_Transfer", "P0_2b_fragsed_e5_spherical_kmeans", "P0_2b_step0_spherical_kmeans"),
        ("F6_Step0Plug_Transfer", "P0_2b_fragsed_e5_hdbscan", "P0_2b_step0_hdbscan"),
        ("F6_Step0Plug_Transfer", "P0_2b_fragsed_e5_2d_se", "P0_2b_fragsed_e5_spherical_kmeans"),
        ("F6_Step0Plug_Transfer", "P0_2b_fragsed_e5_2d_se", "P0_2b_fragsed_e5_hdbscan"),
        ("F6_Step0Plug_Transfer", "K3_kev_hyst", "L5_hyst"),
        ("F6_Step0Plug_Transfer", "C3_clef_hyst", "L5_hyst"),
        # F7: Anonymization & Rubric Robustness
        ("F7_Robustness_Anon", "Q5_optimal", "Q5_anon_pseudonym"),
        ("F7_Robustness_Anon", "Q5_optimal", "Q5_anon_blind"),
        ("F7_Robustness_Anon", "Q5_anon_pseudonym_balanced", "Q5_anon_pseudonym"),
        ("F7_Robustness_Anon", "Q5_anon_pseudonym_balanced", "Step0_2DSE"),
        ("F7_Robustness_Anon", "Q5_anon_pseudonym_strict", "Step0_2DSE"),
        ("F7_Robustness_Anon", "Q5_anon_blind_strict", "Q5_anon_blind"),
        ("F7_Robustness_Anon", "Q5_anon_blind_strict", "Step0_2DSE"),
        ("F7_Robustness_Anon", "Q5_anon_blind_balanced", "Q5_anon_blind"),
        ("F7_Robustness_Anon", "Q5_anon_blind_balanced", "Step0_2DSE"),
        # F8: Full-37 BAAI/bge-m3 Encoder Upgrade
        ("F8_BGEM3_Full37", "R2_bge_m3_cal_fragsed_q5", "Q5_optimal"),
        ("F8_BGEM3_Full37", "R2_bge_m3_def_fragsed_q5", "Q5_optimal"),
        ("F8_BGEM3_Full37", "R2_bge_m3_cal_fragsed_q5", "R2_bge_m3_cal_step0"),
        ("F8_BGEM3_Full37", "R2_bge_m3_cal_fragsed_q5", "R2_bge_m3_cal_cosine_best"),
        ("F8_BGEM3_Full37", "R2_bge_m3_cal_fragsed_q5", "R2_bge_m3_cal_fragsed_e5"),
        ("F8_BGEM3_Full37", "R2_bge_m3_cal_fragsed_q5", "R2_bge_m3_def_fragsed_q5"),
        ("F8_BGEM3_Full37", "R2_bge_m3_cal_fragsed_e5", "E5_reranker"),
        ("F8_BGEM3_Full37", "R2_bge_m3_cal_fragsed_e5", "Q5_optimal"),
        ("F8_BGEM3_Full37", "R2_bge_m3_def_fragsed_e5", "E5_reranker"),
        ("F8_BGEM3_Full37", "R2_bge_m3_cal_fragsed_e5", "R2_bge_m3_cal_step0"),
        ("F8_BGEM3_Full37", "R2_bge_m3_cal_fragsed_e5", "R2_bge_m3_cal_cosine_best"),
        ("F8_BGEM3_Full37", "R2_bge_m3_cal_fragsed_e5", "R2_bge_m3_def_fragsed_e5"),
        # F9: R3 Strict Pre-Call Capping & Single-Factor Controlled Evidence Granularity
        ("F9_Journal_Controlled", "R3_Q5_B5k_strict", "RagSEDE"),
        ("F9_Journal_Controlled", "R3_Q5_B5k_strict", "Step0_2DSE"),
        ("F9_Journal_Controlled", "R3_Q5_B10k_strict", "RagSEDE"),
        ("F9_Journal_Controlled", "R3_Q5_B20k_strict", "RagSEDE"),
        ("F9_Journal_Controlled", "R3_Q5_B5k_strict", "Q5_B5k"),
        ("F9_Journal_Controlled", "R3_Q5_B10k_strict", "Q5_B10k"),
        ("F9_Journal_Controlled", "R3_Q5_B20k_strict", "Q5_B20k_sr10"),
        ("F9_Journal_Controlled", "R3_ev_med2_unb", "R3_ev_med1_unb"),
        ("F9_Journal_Controlled", "R3_ev_med2_unb", "R3_ev_boundary_unb"),
        ("F9_Journal_Controlled", "R3_ev_med2_unb", "R3_ev_random_unb"),
        ("F9_Journal_Controlled", "R3_ev_med1_unb", "R3_ev_boundary_unb"),
        ("F9_Journal_Controlled", "R3_ev_boundary_unb", "R3_ev_random_unb"),
        ("F9_Journal_Controlled", "R3_ev_med2_B10k", "R3_ev_med1_B10k"),
        ("F9_Journal_Controlled", "R3_ev_med2_B10k", "R3_ev_boundary_B10k"),
        ("F9_Journal_Controlled", "R3_ev_med2_B10k", "R3_ev_random_B10k"),
        ("F9_Journal_Controlled", "R3_ev_med1_B10k", "R3_ev_boundary_B10k"),
        ("F9_Journal_Controlled", "R3_ev_boundary_B10k", "R3_ev_random_B10k"),
        ("F9_Journal_Controlled", "R3_ev_med2_B5k", "R3_ev_med1_B5k"),
        ("F9_Journal_Controlled", "R3_ev_med2_B5k", "R3_ev_boundary_B5k"),
        ("F9_Journal_Controlled", "R3_ev_med2_B5k", "R3_ev_random_B5k"),
        ("F9_Journal_Controlled", "R3_ev_med1_B5k", "R3_ev_boundary_B5k"),
        ("F9_Journal_Controlled", "R3_ev_boundary_B5k", "R3_ev_random_B5k"),
    ]
    sig_rows: List[Dict[str, Any]] = []
    for family, a_id, b_id in family_pair_specs:
        if a_id not in systems or b_id not in systems:
            continue
        for scope_name, ho_flag in [("Pooled-27 HO", True), ("Pooled-37 Full", False)]:
            for metric in ("ami", "nmi", "ari"):
                va = _block_vector(systems[a_id], metric, ho_only=ho_flag)
                vb = _block_vector(systems[b_id], metric, ho_only=ho_flag)
                w = paired_wilcoxon_test(va, vb)
                ci = paired_bootstrap_ci(va, vb, n_boot=10000, ci=0.95, seed=42)
                sig_rows.append({
                    "family": family,
                    "pair": f"{a_id} vs {b_id}",
                    "scope": scope_name,
                    "metric": metric.upper(),
                    "mean_a": round(sum(va) / len(va), 2),
                    "mean_b": round(sum(vb) / len(vb), 2),
                    "mean_diff": ci["mean_diff"],
                    "ci95_low": ci["ci_low"],
                    "ci95_high": ci["ci_high"],
                    "excludes_zero": ci["excludes_zero"],
                    "wilcoxon_p": w["p_value"],
                    "p_holm": w["p_value"],
                    "rank_biserial_r": w["rank_biserial_r"],
                    "cohen_dz": w["cohen_dz"],
                    "n_pos_of_total": f"{w['n_pos']}/{w['n_pairs']}",
                    "win_tie_loss": f"{w['n_pos']}/{w['n_ties']}/{w['n_neg']}",
                })

    # Apply Holm-Bonferroni correction per (scope, family, metric)
    grouped_idx: Dict[Tuple[str, str, str], List[int]] = {}
    for idx, row in enumerate(sig_rows):
        grouped_idx.setdefault((row["scope"], row["family"], row["metric"]), []).append(idx)
    for idxs in grouped_idx.values():
        adj = holm_bonferroni_correction([float(sig_rows[i]["wilcoxon_p"]) for i in idxs])
        for i, ph in zip(idxs, adj):
            sig_rows[i]["p_holm"] = round(float(ph), 8) if ph >= 1e-8 else float(ph)

    # 3. Unified Monetary Cost & Cold-Cache Latency Table
    # Reference published/typical pricing: SiliconFlow Qwen3-8B (~$0.07/1M in, $0.28/1M out), Colab T4 (~$0.35/hr GPU eq.)
    cost_rows: List[Dict[str, Any]] = []
    for sid in [
        "Step0_2DSE", "Q5_optimal", "Q5_wo_split", "Q5_wo_cannot_link", "Q5_wo_merge",
        "Q5_B20k_sr10", "Q5_B10k", "Q5_B10k_random", "Q5_B10k_cosine", "Q5_B10k_size_only",
        "Q5_B5k", "Q5_B5k_random", "Q5_B5k_cosine", "Q5_B5k_size_only", "Q_default",
        "Q5_anon_pseudonym", "Q5_anon_pseudonym_balanced", "Q5_anon_pseudonym_strict",
        "Q5_anon_blind", "Q5_anon_blind_balanced", "Q5_anon_blind_strict",
        "Q5_post_pair_B20000", "Q5_post_pair_B10000", "Q5_post_pair_B5000",
        "Q5_post_pair_dsu_B20000", "Q5_post_pair_dsu_B10000", "Q5_post_pair_dsu_B5000",
        "R2_stress_coarse_kmeans_q5_full", "R2_stress_noisy_2dse_q5_full",
        "R2_bge_m3_cal_fragsed_q5", "R2_bge_m3_def_fragsed_q5",
        "R2_bge_m3_cal_fragsed_e5", "R2_bge_m3_def_fragsed_e5",
        "E5_reranker", "E3_reranker_med3", "A1_reranker_def",
        "P0_2b_fragsed_e5_spherical_kmeans", "P0_2b_fragsed_e5_hdbscan",
        "P0_4b_post_pair_e5_B20000", "P0_4b_post_pair_e5_B10000", "P0_4b_post_pair_e5_B5000",
        "L5_hyst", "L5_unified", "L4_wo_split",
        "K3_kev_hyst", "K1_kev_wo_split", "C3_clef_hyst", "C1_clef_wo_split",
        "R3_Q5_B5k_strict", "R3_Q5_B10k_strict", "R3_Q5_B20k_strict",
        "R3_ev_med2_unb", "R3_ev_med2_B10k", "R3_ev_med2_B5k",
        "R3_ev_med1_unb", "R3_ev_med1_B10k", "R3_ev_med1_B5k",
        "R3_ev_boundary_unb", "R3_ev_boundary_B10k", "R3_ev_boundary_B5k",
        "R3_ev_random_unb", "R3_ev_random_B10k", "R3_ev_random_B5k",
    ]:
        if sid not in systems:
            continue
        sd = systems[sid]
        me, mf = sd["meta_en"], sd["meta_fr"]
        ex = sd["extra"]
        pt = int(me.get("prompt_tokens", me.get("total_tokens", 0))) + int(mf.get("prompt_tokens", mf.get("total_tokens", 0)))
        ct = int(me.get("completion_tokens", 0)) + int(mf.get("completion_tokens", 0))
        lats: List[float] = []
        for meta in (me, mf):
            for rec in meta.get("per_block", {}).values():
                if rec.get("elapsed_sec", 0.0) > 0 and rec.get("calls", 0) > 0:
                    lats.append(float(rec["elapsed_sec"]) / float(rec["calls"]))
        prec = str(ex.get("precision", ""))
        is_api = prec == "API"
        cost_cat = (
            "API token-rate calculated (0.07/0.28 USD per 1M in/out)"
            if is_api
            else ("Local CPU (0 USD API fee)" if prec == "CPU" else "Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)")
        )
        c = summarize_backend_cost(
            pt,
            ct,
            cold_wall_sec=ex.get("cold_wall_sec"),
            call_latencies_sec=lats if not ex.get("is_cached_replay") else None,
            input_usd_per_1m=0.07 if is_api else 0.0,
            output_usd_per_1m=0.28 if is_api else 0.0,
            gpu_usd_per_hour=0.0 if (is_api or prec == "CPU") else 0.35,
            tokenizer_name=str(ex.get("tokenizer", "unknown")),
            is_cached_replay=bool(ex.get("is_cached_replay", False)),
        )
        cost_rows.append({"sys_id": sid, "track": sd["track"], "precision": prec, "cost_category": cost_cat, **c})

    # 4. Dev-objective alignment audit & Step-0 manifest audit
    dev_audit = audit_dev_objective_alignment(systems)
    step0_audit = audit_step0_parity(systems)

    # 5. Hard-block quantitative breakdown (Event2012 M_01/M_07/M_21 & Event2018 M_09/M_13/M_16)
    hard_blocks = [("Event2012", "M_01"), ("Event2012", "M_07"), ("Event2012", "M_21"),
                   ("Event2018", "M_09"), ("Event2018", "M_13"), ("Event2018", "M_16")]
    hard_rows: List[Dict[str, Any]] = []
    hb_sids = [s for s in ["Step0_2DSE", "IB_cosine_best", "Q_default", "Q5_optimal", "E5_reranker", "L5_hyst", "K3_kev_hyst", "C3_clef_hyst", "IB_oracle_upper"] if s in systems]
    for dname, bkey in hard_blocks:
        for sid in hb_sids:
            raw = systems[sid][dname][bkey]["raw"]
            aud = raw.get("audit", {})
            et = aud.get("error_transition", {})
            hard_rows.append({
                "dataset": dname,
                "block": bkey,
                "sys_id": sid,
                "n_posts": int(aud.get("n_posts", 0)),
                "k_true": int(aud.get("n_true_events", 0)),
                "k_pred": int(aud.get("n_pred_clusters", 0)),
                "ami": round(systems[sid][dname][bkey]["ami"], 2),
                "ari": round(systems[sid][dname][bkey]["ari"], 2),
                "net_fs_red": int(et.get("net_false_split_reduction", 0)),
                "net_fm_red": int(et.get("net_false_merge_reduction", 0)),
                "calls": int(raw.get("calls", 0)),
                "shown_pct": float(raw.get("shown_pct", 0.0)),
            })

    # 6. Optional P0/P1 Qwen3-8B API summary (3-repeat mean+-std, anonymization rates, French prompt)
    def _find_q_p0_file(rel: str) -> Optional[Path]:
        for base in (ROOT / "results" / "p0_p1_qwen3_8b", ROOT / "docs" / "results" / "p0_p1_qwen3_8b"):
            p = base / rel
            if p.exists():
                return p
        return None

    q8b_p0_section: Dict[str, Any] = {}
    p_sum = _find_q_p0_file("p0_p1_qwen3_8b_summary.json")
    if p_sum is not None:
        q8b_p0_section["summary"] = _load_json(p_sum)

    p_fr = _find_q_p0_file("runs/Q5_fr_prompt_event2018.json") or _find_q_p0_file("Q5_fr_prompt_event2018.json")
    if p_fr is not None and "Q5_optimal" in systems:
        j_fr = _load_json(p_fr)
        if j_fr is not None:
            fr_norm = _normalize_per_block("Event2018", j_fr["per_block"])
            q5_fr = systems["Q5_optimal"]["Event2018"]
            fr_comp: Dict[str, Any] = {
                "mean_full": j_fr.get("mean_full", {}),
                "mean_held_out": j_fr.get("mean_held_out", {}),
                "calls": int(j_fr.get("total_calls", 0)),
                "tokens": int(j_fr.get("total_tokens", 0)),
                "paired_vs_en_prompt": {},
            }
            for sc_lbl, bkeys in [("Event2018_Full16", FR_FULL_KEYS), ("Event2018_HO11", FR_HO_KEYS)]:
                for m in ("ami", "nmi", "ari"):
                    va = [float(fr_norm[k][m]) for k in bkeys]
                    vb = [float(q5_fr[k][m]) for k in bkeys]
                    w = paired_wilcoxon_test(va, vb)
                    ci = paired_bootstrap_ci(va, vb, n_boot=10000, ci=0.95, seed=42)
                    fr_comp["paired_vs_en_prompt"][f"{sc_lbl}_{m}"] = {
                        "fr_mean": round(sum(va) / len(va), 2),
                        "en_mean": round(sum(vb) / len(vb), 2),
                        "diff": ci["mean_diff"],
                        "ci95": [ci["ci_low"], ci["ci_high"]],
                        "wilcoxon_p": w["p_value"],
                    }
            q8b_p0_section["fr_prompt_event2018"] = fr_comp

    anon_audit_rows: List[Dict[str, Any]] = []
    for eid in ("Q5_anon_pseudonym", "Q5_anon_blind"):
        if eid in systems:
            for dname, meta_k in [("Event2012", "meta_en"), ("Event2018", "meta_fr")]:
                mj = systems[eid][meta_k]
                aa = mj.get("anonymization_audit", {})
                anon_audit_rows.append({
                    "exp_id": eid,
                    "dataset": dname,
                    "full_ami": mj.get("mean_full", {}).get("ami", 0.0),
                    "full_ari": mj.get("mean_full", {}).get("ari", 0.0),
                    "ho_ami": mj.get("mean_held_out", {}).get("ami", 0.0),
                    "entity_mask_rate": round(float(aa.get("entity_mask_rate", 0.0)) * 100.0, 2),
                    "hashtag_mask_rate": round(float(aa.get("hashtag_mask_rate", 0.0)) * 100.0, 2),
                    "year_mask_rate": round(float(aa.get("year_mask_rate", 0.0)) * 100.0, 2),
                    "url_mask_rate": round(float(aa.get("url_mask_rate", 0.0)) * 100.0, 2),
                    "n_queries": int(aa.get("n_queries", 0)),
                })
    if anon_audit_rows:
        q8b_p0_section["anonymization_audit"] = anon_audit_rows

    # 6.4 Q5 Full-37 Diagnostic Ablations & Event2018 Anonymization x Rubric Spectrum
    q5_diag_rows: List[Dict[str, Any]] = []
    for sid in ("Q5_optimal", "Q5_wo_split", "Q5_wo_cannot_link", "Q5_B10k", "Q5_B10k_random", "Q5_B5k", "Q5_B5k_random"):
        if sid not in systems:
            continue
        sd = systems[sid]
        me, mf = sd["meta_en"], sd["meta_fr"]
        p27_w, p37_w = weighted_dict[sid]["P27_HO"], weighted_dict[sid]["P37_Full"]
        calls = int(me.get("total_calls", 0)) + int(mf.get("total_calls", 0))
        toks = int(me.get("total_tokens", 0)) + int(mf.get("total_tokens", 0))
        blk_cl = int(me.get("blocked_by_cl", 0)) + int(mf.get("blocked_by_cl", 0))
        sp_acc = int(me.get("split_accepted", 0)) + int(mf.get("split_accepted", 0))
        sp_calls = int(me.get("split_calls", 0)) + int(mf.get("split_calls", 0))
        mg_ops = int(me.get("merge_ops", 0)) + int(mf.get("merge_ops", 0))
        mg_calls = int(me.get("merge_calls", 0)) + int(mf.get("merge_calls", 0))
        net_fs = sum(int(r.get("audit", {}).get("error_transition", {}).get("net_false_split_reduction", 0)) for m in (me, mf) for r in m.get("per_block", {}).values())
        net_fm = sum(int(r.get("audit", {}).get("error_transition", {}).get("net_false_merge_reduction", 0)) for m in (me, mf) for r in m.get("per_block", {}).values())
        q5_diag_rows.append({
            "sys_id": sid,
            "en_full": weighted_dict[sid]["EN"]["macro"],
            "fr_full": weighted_dict[sid]["FR"]["macro"],
            "p27_macro": p27_w["macro"],
            "p27_micro": p27_w["micro_weighted"],
            "p37_macro": p37_w["macro"],
            "calls": calls,
            "split_acc": sp_acc,
            "split_calls": sp_calls,
            "merge_ops": mg_ops,
            "merge_calls": mg_calls,
            "blocked_by_cl": blk_cl,
            "tokens": toks,
            "net_fs": net_fs,
            "net_fm": net_fm,
        })
    if q5_diag_rows:
        q8b_p0_section["q5_diag_ablation"] = q5_diag_rows

    anon_fr_norms: Dict[str, Dict[str, Dict[str, Any]]] = {}
    anon_fr_rows: List[Dict[str, Any]] = []
    anon_fr_specs: List[Tuple[str, str, Optional[Path]]] = [
        ("Step0_2DSE", "none (B=0)", ROOT / "docs" / "results" / "ablation_qwen3_reranker_0p6b" / "A0_step0_2dse_event2018.json"),
        ("Q5_anon_pseudonym_strict", "strict (pseudonym)", _find_q_p0_file("runs/Q5_anon_pseudonym_strict_event2018.json")),
        ("Q5_anon_pseudonym_balanced", "balanced_subevent (pseudonym)", _find_q_p0_file("runs/Q5_anon_pseudonym_balanced_event2018.json")),
        ("Q5_anon_pseudonym", "inclusive_story (pseudonym)", _find_q_p0_file("runs/Q5_anon_pseudonym_event2018.json")),
        ("Q5_anon_blind", "inclusive_story (blind)", _find_q_p0_file("runs/Q5_anon_blind_event2018.json")),
        ("Q5_optimal", "inclusive_story (unmasked)", ROOT / "docs" / "results" / "calibration_qwen3_8b" / "Q5_optimal_full37_event2018.json"),
    ]
    for eid, rubric_lbl, jp in anon_fr_specs:
        if jp is None or not jp.exists():
            continue
        j = _load_json(jp)
        if j is None:
            continue
        norm = _normalize_per_block("Event2018", j["per_block"])
        anon_fr_norms[eid] = norm
        w_full = weighted_block_average(norm, FR_FULL_KEYS)
        w_ho = weighted_block_average(norm, FR_HO_KEYS)
        pb = j.get("per_block", {})
        sp_acc = sum(int(v.get("split_accepted", 0)) for v in pb.values())
        sp_cal = sum(int(v.get("split_calls", 0)) for v in pb.values())
        mg_ops = sum(int(v.get("merge_ops", 0)) for v in pb.values())
        mg_cal = sum(int(v.get("merge_calls", 0)) for v in pb.values())
        net_fs = sum(int(v.get("audit", {}).get("error_transition", {}).get("net_false_split_reduction", 0)) for v in pb.values())
        net_fm = sum(int(v.get("audit", {}).get("error_transition", {}).get("net_false_merge_reduction", 0)) for v in pb.values())
        aa = j.get("anonymization_audit", {})
        mask_pct = round(100.0 * min(
            float(aa.get("entity_mask_rate", 0.0)),
            float(aa.get("hashtag_mask_rate", 0.0)),
            float(aa.get("year_mask_rate", 0.0)),
            float(aa.get("url_mask_rate", 0.0)),
        ), 2) if aa else None
        anon_fr_rows.append({
            "exp_id": eid,
            "rubric": rubric_lbl,
            "full_macro": w_full["macro"],
            "ho_macro": w_ho["macro"],
            "ho_micro": w_ho["micro_weighted"],
            "sp_acc": sp_acc,
            "sp_calls": sp_cal,
            "mg_ops": mg_ops,
            "mg_calls": mg_cal,
            "calls": int(j.get("total_calls", 0)),
            "tokens": int(j.get("total_tokens", 0)),
            "parse_errors": int(j.get("total_parse_errors", 0)),
            "net_fs": net_fs,
            "net_fm": net_fm,
            "min_mask_pct": mask_pct,
        })
    anon_fr_sig: List[Dict[str, Any]] = []
    for a_id, b_id in [
        ("Q5_anon_pseudonym_balanced", "Q5_anon_pseudonym"),
        ("Q5_anon_pseudonym_balanced", "Step0_2DSE"),
        ("Q5_anon_pseudonym_strict", "Q5_anon_pseudonym"),
        ("Q5_anon_pseudonym_strict", "Step0_2DSE"),
        ("Q5_anon_pseudonym_balanced", "Q5_anon_pseudonym_strict"),
    ]:
        if a_id in anon_fr_norms and b_id in anon_fr_norms:
            for sc_lbl, bkeys in [("Event2018_HO11", FR_HO_KEYS), ("Event2018_Full16", FR_FULL_KEYS)]:
                for m in ("ami", "nmi", "ari"):
                    va = [float(anon_fr_norms[a_id][k][m]) for k in bkeys]
                    vb = [float(anon_fr_norms[b_id][k][m]) for k in bkeys]
                    w = paired_wilcoxon_test(va, vb)
                    ci = paired_bootstrap_ci(va, vb, n_boot=10000, ci=0.95, seed=42)
                    anon_fr_sig.append({
                        "scope": sc_lbl,
                        "pair": f"{a_id} vs {b_id}",
                        "metric": m.upper(),
                        "mean_a": round(sum(va) / len(va), 2),
                        "mean_b": round(sum(vb) / len(vb), 2),
                        "diff": ci["mean_diff"],
                        "ci95": [ci["ci_low"], ci["ci_high"]],
                        "wilcoxon_p": w["p_value"],
                        "n_pos": f"{w['n_pos']}/{w['n_pairs']}",
                    })
    if anon_fr_rows:
        q8b_p0_section["event2018_anon_rubric"] = {"rows": anon_fr_rows, "significance": anon_fr_sig}

    # 7. Colab GPU P0/P1 Suites (P0-2b pluggable Step-0 + E5, P0-4b post-pair E5, P1-2 bge-m3/me5-large Event2018)
    gpu_base = ROOT / "docs" / "results" / "p0_p1_gpu"
    gpu_runs = gpu_base / "runs"
    gpu_p0_section: Dict[str, Any] = {}
    if gpu_runs.exists():
        # 7.1 P0-2b pluggable Step-0 + E5
        p0_2b_rows: List[Dict[str, Any]] = []
        for m in ("2d_se", "spherical_kmeans", "hdbscan"):
            for sid, stage in [(f"P0_2b_step0_{m}", "Step-0 (B=0)"), (f"P0_2b_fragsed_e5_{m}", "+ FRAG-SED x E5")]:
                if sid not in systems:
                    continue
                sd = systems[sid]
                p27 = weighted_block_average(_pooled_block_dict(sd, ho_only=True))
                p37 = weighted_block_average(_pooled_block_dict(sd, ho_only=False))
                calls = int(sd["meta_en"].get("total_calls", 0)) + int(sd["meta_fr"].get("total_calls", 0))
                toks = int(sd["meta_en"].get("total_tokens", 0)) + int(sd["meta_fr"].get("total_tokens", 0))
                wall = float(sd["meta_en"].get("elapsed_wall_sec", 0.0)) + float(sd["meta_fr"].get("elapsed_wall_sec", 0.0))
                p0_2b_rows.append({
                    "method": m, "stage": stage, "sys_id": sid,
                    "en_full": sd["meta_en"]["mean_full"], "fr_full": sd["meta_fr"]["mean_full"],
                    "p27_macro": p27["macro"], "p27_micro": p27["micro_weighted"],
                    "p37_macro": p37["macro"], "calls": calls, "tokens": toks, "wall_sec": round(wall, 1),
                })
        if p0_2b_rows:
            gpu_p0_section["p0_2b_step0_plug"] = p0_2b_rows

        # 7.2 P0-4b Post-Pair E5 vs Fragment-Level E4_opt / E5_reranker
        cal_csv = ROOT / "docs" / "results" / "ablation_qwen3_reranker_0p6b" / "calibration_optimal_summary.csv"
        frag_ref_rows: List[Dict[str, Any]] = []
        if cal_csv.exists():
            by_eid = {r["exp_id"]: r for r in csv.DictReader(cal_csv.open("r", encoding="utf-8"))}
            for eid in ("E5_optimal_combined", "E4_opt_B20000", "E4_opt_B10000", "E4_opt_B5000"):
                if eid in by_eid:
                    r = by_eid[eid]
                    frag_ref_rows.append({
                        "exp_id": eid,
                        "en_full_ami": float(r["en2012_full_ami"]), "en_full_ari": float(r["en2012_full_ari"]),
                        "fr_full_ami": float(r["fr2018_full_ami"]), "fr_full_ari": float(r["fr2018_full_ari"]),
                        "p27_ami": float(r["pooled27_ami"]), "p27_nmi": float(r["pooled27_nmi"]), "p27_ari": float(r["pooled27_ari"]),
                        "p37_ami": float(r["pooled37_ami"]), "p37_ari": float(r["pooled37_ari"]),
                        "calls": int(r["total_calls"]), "tokens": int(r["total_tokens"]),
                    })
        post_pair_rows: List[Dict[str, Any]] = []
        for b in (20000, 10000, 5000):
            sid = f"P0_4b_post_pair_e5_B{b}"
            if sid in systems:
                sd = systems[sid]
                p27 = weighted_block_average(_pooled_block_dict(sd, ho_only=True))
                p37 = weighted_block_average(_pooled_block_dict(sd, ho_only=False))
                ml = sum(int(v.get("must_links", 0)) for v in sd["meta_en"]["per_block"].values()) + sum(int(v.get("must_links", 0)) for v in sd["meta_fr"]["per_block"].values())
                cl = sum(int(v.get("cannot_links", 0)) for v in sd["meta_en"]["per_block"].values()) + sum(int(v.get("cannot_links", 0)) for v in sd["meta_fr"]["per_block"].values())
                calls = int(sd["meta_en"].get("total_calls", 0)) + int(sd["meta_fr"].get("total_calls", 0))
                toks = int(sd["meta_en"].get("total_tokens", 0)) + int(sd["meta_fr"].get("total_tokens", 0))
                post_pair_rows.append({
                    "exp_id": sid, "budget": b,
                    "en_full": sd["meta_en"]["mean_full"], "fr_full": sd["meta_fr"]["mean_full"],
                    "p27_macro": p27["macro"], "p27_micro": p27["micro_weighted"], "p37_macro": p37["macro"],
                    "calls": calls, "must_links": ml, "cannot_links": cl, "tokens": toks,
                })
        if post_pair_rows:
            gpu_p0_section["p0_4b_post_pair_e5"] = {"post_pair": post_pair_rows, "frag_ref": frag_ref_rows}

        # 7.3 P1-2 Stronger Multilingual Embeddings on Event2018
        quant_map: Dict[str, Any] = {}
        for enc_tag in ("bge_m3", "me5_large"):
            qp = gpu_base / f"p1_2_{enc_tag}_cosine_quantiles.json"
            if qp.exists():
                quant_map[enc_tag] = _load_json(qp)
        p1_2_rows: List[Dict[str, Any]] = []
        p1_2_norm: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for enc_tag in ("bge_m3", "me5_large"):
            for var_tag in ("def", "cal"):
                for stg_tag in ("step0", "cosine_best", "fragsed_e5"):
                    eid = f"P1_2_{enc_tag}_{var_tag}_{stg_tag}"
                    jp = gpu_runs / f"{eid}_event2018.json"
                    if not jp.exists():
                        continue
                    j = json.loads(jp.read_text(encoding="utf-8"))
                    p1_2_norm[eid] = _normalize_per_block("Event2018", j["per_block"])
                    em = j.get("extra_meta", {})
                    wf = j.get("weighted_full", {}).get("micro_weighted", {})
                    wh = j.get("weighted_held_out", {}).get("micro_weighted", {})
                    p1_2_rows.append({
                        "exp_id": eid, "enc_tag": enc_tag, "variant": var_tag, "stage": stg_tag,
                        "tau_knn": em.get("tau_knn", 0.5),
                        "dev5_selected": em.get("dev5_selected"),
                        "mean_dev": j.get("mean_dev", {}),
                        "mean_full": j.get("mean_full", {}),
                        "mean_held_out": j.get("mean_held_out", {}),
                        "weighted_full": wf, "weighted_held_out": wh,
                        "calls": int(j.get("total_calls", 0)), "tokens": int(j.get("total_tokens", 0)),
                        "wall_sec": float(j.get("elapsed_wall_sec", 0.0)),
                        "dev5_tau_knn_sweep": em.get("dev5_tau_knn_sweep"),
                    })
        p1_2_sig: List[Dict[str, Any]] = []
        p1_2_pairs = [
            ("P1_2_bge_m3_cal_fragsed_e5", "P1_2_bge_m3_cal_step0"),
            ("P1_2_bge_m3_cal_fragsed_e5", "P1_2_bge_m3_cal_cosine_best"),
            ("P1_2_me5_large_cal_fragsed_e5", "P1_2_me5_large_cal_step0"),
            ("P1_2_me5_large_cal_fragsed_e5", "P1_2_me5_large_cal_cosine_best"),
        ]
        for a_id, b_id in p1_2_pairs:
            if a_id in p1_2_norm and b_id in p1_2_norm:
                for m in ("ami", "nmi", "ari"):
                    va = [float(p1_2_norm[a_id][k][m]) for k in FR_HO_KEYS]
                    vb = [float(p1_2_norm[b_id][k][m]) for k in FR_HO_KEYS]
                    w = paired_wilcoxon_test(va, vb)
                    ci = paired_bootstrap_ci(va, vb, n_boot=10000, ci=0.95, seed=42)
                    p1_2_sig.append({
                        "pair": f"{a_id} vs {b_id}", "metric": m.upper(),
                        "mean_a": round(sum(va)/len(va), 2), "mean_b": round(sum(vb)/len(vb), 2),
                        "diff": ci["mean_diff"], "ci95": [ci["ci_low"], ci["ci_high"]], "wilcoxon_p": w["p_value"],
                    })
        if "E5_reranker" in systems:
            base_fr_ho = systems["E5_reranker"]["Event2018"]
            for enc_id in ("P1_2_bge_m3_cal_fragsed_e5", "P1_2_bge_m3_def_fragsed_e5", "P1_2_me5_large_cal_fragsed_e5"):
                if enc_id in p1_2_norm:
                    for m in ("ami", "nmi", "ari"):
                        va = [float(p1_2_norm[enc_id][k][m]) for k in FR_HO_KEYS]
                        vb = [float(base_fr_ho[k][m]) for k in FR_HO_KEYS]
                        w = paired_wilcoxon_test(va, vb)
                        ci = paired_bootstrap_ci(va, vb, n_boot=10000, ci=0.95, seed=42)
                        p1_2_sig.append({
                            "pair": f"{enc_id} vs MiniLM_E5_Event2018", "metric": m.upper(),
                            "mean_a": round(sum(va)/len(va), 2), "mean_b": round(sum(vb)/len(vb), 2),
                            "diff": ci["mean_diff"], "ci95": [ci["ci_low"], ci["ci_high"]], "wilcoxon_p": w["p_value"],
                        })
        if p1_2_rows:
            gpu_p0_section["p1_2_multilingual_emb"] = {
                "quantiles": quant_map, "runs": p1_2_rows, "event2018_ho11_significance": p1_2_sig,
            }

    r2_section = _build_r2_audit_sections(
        systems=systems,
        weighted_dict=weighted_dict,
        sig_rows=sig_rows,
        q8b_p0_section=q8b_p0_section,
    )
    r3_section = _build_journal_sensitivity_sections(
        systems=systems,
        weighted_dict=weighted_dict,
        sig_rows=sig_rows,
    )

    # Save CSVs + JSON + Markdown Report
    def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(OUT_DIR / "weighted_micro_macro_summary.csv", weighted_rows)
    _write_csv(OUT_DIR / "wilcoxon_bootstrap_summary.csv", sig_rows)
    _write_csv(OUT_DIR / "backend_cost_latency_summary.csv", cost_rows)
    (OUT_DIR / "p0_p1_audit.json").write_text(
        json.dumps(
            {
                "dataset_manifest": dataset_manifest,
                "ho27_tokens_map": ho27_tokens_map,
                "weighted_summary": weighted_dict,
                "significance": sig_rows,
                "cost_latency": cost_rows,
                "dev_objective_audit": dev_audit,
                "step0_parity_audit": step0_audit,
                "hard_blocks": hard_rows,
                "qwen3_8b_p0_p1": q8b_p0_section,
                "gpu_p0_p1": gpu_p0_section,
                "r2_paper_hardening": r2_section,
                "r3_journal_revision": r3_section,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    md: List[str] = [
        "# FRAG-SED P0 / P1 / R2 统计显著性、多重检验校正、加权均分、成本与消融诊断审计报告",
        "",
        f"> 自动生成自仓库真实逐块归档（[run_p0_statistical_audit.py](../scripts/run_p0_statistical_audit.py)）。",
        "",
        "## 1. 配对 Wilcoxon 检验、Holm-Bonferroni 校正与效应量（`Pooled-27 HO`）",
        "",
        "| Family | 对比组合 (`A vs B`) | 指标 | Mean A | Mean B | Diff | 95% CI | Raw `p` | **`p_holm`** | Rank-Biserial `r` | Cohen `dz` | W/T/L |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in sig_rows:
        if r["scope"] != "Pooled-27 HO":
            continue
        md.append(
            f"| `{r['family']}` | `{r['pair']}` | {r['metric']} | {r['mean_a']:.2f} | {r['mean_b']:.2f} | {r['mean_diff']:+.2f} | "
            f"`[{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}]` | {_fmt_p(r['wilcoxon_p'])} | **{_fmt_p(r['p_holm'])}** | "
            f"{r['rank_biserial_r']:+.3f} | {r['cohen_dz']:+.3f} | {r['win_tie_loss']} |"
        )
    md.extend([
        "",
        "## 2. 按帖子数加权 Micro 平均 vs 按块等权 Macro 平均（`Pooled-27 HO` / `Pooled-37 Full`）",
        "",
        "| 模型 (`sys_id`) | 轨道 | `P27 HO` Macro (AMI/NMI/ARI) | `P27 HO` Micro-Weighted (AMI/NMI/ARI) | `P37 Full` Macro (AMI/ARI) | `P37 Full` Micro-Weighted (AMI/ARI) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for w in weighted_rows:
        md.append(
            f"| `{w['sys_id']}` | {w['track']} | {w['p27_macro_ami']:.2f}/{w['p27_macro_nmi']:.2f}/{w['p27_macro_ari']:.2f} | "
            f"{w['p27_micro_ami']:.2f}/{w['p27_micro_nmi']:.2f}/{w['p27_micro_ari']:.2f} | "
            f"{w['p37_macro_ami']:.2f}/{w['p37_macro_ari']:.2f} | {w['p37_micro_ami']:.2f}/{w['p37_micro_ari']:.2f} |"
        )
    md.extend([
        "",
        "## 3. 统一货币成本与冷缓存实测耗时核算（参考 SiliconFlow `$0.07/$0.28 per 1M`；T4 GPU `$0.35/hr`）",
        "",
        "> 说明：不同 Tokenizer 词表不可直接横向比绝对 Token 数；`is_cached_replay=True` 时屏蔽重放墙钟时间以避免误导。",
        "",
        "| 模型 (`sys_id`) | Precision | Tokenizer | Prompt+Comp Tokens | API USD | Cold Wall(s) | GPU Hours / USD | Total Est USD | Cached Replay? |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for c in cost_rows:
        cw = f"{c['cold_wall_sec']:.1f}" if c["cold_wall_sec"] is not None else "—"
        if c["precision"] in ("API", "CPU"):
            gpu_col = "— / `$0.000`"
            tot_col = f"`${c['total_usd']:.3f}`"
        elif c["is_cached_replay"]:
            gpu_col = "— (cached)"
            tot_col = "— (cached)"
        else:
            gpu_col = f"{c['gpu_hours']:.4f}h / `${c['gpu_usd']:.3f}`"
            tot_col = f"`${c['total_usd']:.3f}`"
        md.append(
            f"| `{c['sys_id']}` | {c['precision']} | `{c['tokenizer_name']}` | {c['total_tokens']:,} | "
            f"`${c['api_usd']:.3f}` | {cw} | {gpu_col} | {tot_col} | {c['is_cached_replay']} ({c.get('cost_category', '')}) |"
        )
    md.extend([
        "",
        "## 4. `dev_objective = 'ami_nmi_ari'` 对齐重核与 Step-0 缓存一致性审计",
        "",
        "```json",
        json.dumps({"dev_objective_audit": dev_audit, "step0_parity_audit": step0_audit}, indent=2, ensure_ascii=False),
        "```",
        "",
        "## 5. 困难混杂区块误差分解（`Event2012 M_01/M_07/M_21` & `Event2018 M_09/M_13/M_16`）",
        "",
        "| Dataset | Block | $K^*$ | 模型 | $K_f$ | AMI | ARI | Net FS Red. | Net FM Red. | Calls | Shown % |",
        "| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for h in hard_rows:
        md.append(
            f"| {h['dataset']} | `{h['block']}` | {h['k_true']} | `{h['sys_id']}` | {h['k_pred']} | "
            f"{h['ami']:.2f} | {h['ari']:.2f} | {h['net_fs_red']:+,} | {h['net_fm_red']:+,} | {h['calls']} | {h['shown_pct']:.2f}% |"
        )
    if q8b_p0_section:
        md.extend(["", "## 6. Qwen3-8B API P0 / P1 补充验证结果（重复稳定性 / 匿名化 / 法语提示 / 帖子对基线）", ""])
        rep_stats = (q8b_p0_section.get("summary") or {}).get("repeat_3run_stats", {})
        if rep_stats.get("summary_mean_std"):
            st = rep_stats["summary_mean_std"]
            md.extend([
                "### 6.1 三次独立重复稳定性（`HO-27 M_06+`, `Q5` vs `rep2` vs `rep3`）",
                "",
                "| Metric | 3-Run Mean | Std |",
                "| :--- | :---: | :---: |",
            ])
            for mk, mv in st.items():
                md.append(f"| `{mk}` | {mv['mean']:.2f} | {mv['std']:.3f} |")
            md.append("")
        if anon_audit_rows:
            md.extend([
                "### 6.2 抗记忆匿名化验证（`Q5_anon_pseudonym` / `Q5_anon_blind`）",
                "",
                "| Run (`exp_id`) | Dataset | Full AMI / ARI | HO AMI | Entity Mask % | Hashtag Mask % | Year Mask % | URL Mask % | Queries |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for ar in anon_audit_rows:
                md.append(
                    f"| `{ar['exp_id']}` | {ar['dataset']} | {ar['full_ami']:.2f} / {ar['full_ari']:.2f} | {ar['ho_ami']:.2f} | "
                    f"{ar['entity_mask_rate']:.2f}% | {ar['hashtag_mask_rate']:.2f}% | {ar['year_mask_rate']:.2f}% | {ar['url_mask_rate']:.2f}% | {ar['n_queries']} |"
                )
            md.append("")
        if "fr_prompt_event2018" in q8b_p0_section:
            fc = q8b_p0_section["fr_prompt_event2018"]
            mf_fr = fc.get("mean_full", {})
            mho_fr = fc.get("mean_held_out", {})
            md.extend([
                "### 6.3 法语提示消融（`Q5_fr_prompt` vs English `Q5` on `Event2018`）",
                "",
                f"- **Full-16**: AMI={mf_fr.get('ami', 0.0):.2f}, NMI={mf_fr.get('nmi', 0.0):.2f}, ARI={mf_fr.get('ari', 0.0):.2f} | **HO-11**: AMI={mho_fr.get('ami', 0.0):.2f}, ARI={mho_fr.get('ari', 0.0):.2f} (`calls={fc['calls']}`, `tokens={fc['tokens']:,}`)",
                "",
                "| Scope / Metric | FR Prompt | EN Prompt | Diff (FR-EN) | 95% CI | Wilcoxon `p` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ])
            for k_sc, pv in fc.get("paired_vs_en_prompt", {}).items():
                md.append(
                    f"| `{k_sc}` | {pv['fr_mean']:.2f} | {pv['en_mean']:.2f} | {pv['diff']:+.2f} | `[{pv['ci95'][0]:+.2f}, {pv['ci95'][1]:+.2f}]` | {pv['wilcoxon_p']:.4f} |"
                )
            md.append("")
        if q8b_p0_section.get("q5_diag_ablation"):
            md.extend([
                "### 6.4 `Q5` 主模型核心部件/随机调度消融与 `Event2018` 匿名化提示词诊断",
                "",
                "| Run (`sys_id`) | `Event2012` Full | `Event2018` Full | `P27 HO` Macro (AMI/NMI/ARI) | `P27 HO` Micro-Weighted | `P37 Full` Macro | Calls (`Sp/Mg`) | Tokens | Net FS / FM Red. |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for qr in q8b_p0_section["q5_diag_ablation"]:
                ef, ff, p27m, p27w, p37m = qr["en_full"], qr["fr_full"], qr["p27_macro"], qr["p27_micro"], qr["p37_macro"]
                md.append(
                    f"| `{qr['sys_id']}` | {ef['ami']:.2f}/{ef['nmi']:.2f}/{ef['ari']:.2f} | {ff['ami']:.2f}/{ff['nmi']:.2f}/{ff['ari']:.2f} | "
                    f"{p27m['ami']:.2f}/{p27m['nmi']:.2f}/{p27m['ari']:.2f} | {p27w['ami']:.2f}/{p27w['nmi']:.2f}/{p27w['ari']:.2f} | "
                    f"{p37m['ami']:.2f}/{p37m['nmi']:.2f}/{p37m['ari']:.2f} | {qr['calls']:,} ({qr['split_acc']}/{qr['merge_ops']}) | "
                    f"{qr['tokens']:,} | {qr['net_fs']:+,} / {qr['net_fm']:+,} |"
                )
            md.append("")
        if q8b_p0_section.get("event2018_anon_rubric"):
            ar_d = q8b_p0_section["event2018_anon_rubric"]
            md.extend([
                "| Run (`exp_id`) | Rubric / Mode | `Event2018` Full-16 | `Event2018` HO-11 | HO-11 Micro AMI/ARI | Split (`acc/cal`) | Merge (`ops/cal`) | Net FS / FM Red. | Mask % | Tokens (`err`) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in ar_d["rows"]:
                fm, hm, hw = r["full_macro"], r["ho_macro"], r["ho_micro"]
                ms = f"{r['min_mask_pct']:.2f}%" if r["min_mask_pct"] is not None else "—"
                md.append(
                    f"| `{r['exp_id']}` | {r['rubric']} | {fm['ami']:.2f}/{fm['nmi']:.2f}/{fm['ari']:.2f} | "
                    f"{hm['ami']:.2f}/{hm['nmi']:.2f}/{hm['ari']:.2f} | {hw['ami']:.2f}/{hw['ari']:.2f} | "
                    f"{r['sp_acc']}/{r['sp_calls']} | {r['mg_ops']}/{r['mg_calls']} | {r['net_fs']:+,} / {r['net_fm']:+,} | "
                    f"{ms} | {r['tokens']:,} (`{r['parse_errors']}`) |"
                )
            if ar_d.get("significance"):
                md.extend([
                    "",
                    "| Scope | `Event2018` 对比 (`A vs B`) | Metric | Mean A | Mean B | Diff | 95% CI | Wilcoxon `p` | 胜出块 |",
                    "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ])
                for s in ar_d["significance"]:
                    p_s = f"{s['wilcoxon_p']:.2e}" if s["wilcoxon_p"] < 1e-3 else f"{s['wilcoxon_p']:.4f}"
                    md.append(
                        f"| `{s['scope']}` | `{s['pair']}` | {s['metric']} | {s['mean_a']:.2f} | {s['mean_b']:.2f} | "
                        f"{s['diff']:+.2f} | `[{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]` | {p_s} | {s['n_pos']} |"
                    )
            md.append("")
    if gpu_p0_section:
        md.extend(["", "## 7. Colab GPU P0 / P1 实验审计结果（可插拔 Step-0 / 帖对 Reranker / 强多语言嵌入）", ""])
        if "p0_2b_step0_plug" in gpu_p0_section:
            md.extend([
                "### 7.1 可插拔 Step-0 + `FRAG-SED x Qwen3-Reranker-0.6B (E5)`（`P0-2b`, Full-37）",
                "",
                "| Step-0 Base | Stage (`sys_id`) | `Event2012` Full | `Event2018` Full | `P27 HO` Macro (AMI/NMI/ARI) | `P27 HO` Micro-Weighted | `P37 Full` Macro | Calls / Tokens | Wall(s) |",
                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in gpu_p0_section["p0_2b_step0_plug"]:
                ef, ff = r["en_full"], r["fr_full"]
                p27m, p27w, p37m = r["p27_macro"], r["p27_micro"], r["p37_macro"]
                md.append(
                    f"| `{r['method']}` | `{r['sys_id']}` | {ef['ami']:.2f}/{ef['nmi']:.2f}/{ef['ari']:.2f} | {ff['ami']:.2f}/{ff['nmi']:.2f}/{ff['ari']:.2f} | "
                    f"{p27m['ami']:.2f}/{p27m['nmi']:.2f}/{p27m['ari']:.2f} | {p27w['ami']:.2f}/{p27w['nmi']:.2f}/{p27w['ari']:.2f} | "
                    f"{p37m['ami']:.2f}/{p37m['nmi']:.2f}/{p37m['ari']:.2f} | {r['calls']:,} / {r['tokens']:,} | {r['wall_sec']:.1f} |"
                )
            md.append("")
        if "p0_4b_post_pair_e5" in gpu_p0_section:
            pp_d = gpu_p0_section["p0_4b_post_pair_e5"]
            md.extend([
                "### 7.2 匹配预算帖对基线 vs. 碎片级验证（`Qwen3-Reranker-0.6B E5`, `P0-4b`）",
                "",
                "| Run (`exp_id`) | Type | `Event2012` Full | `Event2018` Full | `P27 HO` Macro (AMI/NMI/ARI) | `P37 Full` Macro (AMI/ARI) | Calls (`ML/CL`) | Tokens |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for fr in pp_d.get("frag_ref", []):
                md.append(
                    f"| `{fr['exp_id']}` | Fragment-Level | {fr['en_full_ami']:.2f}/—/{fr['en_full_ari']:.2f} | {fr['fr_full_ami']:.2f}/—/{fr['fr_full_ari']:.2f} | "
                    f"{fr['p27_ami']:.2f}/{fr['p27_nmi']:.2f}/{fr['p27_ari']:.2f} | {fr['p37_ami']:.2f}/{fr['p37_ari']:.2f} | {fr['calls']:,} | {fr['tokens']:,} |"
                )
            for pr in pp_d.get("post_pair", []):
                ef, ff, p27m, p37m = pr["en_full"], pr["fr_full"], pr["p27_macro"], pr["p37_macro"]
                md.append(
                    f"| `{pr['exp_id']}` | Post-Pair Active | {ef['ami']:.2f}/{ef['nmi']:.2f}/{ef['ari']:.2f} | {ff['ami']:.2f}/{ff['nmi']:.2f}/{ff['ari']:.2f} | "
                    f"{p27m['ami']:.2f}/{p27m['nmi']:.2f}/{p27m['ari']:.2f} | {p37m['ami']:.2f}/{p37m['ari']:.2f} | {pr['calls']:,} ({pr['must_links']}/{pr['cannot_links']}) | {pr['tokens']:,} |"
                )
            md.append("")
        if "p1_2_multilingual_emb" in gpu_p0_section:
            m_d = gpu_p0_section["p1_2_multilingual_emb"]
            md.extend(["### 7.3 强多语言句向量消融（`Event2018`, `P1-2`）", ""])
            for enc_tag, qobj in m_d.get("quantiles", {}).items():
                b6 = (qobj or {}).get("blocks", {}).get("M_06", {})
                rc, kc = b6.get("rand_pair_cos", {}), b6.get("knn15_cos", {})
                md.append(
                    f"- **`{enc_tag}` Cosine Distribution (`Event2018 M_06`)**: `rand_pair_cos` p10/p50/p95 = `{rc.get('p10')}/{rc.get('p50')}/{rc.get('p95')}`; "
                    f"`knn15_cos` p10/p50/p95 = `{kc.get('p10')}/{kc.get('p50')}/{kc.get('p95')}`."
                )
            md.extend([
                "",
                "| Run (`exp_id`) | Encoder | $\\tau_{\\text{knn}}$ | Dev-5 AMI/ARI | `Event2018` Full-16 | `Event2018` HO-11 | HO-11 Micro AMI/ARI | Calls / Tokens | Wall(s) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in m_d.get("runs", []):
                md5, mf, mh, wh = r["mean_dev"], r["mean_full"], r["mean_held_out"], r["weighted_held_out"]
                md.append(
                    f"| `{r['exp_id']}` | `{r['enc_tag']}` | {float(r['tau_knn']):.2f} | {md5.get('ami', 0.0):.2f}/{md5.get('ari', 0.0):.2f} | "
                    f"{mf.get('ami', 0.0):.2f}/{mf.get('nmi', 0.0):.2f}/{mf.get('ari', 0.0):.2f} | "
                    f"{mh.get('ami', 0.0):.2f}/{mh.get('nmi', 0.0):.2f}/{mh.get('ari', 0.0):.2f} | "
                    f"{wh.get('ami', 0.0):.2f}/{wh.get('ari', 0.0):.2f} | {r['calls']:,} / {r['tokens']:,} | {r['wall_sec']:.1f} |"
                )
            if m_d.get("event2018_ho11_significance"):
                md.extend([
                    "",
                    "| `Event2018` HO-11 对比 (`A vs B`) | Metric | Mean A | Mean B | Diff | 95% CI | Wilcoxon `p` |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
                ])
                for s in m_d["event2018_ho11_significance"]:
                    p_s = f"{s['wilcoxon_p']:.2e}" if s["wilcoxon_p"] < 1e-3 else f"{s['wilcoxon_p']:.4f}"
                    md.append(
                        f"| `{s['pair']}` | {s['metric']} | {s['mean_a']:.2f} | {s['mean_b']:.2f} | {s['diff']:+.2f} | `[{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]` | {p_s} |"
                    )
            md.append("")
    if r2_section:
        md.extend([
            "",
            f"## 8. R2 审稿硬化实验全量审计（Colab GPU 状态：`{r2_section.get('r2_gpu_status')}`）",
            "",
        ])
        if r2_section.get("sens_rows"):
            md.extend([
                "### 8.1 主模型 `Q5` 超参敏感性、关键词归因、位置偏置与 `sr0/no_rollover`（Full-37）",
                "",
                "| Setting (`sys_id`) | 说明 | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37 Full` Macro | Calls (`Sp/Mg`) | Tokens | Net FS / FM Red. |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in r2_section["sens_rows"]:
                md.append(
                    f"| `{r['sys_id']}` | {r['desc']} | {_fmt3(r['en_full'])} | {_fmt3(r['fr_full'])} | {_fmt3(r['p27_macro'])} | "
                    f"{_fmt3(r['p37_macro'])} | {r['calls']:,} ({r['sp_acc']}/{r['mg_ops']}) | {r['tokens']:,} | {r['net_fs']:+,} / {r['net_fm']:+,} |"
                )
            md.append("")
        if r2_section.get("sched_rows"):
            md.extend([
                "### 8.2 正交调度拆分（Utility vs Cosine vs Size-Only vs 5-Seed Random, Full-37）",
                "",
                "| Budget | Schedule | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37 Full` Macro | Calls / Tokens |",
                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in r2_section["sched_rows"]:
                if r.get("is_aggregate"):
                    rs = r["rand_stats"]
                    ef, ff, h, p3 = rs["en_full"], rs["fr_full"], rs["ho27"], rs["full37"]
                    md.append(
                        f"| {r['budget']} | **{r['schedule']}** | {ef['ami']['mean']:.2f}±{ef['ami']['std']:.2f}/—/{ef['ari']['mean']:.2f}±{ef['ari']['std']:.2f} | "
                        f"{ff['ami']['mean']:.2f}±{ff['ami']['std']:.2f}/—/{ff['ari']['mean']:.2f}±{ff['ari']['std']:.2f} | "
                        f"**{h['ami']['mean']:.2f}±{h['ami']['std']:.2f} / {h['nmi']['mean']:.2f}±{h['nmi']['std']:.2f} / {h['ari']['mean']:.2f}±{h['ari']['std']:.2f}** | "
                        f"{p3['ami']['mean']:.2f}±{p3['ami']['std']:.2f} / — / {p3['ari']['mean']:.2f}±{p3['ari']['std']:.2f} | — |"
                    )
                else:
                    md.append(
                        f"| {r['budget']} | {r['schedule']} (`{r['sys_id']}`) | {_fmt3(r['en_full'])} | {_fmt3(r['fr_full'])} | "
                        f"{_fmt3(r['p27_macro'])} | {_fmt3(r['p37_macro'])} | {r['calls']:,} / {r['tokens']:,} |"
                    )
            md.append("")
        if r2_section.get("pair_ladder_rows"):
            md.extend([
                "### 8.3 三层帖对基线因果天梯（Graph Re-solve vs Cluster-DSU `[noCL/CL]` vs Fragment-Level）",
                "",
                "| Backend | Budget | Rung (`sys_id`) | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37 Full` Macro | Calls (`blk_cl`) / Tokens |",
                "| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in r2_section["pair_ladder_rows"]:
                md.append(
                    f"| `{r['backend']}` | {r['budget']} | {r['rung']} (`{r['sys_id']}`) | {_fmt3(r['en_full'])} | {_fmt3(r['fr_full'])} | "
                    f"{_fmt3(r['p27_macro'])} | {_fmt3(r['p37_macro'])} | {r['calls']:,} ({r['blocked_cl']}) / {r['tokens']:,} |"
                )
            md.append("")
        if r2_section.get("coarse_stress_rows"):
            md.extend([
                "### 8.4 污染/粗粒度 Step-0 压力测试（`coarse_kmeans` & `noisy_2dse`, Step-1 & `cannot-link` 条件效用）",
                "",
                "| Base | Variant (`sys_id`) | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37 Full` Macro | Calls (`Sp_acc`) | `blk_cl` | Tokens | Net FS / FM Red. |",
                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in r2_section["coarse_stress_rows"]:
                md.append(
                    f"| `{r['base']}` | `{r['sys_id']}` | {_fmt3(r['en_full'])} | {_fmt3(r['fr_full'])} | {_fmt3(r['p27_macro'])} | "
                    f"{_fmt3(r['p37_macro'])} | {r['calls']:,} ({r['sp_acc']}) | {r['blocked_cl']} | {r['tokens']:,} | {r['net_fs']:+,} / {r['net_fm']:+,} |"
                )
            md.append("")
        if r2_section.get("step0_grid_rows"):
            md.extend([
                "### 8.5 Step-0 图构超参 11 点敏感性网格（Full-37：`Step-0` vs `+ Q5` vs `+ E5`）",
                "",
                "| `(k_knn, tau_knn, alpha)` | Step-0 `Event2012` | Step-0 `Event2018` | Step-0 `P27 HO` | `+ Q5` `P27 HO` | `+ Q5` `P37 Full` | `Q5` Calls / Tokens | **`+ E5` `P27 HO`** | `+ E5` `P37 Full` | `E5` Calls / Tokens |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for g in r2_section["step0_grid_rows"]:
                s0, q5, e5 = g["step0"], g.get("q5"), g.get("e5")
                q_ho = _fmt3(q5["p27_macro"]) if q5 else "—"
                q_p37 = _fmt3(q5["p37_macro"]) if q5 else "—"
                q_ct = f"{q5['calls']:,} / {q5['tokens']:,}" if q5 else "—"
                e_ho = _fmt3(e5["p27_macro"]) if e5 else "—"
                e_p37 = _fmt3(e5["p37_macro"]) if e5 else "—"
                e_ct = f"{e5['calls']:,} / {e5['tokens']:,}" if e5 else "—"
                md.append(
                    f"| `({g['knn_k']}, {g['tau_knn']:.2f}, {g['attr_alpha']:.2f})` | {_fmt3(s0['en_full'])} | {_fmt3(s0['fr_full'])} | "
                    f"{_fmt3(s0['p27_macro'])} | {q_ho} | {q_p37} | {q_ct} | {e_ho} | {e_p37} | {e_ct} |"
                )
            md.append("")
        if r2_section.get("anon_leakfree_rows"):
            md.extend([
                "### 8.6 防泄漏 Dev-10 Full-37 匿名化对比（`Pseudonym` & `Blind`）",
                "",
                "| Mode | Rubric (`sys_id`) | Dev-10 (3-Met / 5-Met) | Dev-10 Winner? | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37 Full` Macro | Calls / Tokens | Net FM Red. |",
                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in r2_section["anon_leakfree_rows"]:
                w_mark = "**Yes (Selected)**" if r["is_dev10_winner"] else "No"
                md.append(
                    f"| `{r['mode']}` | `{r['rubric']}` (`{r['sys_id']}`) | {r['dev10_3m']:.3f} / {r['dev10_5m']:.3f} | {w_mark} | "
                    f"{_fmt3(r['en_full'])} | {_fmt3(r['fr_full'])} | {_fmt3(r['p27_macro'])} | {_fmt3(r['p37_macro'])} | {r['calls']:,} / {r['tokens']:,} | {r['net_fm']:+,} |"
                )
            md.append("")
        if r2_section.get("variance_decomp"):
            md.extend([
                "### 8.7 多源方差分解（`HO-27 M_06+`）",
                "",
                "| Variance Source | Scope | `n` | AMI (`mean ± std`) | NMI (`mean ± std`) | ARI (`mean ± std`) | Notes |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
            ])
            for r in r2_section["variance_decomp"]:
                md.append(f"| {r['source']} | {r['scope']} | {r['n_samples']} | {r['ami']} | {r['nmi']} | {r['ari']} | {r['note']} |")
            md.append("")
        wld = r2_section.get("win_loss_diag") or {}
        if wld.get("ho27_win_tie_loss"):
            md.extend([
                "### 8.8 逐块胜负统计、困难块 `Event2018 M_09` 与非单调预算诊断",
                "",
                "| `HO-27` Contrast | Metric | Win | Tie | Loss | Degraded Blocks |",
                "| :--- | :---: | :---: | :---: | :---: | :--- |",
            ])
            for r in wld["ho27_win_tie_loss"]:
                md.append(f"| `{r['pair']}` | {r['metric']} | {r['win']} | {r['tie']} | {r['loss']} | {r['loss_blocks'] or '—'} |")
            md.append("")
        if wld.get("m09_breakdown"):
            md.extend([
                "**`Event2018 M_09` ($K^*=31$) 逐系统拆合误差诊断：**",
                "",
                "| System (`sys_id`) | $K_f$ | AMI | ARI | Split (`acc/cal`) | Merge (`ops/cal`) | Net FS Red. | Net FM Red. |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in wld["m09_breakdown"]:
                md.append(
                    f"| `{r['sys_id']}` | {r['k_pred']} | {r['ami']:.2f} | {r['ari']:.2f} | {r['sp_acc_cal']} | {r['mg_ops_cal']} | {r['net_fs']:+,} | {r['net_fm']:+,} |"
                )
            md.append("")
        if wld.get("budget_nonmonotonicity"):
            md.extend([
                "**未校准 `A1 (thr=0.50)` 预算非单调性 vs 校准 `E5 (thr=0.05)` 单调缩放：**",
                "",
                "| Regime | `exp_id` | `P27 HO` (AMI/NMI/ARI) | `P37 Full` (AMI/ARI) | Calls (`Sp/Mg`) | Tokens | Diagnosis |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
            ])
            for r in wld["budget_nonmonotonicity"]:
                md.append(
                    f"| {r['regime']} | `{r['exp_id']}` | {r['p27_ami']:.2f} / {r['p27_nmi']:.2f} / {r['p27_ari']:.2f} | "
                    f"{r['p37_ami']:.2f} / {r['p37_ari']:.2f} | {r['total_calls']:,} ({r['sp_calls']}/{r['mg_calls']}) | {r['total_tokens']:,} | {r['note']} |"
                )
            md.append("")
        if r2_section.get("bge_m3_full37_rows"):
            md.extend([
                "### 8.9 Full-37 强多语言嵌入升级对比（`BAAI/bge-m3`: `Step-0` / `Cosine-Best` / `FRAG-SED × E5` / `FRAG-SED × Q5`）",
                "",
                "| Regime | Stage (`sys_id`) | $\\tau_{\\text{knn}}$ | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P27 HO` Micro | `P37 Full` Macro | Calls / Tokens | Net FM (`EN` / `FR`) |",
                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in r2_section["bge_m3_full37_rows"]:
                md.append(
                    f"| `{r['regime']}` | {r['stage_label']} (`{r['sys_id']}`) | {r['tau_knn']:.2f} | {_fmt3(r['en_full'])} | {_fmt3(r['fr_full'])} | "
                    f"**{_fmt3(r['p27_macro'])}** | {_fmt3(r['p27_micro'])} | {_fmt3(r['p37_macro'])} | {r['calls']:,} / {r['tokens']:,} | "
                    f"{r['en_net_fm']:+,} / {r['fr_net_fm']:+,} |"
                )
            f8_rows = [s for s in sig_rows if s["family"] == "F8_BGEM3_Full37" and s["scope"] == "Pooled-27 HO"]
            if f8_rows:
                md.extend([
                    "",
                    "**`F8_BGEM3_Full37` 配对显著性校验（`Pooled-27 HO`）：**",
                    "",
                    "| `A vs B` | Metric | Mean A | Mean B | Diff | 95% CI | Raw `p` | **`p_holm`** | W/T/L |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ])
                for s in f8_rows:
                    md.append(
                        f"| `{s['pair']}` | {s['metric']} | {s['mean_a']:.2f} | {s['mean_b']:.2f} | {s['mean_diff']:+.2f} | "
                        f"`[{s['ci95_low']:+.2f}, {s['ci95_high']:+.2f}]` | {_fmt_p(s['wilcoxon_p'])} | **{_fmt_p(s['p_holm'])}** | {s['win_tie_loss']} |"
                    )
            md.append("")

    if r3_section:
        md.extend([
            "",
            "## 9. 期刊审稿统计学稳健性、严格预算合规与单因素证据粒度审计 (`R3` / `F9`)",
            "",
        ])
        if r3_section.get("per_corpus_and_m21"):
            md.extend([
                "### 9.1 分语料效应量（`EN HO-16` / `FR HO-11`）与剔除 `Event2012 M_21`（`HO-26`）敏感性",
                "",
                "| Scope | 对比组合 (`A vs B`) | Metric | Mean A | Mean B | Diff | 95% CI | Wilcoxon `p` | `r` / `dz` | W/T/L |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in r3_section["per_corpus_and_m21"]:
                md.append(
                    f"| `{r['scope']}` | `{r['pair']}` | {r['metric']} | {r['mean_a']:.2f} | {r['mean_b']:.2f} | {r['mean_diff']:+.2f} | "
                    f"`[{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}]` | {_fmt_p(r['wilcoxon_p'])} | "
                    f"{r['rank_biserial_r']:+.3f} / {r['cohen_dz']:+.3f} | {r['win_tie_loss']} |"
                )
            md.append("")
        if r3_section.get("temporal_sensitivity"):
            md.extend([
                "### 9.2 流内时间自相关稳健性：`Moving-Block Bootstrap (L=2, 3)` 与连续 3 日删窗检定 (`Pooled-27 HO`)",
                "",
                "| 对比组合 (`A vs B`) | Metric | Diff | IID 95% CI | MBB ($L=2$) 95% CI | MBB ($L=3$) 95% CI | Leave-3-Out `min Diff` / `max p` (All $p<0.05$?) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in r3_section["temporal_sensitivity"]:
                md.append(
                    f"| `{r['pair']}` | {r['metric']} | {r['mean_diff']:+.2f} | "
                    f"`[{r['iid_ci'][0]:+.2f}, {r['iid_ci'][1]:+.2f}]` | "
                    f"`[{r['mbb_L2_ci'][0]:+.2f}, {r['mbb_L2_ci'][1]:+.2f}]` | "
                    f"`[{r['mbb_L3_ci'][0]:+.2f}, {r['mbb_L3_ci'][1]:+.2f}]` | "
                    f"`{r['lwo_min_diff']:+.2f}` / `{_fmt_p(r['lwo_max_p'])}` (`{r['lwo_all_p_lt_0p05']}`) |"
                )
            md.append("")
        if r3_section.get("budget_compliance_rows"):
            md.extend([
                "### 9.3 逐块预算单位与超限合规明细 (`tokens/block`, Full-37)",
                "",
                "| `sys_id` | Regime | Unit | Cap $B$ | 37-Block Total Tok | Blocks Over (`n/37`) | Sum Overshoot | Max Block Tok |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in r3_section["budget_compliance_rows"]:
                md.append(
                    f"| `{r['sys_id']}` | `{r['cap_mode']}` | `{r['unit']}` | {r['nominal_cap']:,} | {r['actual_total_tokens']:,} | "
                    f"**{r['n_over']} / {r['n_blocks']}** | {r['sum_overshoot']:,} | {r['max_block_tokens']:,} |"
                )
            md.append("")
        if r3_section.get("evidence_ctrl_rows"):
            md.extend([
                "### 9.4 代表帖选取策略消融（证据视图对比 `R3_ev_*`, 固定 `2D-SE` / 无 Split / `utility` / `k=1` / `CleanConstraintDSU`）",
                "",
                "| Evidence Arm (`sys_id`) | Budget | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P27 HO` Micro | `P37 Full` | Calls | Tokens (`over`) | Shown % |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in r3_section["evidence_ctrl_rows"]:
                ov_s = f"{r['tokens']:,} ({r['n_over']})" if r['nominal_cap'] is not None else f"{r['tokens']:,} (unb)"
                md.append(
                    f"| {r['arm_label']} (`{r['sys_id']}`) | {r['budget_tag']} | {_fmt3(r['en_full'])} | {_fmt3(r['fr_full'])} | "
                    f"**{_fmt3(r['p27_macro'])}** | {_fmt3(r['p27_micro'])} | {_fmt3(r['p37_macro'])} | {r['calls']:,} | {ov_s} | {r['shown_pct']:.2f}% |"
                )
            f9_rows = [s for s in sig_rows if s["family"] == "F9_Journal_Controlled" and s["scope"] == "Pooled-27 HO"]
            if f9_rows:
                md.extend([
                    "",
                    "**`F9_Journal_Controlled` 配对 Holm-Bonferroni 检定 (`Pooled-27 HO`)：**",
                    "",
                    "| `A vs B` | Metric | Mean A | Mean B | Diff | 95% CI | Raw `p` | **`p_holm`** | W/T/L |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ])
                for s in f9_rows:
                    md.append(
                        f"| `{s['pair']}` | {s['metric']} | {s['mean_a']:.2f} | {s['mean_b']:.2f} | {s['mean_diff']:+.2f} | "
                        f"`[{s['ci95_low']:+.2f}, {s['ci95_high']:+.2f}]` | {_fmt_p(s['wilcoxon_p'])} | **{_fmt_p(s['p_holm'])}** | {s['win_tie_loss']} |"
                    )
            md.append("")

    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    _write_canonical_paper_tables(
        systems=systems,
        weighted_dict=weighted_dict,
        sig_rows=sig_rows,
        cost_rows=cost_rows,
        q8b_p0_section=q8b_p0_section,
        gpu_p0_section=gpu_p0_section,
        r2_section=r2_section,
        r3_section=r3_section,
        dev_audit=dev_audit,
        dataset_manifest=dataset_manifest,
    )
    print(f"Wrote audit report: {REPORT_MD} ({len(sig_rows)} sig rows, {len(weighted_rows)} systems, {len(hard_rows)} hard-block rows)")


def _fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 1e-3 else f"{p:.4f}"


def _mean_std_dict(rows: List[Dict[str, float]], keys: Sequence[str] = ("ami", "nmi", "ari")) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows]
        out[k] = {
            "mean": round(statistics.mean(vals), 2),
            "std": round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0,
        }
    return out


def _sys_row_metrics(sid: str, systems: Dict[str, Dict[str, Any]], weighted_dict: Dict[str, Any]) -> Dict[str, Any]:
    sd, w = systems[sid], weighted_dict[sid]
    me, mf = sd["meta_en"], sd["meta_fr"]
    tok_ho27 = sum(
        int(rec.get("tokens", rec.get("total_tokens", 0)))
        for meta in (me, mf)
        for bk, rec in (meta.get("per_block") or {}).items()
        if int(bk.split("_")[1]) >= 6
    )
    return {
        "sys_id": sid,
        "label": sd["label"],
        "en_full": w["EN"]["macro"],
        "fr_full": w["FR"]["macro"],
        "p27_macro": w["P27_HO"]["macro"],
        "p27_micro": w["P27_HO"]["micro_weighted"],
        "p37_macro": w["P37_Full"]["macro"],
        "p37_micro": w["P37_Full"]["micro_weighted"],
        "calls": int(me.get("total_calls", 0)) + int(mf.get("total_calls", 0)),
        "sp_calls": int(me.get("split_calls", 0)) + int(mf.get("split_calls", 0)),
        "sp_acc": int(me.get("split_accepted", 0)) + int(mf.get("split_accepted", 0)),
        "mg_calls": int(me.get("merge_calls", 0)) + int(mf.get("merge_calls", 0)),
        "mg_ops": int(me.get("merge_ops", 0)) + int(mf.get("merge_ops", 0)),
        "blocked_cl": int(me.get("blocked_by_cl", 0)) + int(mf.get("blocked_by_cl", 0)),
        "tokens": int(me.get("total_tokens", 0)) + int(mf.get("total_tokens", 0)),
        "tokens_ho27": tok_ho27,
        "parse_errors": int(me.get("total_parse_errors", 0)) + int(mf.get("total_parse_errors", 0)),
        "net_fs": sum(
            int(r.get("audit", {}).get("error_transition", {}).get("net_false_split_reduction", 0))
            for m in (me, mf) for r in m.get("per_block", {}).values()
        ),
        "net_fm": sum(
            int(r.get("audit", {}).get("error_transition", {}).get("net_false_merge_reduction", 0))
            for m in (me, mf) for r in m.get("per_block", {}).values()
        ),
    }


def _build_r2_audit_sections(
    *,
    systems: Dict[str, Dict[str, Any]],
    weighted_dict: Dict[str, Any],
    sig_rows: List[Dict[str, Any]],
    q8b_p0_section: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble all R2 paper-hardening tables and diagnostic breakdowns from archived runs."""
    r2: Dict[str, Any] = {
        "r2_gpu_status": "present" if (ROOT / "docs" / "results" / "r2_gpu" / "runs").exists() else "pending_colab_execution",
    }
    r2_sum = _load_json(ROOT / "docs" / "results" / "r2_paper_hardening" / "r2_paper_hardening_summary.json") or {}
    r2["local_summary_meta"] = {
        k: r2_sum.get(k) for k in ("n_run_files", "total_live_calls_session", "total_cached_calls_session") if k in r2_sum
    }

    # 1. Main-Model Q5 Sensitivity + Position Bias + Rollover
    sens_specs = [
        ("Q5_optimal", "Anchor: Q5 optimal (`inc_story, med=2, kw=0, k=1, tau=0.50`)"),
        ("Q5_wo_split", "Component: w/o Step-1 Split (`enable_split=False`)"),
        ("Q5_wo_cannot_link", "Component: w/o Hard Cannot-Link (`use_cannot_link=False`)"),
        ("Q5_wo_merge", "Component: w/o Step-2 Merge (`enable_merge=False`)"),
        ("Q5_kw2", "Summary Keywords: `max_keywords=2`"),
        ("Q5_kw5", "Summary Keywords: `max_keywords=5`"),
        ("Q5_med1", "Medoids Count: `max_medoids=1`"),
        ("Q5_med3", "Medoids Count: `max_medoids=3`"),
        ("Q5_k2", "Pack Window: `k=2`"),
        ("Q5_k4", "Pack Window & Pos-Bias Anchor: `k=4 (sim_desc)`"),
        ("Q5_k4_sim_asc", "Pos-Bias: `k=4 (sim_asc order)`"),
        ("Q5_k4_shuffle", "Pos-Bias: `k=4 (shuffle order)`"),
        ("Q5_rubric_balanced_k1", "Rubric at `k=1`: `balanced_subevent` (`kw=0`)"),
        ("Q5_rubric_strict_k1", "Rubric at `k=1`: `strict` (`kw=0`)"),
        ("Q5_tau0p45", "Cosine Gate: `tau_lo=0.45`"),
        ("Q5_tau0p55", "Cosine Gate: `tau_lo=0.55`"),
        ("Q5_B5k", "Budget `B=5k`: `sr=0.20, rollover=True`"),
        ("Q5_B5k_no_rollover", "Budget `B=5k`: `sr=0.20, rollover=False`"),
        ("Q5_B5k_sr0", "Budget `B=5k`: `sr=0.00 (Merge-only)`"),
        ("Q5_B10k", "Budget `B=10k`: `sr=0.20, rollover=True`"),
        ("Q5_B10k_no_rollover", "Budget `B=10k`: `sr=0.20, rollover=False`"),
        ("Q5_B10k_sr0", "Budget `B=10k`: `sr=0.00 (Merge-only)`"),
    ]
    r2["sens_rows"] = [
        {**_sys_row_metrics(sid, systems, weighted_dict), "desc": desc}
        for sid, desc in sens_specs if sid in systems
    ]

    # 2. Orthogonal Scheduling Decomposition + 5-Seed Random Summary
    sched_rows: List[Dict[str, Any]] = []
    rand_5seed_summary: Dict[str, Any] = {}
    for btag, u_id, c_id, s_id, r42_id in [
        ("B=5,000", "Q5_B5k", "Q5_B5k_cosine", "Q5_B5k_size_only", "Q5_B5k_random"),
        ("B=10,000", "Q5_B10k", "Q5_B10k_cosine", "Q5_B10k_size_only", "Q5_B10k_random"),
    ]:
        for order_lbl, sid in [
            ("Utility `U(a)` (Size x Cos)", u_id),
            ("Cosine-Only Order", c_id),
            ("Size-Only Order", s_id),
            ("Random (seed=42)", r42_id),
        ]:
            if sid in systems:
                sched_rows.append({"budget": btag, "schedule": order_lbl, **_sys_row_metrics(sid, systems, weighted_dict)})
        r_ids = [r42_id] + [f"{r42_id}_s{sd}" for sd in (43, 44, 45, 46)]
        avail = [rid for rid in r_ids if rid in systems]
        if len(avail) >= 2:
            ms_ho = _mean_std_dict([weighted_dict[rid]["P27_HO"]["macro"] for rid in avail])
            ms_full = _mean_std_dict([weighted_dict[rid]["P37_Full"]["macro"] for rid in avail])
            ms_en = _mean_std_dict([weighted_dict[rid]["EN"]["macro"] for rid in avail])
            ms_fr = _mean_std_dict([weighted_dict[rid]["FR"]["macro"] for rid in avail])
            rand_5seed_summary[btag] = {
                "n_seeds": len(avail), "seeds": avail,
                "ho27": ms_ho, "full37": ms_full, "en_full": ms_en, "fr_full": ms_fr,
            }
            sched_rows.append({
                "budget": btag,
                "schedule": f"Random {len(avail)}-Seed Mean ± Std",
                "sys_id": f"{r42_id}_{len(avail)}seeds",
                "is_aggregate": True,
                "rand_stats": rand_5seed_summary[btag],
            })
    r2["sched_rows"] = sched_rows
    r2["rand_5seed_summary"] = rand_5seed_summary

    # 3. 3-Rung Post-Pair Causal Ladder (Graph Re-solve vs Cluster-DSU [noCL/CL] vs Fragment-Level)
    ladder_specs = [
        ("Qwen3-8B", "B=20k", "Rung 1: Post-Pair Graph Re-solve", "Q5_post_pair_B20000"),
        ("Qwen3-8B", "B=20k", "Rung 2a: Post-Pair + Cluster DSU (noCL)", "Q5_post_pair_dsu_nocl_B20000"),
        ("Qwen3-8B", "B=20k", "Rung 2b: Post-Pair + Cluster DSU (CL)", "Q5_post_pair_dsu_B20000"),
        ("Qwen3-8B", "B=20k", "Rung 3: FRAG-SED Fragment (`Q5_B20k_sr10`)", "Q5_B20k_sr10"),
        ("Qwen3-8B", "B=10k", "Rung 1: Post-Pair Graph Re-solve", "Q5_post_pair_B10000"),
        ("Qwen3-8B", "B=10k", "Rung 2a: Post-Pair + Cluster DSU (noCL)", "Q5_post_pair_dsu_nocl_B10000"),
        ("Qwen3-8B", "B=10k", "Rung 2b: Post-Pair + Cluster DSU (CL)", "Q5_post_pair_dsu_B10000"),
        ("Qwen3-8B", "B=10k", "Rung 3: FRAG-SED Fragment (`Q5_B10k`)", "Q5_B10k"),
        ("Qwen3-8B", "B=5k", "Rung 1: Post-Pair Graph Re-solve", "Q5_post_pair_B5000"),
        ("Qwen3-8B", "B=5k", "Rung 2a: Post-Pair + Cluster DSU (noCL)", "Q5_post_pair_dsu_nocl_B5000"),
        ("Qwen3-8B", "B=5k", "Rung 2b: Post-Pair + Cluster DSU (CL)", "Q5_post_pair_dsu_B5000"),
        ("Qwen3-8B", "B=5k", "Rung 3: FRAG-SED Fragment (`Q5_B5k`)", "Q5_B5k"),
        ("Reranker E5", "B=20k", "Rung 1: Post-Pair Graph Re-solve", "P0_4b_post_pair_e5_B20000"),
        ("Reranker E5", "B=20k", "Rung 2a: Post-Pair + Cluster DSU (noCL)", "R2_pair_dsu_nocl_e5_B20000"),
        ("Reranker E5", "B=20k", "Rung 2b: Post-Pair + Cluster DSU (CL)", "R2_pair_dsu_e5_B20000"),
        ("Reranker E5", "B=10k", "Rung 1: Post-Pair Graph Re-solve", "P0_4b_post_pair_e5_B10000"),
        ("Reranker E5", "B=10k", "Rung 2a: Post-Pair + Cluster DSU (noCL)", "R2_pair_dsu_nocl_e5_B10000"),
        ("Reranker E5", "B=10k", "Rung 2b: Post-Pair + Cluster DSU (CL)", "R2_pair_dsu_e5_B10000"),
        ("Reranker E5", "B=5k", "Rung 1: Post-Pair Graph Re-solve", "P0_4b_post_pair_e5_B5000"),
        ("Reranker E5", "B=5k", "Rung 2a: Post-Pair + Cluster DSU (noCL)", "R2_pair_dsu_nocl_e5_B5000"),
        ("Reranker E5", "B=5k", "Rung 2b: Post-Pair + Cluster DSU (CL)", "R2_pair_dsu_e5_B5000"),
        ("Reranker E5", "None", "Rung 3: FRAG-SED Fragment (`E5_reranker`)", "E5_reranker"),
    ]
    r2["pair_ladder_rows"] = [
        {"backend": be, "budget": bg, "rung": rg, **_sys_row_metrics(sid, systems, weighted_dict)}
        for be, bg, rg, sid in ladder_specs if sid in systems
    ]

    # 4. Coarse / Contaminated Step-0 Stress Test
    coarse_rows: List[Dict[str, Any]] = []
    for base in ("coarse_kmeans", "noisy_2dse"):
        for vtag in ("step0", "q5_full", "q5_wo_split", "q5_wo_cl", "q5bal_full", "q5bal_wo_split", "q5bal_wo_cl", "e5_full", "e5_wo_split", "e5_wo_cl", "e5_hyst", "a1_full", "a1_wo_split"):
            sid = f"R2_stress_{base}_{vtag}"
            if sid in systems:
                coarse_rows.append({"base": base, "variant": vtag, **_sys_row_metrics(sid, systems, weighted_dict)})
    r2["coarse_stress_rows"] = coarse_rows

    # 5. Step-0 11-Point Hyperparameter Grid
    grid_pts = [
        (10, 0.40, 0.50), (10, 0.50, 0.50), (10, 0.60, 0.50),
        (15, 0.40, 0.50), (15, 0.50, 0.50), (15, 0.60, 0.50),
        (25, 0.40, 0.50), (25, 0.50, 0.50), (25, 0.60, 0.50),
        (15, 0.50, 0.00), (15, 0.50, 1.00),
    ]
    s0_grid_rows: List[Dict[str, Any]] = []
    for kk, tk, aa in grid_pts:
        if kk == 15 and abs(tk - 0.50) < 1e-9 and abs(aa - 0.50) < 1e-9:
            sid0, sidq, side5 = "Step0_2DSE", "Q5_optimal", "E5_reranker"
        else:
            tag = f"k{kk}_t{f'{tk:.2f}'.replace('.', 'p')}_a{f'{aa:.2f}'.replace('.', 'p')}"
            sid0, sidq, side5 = f"R2_s0grid_{tag}_step0", f"R2_s0grid_{tag}_q5", f"R2_s0grid_{tag}_e5"
        if sid0 in systems:
            row: Dict[str, Any] = {
                "knn_k": kk, "tau_knn": tk, "attr_alpha": aa,
                "step0": _sys_row_metrics(sid0, systems, weighted_dict),
            }
            if sidq in systems:
                row["q5"] = _sys_row_metrics(sidq, systems, weighted_dict)
            if side5 in systems:
                row["e5"] = _sys_row_metrics(side5, systems, weighted_dict)
            s0_grid_rows.append(row)
    r2["step0_grid_rows"] = s0_grid_rows

    # 5B. Full-37 BAAI/bge-m3 Encoder Upgrade Table
    cal_s0_meta = systems.get("R2_bge_m3_cal_step0", {}).get("meta_en", {}) or {}
    cal_tau_default = float((cal_s0_meta.get("extra_meta") or {}).get("tau_knn", 0.60))
    bge_specs = [
        ("def", "Step-0 (`2D-SE`, def)", "R2_bge_m3_def_step0"),
        ("def", "Cosine-Best (def)", "R2_bge_m3_def_cosine_best"),
        ("def", "`FRAG-SED × E5` (def)", "R2_bge_m3_def_fragsed_e5"),
        ("def", "`FRAG-SED × Q5` (def)", "R2_bge_m3_def_fragsed_q5"),
        ("cal", "Step-0 (`2D-SE`, Dev-5 cal)", "R2_bge_m3_cal_step0"),
        ("cal", "Cosine-Best (Dev-5 cal)", "R2_bge_m3_cal_cosine_best"),
        ("cal", "`FRAG-SED × E5` (Dev-5 cal)", "R2_bge_m3_cal_fragsed_e5"),
        ("cal", "`FRAG-SED × Q5` (Dev-5 cal)", "R2_bge_m3_cal_fragsed_q5"),
    ]
    bge_rows: List[Dict[str, Any]] = []
    for reg, st_lbl, sid in bge_specs:
        if sid not in systems:
            continue
        sd = systems[sid]
        me_em = (sd["meta_en"].get("extra_meta") or {})
        tk = me_em.get("tau_knn")
        if tk is None:
            tk = 0.50 if reg == "def" else cal_tau_default
        en_fm = sum(int(r.get("audit", {}).get("error_transition", {}).get("net_false_merge_reduction", 0)) for r in sd["meta_en"].get("per_block", {}).values())
        fr_fm = sum(int(r.get("audit", {}).get("error_transition", {}).get("net_false_merge_reduction", 0)) for r in sd["meta_fr"].get("per_block", {}).values())
        bge_rows.append({
            "regime": reg,
            "stage_label": st_lbl,
            "tau_knn": float(tk),
            "en_net_fm": en_fm,
            "fr_net_fm": fr_fm,
            **_sys_row_metrics(sid, systems, weighted_dict),
        })
    r2["bge_m3_full37_rows"] = bge_rows

    # 6. Leak-Free Dev-10 Full-37 Anonymization Table
    anon_lf = r2_sum.get("anon_dev10_leakfree_selection") or {}
    anon_rows: List[Dict[str, Any]] = []
    for mode in ("pseudonym", "blind"):
        md_m = anon_lf.get(mode) or {}
        winner_3m = md_m.get("dev10_winner_3metric")
        for cand in md_m.get("candidates", []):
            eid = cand["exp_id"]
            if eid in systems:
                m = _sys_row_metrics(eid, systems, weighted_dict)
                anon_rows.append({
                    **m,
                    "mode": mode,
                    "rubric": cand["rubric"],
                    "dev10_3m": cand["dev10_ami_nmi_ari"],
                    "dev10_5m": cand["dev10_legacy_5metric"],
                    "is_dev10_winner": cand["rubric"] == winner_3m,
                })
    r2["anon_leakfree_rows"] = anon_rows

    # 7. Multi-Source Variance Decomposition (HO-27 M_06+)
    var_rows: List[Dict[str, Any]] = []
    rep_st = (q8b_p0_section.get("summary") or {}).get("repeat_3run_stats", {}).get("summary_mean_std", {})
    if rep_st:
        var_rows.append({
            "source": "1. Repeat Stability (`temp=0.0`, 3 runs)",
            "scope": "HO-27",
            "n_samples": 3,
            "ami": f"{rep_st['p27_ami']['mean']:.2f} ± {rep_st['p27_ami']['std']:.3f}",
            "nmi": f"{rep_st['p27_nmi']['mean']:.2f} ± {rep_st['p27_nmi']['std']:.3f}",
            "ari": f"{rep_st['p27_ari']['mean']:.2f} ± {rep_st['p27_ari']['std']:.3f}",
            "note": "Deterministic greedy decoding variance",
        })
    for btag in ("B=5,000", "B=10,000"):
        rs = rand_5seed_summary.get(btag)
        if rs:
            h = rs["ho27"]
            var_rows.append({
                "source": f"2. Random Scheduling ({btag}, seeds 42..46)",
                "scope": "HO-27",
                "n_samples": rs["n_seeds"],
                "ami": f"{h['ami']['mean']:.2f} ± {h['ami']['std']:.3f}",
                "nmi": f"{h['nmi']['mean']:.2f} ± {h['nmi']['std']:.3f}",
                "ari": f"{h['ari']['mean']:.2f} ± {h['ari']['std']:.3f}",
                "note": f"Full-37 ARI ± {rs['full37']['ari']['std']:.3f}",
            })

    def _ho27_from_r2(eid: str) -> Optional[Dict[str, float]]:
        p_en = (ROOT / "docs" / "results" / "r2_paper_hardening" / "runs" / f"{eid}_event2012.json")
        p_fr = (ROOT / "docs" / "results" / "r2_paper_hardening" / "runs" / f"{eid}_event2018.json")
        if not (p_en.exists() and p_fr.exists()):
            return None
        j_en, j_fr = _load_json(p_en), _load_json(p_fr)
        if not j_en or not j_fr:
            return None
        n_en = _normalize_per_block("Event2012", j_en["per_block"])
        n_fr = _normalize_per_block("Event2018", j_fr["per_block"])
        pool = {f"EN_{k}": n_en[k] for k in EN_HO_KEYS if k in n_en}
        pool.update({f"FR_{k}": n_fr[k] for k in FR_HO_KEYS if k in n_fr})
        return weighted_block_average(pool)["macro"]

    if "Q5_optimal" in systems:
        para_vecs = [("default", weighted_dict["Q5_optimal"]["P27_HO"]["macro"])]
        for pid in ("Q5_para1_ho27", "Q5_para2_ho27"):
            v = _ho27_from_r2(pid)
            if v:
                para_vecs.append((pid, v))
        if len(para_vecs) >= 2:
            ms_p = _mean_std_dict([x[1] for x in para_vecs])
            var_rows.append({
                "source": "3. Prompt Paraphrase Framing (`temp=0.0`, 3 prompts)",
                "scope": "HO-27",
                "n_samples": len(para_vecs),
                "ami": f"{ms_p['ami']['mean']:.2f} ± {ms_p['ami']['std']:.3f}",
                "nmi": f"{ms_p['nmi']['mean']:.2f} ± {ms_p['nmi']['std']:.3f}",
                "ari": f"{ms_p['ari']['mean']:.2f} ± {ms_p['ari']['std']:.3f}",
                "note": "Default vs Newsroom (`para1`) vs Timeline (`para2`)",
            })
            r2["paraphrase_runs"] = [{"id": pid, **v} for pid, v in para_vecs]

    t03_vecs = []
    for tid in ("Q5_temp0p3_s1_ho27", "Q5_temp0p3_s2_ho27", "Q5_temp0p3_s3_ho27"):
        v = _ho27_from_r2(tid)
        if v:
            t03_vecs.append((tid, v))
    if len(t03_vecs) >= 2:
        ms_t = _mean_std_dict([x[1] for x in t03_vecs])
        var_rows.append({
            "source": "4. Sampling Variance (`temp=0.3, top_p=0.95`, 3 seeds)",
            "scope": "HO-27",
            "n_samples": len(t03_vecs),
            "ami": f"{ms_t['ami']['mean']:.2f} ± {ms_t['ami']['std']:.3f}",
            "nmi": f"{ms_t['nmi']['mean']:.2f} ± {ms_t['nmi']['std']:.3f}",
            "ari": f"{ms_t['ari']['mean']:.2f} ± {ms_t['ari']['std']:.3f}",
            "note": "Multi-seed stochastic decoding check",
        })
        r2["temp0p3_runs"] = [{"id": tid, **v} for tid, v in t03_vecs]
    r2["variance_decomp"] = var_rows

    # 8. Win/Loss/Failure & Budget Non-Monotonicity Diagnostics
    wl_rows: List[Dict[str, Any]] = []
    if "Q5_optimal" in systems:
        for cmp_id in ("Step0_2DSE", "HISEvent", "RPLM_SED_d", "RagSEDE", "IB_cosine_best", "E5_reranker"):
            if cmp_id not in systems:
                continue
            for m in ("ami", "ari"):
                w_cnt, t_cnt, l_cnt = 0, 0, 0
                losses: List[str] = []
                for dname, dshort, bkeys in [("Event2012", "EN", EN_HO_KEYS), ("Event2018", "FR", FR_HO_KEYS)]:
                    for bk in bkeys:
                        diff = float(systems["Q5_optimal"][dname][bk][m]) - float(systems[cmp_id][dname][bk][m])
                        if diff > 1e-9:
                            w_cnt += 1
                        elif diff < -1e-9:
                            l_cnt += 1
                            losses.append(f"{dshort}_{bk}({diff:+.2f})")
                        else:
                            t_cnt += 1
                wl_rows.append({
                    "pair": f"Q5_optimal vs {cmp_id}",
                    "metric": m.upper(),
                    "win": w_cnt, "tie": t_cnt, "loss": l_cnt,
                    "loss_blocks": ", ".join(losses),
                })

    m09_rows: List[Dict[str, Any]] = []
    for sid in [
        "Step0_2DSE", "IB_cosine_best", "Q_default", "Q5_optimal",
        "Q5_rubric_balanced_k1", "Q5_rubric_strict_k1",
        "Q5_anon_pseudonym", "Q5_anon_pseudonym_balanced", "Q5_anon_pseudonym_strict",
        "E5_reranker", "K3_kev_hyst", "IB_oracle_upper",
    ]:
        if sid not in systems or "M_09" not in systems[sid].get("Event2018", {}):
            continue
        raw = systems[sid]["Event2018"]["M_09"]["raw"]
        aud = raw.get("audit", {})
        et = aud.get("error_transition", {})
        m09_rows.append({
            "sys_id": sid,
            "k_pred": int(aud.get("n_pred_clusters", 0)),
            "ami": round(systems[sid]["Event2018"]["M_09"]["ami"], 2),
            "ari": round(systems[sid]["Event2018"]["M_09"]["ari"], 2),
            "sp_acc_cal": f"{int(raw.get('split_accepted', 0))}/{int(raw.get('split_calls', 0))}",
            "mg_ops_cal": f"{int(raw.get('merge_ops', 0))}/{int(raw.get('merge_calls', 0))}",
            "net_fs": int(et.get("net_false_split_reduction", 0)),
            "net_fm": int(et.get("net_false_merge_reduction", 0)),
        })

    bud_diag_rows: List[Dict[str, Any]] = []
    ab_p = ROOT / "docs" / "results" / "ablation_qwen3_reranker_0p6b" / "ablation_summary.csv"
    cal_p = ROOT / "docs" / "results" / "ablation_qwen3_reranker_0p6b" / "calibration_optimal_summary.csv"
    if ab_p.exists() and cal_p.exists():
        ab_map = {r["exp_id"]: r for r in csv.DictReader(ab_p.open("r", encoding="utf-8"))}
        cal_map = {r["exp_id"]: r for r in csv.DictReader(cal_p.open("r", encoding="utf-8"))}
        for regime, rmap, eid, note in [
            ("Uncalibrated `A1` (`thr=0.50`)", ab_map, "C1_B2000", "2k tight cap"),
            ("Uncalibrated `A1` (`thr=0.50`)", ab_map, "C1_B5000", "5k cap"),
            ("Uncalibrated `A1` (`thr=0.50`)", ab_map, "C1_B10000", "10k cap"),
            ("Uncalibrated `A1` (`thr=0.50`)", ab_map, "C1_B20000", "Peaks (`86.49`) before tail over-split/merge"),
            ("Uncalibrated `A1` (`thr=0.50`)", ab_map, "C2_B20k_sr0", "Merge-only 20k (`86.50` > `A1`)"),
            ("Uncalibrated `A1` (`thr=0.50`)", ab_map, "A1_full_default", "Unbounded drops `-0.31` vs `B=20k` (880 split calls)"),
            ("Uncalibrated `A1` (`thr=0.50`)", ab_map, "A2_wo_split", "w/o Split recovers `+0.39` (`86.57`)"),
            ("Calibrated `E5` (`thr=0.05`)", cal_map, "E4_opt_B5000", "Monotonic 5k (`87.22`)"),
            ("Calibrated `E5` (`thr=0.05`)", cal_map, "E4_opt_B10000", "Monotonic 10k (`87.36`)"),
            ("Calibrated `E5` (`thr=0.05`)", cal_map, "E4_opt_B20000", "Monotonic 20k (`87.47`)"),
            ("Calibrated `E5` (`thr=0.05`)", cal_map, "E5_optimal_combined", "Monotonic Unbounded peak (`87.51`)"),
        ]:
            row = rmap.get(eid)
            if row:
                bud_diag_rows.append({
                    "regime": regime, "exp_id": eid,
                    "p27_ami": float(row["pooled27_ami"]), "p27_nmi": float(row["pooled27_nmi"]), "p27_ari": float(row["pooled27_ari"]),
                    "p37_ami": float(row["pooled37_ami"]), "p37_ari": float(row["pooled37_ari"]),
                    "sp_calls": int(row["split_calls"]), "mg_calls": int(row["merge_calls"]),
                    "total_calls": int(row["total_calls"]), "total_tokens": int(row["total_tokens"]),
                    "note": note,
                })

    r2["win_loss_diag"] = {"ho27_win_tie_loss": wl_rows, "m09_breakdown": m09_rows, "budget_nonmonotonicity": bud_diag_rows}
    return r2


def _build_journal_sensitivity_sections(
    *,
    systems: Dict[str, Dict[str, Any]],
    weighted_dict: Dict[str, Any],
    sig_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build per-corpus effect sizes, temporal block-correlation checks, budget compliance, and R3 controlled tables."""
    sig_lookup = {(r["scope"], r["pair"], r["metric"]): r for r in sig_rows}
    key_pairs = [
        ("Q5_optimal", "RagSEDE"),
        ("Q5_optimal", "HISEvent"),
        ("Q5_optimal", "RPLM_SED_d"),
        ("Q5_optimal", "IB_cosine_best"),
        ("Q5_optimal", "Step0_2DSE"),
        ("R2_bge_m3_cal_fragsed_e5", "R2_bge_m3_cal_cosine_best"),
        ("R3_Q5_B5k_strict", "RagSEDE"),
    ]

    per_corpus_rows: List[Dict[str, Any]] = []
    temporal_rows: List[Dict[str, Any]] = []
    for a_id, b_id in key_pairs:
        if a_id not in systems or b_id not in systems:
            continue
        pair_name = f"{a_id} vs {b_id}"
        for sc_lbl, en_ks, fr_ks in [
            ("EN_HO16", EN_HO_KEYS, []),
            ("FR_HO11", [], FR_HO_KEYS),
            ("Pooled_26_NoM21", [k for k in EN_HO_KEYS if k != "M_21"], FR_HO_KEYS),
        ]:
            for m in ("ami", "nmi", "ari"):
                va = [float(systems[a_id]["Event2012"][k][m]) for k in en_ks] + [float(systems[a_id]["Event2018"][k][m]) for k in fr_ks]
                vb = [float(systems[b_id]["Event2012"][k][m]) for k in en_ks] + [float(systems[b_id]["Event2018"][k][m]) for k in fr_ks]
                w = paired_wilcoxon_test(va, vb)
                ci = paired_bootstrap_ci(va, vb, n_boot=10000, ci=0.95, seed=42)
                per_corpus_rows.append({
                    "scope": sc_lbl,
                    "pair": pair_name,
                    "metric": m.upper(),
                    "mean_a": round(sum(va) / len(va), 2),
                    "mean_b": round(sum(vb) / len(vb), 2),
                    "mean_diff": ci["mean_diff"],
                    "ci95_low": ci["ci_low"],
                    "ci95_high": ci["ci_high"],
                    "wilcoxon_p": w["p_value"],
                    "rank_biserial_r": w["rank_biserial_r"],
                    "cohen_dz": w["cohen_dz"],
                    "win_tie_loss": f"{w['n_pos']}/{w['n_ties']}/{w['n_neg']}",
                })
        # Pooled-27 HO chronological within-stream temporal block-correlation sensitivity
        for m in ("ami", "nmi", "ari"):
            va27 = [float(systems[a_id]["Event2012"][k][m]) for k in EN_HO_KEYS] + [float(systems[a_id]["Event2018"][k][m]) for k in FR_HO_KEYS]
            vb27 = [float(systems[b_id]["Event2012"][k][m]) for k in EN_HO_KEYS] + [float(systems[b_id]["Event2018"][k][m]) for k in FR_HO_KEYS]
            iid = paired_bootstrap_ci(va27, vb27, n_boot=10000, ci=0.95, seed=42)
            mbb2 = moving_block_bootstrap_ci(va27, vb27, stream_lengths=(16, 11), block_len=2, n_boot=10000, ci=0.95, seed=42)
            mbb3 = moving_block_bootstrap_ci(va27, vb27, stream_lengths=(16, 11), block_len=3, n_boot=10000, ci=0.95, seed=42)
            lwo = leave_contiguous_window_out_sensitivity(va27, vb27, stream_lengths=(16, 11), window_len=3)
            temporal_rows.append({
                "pair": pair_name,
                "metric": m.upper(),
                "mean_diff": iid["mean_diff"],
                "iid_ci": [iid["ci_low"], iid["ci_high"]],
                "mbb_L2_ci": [mbb2["ci_low"], mbb2["ci_high"]],
                "mbb_L3_ci": [mbb3["ci_low"], mbb3["ci_high"]],
                "lwo_min_diff": lwo["min_mean_diff"],
                "lwo_max_p": lwo["max_wilcoxon_p"],
                "lwo_all_p_lt_0p05": lwo["all_p_lt_0p05"],
            })

    budget_specs = [
        ("Q5_B5k", "soft_postcall", 5000),
        ("Q5_B10k", "soft_postcall", 10000),
        ("Q5_B20k_sr10", "soft_postcall", 20000),
        ("R3_Q5_B5k_strict", "strict_precall", 5000),
        ("R3_Q5_B10k_strict", "strict_precall", 10000),
        ("R3_Q5_B20k_strict", "strict_precall", 20000),
        ("Q5_post_pair_B5000", "soft_postcall", 5000),
        ("Q5_post_pair_B10000", "soft_postcall", 10000),
        ("Q5_post_pair_B20000", "soft_postcall", 20000),
        ("Q5_post_pair_dsu_B5000", "soft_postcall", 5000),
        ("Q5_post_pair_dsu_B10000", "soft_postcall", 10000),
        ("Q5_post_pair_dsu_B20000", "soft_postcall", 20000),
        ("Q5_post_pair_dsu_nocl_B5000", "soft_postcall", 5000),
        ("Q5_post_pair_dsu_nocl_B10000", "soft_postcall", 10000),
        ("Q5_post_pair_dsu_nocl_B20000", "soft_postcall", 20000),
        ("P0_4b_post_pair_e5_B5000", "soft_postcall", 5000),
        ("P0_4b_post_pair_e5_B10000", "soft_postcall", 10000),
        ("P0_4b_post_pair_e5_B20000", "soft_postcall", 20000),
        ("R2_pair_dsu_e5_B5000", "soft_postcall", 5000),
        ("R2_pair_dsu_e5_B10000", "soft_postcall", 10000),
        ("R2_pair_dsu_e5_B20000", "soft_postcall", 20000),
        ("R2_pair_dsu_nocl_e5_B5000", "soft_postcall", 5000),
        ("R2_pair_dsu_nocl_e5_B10000", "soft_postcall", 10000),
        ("R2_pair_dsu_nocl_e5_B20000", "soft_postcall", 20000),
    ]
    for arm in ("med2", "med1", "boundary", "random"):
        for btag, bval in (("B10k", 10000), ("B5k", 5000)):
            budget_specs.append((f"R3_ev_{arm}_{btag}", "strict_precall", bval))

    compliance_rows: List[Dict[str, Any]] = []
    compliance_map: Dict[str, Dict[str, Any]] = {}
    for sid, cap_mode, cap_val in budget_specs:
        if sid not in systems:
            continue
        sd = systems[sid]
        toks = [
            int(rec["raw"].get("total_tokens", rec["raw"].get("tokens", 0)))
            for dname in ("Event2012", "Event2018")
            for rec in sd[dname].values()
        ]
        overs = [t - cap_val for t in toks if t > cap_val]
        row = {
            "sys_id": sid,
            "cap_mode": cap_mode,
            "unit": "tokens/block",
            "nominal_cap": cap_val,
            "n_blocks": len(toks),
            "actual_total_tokens": int(sum(toks)),
            "n_over": len(overs),
            "sum_overshoot": int(sum(overs)),
            "max_block_tokens": int(max(toks)) if toks else 0,
        }
        compliance_rows.append(row)
        compliance_map[sid] = row

    evidence_ctrl_rows: List[Dict[str, Any]] = []
    arm_meta = [
        ("med2", "2-Medoid Fragment (`kw=0`)"),
        ("med1", "1-Medoid Centroid (`kw=0`)"),
        ("boundary", "1-Boundary Post Pair (`max cos`)"),
        ("random", "1-Random Post Pair (`seed=42`)"),
    ]
    for btag, b_lbl, bval in (("unb", "Unbounded", None), ("B10k", "`B=10,000` (strict)", 10000), ("B5k", "`B=5,000` (strict)", 5000)):
        for arm_tag, arm_lbl in arm_meta:
            sid = f"R3_ev_{arm_tag}_{btag}"
            if sid not in systems:
                continue
            m = _sys_row_metrics(sid, systems, weighted_dict)
            sd = systems[sid]
            shown_posts = sum(
                int(rec["raw"].get("shown_posts", 0))
                for dname in ("Event2012", "Event2018")
                for rec in sd[dname].values()
            )
            tot_posts = sum(
                int(rec.get("n_posts", 0))
                for dname in ("Event2012", "Event2018")
                for rec in sd[dname].values()
            )
            comp = compliance_map.get(sid)
            evidence_ctrl_rows.append({
                **m,
                "arm_tag": arm_tag,
                "arm_label": arm_lbl,
                "budget_tag": b_lbl,
                "b_key": btag,
                "nominal_cap": bval,
                "n_over": comp["n_over"] if comp else 0,
                "shown_posts": shown_posts,
                "shown_pct": round(100.0 * shown_posts / tot_posts, 2),
            })

    strict_q5_rows: List[Dict[str, Any]] = []
    for sid, b_lbl, bval in [
        ("R3_Q5_B20k_strict", "`B=20,000` (`strict_precall`, `sr=0.10`)", 20000),
        ("R3_Q5_B10k_strict", "`B=10,000` (`strict_precall`, `sr=0.20`)", 10000),
        ("R3_Q5_B5k_strict", "`B=5,000` (`strict_precall`, `sr=0.20`)", 5000),
    ]:
        if sid in systems:
            strict_q5_rows.append({
                **_sys_row_metrics(sid, systems, weighted_dict),
                "budget_label": b_lbl,
                "nominal_cap": bval,
                "compliance": compliance_map.get(sid, {}),
            })

    return {
        "per_corpus_and_m21": per_corpus_rows,
        "temporal_sensitivity": temporal_rows,
        "budget_compliance_rows": compliance_rows,
        "budget_compliance_map": compliance_map,
        "strict_q5_rows": strict_q5_rows,
        "evidence_ctrl_rows": evidence_ctrl_rows,
        "f9_count": sum(1 for r in sig_rows if r["family"] == "F9_Journal_Controlled"),
    }


def _fmt3(d: Dict[str, Any]) -> str:
    return f"{d['ami']:.2f} / {d['nmi']:.2f} / {d['ari']:.2f}"


def _write_canonical_paper_tables(
    *,
    systems: Dict[str, Dict[str, Any]],
    weighted_dict: Dict[str, Any],
    sig_rows: List[Dict[str, Any]],
    cost_rows: List[Dict[str, Any]],
    q8b_p0_section: Dict[str, Any],
    gpu_p0_section: Dict[str, Any],
    r2_section: Optional[Dict[str, Any]] = None,
    r3_section: Optional[Dict[str, Any]] = None,
    dev_audit: Optional[Dict[str, Any]] = None,
    dataset_manifest: Optional[Dict[str, Any]] = None,
) -> None:
    """Emit frozen single-precision canonical paper Tables 1-12 into `docs/PAPER_TABLES_CANONICAL.md`."""
    cost_by_id = {c["sys_id"]: c for c in cost_rows}
    sig_lookup = {(r["scope"], r["pair"], r["metric"]): r for r in sig_rows}
    r2 = r2_section or {}
    r3 = r3_section or {}
    da = dev_audit or {}

    def _usd_str(sid: str, fallback: str = "—") -> str:
        c = cost_by_id.get(sid)
        if c is None:
            return fallback
        if c.get("precision") in ("API", "CPU"):
            return f"`${c['total_usd']:.3f}`"
        if c.get("is_cached_replay"):
            return "— (cached)"
        return f"`${c['total_usd']:.3f}` (T4)"

    def _sig_p(pair: str, metric: str = "AMI", scope: str = "Pooled-27 HO") -> str:
        r = sig_lookup.get((scope, pair, metric))
        if not r:
            return "—"
        return _fmt_p(float(r["wilcoxon_p"]))

    def _sig_ph(pair: str, metric: str = "AMI", scope: str = "Pooled-27 HO") -> str:
        r = sig_lookup.get((scope, pair, metric))
        if not r:
            return "—"
        return _fmt_p(float(r["p_holm"]))

    def _sig_diff(pair: str, metric: str = "AMI", scope: str = "Pooled-27 HO") -> str:
        r = sig_lookup.get((scope, pair, metric))
        if not r:
            return "—"
        return f"{float(r['mean_diff']):+.2f}"

    def _sig_ci(pair: str, metric: str = "AMI", scope: str = "Pooled-27 HO") -> str:
        r = sig_lookup.get((scope, pair, metric))
        if not r:
            return "—"
        return f"`[{float(r['ci95_low']):+.2f}, {float(r['ci95_high']):+.2f}]`"

    dm = dataset_manifest or {}
    dm_en = dm.get("Event2012", {})
    dm_fr = dm.get("Event2018", {})
    manifest_note = (
        f"> Dataset Manifest (Verified Per-Block `n_posts`): `Event2012` = {dm_en.get('n_blocks', 21)} blocks, "
        f"**{dm_en.get('full21_posts', 48587):,}** posts (`Dev-5`: {dm_en.get('dev5_posts', 15892):,}, `HO-16`: {dm_en.get('ho16_posts', 32695):,}); "
        f"`Event2018` = {dm_fr.get('n_blocks', 16)} blocks, **{dm_fr.get('full16_posts', 50188):,}** posts "
        f"(`Dev-5`: {dm_fr.get('dev5_posts', 17027):,}, `HO-11`: {dm_fr.get('ho11_posts', 33161):,}); "
        f"Combined = **{dm.get('full37_posts', 98775):,}** posts (`Dev-10`: {dm.get('dev10_posts', 32919):,}, `Pooled-27 HO`: {dm.get('ho27_posts', 65856):,})."
    )
    lines: List[str] = [
        "# FRAG-SED Canonical Frozen Paper Tables (Single-Precision Source of Truth)",
        "",
        "> 自动生成自 [run_p0_statistical_audit.py](../scripts/run_p0_statistical_audit.py)（Pass-7：基于逐块原始精度指标、[p0_p1_audit.json](results/p0_p1_audit/p0_p1_audit.json) 与 [paper_diagnostics/](results/paper_diagnostics/) 单次四舍五入至两位小数）。论文正文与全部同步文档的引用数值均以本文件为唯一权威口径。",
        manifest_note,
        "",
        "## Table 1: Main Benchmark Comparison (Published External Baselines incl. LHG & RagSEDE, Dev-0 Defaults, Track A Dev-10 & Internal Baselines)",
        "",
        "> 注：(1) 外部基线：前代图/LM/熵方法取自 `HISEvent` (`AAAI '24`, `arXiv:2312.11891`) 与 `RPLM-SED` (`TOIS '24`, `arXiv:2404.08263`) 同切分论文主表精确算均值；`GraphHAM*`、`HyperSED`、`LLM_pseudo` 与 `LHG` (`Qwen3-8B` / `Llama3.1-8B`) 逐字引自 Qiu et al. (`WWW '26`, Tables 2, 3, 10, 11)，原论文按 `(ARI | AMI)` 顺序汇报且未报告 `NMI`，此处统一映射为 `AMI / — / ARI`；`CP-Tuning*`、`PromptSED*`、`RagSEDE`、`HISEvent`、`RPLM_SED^d` 与全部 `FRAG-SED` / 内部基线行均由 37 块逐块归档统一核算（`*` 表示按 `RagSEDE` Tables 1–2 使用真实标签或已知类数 $K_t^*$）；(2) `Dev-0 Default` 表示零任何开发块标签调参；`Track A` 表示零 $M_0$ 事件训练、仅在隔离前缀 `Dev-10 (M_01..M_05)` 自动校准后单次盲测 `Pooled-27 HO (M_06+)`。",
        "",
        "| System | Supervision / Calibration | Known $K_t^*$? | `Event2012` Full | `Event2018` Full | **`Pooled-27 HO` Macro** | `P27 HO` Micro-Weighted | `Pooled-37 Full` Macro | Total USD |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    ext_static = [
        ("`EventX` (`TKDD '20`, via `HISEvent`)", "Unsupervised", "No", "17.33 / 60.24 / 9.33", "16.38 / 44.94 / 6.31", "17.33 / 55.37 / 7.67", "—", "16.92 / 53.62 / 8.03", "—"),
        ("`PP-GCN` (`IJCAI '19`, via `RPLM-SED`)", "$M_0$ supervised", "Yes", "44.19 / 47.71 / 34.71", "53.56 / 55.12 / 33.94", "48.70 / 51.74 / 34.96", "—", "48.24 / 50.92 / 34.38", "—"),
        ("`BERT*` (`NAACL '19`, via `HISEvent`)", "Pretrained + $K$-means", "Yes", "61.00 / 64.52 / 29.86", "47.06 / 48.69 / 22.31", "55.52 / 58.48 / 26.26", "—", "54.97 / 57.68 / 26.59", "—"),
        ("`KPGNN*` (`WWW '21`, via `HISEvent`)", "$M_0$ GNN", "Yes", "67.10 / 69.76 / 44.76", "55.94 / 56.69 / 20.56", "63.11 / 65.30 / 35.70", "—", "62.27 / 64.11 / 34.30", "—"),
        ("`QSGNN*` (`CIKM '22`, via `HISEvent`)", "$M_0$ GNN", "Yes", "68.52 / 71.05 / 45.05", "57.50 / 59.12 / 21.75", "64.30 / 66.63 / 36.26", "—", "63.76 / 65.89 / 34.97", "—"),
        ("`GraphHAM*` (`WWW '24`, via `LHG`)", "$M_0$ Hyperbolic GNN", "Yes*", "62.00 / — / 51.00", "73.00 / — / 77.00", "—", "—", "—", "—"),
        ("`FinEvent^k` (`TPAMI '22`, via `RPLM-SED`)", "$M_0$ RL-GNN + $K$-means", "Yes", "70.19 / 72.33 / 40.76", "58.81 / 59.56 / 39.19", "66.11 / 68.11 / 40.04", "—", "65.27 / 66.81 / 40.08", "—"),
        ("`FinEvent^d` (`TPAMI '22`, via `RPLM-SED`)", "$M_0$ RL-GNN + DBSCAN", "No", "77.67 / 78.76 / 64.52", "63.25 / 67.94 / 50.31", "70.22 / 73.56 / 56.81", "—", "71.43 / 74.08 / 58.38", "—"),
        ("`SBERT*` (`EMNLP '19`, via `HISEvent`)", "Pretrained + $K$-means", "Yes", "77.29 / 79.24 / 44.62", "67.69 / 68.69 / 35.12", "74.48 / 76.19 / 40.93", "—", "73.14 / 74.68 / 40.51", "—"),
        ("`RPLM_SED^k` (`TOIS '24`, `arXiv:2404.08263`)", "$M_0$ Pairwise LM + $K$-means", "Yes", "79.57 / 81.29 / 53.52", "72.94 / 73.88 / 60.44", "77.15 / 78.63 / 54.67", "—", "76.70 / 78.08 / 56.51", "—"),
        ("`HyperSED` (`AAAI '25`, via `LHG`)", "Unsupervised (Hyperbolic)", "No", "82.00 / — / 80.00", "74.00 / — / 73.00", "—", "—", "—", "—"),
        ("`LLM_pseudo` (`LHG` Table 11, `Llama3.1-8B`)", "Unsup. 100%-Post LLM", "No", "80.00 / — / 68.00", "75.00 / — / 67.00", "—", "—", "—", "—"),
        ("`LHG (Qwen3-8B)` (`WWW '26`, Table 10)", "Unsup. 100%-Post LLM + HGCN", "No", "79.35 / — / 69.26", "—", "—", "—", "—", "—"),
        ("`LHG (Llama3.1-8B)` (`WWW '26`, Tables 2–3)", "Unsup. 100%-Post LLM + HGCN", "No", "83.79 / — / 74.83", "81.29 / — / 76.07", "—", "—", "—", "—"),
    ]
    for row in ext_static:
        lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} | {row[6]} | {row[7]} | {row[8]} |")

    table1_dynamic = [
        ("CP_Tuning", "`CP-Tuning*` (`WSDM '23`, via `RagSEDE`)", "$M_0$ Continual Prompt", "Yes*", "—"),
        ("PromptSED", "`PromptSED*` (`NN '25`, via `RagSEDE`)", "$M_0$ Topic Prompt", "Yes*", "—"),
        ("HISEvent", "`HISEvent` (`AAAI '24`, `arXiv:2312.11891`)", "Unsupervised (`distiluse` + multi-2DSE)", "No", "—"),
        ("RPLM_SED_d", "`RPLM_SED^d` (`TOIS '24`, `arXiv:2404.08263`)", "$M_0$ Pairwise LM + DBSCAN", "No", "—"),
        ("RagSEDE", "`RagSEDE` (`WWW '26`, `deepseek-r1:32b`)", "Unsup. KMS + 32B RAG-LLM", "No", "—"),
        ("Step0_2DSE", "`FRAG-SED` Step-0 Only (`2D-SE`, $B=0$)", "Zero-Label / Zero-Dev", "No", "`$0.000` (CPU)"),
        ("IB_cosine_best", "`IB_cosine_nosplit_t0p70` (Internal Baseline)", "Zero-$M_0$ + Dev-10 ($\\tau_{\\cos}=0.70$)", "No", "`$0.000` (CPU)"),
        ("Q_default", "`FRAG-SED × Qwen3-8B` (`Dev-0 Default`, `strict`)", "**Zero-Label / Zero-Dev**", "No", _usd_str("Q_default")),
        ("A1_reranker_def", "`FRAG-SED × Qwen3-Reranker-0.6B` (`A1 Dev-0 Default`)", "**Zero-Label / Zero-Dev** (T4 FP16)", "No", _usd_str("A1_reranker_def")),
        ("L5_hyst", "`FRAG-SED × laya-multilingual` (`L5_hyst`, 322M)", "Zero-$M_0$ + Dev-10 (T4 FP32)", "No", "— (cached)"),
        ("E5_reranker", "`FRAG-SED × Qwen3-Reranker-0.6B` (`E5`, 0.6B)", "Zero-$M_0$ + Dev-10 (T4 FP16)", "No", "`$0.014` (cold `E3`)"),
        ("Q5_B5k", "`FRAG-SED × Qwen3-8B` (`Q5_opt_B5000`, $B=5\\text{k}$)", "Zero-$M_0$ + Dev-10 (API)", "No", _usd_str("Q5_B5k")),
        ("Q5_B20k_sr10", "`FRAG-SED × Qwen3-8B` (`Q5_B20k_sr10`, $B=20\\text{k}$)", "Zero-$M_0$ + Dev-10 (API)", "No", _usd_str("Q5_B20k_sr10")),
        ("Q5_optimal", "**`FRAG-SED × Qwen3-8B` (`Q5_optimal`, Full Unbounded)**", "Zero-$M_0$ + Dev-10 (API)", "No", _usd_str("Q5_optimal")),
        ("IB_oracle_upper", "*`IB_oracle_upper` (Isomorphic Graph Upper Bound, `is_deployable=False`)*", "*Non-Deployable Oracle*", "No", "—"),
    ]
    for sid, name_s, cal_s, kt_s, usd_s in table1_dynamic:
        if sid not in weighted_dict:
            continue
        w = weighted_dict[sid]
        lines.append(
            f"| {name_s} | {cal_s} | {kt_s} | {_fmt3(w['EN']['macro'])} | {_fmt3(w['FR']['macro'])} | "
            f"{_fmt3(w['P27_HO']['macro'])} | {_fmt3(w['P27_HO']['micro_weighted'])} | {_fmt3(w['P37_Full']['macro'])} | {usd_s} |"
        )
    lines.extend([
        "",
        f"- **Zero-Dev Baseline Significance (`Pooled-27 HO`, Wilcoxon `p` / `p_holm` within `F2_ZeroDev_Defaults`)**: `Q_default vs HISEvent` `{_sig_diff('Q_default vs HISEvent', 'AMI')} AMI` (95% CI {_sig_ci('Q_default vs HISEvent', 'AMI')}, `p={_sig_p('Q_default vs HISEvent', 'AMI')}`, `p_holm={_sig_ph('Q_default vs HISEvent', 'AMI')}`; NMI `{_sig_diff('Q_default vs HISEvent', 'NMI')}`), `Q_default vs RPLM_SED^d` `{_sig_diff('Q_default vs RPLM_SED_d', 'AMI')} AMI` (`p={_sig_p('Q_default vs RPLM_SED_d', 'AMI')}`, `p_holm={_sig_ph('Q_default vs RPLM_SED_d', 'AMI')}`, **ARI `{_sig_diff('Q_default vs RPLM_SED_d', 'ARI')}` `p={_sig_p('Q_default vs RPLM_SED_d', 'ARI')}` non-sig prior to Dev-10 calibration**), `Q_default vs RagSEDE` `{_sig_diff('Q_default vs RagSEDE', 'AMI')} AMI` (`p={_sig_p('Q_default vs RagSEDE', 'AMI')}`, `p_holm={_sig_ph('Q_default vs RagSEDE', 'AMI')}`, NMI `{_sig_diff('Q_default vs RagSEDE', 'NMI')}`); `A1_reranker_def vs HISEvent` `{_sig_diff('A1_reranker_def vs HISEvent', 'AMI')} AMI` (`p={_sig_p('A1_reranker_def vs HISEvent', 'AMI')}`, `p_holm={_sig_ph('A1_reranker_def vs HISEvent', 'AMI')}`), `A1_reranker_def vs RPLM_SED^d` `{_sig_diff('A1_reranker_def vs RPLM_SED_d', 'AMI')} AMI` (`p={_sig_p('A1_reranker_def vs RPLM_SED_d', 'AMI')}`, `p_holm={_sig_ph('A1_reranker_def vs RPLM_SED_d', 'AMI')}`, ARI `{_sig_diff('A1_reranker_def vs RPLM_SED_d', 'ARI')}` `p={_sig_p('A1_reranker_def vs RPLM_SED_d', 'ARI')}`), `A1_reranker_def vs RagSEDE` `{_sig_diff('A1_reranker_def vs RagSEDE', 'AMI')} AMI / {_sig_diff('A1_reranker_def vs RagSEDE', 'ARI')} ARI` (`p={_sig_p('A1_reranker_def vs RagSEDE', 'AMI')}`, `p_holm={_sig_ph('A1_reranker_def vs RagSEDE', 'AMI')}`).",
        f"- **Track A Peak Significance (`Pooled-27 HO`, `F1_Main_External`)**: `Q5_optimal vs Step0_2DSE` `p_holm={_sig_ph('Q5_optimal vs Step0_2DSE', 'AMI')}`, `vs HISEvent` `p_holm={_sig_ph('Q5_optimal vs HISEvent', 'AMI')}`, `vs RPLM_SED_d` `p_holm={_sig_ph('Q5_optimal vs RPLM_SED_d', 'AMI')}`, `vs RagSEDE` `{_sig_diff('Q5_optimal vs RagSEDE', 'AMI')} AMI / {_sig_diff('Q5_optimal vs RagSEDE', 'ARI')} ARI` (95% CI {_sig_ci('Q5_optimal vs RagSEDE', 'AMI')}, `p={_sig_p('Q5_optimal vs RagSEDE', 'AMI')}`, `p_holm={_sig_ph('Q5_optimal vs RagSEDE', 'AMI')}`; ARI `p_holm={_sig_ph('Q5_optimal vs RagSEDE', 'ARI')}`), `Q5_B5k vs RagSEDE` `{_sig_diff('Q5_B5k vs RagSEDE', 'AMI')} AMI / {_sig_diff('Q5_B5k vs RagSEDE', 'ARI')} ARI` (`p_holm={_sig_ph('Q5_B5k vs RagSEDE', 'AMI')} / {_sig_ph('Q5_B5k vs RagSEDE', 'ARI')}`), `E5_reranker vs RagSEDE` `{_sig_diff('E5_reranker vs RagSEDE', 'AMI')} AMI / {_sig_diff('E5_reranker vs RagSEDE', 'ARI')} ARI` (`p_holm={_sig_ph('E5_reranker vs RagSEDE', 'AMI')} / {_sig_ph('E5_reranker vs RagSEDE', 'ARI')}`), `Q5_optimal vs IB_cosine_best` `{_sig_diff('Q5_optimal vs IB_cosine_best', 'AMI')} AMI / {_sig_diff('Q5_optimal vs IB_cosine_best', 'ARI')} ARI` (`p={_sig_p('Q5_optimal vs IB_cosine_best', 'AMI')}` / `p_holm={_sig_ph('Q5_optimal vs IB_cosine_best', 'AMI')}`), `vs E5_reranker` `p_holm={_sig_ph('Q5_optimal vs E5_reranker', 'AMI')}`; note `E5_reranker vs IB_cosine_best` macro diff `{_sig_diff('E5_reranker vs IB_cosine_best', 'AMI')} AMI` (`p={_sig_p('E5_reranker vs IB_cosine_best', 'AMI')}`) while Micro-Weighted ARI is **`77.87` vs `70.25`**.",
        "",
    ])

    # Table 2: Component & Scheduling Ablation across Qwen3-8B, Reranker, Laya
    lines.extend([
        "## Table 2: Component & Utility-Scheduling Ablation Across Three Verifier Families",
        "",
        "| Family | Variant (`exp_id`) | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P27 HO` Micro | `P37 Full` Macro | Calls | Tokens | Diff AMI vs Anchor (`HO` `p`) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sid, fam, pair_key in [
        ("Q5_optimal", "`Qwen3-8B`", None),
        ("Q5_wo_split", "`Qwen3-8B`", "Q5_optimal vs Q5_wo_split"),
        ("Q5_wo_cannot_link", "`Qwen3-8B`", "Q5_optimal vs Q5_wo_cannot_link"),
        ("Q5_wo_merge", "`Qwen3-8B`", "Q5_optimal vs Q5_wo_merge"),
        ("Q5_B10k", "`Qwen3-8B` ($B=10\\text{k}$)", None),
        ("Q5_B10k_cosine", "`Qwen3-8B` ($B=10\\text{k}$)", "Q5_B10k vs Q5_B10k_cosine"),
        ("Q5_B10k_size_only", "`Qwen3-8B` ($B=10\\text{k}$)", "Q5_B10k vs Q5_B10k_size_only"),
        ("Q5_B10k_random", "`Qwen3-8B` ($B=10\\text{k}$)", "Q5_B10k vs Q5_B10k_random"),
        ("Q5_B10k_sr0", "`Qwen3-8B` ($B=10\\text{k}$)", "Q5_B10k vs Q5_B10k_sr0"),
        ("Q5_B10k_no_rollover", "`Qwen3-8B` ($B=10\\text{k}$)", "Q5_B10k vs Q5_B10k_no_rollover"),
        ("Q5_B5k", "`Qwen3-8B` ($B=5\\text{k}$)", None),
        ("Q5_B5k_cosine", "`Qwen3-8B` ($B=5\\text{k}$)", "Q5_B5k vs Q5_B5k_cosine"),
        ("Q5_B5k_size_only", "`Qwen3-8B` ($B=5\\text{k}$)", "Q5_B5k vs Q5_B5k_size_only"),
        ("Q5_B5k_random", "`Qwen3-8B` ($B=5\\text{k}$)", "Q5_B5k vs Q5_B5k_random"),
        ("Q5_B5k_sr0", "`Qwen3-8B` ($B=5\\text{k}$)", "Q5_B5k vs Q5_B5k_sr0"),
        ("Q5_B5k_no_rollover", "`Qwen3-8B` ($B=5\\text{k}$)", "Q5_B5k vs Q5_B5k_no_rollover"),
    ]:
        if sid not in weighted_dict or sid not in systems:
            continue
        w, sd = weighted_dict[sid], systems[sid]
        calls = int(sd["meta_en"].get("total_calls", 0)) + int(sd["meta_fr"].get("total_calls", 0))
        toks = int(sd["meta_en"].get("total_tokens", 0)) + int(sd["meta_fr"].get("total_tokens", 0))
        if pair_key and ("Pooled-27 HO", pair_key, "AMI") in sig_lookup:
            sr_ami = sig_lookup[("Pooled-27 HO", pair_key, "AMI")]
            sr_ari = sig_lookup[("Pooled-27 HO", pair_key, "ARI")]
            note = f"Anc {-sr_ami['mean_diff']:+.2f} / ARI {-sr_ari['mean_diff']:+.2f} (`p={_sig_p(pair_key, 'AMI')}`, `p_holm={_sig_ph(pair_key, 'AMI')}`)"
        else:
            note = "Anchor"
        lines.append(
            f"| {fam} | `{sid}` | {_fmt3(w['EN']['macro'])} | {_fmt3(w['FR']['macro'])} | "
            f"{_fmt3(w['P27_HO']['macro'])} | {_fmt3(w['P27_HO']['micro_weighted'])} | {_fmt3(w['P37_Full']['macro'])} | {calls:,} | {toks:,} | {note} |"
        )
    # Add CSV-backed Reranker & Laya component ablations directly from their archived CSV summaries
    ab_csv = {r["exp_id"]: r for r in csv.DictReader((ROOT / "docs/results/ablation_qwen3_reranker_0p6b/ablation_summary.csv").open("r", encoding="utf-8"))}
    cal_csv = {r["exp_id"]: r for r in csv.DictReader((ROOT / "docs/results/ablation_qwen3_reranker_0p6b/calibration_optimal_summary.csv").open("r", encoding="utf-8"))}
    lay_csv = {r["exp_id"]: r for r in csv.DictReader((ROOT / "docs/results/calibration_laya_multilingual/laya_calibration_optimal_summary.csv").open("r", encoding="utf-8"))}

    def _csv_f(row: Dict[str, Any], key: str) -> float:
        return float(row[key]) if key in row and row[key] != "" else 0.0

    for fam, row_map, eid, has_nmi_full in [
        ("`Reranker E5`", cal_csv, "E5_optimal_combined", False),
        ("`Reranker E5`", cal_csv, "E4_opt_wo_split", False),
        ("`Reranker E5`", cal_csv, "E4_opt_wo_cannot_link", False),
        ("`Reranker E5`", cal_csv, "E4_opt_wo_merge", False),
        ("`Reranker A1`", ab_csv, "A1_full_default", True),
        ("`Reranker A1`", ab_csv, "A2_wo_split", True),
        ("`Reranker A1`", ab_csv, "A4_wo_cannot_link", True),
        ("`Reranker A1`", ab_csv, "A7_order_random", True),
        ("`Reranker C1` ($B=10\\text{k}$)", ab_csv, "C1_B10000", True),
        ("`Reranker C1` ($B=10\\text{k}$)", ab_csv, "C3_B10k_random", True),
        ("`Laya L5`", lay_csv, "L5_optimal_unified", True),
        ("`Laya L5`", lay_csv, "L5_optimal_hysteresis", True),
        ("`Laya L5`", lay_csv, "L4_opt_wo_split", True),
        ("`Laya L5`", lay_csv, "L4_opt_wo_cannot_link", True),
    ]:
        r = row_map.get(eid)
        if not r:
            continue
        en_s = (
            f"{_csv_f(r, 'en2012_full_ami'):.2f} / {_csv_f(r, 'en2012_full_nmi'):.2f} / {_csv_f(r, 'en2012_full_ari'):.2f}"
            if has_nmi_full else f"{_csv_f(r, 'en2012_full_ami'):.2f} / — / {_csv_f(r, 'en2012_full_ari'):.2f}"
        )
        fr_s = (
            f"{_csv_f(r, 'fr2018_full_ami'):.2f} / {_csv_f(r, 'fr2018_full_nmi'):.2f} / {_csv_f(r, 'fr2018_full_ari'):.2f}"
            if has_nmi_full else f"{_csv_f(r, 'fr2018_full_ami'):.2f} / — / {_csv_f(r, 'fr2018_full_ari'):.2f}"
        )
        p27_s = f"{_csv_f(r, 'pooled27_ami'):.2f} / {_csv_f(r, 'pooled27_nmi'):.2f} / {_csv_f(r, 'pooled27_ari'):.2f}"
        p37_s = f"{_csv_f(r, 'pooled37_ami'):.2f} / {_csv_f(r, 'pooled37_nmi'):.2f} / {_csv_f(r, 'pooled37_ari'):.2f}"
        mic_s = _fmt3(weighted_dict[eid]["P27_HO"]["micro_weighted"]) if eid in weighted_dict else "—"
        lines.append(
            f"| {fam} | `{eid}` | {en_s} | {fr_s} | {p27_s} | {mic_s} | {p37_s} | "
            f"{int(r['total_calls']):,} | {int(r['total_tokens']):,} | CSV archive |"
        )
    r5 = r2.get("rand_5seed_summary") or {}
    if r5:
        lines.extend([
            "",
            "### 2B. 5-Seed Random Scheduling (`seed 42..46`) vs. Orthogonal Order Summary (`Full-37` / `P27 HO`)",
            "",
            "| Budget | Schedule (`5 seeds`) | `Event2012` Full (AMI / ARI) | `Event2018` Full (AMI / ARI) | **`P27 HO` Macro (AMI / NMI / ARI)** | `P37 Full` Macro (AMI / ARI) |",
            "| :---: | :--- | :---: | :---: | :---: | :---: |",
        ])
        for btag in ("B=10,000", "B=5,000"):
            rs = r5.get(btag)
            if rs:
                ef, ff, h, p3 = rs["en_full"], rs["fr_full"], rs["ho27"], rs["full37"]
                lines.append(
                    f"| {btag} | Random {rs['n_seeds']}-Seed (`mean ± std`) | {ef['ami']['mean']:.2f}±{ef['ami']['std']:.2f} / {ef['ari']['mean']:.2f}±{ef['ari']['std']:.2f} | "
                    f"{ff['ami']['mean']:.2f}±{ff['ami']['std']:.2f} / {ff['ari']['mean']:.2f}±{ff['ari']['std']:.2f} | "
                    f"**{h['ami']['mean']:.2f}±{h['ami']['std']:.2f} / {h['nmi']['mean']:.2f}±{h['nmi']['std']:.2f} / {h['ari']['mean']:.2f}±{h['ari']['std']:.2f}** | "
                    f"{p3['ami']['mean']:.2f}±{p3['ami']['std']:.2f} / {p3['ari']['mean']:.2f}±{p3['ari']['std']:.2f} |"
                )
    lines.append("")

    # Table 3: End-to-End Strategy Comparison & Per-Block Budget Compliance (+ Strict R3 & Controlled Table 3B)
    comp_map = r3.get("budget_compliance_map") or {}
    lines.extend([
        "## Table 3: End-to-End Strategy Comparison & Per-Block Budget Compliance (Graph Re-solve vs. Cluster-DSU vs. Fragment-Level)",
        "",
        "> Note: Budget $B$ denotes the per-block nominal allowance (`tokens/block`). Legacy rows (`soft_postcall`) halt after the call crossing $B$; `strict_precall` (`R3_Q5_*_strict`) applies a conservative pre-call UTF-8 token-estimation gate (`ceil(UTF-8 bytes/2)+48+32`), keeping recorded spend below $B$ in all `37/37` evaluated blocks (**`0/37` recorded overshoots**; empirical pre-call guard rather than a provable server-side hard ceiling).",
        "",
        "| Backend & Strategy (`sys_id`) | Nominal $B$ (Mode) | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P27 HO` Micro | `P37 Full` Macro | Calls (`blk_cl`) | Tokens (`Over/37`, `MaxBlk`) | Contrast (`HO` AMI / ARI, `p_holm`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sid, label, bud_s, cmp_pair in [
        ("R3_Q5_B20k_strict", "`Qwen3-8B` Frag Strict (`R3_Q5_B20k_strict`)", "20,000 (strict)", "R3_Q5_B20k_strict vs Q5_B20k_sr10"),
        ("Q5_B20k_sr10", "`Qwen3-8B` Frag Soft (`Q5_B20k_sr10`)", "20,000 (soft)", "Q5_B20k_sr10 vs Q5_post_pair_B20000"),
        ("Q5_post_pair_dsu_B20000", "`Qwen3-8B` PostPair-DSU (CL)", "20,000 (soft)", "Q5_B20k_sr10 vs Q5_post_pair_dsu_B20000"),
        ("Q5_post_pair_dsu_nocl_B20000", "`Qwen3-8B` PostPair-DSU (noCL)", "20,000 (soft)", None),
        ("Q5_post_pair_B20000", "`Qwen3-8B` PostPair-Graph (`Q5_post_pair_B20000`)", "20,000 (soft)", None),
        ("R3_Q5_B10k_strict", "`Qwen3-8B` Frag Strict (`R3_Q5_B10k_strict`)", "10,000 (strict)", "R3_Q5_B10k_strict vs RagSEDE"),
        ("Q5_B10k", "`Qwen3-8B` Frag Soft (`Q5_B10k`)", "10,000 (soft)", "Q5_B10k vs Q5_post_pair_B10000"),
        ("Q5_post_pair_dsu_B10000", "`Qwen3-8B` PostPair-DSU (CL)", "10,000 (soft)", "Q5_B10k vs Q5_post_pair_dsu_B10000"),
        ("Q5_post_pair_dsu_nocl_B10000", "`Qwen3-8B` PostPair-DSU (noCL)", "10,000 (soft)", None),
        ("Q5_post_pair_B10000", "`Qwen3-8B` PostPair-Graph (`Q5_post_pair_B10000`)", "10,000 (soft)", None),
        ("R3_Q5_B5k_strict", "`Qwen3-8B` Frag Strict (`R3_Q5_B5k_strict`)", "5,000 (strict)", "R3_Q5_B5k_strict vs RagSEDE"),
        ("Q5_B5k", "`Qwen3-8B` Frag Soft (`Q5_B5k`)", "5,000 (soft)", "Q5_B5k vs Q5_post_pair_B5000"),
        ("Q5_post_pair_dsu_B5000", "`Qwen3-8B` PostPair-DSU (CL)", "5,000 (soft)", "Q5_B5k vs Q5_post_pair_dsu_B5000"),
        ("Q5_post_pair_dsu_nocl_B5000", "`Qwen3-8B` PostPair-DSU (noCL)", "5,000 (soft)", None),
        ("Q5_post_pair_B5000", "`Qwen3-8B` PostPair-Graph (`Q5_post_pair_B5000`)", "5,000 (soft)", None),
        ("E5_reranker", "`Reranker-0.6B E5` Frag (`E5_reranker`)", "None", None),
    ]:
        if sid not in weighted_dict:
            continue
        w, sd = weighted_dict[sid], systems[sid]
        calls = int(sd["meta_en"].get("total_calls", 0)) + int(sd["meta_fr"].get("total_calls", 0))
        bcl = int(sd["meta_en"].get("blocked_by_cl", 0)) + int(sd["meta_fr"].get("blocked_by_cl", 0))
        toks = int(sd["meta_en"].get("total_tokens", 0)) + int(sd["meta_fr"].get("total_tokens", 0))
        cinfo = comp_map.get(sid)
        tok_s = f"{toks:,} ({cinfo['n_over']}/37, {cinfo['max_block_tokens']:,})" if cinfo else f"{toks:,}"
        diff_s = "—"
        if cmp_pair and ("Pooled-27 HO", cmp_pair, "AMI") in sig_lookup:
            sa = sig_lookup[("Pooled-27 HO", cmp_pair, "AMI")]
            sr = sig_lookup[("Pooled-27 HO", cmp_pair, "ARI")]
            diff_s = f"`{sa['mean_diff']:+.2f}` / `{sr['mean_diff']:+.2f}` (`AMI p_holm={_sig_ph(cmp_pair, 'AMI')}`)"
        lines.append(
            f"| {label} | {bud_s} | {_fmt3(w['EN']['macro'])} | {_fmt3(w['FR']['macro'])} | "
            f"{_fmt3(w['P27_HO']['macro'])} | {_fmt3(w['P27_HO']['micro_weighted'])} | {_fmt3(w['P37_Full']['macro'])} | {calls:,} ({bcl}) | {tok_s} | {diff_s} |"
        )
    for eid, bud_s in [("E4_opt_B20000", "20,000 (soft)"), ("E4_opt_B10000", "10,000 (soft)"), ("E4_opt_B5000", "5,000 (soft)")]:
        r = cal_csv.get(eid)
        if r:
            lines.append(
                f"| `Reranker E5` Frag (`{eid}`) | {bud_s} | {_csv_f(r, 'en2012_full_ami'):.2f} / — / {_csv_f(r, 'en2012_full_ari'):.2f} | "
                f"{_csv_f(r, 'fr2018_full_ami'):.2f} / — / {_csv_f(r, 'fr2018_full_ari'):.2f} | "
                f"{_csv_f(r, 'pooled27_ami'):.2f} / {_csv_f(r, 'pooled27_nmi'):.2f} / {_csv_f(r, 'pooled27_ari'):.2f} | — | "
                f"{_csv_f(r, 'pooled37_ami'):.2f} / {_csv_f(r, 'pooled37_nmi'):.2f} / {_csv_f(r, 'pooled37_ari'):.2f} | "
                f"{int(r['total_calls']):,} (0) | {int(r['total_tokens']):,} | Matched-or-smaller $B$ |"
            )
    for sid, bud_s, cmp_pair in [
        ("P0_4b_post_pair_e5_B20000", "20,000 (soft)", "E5_reranker vs P0_4b_post_pair_e5_B20000"),
        ("R2_pair_dsu_nocl_e5_B20000", "20,000 (soft)", None),
        ("R2_pair_dsu_e5_B20000", "20,000 (soft)", "E5_reranker vs R2_pair_dsu_e5_B20000"),
        ("P0_4b_post_pair_e5_B10000", "10,000 (soft)", "E5_reranker vs P0_4b_post_pair_e5_B10000"),
        ("R2_pair_dsu_nocl_e5_B10000", "10,000 (soft)", None),
        ("R2_pair_dsu_e5_B10000", "10,000 (soft)", "E5_reranker vs R2_pair_dsu_e5_B10000"),
        ("P0_4b_post_pair_e5_B5000", "5,000 (soft)", "E5_reranker vs P0_4b_post_pair_e5_B5000"),
        ("R2_pair_dsu_nocl_e5_B5000", "5,000 (soft)", None),
        ("R2_pair_dsu_e5_B5000", "5,000 (soft)", "E5_reranker vs R2_pair_dsu_e5_B5000"),
    ]:
        if sid not in weighted_dict:
            continue
        w, sd = weighted_dict[sid], systems[sid]
        calls = int(sd["meta_en"].get("total_calls", 0)) + int(sd["meta_fr"].get("total_calls", 0))
        bcl = int(sd["meta_en"].get("blocked_by_cl", 0)) + int(sd["meta_fr"].get("blocked_by_cl", 0))
        toks = int(sd["meta_en"].get("total_tokens", 0)) + int(sd["meta_fr"].get("total_tokens", 0))
        cinfo = comp_map.get(sid)
        tok_s = f"{toks:,} ({cinfo['n_over']}/37, {cinfo['max_block_tokens']:,})" if cinfo else f"{toks:,}"
        sa = sig_lookup.get(("Pooled-27 HO", cmp_pair, "AMI")) if cmp_pair else None
        sr = sig_lookup.get(("Pooled-27 HO", cmp_pair, "ARI")) if cmp_pair else None
        diff_s = f"`E5 {sa['mean_diff']:+.2f}` / `{sr['mean_diff']:+.2f}` (`p_holm={_sig_ph(cmp_pair, 'AMI')}`)" if sa and sr and cmp_pair else "—"
        lines.append(
            f"| `Reranker E5` Post-Pair (`{sid}`) | {bud_s} | {_fmt3(w['EN']['macro'])} | {_fmt3(w['FR']['macro'])} | "
            f"{_fmt3(w['P27_HO']['macro'])} | {_fmt3(w['P27_HO']['micro_weighted'])} | {_fmt3(w['P37_Full']['macro'])} | {calls:,} ({bcl}) | {tok_s} | {diff_s} |"
        )
    if r3.get("evidence_ctrl_rows"):
        lines.extend([
            "",
            "### 3B. Evidence-View Policy Ablation (Fixed `2D-SE`, No Split, `utility U(a)`, `k=1`, `CleanConstraintDSU`)",
            "",
            "> Note: All four arms start from identical `2D-SE` fragments and share `utility U(a)`, `k=1`, and `CleanConstraintDSU` rules; downstream accepted merges dynamically alter later candidate pools, so comparisons measure end-to-end representative-selection policy effects.",
            "",
            "| Evidence Arm (`sys_id`) | Budget | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P27 HO` Micro | `P37 Full` Macro | Calls | Tokens (`Over/37`) | Shown % | vs `med2` (`HO` AMI / ARI, `AMI p_holm` in `F9`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for r in r3["evidence_ctrl_rows"]:
            ov_s = f"{r['tokens']:,} ({r['n_over']}/37)" if r["nominal_cap"] is not None else f"{r['tokens']:,} (0)"
            if r["arm_tag"] == "med2":
                cmp_s = "Control Anchor"
            else:
                pk = f"R3_ev_med2_{r['b_key']} vs {r['sys_id']}"
                sa = sig_lookup.get(("Pooled-27 HO", pk, "AMI"))
                sr = sig_lookup.get(("Pooled-27 HO", pk, "ARI"))
                cmp_s = f"`{-sa['mean_diff']:+.2f}` / `{-sr['mean_diff']:+.2f}` (`AMI p_holm={_sig_ph(pk, 'AMI')}`)" if sa and sr else "—"
            lines.append(
                f"| {r['arm_label']} (`{r['sys_id']}`) | {r['budget_tag']} | {_fmt3(r['en_full'])} | {_fmt3(r['fr_full'])} | "
                f"{_fmt3(r['p27_macro'])} | {_fmt3(r['p27_micro'])} | {_fmt3(r['p37_macro'])} | {r['calls']:,} | {ov_s} | {r['shown_pct']:.2f}% | {cmp_s} |"
            )
    lines.append("")

    # Table 4: Pluggable Step-0 (P0-2b) & Stronger Multilingual Embeddings (P1-2)
    lines.extend([
        "## Table 4: Pluggable Base Partitioners (`P0-2b`, Full-37) & Strong Multilingual Encoders (`P1-2`, `Event2018`)",
        "",
        "### 4A. Pluggable Step-0 Base Partitioners + `FRAG-SED × E5` (`T4 FP16`, Full-37)",
        "",
        "| Step-0 Base | Stage (`sys_id`) | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P27 HO` Micro | `P37 Full` Macro | Calls / Tokens | Wall(s) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in gpu_p0_section.get("p0_2b_step0_plug", []):
        ef, ff, p27m, p27w, p37m = r["en_full"], r["fr_full"], r["p27_macro"], r["p27_micro"], r["p37_macro"]
        lines.append(
            f"| `{r['method']}` | `{r['sys_id']}` | {ef['ami']:.2f}/{ef['nmi']:.2f}/{ef['ari']:.2f} | "
            f"{ff['ami']:.2f}/{ff['nmi']:.2f}/{ff['ari']:.2f} | {p27m['ami']:.2f}/{p27m['nmi']:.2f}/{p27m['ari']:.2f} | "
            f"{p27w['ami']:.2f}/{p27w['nmi']:.2f}/{p27w['ari']:.2f} | {p37m['ami']:.2f}/{p37m['nmi']:.2f}/{p37m['ari']:.2f} | "
            f"{r['calls']:,} / {r['tokens']:,} | {r['wall_sec']:.1f} |"
        )
    lines.extend([
        "",
        "### 4B. Multilingual Embedding Upgrade & Cosine Anisotropy Diagnosis (`P1-2`, `Event2018`)",
        "",
        "| Run (`exp_id`) | Encoder | $\\tau_{\\text{knn}}$ | Dev-5 AMI/ARI | `Event2018` Full-16 | **`Event2018` HO-11** | HO-11 Micro AMI/ARI | Calls / Tokens | Wall(s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in gpu_p0_section.get("p1_2_multilingual_emb", {}).get("runs", []):
        md5, mf, mh, wh = r["mean_dev"], r["mean_full"], r["mean_held_out"], r["weighted_held_out"]
        lines.append(
            f"| `{r['exp_id']}` | `{r['enc_tag']}` | {float(r['tau_knn']):.2f} | {md5.get('ami', 0.0):.2f}/{md5.get('ari', 0.0):.2f} | "
            f"{mf.get('ami', 0.0):.2f}/{mf.get('nmi', 0.0):.2f}/{mf.get('ari', 0.0):.2f} | "
            f"{mh.get('ami', 0.0):.2f}/{mh.get('nmi', 0.0):.2f}/{mh.get('ari', 0.0):.2f} | "
            f"{wh.get('ami', 0.0):.2f}/{wh.get('ari', 0.0):.2f} | {r['calls']:,} / {r['tokens']:,} | {r['wall_sec']:.1f} |"
        )
    lines.append("")

    if r2.get("bge_m3_full37_rows"):
        lines.extend([
            "### 4C. Full-37 Strong Multilingual Encoder Upgrade (`BAAI/bge-m3`: `Step-0` / `Cosine-Best` / `FRAG-SED × E5` / `FRAG-SED × Q5`)",
            "",
            "| Regime | Stage (`sys_id`) | $\\tau_{\\text{knn}}$ | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P27 HO` Micro | `P37 Full` Macro | Calls / Tokens | Net FM (`EN` / `FR`) | `F8` `p_holm` (`HO` AMI vs Ref) |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for r in r2["bge_m3_full37_rows"]:
            sid = r["sys_id"]
            if sid == "R2_bge_m3_cal_fragsed_e5":
                p1, p2 = "R2_bge_m3_cal_fragsed_e5 vs E5_reranker", "R2_bge_m3_cal_fragsed_e5 vs Q5_optimal"
                p3 = "R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best"
                cmp_s = f"`{_sig_diff(p1)}`/`{_sig_ph(p1)}` vs `E5`; `{_sig_diff(p2)}`/`{_sig_ph(p2)}` vs `Q5`; `{_sig_diff(p3)}`/`{_sig_ph(p3)}` vs `Cos`"
            elif sid == "R2_bge_m3_def_fragsed_e5":
                p1 = "R2_bge_m3_def_fragsed_e5 vs E5_reranker"
                cmp_s = f"`{_sig_diff(p1)}` AMI / `{_sig_diff(p1, 'ARI')}` ARI vs `E5` (`p_holm={_sig_ph(p1)}`)"
            elif sid == "R2_bge_m3_cal_fragsed_q5":
                p1, p2 = "R2_bge_m3_cal_fragsed_q5 vs Q5_optimal", "R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_fragsed_e5"
                p3 = "R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_step0"
                cmp_s = f"`{_sig_diff(p1)}`/`{_sig_ph(p1)}` vs `Q5`; `{_sig_diff(p2)}`/`{_sig_ph(p2)}` vs `bge-E5`; `{_sig_diff(p3)}`/`{_sig_ph(p3)}` vs `S0`"
            elif sid == "R2_bge_m3_def_fragsed_q5":
                p1 = "R2_bge_m3_def_fragsed_q5 vs Q5_optimal"
                cmp_s = f"`{_sig_diff(p1)}` AMI (`p_holm={_sig_ph(p1)}`) vs `Q5_opt`"
            else:
                cmp_s = "Base / Heuristic Ref"
            lines.append(
                f"| `{r['regime']}` | {r['stage_label']} (`{sid}`) | {r['tau_knn']:.2f} | {_fmt3(r['en_full'])} | {_fmt3(r['fr_full'])} | "
                f"**{_fmt3(r['p27_macro'])}** | {_fmt3(r['p27_micro'])} | {_fmt3(r['p37_macro'])} | {r['calls']:,} / {r['tokens']:,} | "
                f"{r['en_net_fm']:+,} / {r['fr_net_fm']:+,} | {cmp_s} |"
            )
        lines.append("")

    # Table 5: Robustness (Repeats, Native French Prompt, Anonymization x Rubric)
    lines.extend([
        "## Table 5: Reproducibility, Native French Prompt & 100% Anonymization × Rubric Interaction (`Qwen3-8B`)",
        "",
    ])
    rep_stats = (q8b_p0_section.get("summary") or {}).get("repeat_3run_stats", {}).get("summary_mean_std", {})
    if rep_stats:
        p27_s = (
            f"{rep_stats['p27_ami']['mean']:.2f}±{rep_stats['p27_ami']['std']:.3f} / "
            f"{rep_stats['p27_nmi']['mean']:.2f}±{rep_stats['p27_nmi']['std']:.3f} / "
            f"{rep_stats['p27_ari']['mean']:.2f}±{rep_stats['p27_ari']['std']:.3f}"
        )
        en_s = f"{rep_stats['en_ho_ami']['mean']:.2f}±{rep_stats['en_ho_ami']['std']:.3f} (ARI {rep_stats['en_ho_ari']['mean']:.2f}±{rep_stats['en_ho_ari']['std']:.3f})"
        fr_s = f"{rep_stats['fr_ho_ami']['mean']:.2f}±{rep_stats['fr_ho_ami']['std']:.3f} (ARI {rep_stats['fr_ho_ari']['mean']:.2f}±{rep_stats['fr_ho_ari']['std']:.3f})"
        lines.append(f"- **3-Run Independent Repeat Stability (`HO-27 M_06+`)**: `Pooled-27` = **{p27_s}** | `Event2012` HO = `{en_s}` | `Event2018` HO = `{fr_s}`.")
    frp = q8b_p0_section.get("fr_prompt_event2018")
    if frp:
        mf, mh = frp["mean_full"], frp["mean_held_out"]
        p_full = frp["paired_vs_en_prompt"]["Event2018_Full16_ami"]
        lines.append(
            f"- **Native French Prompt (`Q5_fr_prompt` vs EN on `Event2018`)**: Full `{mf['ami']:.2f} / {mf['nmi']:.2f} / {mf['ari']:.2f}` | HO `{mh['ami']:.2f} / {mh['nmi']:.2f} / {mh['ari']:.2f}` "
            f"(`{frp['calls']:,}` calls, `{frp['tokens']:,}` tok, `0` parse err; Full diff `{p_full['diff']:+.2f}` AMI, `p={p_full['wilcoxon_p']:.4f}`)."
        )
    lines.extend([
        "",
        "### 5A. Full-37 Anonymization (`Event2012` & `Event2018`, 100.00% Entity/Hashtag/Year/URL Masking)",
        "",
        "| Run (`sys_id`) | Mode | `Event2012` Full | `Event2012` HO-16 | `Event2018` Full | `Event2018` HO-11 | `P27 HO` Macro | Mask Rate |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sid, mode_s in [("Q5_optimal", "Unmasked Ref"), ("Q5_anon_pseudonym", "Pseudonym `[ENT_k]`"), ("Q5_anon_blind", "Blind `[ENTITY]`")]:
        if sid not in weighted_dict:
            continue
        w = weighted_dict[sid]
        sd = systems[sid]
        en_ho = weighted_block_average(sd["Event2012"], EN_HO_KEYS)["macro"]
        fr_ho = weighted_block_average(sd["Event2018"], FR_HO_KEYS)["macro"]
        lines.append(
            f"| `{sid}` | {mode_s} | {_fmt3(w['EN']['macro'])} | {_fmt3(en_ho)} | {_fmt3(w['FR']['macro'])} | {_fmt3(fr_ho)} | "
            f"{_fmt3(w['P27_HO']['macro'])} | {'0%' if sid == 'Q5_optimal' else '100.00%'} |"
        )
    ar_d = q8b_p0_section.get("event2018_anon_rubric")
    if ar_d and ar_d.get("rows"):
        lines.extend([
            "",
            "### 5B. `Event2018` Anonymization × Rubric Leniency Diagnostic (`Step-0` vs `strict` vs `balanced_subevent` vs `inclusive_story`)",
            "",
            "| Run (`exp_id`) | Rubric | `Event2018` Full-16 | `Event2018` HO-11 | Split (`acc/cal`) | Merge (`ops/cal`) | Net FS / FM Red. | Mask % |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in ar_d["rows"]:
            fm, hm = r["full_macro"], r["ho_macro"]
            ms = f"{r['min_mask_pct']:.2f}%" if r["min_mask_pct"] is not None else "—"
            lines.append(
                f"| `{r['exp_id']}` | {r['rubric']} | {fm['ami']:.2f} / {fm['nmi']:.2f} / {fm['ari']:.2f} | "
                f"{hm['ami']:.2f} / {hm['nmi']:.2f} / {hm['ari']:.2f} | {r['sp_acc']}/{r['sp_calls']} | "
                f"{r['mg_ops']}/{r['mg_calls']} | {r['net_fs']:+,} / {r['net_fm']:+,} | {ms} |"
            )
    if r2.get("anon_leakfree_rows"):
        lines.extend([
            "",
            "### 5C. Strict Leak-Free Dev-10 Full-37 Anonymization Selection (`Pseudonym` & `Blind` x 3 Rubrics)",
            "",
            "| Mode | Rubric (`sys_id`) | Dev-10 (3-Met / 5-Met) | Selected? | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37 Full` Macro | Net FM Red. |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in r2["anon_leakfree_rows"]:
            w_mark = "**Yes (Dev-10 Winner)**" if r["is_dev10_winner"] else "No"
            lines.append(
                f"| `{r['mode']}` | `{r['rubric']}` (`{r['sys_id']}`) | {r['dev10_3m']:.3f} / {r['dev10_5m']:.3f} | {w_mark} | "
                f"{_fmt3(r['en_full'])} | {_fmt3(r['fr_full'])} | {_fmt3(r['p27_macro'])} | {_fmt3(r['p37_macro'])} | {r['net_fm']:+,} |"
            )
    if r2.get("variance_decomp"):
        lines.extend([
            "",
            "### 5D. Multi-Source Variance Decomposition (`HO-27 M_06+`: Determinism, Random Seeds, Paraphrases & `temp=0.3`)",
            "",
            "| Variance Source | Scope | `n` | AMI (`mean ± std`) | NMI (`mean ± std`) | ARI (`mean ± std`) | Notes |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for r in r2["variance_decomp"]:
            lines.append(f"| {r['source']} | {r['scope']} | {r['n_samples']} | {r['ami']} | {r['nmi']} | {r['ari']} | {r['note']} |")
    lines.append("")

    # Table 6: Track B Zero-Shot 4-bit Transfer & Cross-Day Appendix
    lines.extend([
        "## Table 6: Track B Zero-Shot 4-bit Transfer & Zero-Token Cross-Day Linking (`M_06+` Appendix)",
        "",
        "| Model (`sys_id`) | Track / Prec | `Event2012` Full | `Event2018` Full | `P27 HO` Macro | `P37 Full` Macro | Calls / Tokens | Cross-Day `Event2018` (`proto_attr@0.85`) | Cross-Day `Event2012` (`proto@0.90` / `proto_attr@0.85`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    xd_files = {
        "Step0_2DSE": ROOT / "docs/results/calibration_qwen3_8b/Q5_optimal_cross_day_results.json",
        "Q5_optimal": ROOT / "docs/results/calibration_qwen3_8b/Q5_optimal_cross_day_results.json",
        "E5_reranker": ROOT / "docs/results/ablation_qwen3_reranker_0p6b/E5_optimal_cross_day_results.json",
        "L5_unified": ROOT / "docs/results/calibration_laya_multilingual/L5_optimal_cross_day_results.json",
        "K1_kev_wo_split": ROOT / "docs/results/kev_9b_laya_config/K_optimal_cross_day_results.json",
        "K3_kev_hyst": ROOT / "docs/results/kev_9b_laya_config/K_optimal_cross_day_results.json",
        "C1_clef_wo_split": ROOT / "docs/results/clef_flash_9b_laya_config/C_optimal_cross_day_results.json",
        "C3_clef_hyst": ROOT / "docs/results/clef_flash_9b_laya_config/C_optimal_cross_day_results.json",
    }
    xd_src_map = {
        "Step0_2DSE": "Step0_2DSE",
        "Q5_optimal": "Q5_optimal_full37",
        "E5_reranker": "E5_optimal_combined",
        "L5_unified": "L5_optimal_unified",
        "K1_kev_wo_split": "K1_laya_opt_wo_split",
        "K3_kev_hyst": "K3_laya_opt_hysteresis",
        "C1_clef_wo_split": "C1_laya_opt_wo_split",
        "C3_clef_hyst": "C3_laya_opt_hysteresis",
    }

    def _find_xd(sid: str, dname: str, mode: str, tau: float) -> str:
        jp = xd_files.get(sid)
        src_name = xd_src_map.get(sid, sid)
        if jp and jp.exists():
            obj = _load_json(jp) or {}
            for row in obj.get(dname, []):
                if row.get("source") == src_name and row.get("mode") == mode and abs(float(row.get("tau_proto", 0.0)) - tau) < 1e-6:
                    return f"{row['g_ami']:.2f} / {row['g_ari']:.2f}"
        return "—"

    for sid, trk in [
        ("Step0_2DSE", "Ref (CPU)"),
        ("L5_hyst", "Track A (FP32)"),
        ("L5_unified", "Track A (FP32)"),
        ("K3_kev_hyst", "Track B (NF4)"),
        ("K1_kev_wo_split", "Sensitivity (NF4)"),
        ("C3_clef_hyst", "Track B (NF4)"),
        ("C1_clef_wo_split", "Sensitivity (NF4)"),
        ("E5_reranker", "Track A (FP16)"),
        ("Q5_optimal", "Track A (API)"),
    ]:
        if sid not in weighted_dict or sid not in systems:
            continue
        w, sd = weighted_dict[sid], systems[sid]
        calls = int(sd["meta_en"].get("total_calls", 0)) + int(sd["meta_fr"].get("total_calls", 0))
        toks = int(sd["meta_en"].get("total_tokens", 0)) + int(sd["meta_fr"].get("total_tokens", 0))
        xd_fr = _find_xd(sid, "Event2018", "proto_attr_only", 0.85)
        xd_en = _find_xd(sid, "Event2012", "proto_only", 0.90)
        if xd_en == "—":
            xd_en = _find_xd(sid, "Event2012", "proto_attr_only", 0.85)
        lines.append(
            f"| `{sid}` | {trk} | {_fmt3(w['EN']['macro'])} | {_fmt3(w['FR']['macro'])} | "
            f"{_fmt3(w['P27_HO']['macro'])} | {_fmt3(w['P37_Full']['macro'])} | {calls:,} / {toks:,} | {xd_fr} | {xd_en} |"
        )
    lines.append("")

    # Table 7: Main-Model Q5 Sensitivity Grid, Position Bias, Rollover & Dev-10 Objective Alignment
    if r2.get("sens_rows"):
        lines.extend([
            "## Table 7: Main-Model `Q5` Sensitivity Grid, Position Bias, Rollover & `Dev-10` Objective Alignment",
            "",
            "| Variant (`sys_id`) | Setting / Stress Dimension | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37 Full` Macro | Calls (`Sp/Mg`) | Tokens | Net FS / FM Red. |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in r2["sens_rows"]:
            lines.append(
                f"| `{r['sys_id']}` | {r['desc']} | {_fmt3(r['en_full'])} | {_fmt3(r['fr_full'])} | {_fmt3(r['p27_macro'])} | "
                f"{_fmt3(r['p37_macro'])} | {r['calls']:,} ({r['sp_acc']}/{r['mg_ops']}) | {r['tokens']:,} | {r['net_fs']:+,} / {r['net_fm']:+,} |"
            )
        lines.append("")
    if da:
        lines.extend([
            "### 7B. `Dev-10` 5-Metric vs. Aligned 3-Metric (`(AMI+NMI+ARI)/3`) Selection & Held-Out `Pooled-27 HO` Comparison",
            "",
            "| Suite / Stage | Legacy 5-Metric Winner (`HO-27`) | Aligned 3-Metric Winner (`HO-27`) | Unchanged? |",
            "| :--- | :---: | :---: | :---: |",
        ])
        q_da = da.get("Qwen3_8B_Dev10") or {}
        if q_da:
            w5 = (q_da.get("legacy_5metric_top3") or [("?", 0)])[0][0]
            w3 = (q_da.get("aligned_3metric_top3") or [("?", 0)])[0][0]
            h3 = q_da.get("aligned_winner_ho27") or {}
            lines.append(f"| `Qwen3-8B` Dev-10 | `{w5}` ({_fmt3(h3) if h3 else '—'}) | `{w3}` ({_fmt3(h3) if h3 else '—'}) | {q_da.get('winner_unchanged')} |")
        r_da = da.get("Qwen3_Reranker_Dev10") or {}
        if r_da:
            s1_5, s1_3 = r_da.get("stage1_legacy_winner") or ("?", 0), r_da.get("stage1_aligned_winner") or ("?", 0)
            h5, h3 = r_da.get("stage1_legacy_ho27") or {}, r_da.get("stage1_aligned_ho27") or {}
            lines.append(f"| `Reranker` Stage-1 | `{s1_5[0]}` ({_fmt3(h5) if h5 else '—'}) | `{s1_3[0]}` ({_fmt3(h3) if h3 else '—'}) | {s1_5[0] == s1_3[0]} |")
        l_da = da.get("Laya_Stages1_3") or {}
        if l_da:
            s1_5, s1_3 = l_da.get("stage1_legacy_winner"), l_da.get("stage1_aligned_winner")
            h5, h3 = l_da.get("stage1_legacy_ho27") or {}, l_da.get("stage1_aligned_ho27") or {}
            lines.append(f"| `Laya` Stage-1 | `{s1_5}` ({_fmt3(h5) if h5 else '—'}) | `{s1_3}` ({_fmt3(h3) if h3 else '—'}) | {l_da.get('stage1_winner_unchanged')} |")
            o5 = (l_da.get("overall_legacy_top3") or [("?", 0)])[0][0]
            o3 = (l_da.get("overall_aligned_top3") or [("?", 0)])[0][0]
            oh5, oh3 = l_da.get("overall_legacy_ho27") or {}, l_da.get("overall_aligned_ho27") or {}
            lines.append(f"| `Laya` Stages 1–3 | `{o5}` ({_fmt3(oh5) if oh5 else '—'}) | `{o3}` ({_fmt3(oh3) if oh3 else '—'}) | {o5 == o3} |")
        a_da = da.get("R2_Anon_Dev10") or {}
        for am in ("pseudonym", "blind"):
            amd = a_da.get(am)
            if amd:
                ah = amd.get("winner_ho27") or {}
                lines.append(
                    f"| `R2 Anon ({am})` | `{amd.get('winner_5metric')}` ({_fmt3(ah) if ah else '—'}) | "
                    f"`{amd.get('winner_3metric')}` ({_fmt3(ah) if ah else '—'}) | {amd.get('winner_unchanged')} |"
                )
        lines.append("")

    # Table 8: Conditional Safety Under Coarse / Contaminated Step-0
    if r2.get("coarse_stress_rows"):
        lines.extend([
            "## Table 8: Conditional Utility of Step-1 Split & `CleanConstraintDSU` Under Coarse / Contaminated Step-0 (`Full-37`)",
            "",
            "| Step-0 Base | Variant (`sys_id`) | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37 Full` Macro | Calls (`Sp_acc`, `blk_cl`) | Tokens | Diff AMI vs `full` (`HO` `p_holm`) |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in r2["coarse_stress_rows"]:
            base, vtag, sid = r["base"], r["variant"], r["sys_id"]
            if vtag in ("q5_wo_split", "q5_wo_cl", "q5bal_wo_split", "q5bal_wo_cl", "e5_wo_split", "e5_wo_cl", "a1_wo_split"):
                pfx = vtag.split("_wo_", 1)[0]
                pk = f"R2_stress_{base}_{pfx}_full vs {sid}"
                sa = sig_lookup.get(("Pooled-27 HO", pk, "AMI"))
                sr = sig_lookup.get(("Pooled-27 HO", pk, "ARI"))
                cmp_s = f"`{-sa['mean_diff']:+.2f}` / `{-sr['mean_diff']:+.2f}` (`p_holm={_sig_ph(pk, 'AMI')}`)" if sa and sr else "—"
            elif vtag == "e5_hyst":
                pk = f"{sid} vs R2_stress_{base}_e5_wo_split"
                pk_f = f"{sid} vs R2_stress_{base}_e5_full"
                sa = sig_lookup.get(("Pooled-27 HO", pk, "AMI"))
                sr = sig_lookup.get(("Pooled-27 HO", pk, "ARI"))
                sf = sig_lookup.get(("Pooled-27 HO", pk_f, "AMI"))
                if sa and sr:
                    sf_s = f"; `{sf['mean_diff']:+.2f}` vs `e5_full`" if sf else ""
                    cmp_s = f"`{sa['mean_diff']:+.2f}` / `{sr['mean_diff']:+.2f}` vs `wo_split` (`p_holm={_sig_ph(pk, 'AMI')}`{sf_s})"
                else:
                    cmp_s = "—"
            elif vtag in ("q5_full", "q5bal_full", "e5_full", "a1_full"):
                pk = f"{sid} vs R2_stress_{base}_step0"
                sa = sig_lookup.get(("Pooled-27 HO", pk, "AMI"))
                cmp_s = f"Anchor (`{sa['mean_diff']:+.2f}` vs `step0`, `p_holm={_sig_ph(pk, 'AMI')}`)" if sa else "Anchor"
            else:
                cmp_s = "Base (`B=0`)"
            lines.append(
                f"| `{base}` | `{sid}` | {_fmt3(r['en_full'])} | {_fmt3(r['fr_full'])} | {_fmt3(r['p27_macro'])} | "
                f"{_fmt3(r['p37_macro'])} | {r['calls']:,} ({r['sp_acc']}, {r['blocked_cl']}) | {r['tokens']:,} | {cmp_s} |"
            )
        lines.append("")

    # Table 9: 11-Point Step-0 Grid & Failure / Budget Diagnostics
    if r2.get("step0_grid_rows"):
        lines.extend([
            "## Table 9: 11-Point Step-0 Graph Sensitivity Grid & Failure / Budget Non-Monotonicity Diagnostics",
            "",
            "| `(k_knn, tau_knn, alpha)` | Step-0 `Event2012` | Step-0 `Event2018` | Step-0 `P27 HO` | `+ Q5` `P27 HO` | `+ Q5` `P37 Full` | `Q5` Calls / Tok | **`+ E5` `P27 HO`** | `+ E5` `P37 Full` | `E5` Calls / Tok |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for g in r2["step0_grid_rows"]:
            s0, q5, e5 = g["step0"], g.get("q5"), g.get("e5")
            q_ho = _fmt3(q5["p27_macro"]) if q5 else "—"
            q_p37 = _fmt3(q5["p37_macro"]) if q5 else "—"
            q_ct = f"{q5['calls']:,} / {q5['tokens']:,}" if q5 else "—"
            e_ho = _fmt3(e5["p27_macro"]) if e5 else "—"
            e_p37 = _fmt3(e5["p37_macro"]) if e5 else "—"
            e_ct = f"{e5['calls']:,} / {e5['tokens']:,}" if e5 else "—"
            lines.append(
                f"| `({g['knn_k']}, {g['tau_knn']:.2f}, {g['attr_alpha']:.2f})` | {_fmt3(s0['en_full'])} | {_fmt3(s0['fr_full'])} | "
                f"{_fmt3(s0['p27_macro'])} | {q_ho} | {q_p37} | {q_ct} | {e_ho} | {e_p37} | {e_ct} |"
            )
        lines.append("")
    wld = r2.get("win_loss_diag") or {}
    if wld.get("m09_breakdown"):
        lines.extend([
            "### 9B. `Event2018 M_09` ($K^*=31$) Failure Diagnosis & Uncalibrated Budget Non-Monotonicity (`A1` vs `E5`)",
            "",
            "| System (`sys_id`) | $K_f$ | AMI | ARI | Split (`acc/cal`) | Merge (`ops/cal`) | Net FS Red. | Net FM Red. |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in wld["m09_breakdown"]:
            lines.append(
                f"| `{r['sys_id']}` | {r['k_pred']} | {r['ami']:.2f} | {r['ari']:.2f} | {r['sp_acc_cal']} | {r['mg_ops_cal']} | {r['net_fs']:+,} | {r['net_fm']:+,} |"
            )
        lines.append("")
    if wld.get("budget_nonmonotonicity"):
        lines.extend([
            "| Regime | `exp_id` | `P27 HO` (AMI/NMI/ARI) | `P37 Full` (AMI/ARI) | Calls (`Sp/Mg`) | Tokens | Diagnosis |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
        ])
        for r in wld["budget_nonmonotonicity"]:
            lines.append(
                f"| {r['regime']} | `{r['exp_id']}` | {r['p27_ami']:.2f} / {r['p27_nmi']:.2f} / {r['p27_ari']:.2f} | "
                f"{r['p37_ami']:.2f} / {r['p37_ari']:.2f} | {r['total_calls']:,} ({r['sp_calls']}/{r['mg_calls']}) | {r['total_tokens']:,} | {r['note']} |"
            )
        lines.append("")

    # Table 10: Complete Per-Block Open-Set Benchmark Comparison (Event2012 M_01..M_21 & Event2018 M_01..M_16)
    pb_cols = [
        ("HISEvent", "`HISEvent`"),
        ("RPLM_SED_d", "`RPLM_SED^d`"),
        ("RagSEDE", "`RagSEDE`"),
        ("Step0_2DSE", "`Step-0`"),
        ("IB_cosine_best", "`Cosine`"),
        ("E5_reranker", "`E5 (0.6B)`"),
        ("Q5_B5k", "`Q5_B5k`"),
        ("Q5_optimal", "**`Q5_optimal`**"),
    ]
    pb_cols = [(sid, lbl) for sid, lbl in pb_cols if sid in systems]
    if pb_cols:
        lines.extend([
            "## Table 10: Complete Per-Block Open-Set Benchmark Comparison (`Event2012 M_01..M_21` & `Event2018 M_01..M_16`, AMI / NMI / ARI)",
            "",
            "> 注：严格对齐 `RagSEDE` (WWW '26, Tables 1–2) 逐块汇报体例，统一为 **`AMI / NMI / ARI`**（%）。`Dev-5` 为 `M_01..M_05`，`HO` 为盲测留出集 `M_06+`。",
            "",
            "### 10A. `Event2012` Full 21 Open-Set Blocks (`M_01..M_21`)",
            "",
            "| Block (`N`) | " + " | ".join(lbl for _, lbl in pb_cols) + " |",
            "| :--- | " + " | ".join(":---:" for _ in pb_cols) + " |",
        ])
        for bk in EN_FULL_KEYS:
            n_p = EVENT2012_N_POSTS[bk]
            vals = [_fmt3(systems[sid]["Event2012"][bk]) for sid, _ in pb_cols]
            lines.append(f"| `{bk}` ({n_p:,}) | " + " | ".join(vals) + " |")
        for sum_lbl, bks, is_micro in [
            ("**Dev-5 Macro (`M_01..M_05`)**", [f"M_{b:02d}" for b in range(1, 6)], False),
            ("**HO-16 Macro (`M_06..M_21`)**", EN_HO_KEYS, False),
            ("**Full-21 Macro (`M_01..M_21`)**", EN_FULL_KEYS, False),
            ("**Full-21 Micro-Weighted**", EN_FULL_KEYS, True),
        ]:
            vals = []
            for sid, _ in pb_cols:
                wa = weighted_block_average(systems[sid]["Event2012"], bks)
                vals.append(_fmt3(wa["micro_weighted"] if is_micro else wa["macro"]))
            lines.append(f"| {sum_lbl} | " + " | ".join(vals) + " |")
        lines.extend([
            "",
            "### 10B. `Event2018` Full 16 Open-Set Blocks (`M_01..M_16`)",
            "",
            "| Block (`N`) | " + " | ".join(lbl for _, lbl in pb_cols) + " |",
            "| :--- | " + " | ".join(":---:" for _ in pb_cols) + " |",
        ])
        for bk in FR_FULL_KEYS:
            n_p = EVENT2018_N_POSTS[bk]
            vals = [_fmt3(systems[sid]["Event2018"][bk]) for sid, _ in pb_cols]
            lines.append(f"| `{bk}` ({n_p:,}) | " + " | ".join(vals) + " |")
        for sum_lbl, bks, is_micro in [
            ("**Dev-5 Macro (`M_01..M_05`)**", [f"M_{b:02d}" for b in range(1, 6)], False),
            ("**HO-11 Macro (`M_06..M_16`)**", FR_HO_KEYS, False),
            ("**Full-16 Macro (`M_01..M_16`)**", FR_FULL_KEYS, False),
            ("**Full-16 Micro-Weighted**", FR_FULL_KEYS, True),
        ]:
            vals = []
            for sid, _ in pb_cols:
                wa = weighted_block_average(systems[sid]["Event2018"], bks)
                vals.append(_fmt3(wa["micro_weighted"] if is_micro else wa["macro"]))
            lines.append(f"| {sum_lbl} | " + " | ".join(vals) + " |")
        lines.append("")

    # Table 11: Cold-Cache End-to-End Runtime on 3 Largest Open-Set Blocks (RagSEDE Fig. 5 protocol)
    eff_diag = _load_json(ROOT / "docs" / "results" / "paper_diagnostics" / "efficiency_largest_blocks.json")
    e3_en = _load_json(ROOT / "docs" / "results" / "ablation_qwen3_reranker_0p6b" / "E3_nokw_t0p05_med3_event2012.json") or {}
    e3_fr = _load_json(ROOT / "docs" / "results" / "ablation_qwen3_reranker_0p6b" / "E3_nokw_t0p05_med3_event2018.json") or {}
    a1_en = _load_json(ROOT / "docs" / "results" / "event2012_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json") or {}
    a1_fr = _load_json(ROOT / "docs" / "results" / "event2018_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json") or {}
    if eff_diag or (e3_en and e3_fr):
        lines.extend([
            "## Table 11: Cold-Cache End-to-End Runtime & Speedup on 3 Largest Open-Set Blocks (`RagSEDE` Fig. 5 Protocol)",
            "",
            "| System & Hardware | `Event2012 M_01` (8,722) | `Event2018 M_01` (5,356) | `Event2012 M_07` (5,278) | Total 3-Block (s) | Speedup vs `RagSEDE` (`32B` / `4o-mini`) | Calls (`M01/FR01/M07`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        rag_32b_sum = 13680.0 + 5880.0 + 6000.0
        rag_4om_sum = 1320.0 + 960.0 + 840.0

        def _fmt_sec(v: float) -> str:
            if v >= 3600.0:
                h = int(v // 3600)
                m = int(round((v - h * 3600) / 60.0))
                return f"{v:,.0f}s ({h}h {m}m)"
            if v >= 600.0:
                return f"{v:,.0f}s ({v / 60.0:.1f}m)"
            return f"{v:.2f}s"

        def _spd_str(tot_s: float) -> str:
            if tot_s <= 0:
                return "—"
            return f"{rag_32b_sum / tot_s:,.1f}× / {rag_4om_sum / tot_s:,.1f}×"

        ext_time_rows = [
            ("`RagSEDE w/o KMS` (`deepseek-r1:32b`, [12] Fig. 5, Published)", 108000.0, 92640.0, 86040.0, "—", ">108ks (`>30h`)", "92,640s (25h 44m)", "86,040s (23h 54m)"),
            ("`HISEvent` (`RagSEDE` Fig. 5, Published)", 15360.0, 6000.0, 3180.0, "0 / 0 / 0", "15,360s (4h 16m)", "6,000s (1h 40m)", "3,180s (53m)"),
            ("`RagSEDE` (`deepseek-r1:32b`, 2×RTX 6000 Ada, Published)", 13680.0, 5880.0, 6000.0, "KMS + RAG", "13,680s (3h 48m)", "5,880s (1h 38m)", "6,000s (1h 40m)"),
            ("`RagSEDE` (`gpt-4o-mini` API, Fig. 5, Published)", 1320.0, 960.0, 840.0, "KMS + RAG", "1,320s (22m)", "960s (16m)", "840s (14m)"),
        ]
        for nm, t1, t2, t3, cl_s, s1, s2, s3 in ext_time_rows:
            tsum = t1 + t2 + t3
            spd = "—" if "w/o KMS" in nm else ("1.0× / 0.12×" if "32b" in nm else ("8.2× / 1.0×" if "4o-mini" in nm else _spd_str(tsum)))
            lines.append(f"| {nm} | {s1} | {s2} | {s3} | {tsum:,.0f}s | {spd} | {cl_s} |")

        s0b = (eff_diag or {}).get("step0_blocks", {})
        if s0b:
            t_m01 = float(s0b["Event2012_M01"]["step0_total_sec"])
            t_fr1 = float(s0b["Event2018_M01"]["step0_total_sec"])
            t_m07 = float(s0b["Event2012_M07"]["step0_total_sec"])
            s0_sum = t_m01 + t_fr1 + t_m07
            lines.append(
                f"| `FRAG-SED` Step-0 Only (Same-Device Cold: GTX 1650 + CPU) | {t_m01:.2f}s | {t_fr1:.2f}s | {t_m07:.2f}s | {s0_sum:.2f}s | {_spd_str(s0_sum)} (pub-ref) | 0 / 0 / 0 |"
            )

        e5l = (eff_diag or {}).get("e5_reranker_cold_local", {})
        if "Event2012_M01" in e5l and "Event2018_M01" in e5l and "Event2012_M07" in e5l:
            dev_nm = e5l["Event2012_M01"].get("device", "Local GPU")
            t1, t2, t3 = float(e5l["Event2012_M01"]["e2e_total_sec"]), float(e5l["Event2018_M01"]["e2e_total_sec"]), float(e5l["Event2012_M07"]["e2e_total_sec"])
            c1, c2, c3 = int(e5l["Event2012_M01"]["calls"]), int(e5l["Event2018_M01"]["calls"]), int(e5l["Event2012_M07"]["calls"])
            lines.append(
                f"| `FRAG-SED × E5` (Same-Device Cold: 0.6B FP16 @ {dev_nm} 4GB) | {_fmt_sec(t1)} | {_fmt_sec(t2)} | {_fmt_sec(t3)} | {t1+t2+t3:.2f}s | {_spd_str(t1+t2+t3)} (pub-ref) | {c1} / {c2} / {c3} |"
            )

        if e3_en and e3_fr and s0b:
            e3_v1 = float(e3_en["per_block"]["M_01"]["api_wall_sec"])
            e3_v2 = float(e3_fr["per_block"]["M_01"]["api_wall_sec"])
            e3_v3 = float(e3_en["per_block"]["M_07"]["api_wall_sec"])
            t1 = float(s0b["Event2012_M01"]["step0_total_sec"]) + e3_v1
            t2 = float(s0b["Event2018_M01"]["step0_total_sec"]) + e3_v2
            t3 = float(s0b["Event2012_M07"]["step0_total_sec"]) + e3_v3
            c1, c2, c3 = int(e3_en["per_block"]["M_01"]["calls"]), int(e3_fr["per_block"]["M_01"]["calls"]), int(e3_en["per_block"]["M_07"]["calls"])
            lines.append(
                f"| `FRAG-SED × E3` (**Cross-Device Stage Est.**: T4 Verif + GTX1650 Step-0) | {e3_v1:.2f}s + {s0b['Event2012_M01']['step0_total_sec']:.2f}s = **{t1:.2f}s** | "
                f"{e3_v2:.2f}s + {s0b['Event2018_M01']['step0_total_sec']:.2f}s = **{t2:.2f}s** | "
                f"{e3_v3:.2f}s + {s0b['Event2012_M07']['step0_total_sec']:.2f}s = **{t3:.2f}s** | {t1+t2+t3:.2f}s (est.) | {_spd_str(t1+t2+t3)} (est. vs pub) | {c1} / {c2} / {c3} |"
            )

        if a1_en and a1_fr and s0b:
            a1_v1 = float(a1_en["per_block"]["M_01"]["api_wall_sec"])
            a1_v2 = float(a1_fr["per_block"]["M_01"]["api_wall_sec"])
            a1_v3 = float(a1_en["per_block"]["M_07"]["api_wall_sec"])
            t1 = float(s0b["Event2012_M01"]["step0_total_sec"]) + a1_v1
            t2 = float(s0b["Event2018_M01"]["step0_total_sec"]) + a1_v2
            t3 = float(s0b["Event2012_M07"]["step0_total_sec"]) + a1_v3
            c1, c2, c3 = int(a1_en["per_block"]["M_01"]["calls"]), int(a1_fr["per_block"]["M_01"]["calls"]), int(a1_en["per_block"]["M_07"]["calls"])
            lines.append(
                f"| `FRAG-SED × A1` (**Cross-Device Stage Est.**: T4 Verif + GTX1650 Step-0) | {t1:.2f}s | {t2:.2f}s | {t3:.2f}s | {t1+t2+t3:.2f}s (est.) | {_spd_str(t1+t2+t3)} (est. vs pub) | {c1} / {c2} / {c3} |"
            )

        for key_nm, lbl in [("q5_optimal_cold_api", "`FRAG-SED × Q5_optimal` (Same-Machine Step-0 + SiliconFlow API Cold)"), ("q5_b5k_cold_api", "`FRAG-SED × Q5_B5k` (Same-Machine Step-0 + SiliconFlow API Cold)")]:
            qd = (eff_diag or {}).get(key_nm, {})
            if "Event2012_M01" in qd and "Event2018_M01" in qd and "Event2012_M07" in qd:
                t1, t2, t3 = float(qd["Event2012_M01"]["e2e_total_sec"]), float(qd["Event2018_M01"]["e2e_total_sec"]), float(qd["Event2012_M07"]["e2e_total_sec"])
                c1, c2, c3 = int(qd["Event2012_M01"]["calls"]), int(qd["Event2018_M01"]["calls"]), int(qd["Event2012_M07"]["calls"])
                lines.append(
                    f"| {lbl} | {_fmt_sec(t1)} | {_fmt_sec(t2)} | {_fmt_sec(t3)} | {t1+t2+t3:.2f}s | {_spd_str(t1+t2+t3)} (pub-ref) | {c1} / {c2} / {c3} |"
                )
        lines.append("")

    # Table 12: Full-37 Post Exposure, Unqueried Propagation & Decision/Parse Error Audit
    exp_diag = _load_json(ROOT / "docs" / "results" / "paper_diagnostics" / "exposure_propagation_error_audit.json")
    if exp_diag and exp_diag.get("systems"):
        lines.extend([
            "## Table 12: Full-37 Post Exposure (`all_shown`), Unqueried Propagation (`ΔMicro-B³`) & Error-Taxonomy Audit (`98,775` Posts)",
            "",
            "| System (`sys_id`) | Shown / Total | Micro Shown % (`EN` / `FR`) | Macro % (`Min–Max`) | Unqueried Net Imp (`Imp / Deg`) | Mean Unq ΔMicro-B³ | Calls (`Sp_acc/cal`, `Mg_ops/cal`) | Parse Err (%) | Net FS Red. (`FS/Call`) | Net FM Red. |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in exp_diag["systems"]:
            lines.append(
                f"| `{r['sys_id']}` | {r['shown_posts_total']:,} / {r['total_posts']:,} | "
                f"{r['shown_micro_pct']:.2f}% ({r['shown_en_micro_pct']:.2f}% / {r['shown_fr_micro_pct']:.2f}%) | "
                f"{r['shown_macro_pct']:.2f}% ({r['shown_min_pct']:.2f}%–{r['shown_max_pct']:.2f}%) | "
                f"{r['unqueried_net_improved_posts']:+,} ({r['unqueried_improved_posts']:,} / {r['unqueried_degraded_posts']:,}) | "
                f"{r['mean_unqueried_delta_micro_b3']:+.2f} | "
                f"{r['total_calls']:,} ({r['split_accepted']}/{r['split_calls']}, {r['merge_ops']}/{r['merge_calls']}) | "
                f"{r['parse_errors']} ({r['parse_error_rate_pct']:.3f}%) | "
                f"{r['net_fs_red']:+,} ({r['fs_per_call']:,}) | {r['net_fm_red']:+,} |"
            )
        lines.append("")

    if r3.get("per_corpus_and_m21") or r3.get("temporal_sensitivity"):
        lines.extend([
            "## Table 13: Journal Statistical Sensitivity (Per-Corpus Effects, `M_21`-Excluded, Moving-Block Bootstrap & Leave-3-Out)",
            "",
        ])
        if r3.get("per_corpus_and_m21"):
            lines.extend([
                "### 13A. Per-Corpus Effect Sizes (`EN HO-16`, `FR HO-11`) & `Event2012 M_21`-Excluded (`Pooled-26 HO`)",
                "",
                "| Scope | Contrast (`A vs B`) | Metric | Mean A | Mean B | Diff | 95% CI | `p` | `r` / `dz` | W/T/L |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in r3["per_corpus_and_m21"]:
                lines.append(
                    f"| `{r['scope']}` | `{r['pair']}` | {r['metric']} | {r['mean_a']:.2f} | {r['mean_b']:.2f} | {r['mean_diff']:+.2f} | "
                    f"`[{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}]` | {_fmt_p(r['wilcoxon_p'])} | {r['rank_biserial_r']:+.3f} / {r['cohen_dz']:+.3f} | {r['win_tie_loss']} |"
                )
            lines.append("")
        if r3.get("temporal_sensitivity"):
            lines.extend([
                "### 13B. Within-Stream Temporal Autocorrelation Checks (`Pooled-27 HO`: MBB `L=2,3` & Leave-3-Contiguous-Days-Out)",
                "",
                "| Contrast (`A vs B`) | Metric | Diff | IID 95% CI | MBB ($L=2$) 95% CI | MBB ($L=3$) 95% CI | Leave-3-Out `min Diff` / `max p` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r in r3["temporal_sensitivity"]:
                lines.append(
                    f"| `{r['pair']}` | {r['metric']} | {r['mean_diff']:+.2f} | "
                    f"`[{r['iid_ci'][0]:+.2f}, {r['iid_ci'][1]:+.2f}]` | "
                    f"`[{r['mbb_L2_ci'][0]:+.2f}, {r['mbb_L2_ci'][1]:+.2f}]` | "
                    f"`[{r['mbb_L3_ci'][0]:+.2f}, {r['mbb_L3_ci'][1]:+.2f}]` | "
                    f"`{r['lwo_min_diff']:+.2f}` / `{_fmt_p(r['lwo_max_p'])}` |"
                )
            lines.append("")

    canon_md = ROOT / "docs" / "PAPER_TABLES_CANONICAL.md"
    canon_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote canonical paper tables: {canon_md}")


if __name__ == "__main__":
    main()
