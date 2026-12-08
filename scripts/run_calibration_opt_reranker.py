"""Threshold calibration inflection sweep & leak-free optimal hyperparameter synergy runner.

Reuses the existing `pair_cache_{event2018,event2012}.jsonl` and Round-1 JSON checkpoints
under `runs/` to:
  - Stage 1 (E1 & E2): Sweep low/full probability thresholds (`0.01..0.70`) for both
    `Default (2 Medoids + 5 IDF KW)` and `Medoids-Only (2 Medoids, w/o KW)`.
  - Leak-Free Selection: Select the best `(summary, match_threshold)` strictly on Dev blocks
    `M_01..M_05` (Pooled-10 Dev) so Held-Out `M_06+` (Pooled-27) remains strictly untouched.
  - Stage 2 (E3): One-factor synergy refinement around the Dev-selected anchor across
    `m_split`, `delta`, `tau_lo`, `k`, and `max_medoids`.
  - Stage 3 (E4 & E5): Synthesize the Dev-optimal combined configuration (`E5_optimal_combined`)
    and verify core component ablations (`w/o Split`, `w/o Merge`, `w/o Cannot-Link`),
    bounded budgets (`B=5k, 10k, 20k`), and zero-token Cross-Day Linking (`M_06+`).
"""

from __future__ import annotations

import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Load canonical ablation helpers cleanly regardless of invocation path
_BASE_SPEC = importlib.util.spec_from_file_location(
    "run_ablation_reranker_base", str(ROOT / "scripts" / "run_ablation_reranker.py")
)
assert _BASE_SPEC is not None and _BASE_SPEC.loader is not None
_BASE = importlib.util.module_from_spec(_BASE_SPEC)
sys.modules[_BASE_SPEC.name] = _BASE
_BASE_SPEC.loader.exec_module(_BASE)

AblationSpec = _BASE.AblationSpec
DATASET_BLOCKS = _BASE.DATASET_BLOCKS
load_all_completed_runs = _BASE.load_all_completed_runs
pool_two_datasets = _BASE.pool_two_datasets
prepare_dataset_context = _BASE.prepare_dataset_context
run_single_ablation = _BASE.run_single_ablation

from frag_sed.baselines import DEV_OBJECTIVES, score_dev_metrics
from frag_sed.cross_day import evaluate_cross_day_stream
from frag_sed.reranker import DEFAULT_RERANKER_MODEL, PairScoreCache, Qwen3RerankerScorer

DEFAULT_THR_LOW = (0.01, 0.03, 0.05, 0.10, 0.15)
DEFAULT_THR_ALL = (0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)

NOKW_THR_SWEEP = (0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.70)
NOKW_THR_ALL = (0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70)


def _thr_tag(thr: float) -> str:
    return f"{thr:.2f}".replace(".", "p")


def default_thr_exp_id(thr: float) -> str:
    if abs(thr - 0.50) < 1e-9:
        return "A1_full_default"
    if thr >= 0.199:
        return f"B5_thr_{_thr_tag(thr)}"
    return f"E1_def_thr_{_thr_tag(thr)}"


def nokw_thr_exp_id(thr: float) -> str:
    if abs(thr - 0.50) < 1e-9:
        return "A8_wo_keywords"
    return f"E2_nokw_thr_{_thr_tag(thr)}"


def build_stage1_specs() -> List[AblationSpec]:
    """Build Stage 1 specs: E1 (default summary low thresholds) + E2 (medoids-only full curve)."""
    specs: List[AblationSpec] = []
    # Ensure A1 & A8 anchors exist if running standalone without prior Round-1 files
    specs.append(
        AblationSpec(
            exp_id="A1_full_default",
            group="A_component",
            subtable="E1_def_threshold",
            label="Default (2M+5KW) thr=0.50",
        )
    )
    specs.append(
        AblationSpec(
            exp_id="A8_wo_keywords",
            group="A_component",
            subtable="E2_nokw_threshold",
            label="Medoids-Only (2M,0KW) thr=0.50",
            max_keywords=0,
        )
    )
    for thr in DEFAULT_THR_LOW:
        specs.append(
            AblationSpec(
                exp_id=default_thr_exp_id(thr),
                group="E_calibration",
                subtable="E1_def_threshold",
                label=f"Default (2M+5KW) thr={thr:.2f}",
                match_threshold=thr,
            )
        )
    for thr in NOKW_THR_SWEEP:
        specs.append(
            AblationSpec(
                exp_id=nokw_thr_exp_id(thr),
                group="E_calibration",
                subtable="E2_nokw_threshold",
                label=f"Medoids-Only (2M,0KW) thr={thr:.2f}",
                max_keywords=0,
                match_threshold=thr,
            )
        )
    return specs


def pool_dev_blocks(
    summ_en: Optional[Dict[str, Any]],
    summ_fr: Optional[Dict[str, Any]],
    dev_objective: str = "ami_nmi_ari",
) -> Dict[str, Any]:
    """Compute macro-averaged metrics strictly on Dev blocks `M_01..M_05` (Pooled-10 Dev)."""
    if dev_objective not in DEV_OBJECTIVES:
        raise ValueError(f"Unsupported dev_objective={dev_objective!r}; expected one of {DEV_OBJECTIVES}")
    recs: List[Dict[str, Any]] = []
    for s in (summ_en, summ_fr):
        if s is None:
            continue
        for bname, rec in s["per_block"].items():
            bid = int(bname.split("_")[1])
            if bid <= 5:
                recs.append(rec)
    n = max(1, len(recs))
    ari = sum(r["audit"]["ari"] * 100.0 for r in recs) / n
    nmi = sum(r["audit"]["nmi"] * 100.0 for r in recs) / n
    ami = sum(r["audit"]["ami"] * 100.0 for r in recs) / n
    mic = sum(r["audit"]["bcubed_full"]["micro_b3_f1"] * 100.0 for r in recs) / n
    mac = sum(r["audit"]["bcubed_full"]["macro_b3_f1"] * 100.0 for r in recs) / n
    composite = score_dev_metrics(
        {"ari": ari, "nmi": nmi, "ami": ami, "micro_b3": mic, "macro_b3": mac},
        dev_objective=dev_objective,
    )
    return {
        "blocks": len(recs),
        "ari": round(ari, 2),
        "nmi": round(nmi, 2),
        "ami": round(ami, 2),
        "micro_b3": round(mic, 2),
        "macro_b3": round(mac, 2),
        "dev_objective": dev_objective,
        "dev_score": round(composite, 3),
    }


def select_best_on_dev(
    candidate_ids: Sequence[str],
    all_results: Dict[str, Dict[str, Dict[str, Any]]],
    dev_objective: str = "ami_nmi_ari",
) -> Tuple[str, Dict[str, Any]]:
    """Select the winning `exp_id` strictly by Pooled-10 Dev composite score (zero M_06+ peeking)."""
    ranked: List[Tuple[float, str, Dict[str, Any]]] = []
    for eid in candidate_ids:
        ds_map = all_results.get(eid)
        if not ds_map:
            continue
        dev_m = pool_dev_blocks(
            ds_map.get("Event2012"),
            ds_map.get("Event2018"),
            dev_objective=dev_objective,
        )
        ranked.append((float(dev_m["dev_score"]), eid, dev_m))
    if not ranked:
        raise RuntimeError(f"No completed runs found among candidates: {candidate_ids}")
    ranked.sort(key=lambda x: (-x[0], x[1]))
    _, best_id, best_dev = ranked[0]
    return best_id, best_dev


def build_stage2_synergy_specs(anchor_spec_dict: Dict[str, Any]) -> Tuple[List[AblationSpec], Dict[str, List[Tuple[Any, str]]]]:
    """Build one-factor-at-a-time synergy sweeps around the Dev-selected Stage-1 anchor."""
    base_kw = int(anchor_spec_dict.get("max_keywords", 0))
    base_med = int(anchor_spec_dict.get("max_medoids", 2))
    base_thr = float(anchor_spec_dict.get("match_threshold", 0.20))
    base_ms = int(anchor_spec_dict.get("m_split", 8))
    base_delta = float(anchor_spec_dict.get("delta", 0.12))
    base_tau = float(anchor_spec_dict.get("tau_lo", 0.50))
    base_k = int(anchor_spec_dict.get("k", 4))
    sum_tag = "nokw" if base_kw == 0 else "def"
    prefix = f"E3_{sum_tag}_t{_thr_tag(base_thr)}"

    specs: List[AblationSpec] = []
    factor_map: Dict[str, List[Tuple[Any, str]]] = {
        "m_split": [],
        "delta": [],
        "tau_lo": [],
        "k": [],
        "max_medoids": [],
    }

    for ms in (4, 8, 16, 32):
        if ms == base_ms:
            factor_map["m_split"].append((ms, "__ANCHOR__"))
            continue
        eid = f"{prefix}_ms{ms}"
        factor_map["m_split"].append((ms, eid))
        specs.append(
            AblationSpec(
                exp_id=eid,
                group="E_calibration",
                subtable="E3_m_split",
                label=f"Anchor + m_split={ms}",
                max_keywords=base_kw,
                max_medoids=base_med,
                match_threshold=base_thr,
                m_split=ms,
            )
        )

    for d in (0.06, 0.12, 0.18, 0.24):
        if abs(d - base_delta) < 1e-9:
            factor_map["delta"].append((d, "__ANCHOR__"))
            continue
        eid = f"{prefix}_d{_thr_tag(d)}"
        factor_map["delta"].append((d, eid))
        specs.append(
            AblationSpec(
                exp_id=eid,
                group="E_calibration",
                subtable="E3_delta",
                label=f"Anchor + delta={d:.2f}",
                max_keywords=base_kw,
                max_medoids=base_med,
                match_threshold=base_thr,
                delta=d,
            )
        )

    for tau in (0.40, 0.45, 0.50, 0.55):
        if abs(tau - base_tau) < 1e-9:
            factor_map["tau_lo"].append((tau, "__ANCHOR__"))
            continue
        eid = f"{prefix}_tau{_thr_tag(tau)}"
        factor_map["tau_lo"].append((tau, eid))
        specs.append(
            AblationSpec(
                exp_id=eid,
                group="E_calibration",
                subtable="E3_tau_lo",
                label=f"Anchor + tau_lo={tau:.2f}",
                max_keywords=base_kw,
                max_medoids=base_med,
                match_threshold=base_thr,
                tau_lo=tau,
            )
        )

    for kv in (2, 4, 6):
        if kv == base_k:
            factor_map["k"].append((kv, "__ANCHOR__"))
            continue
        eid = f"{prefix}_k{kv}"
        factor_map["k"].append((kv, eid))
        specs.append(
            AblationSpec(
                exp_id=eid,
                group="E_calibration",
                subtable="E3_k",
                label=f"Anchor + k={kv}",
                max_keywords=base_kw,
                max_medoids=base_med,
                match_threshold=base_thr,
                k=kv,
            )
        )

    for mm in (1, 2, 3, 4):
        if mm == base_med:
            factor_map["max_medoids"].append((mm, "__ANCHOR__"))
            continue
        eid = f"{prefix}_med{mm}"
        factor_map["max_medoids"].append((mm, eid))
        specs.append(
            AblationSpec(
                exp_id=eid,
                group="E_calibration",
                subtable="E3_max_medoids",
                label=f"Anchor + max_medoids={mm}",
                max_keywords=base_kw,
                max_medoids=mm,
                match_threshold=base_thr,
            )
        )

    return specs, factor_map


def build_nokw_medoid_specs(nokw_thr: float) -> Tuple[List[AblationSpec], List[Tuple[int, str]]]:
    """Dedicated pure-medoids (`max_keywords=0`) medoid-count sweep `{1, 2*, 3, 4}`."""
    prefix = f"E3_nokw_t{_thr_tag(nokw_thr)}"
    specs: List[AblationSpec] = []
    med_map: List[Tuple[int, str]] = []
    anchor_id = nokw_thr_exp_id(nokw_thr)
    for mm in (1, 2, 3, 4):
        if mm == 2:
            med_map.append((2, anchor_id))
            continue
        eid = f"{prefix}_med{mm}"
        med_map.append((mm, eid))
        specs.append(
            AblationSpec(
                exp_id=eid,
                group="E_calibration",
                subtable="E2b_nokw_medoids",
                label=f"Medoids-Only (0KW, thr={nokw_thr:.2f}) max_medoids={mm}",
                max_keywords=0,
                max_medoids=mm,
                match_threshold=nokw_thr,
            )
        )
    return specs, med_map


def build_stage3_optimal_specs(
    opt_params: Dict[str, Any],
) -> List[AblationSpec]:
    """Build Stage 3 specs: E5_optimal_combined + component re-check + budget frontier."""
    kw = int(opt_params["max_keywords"])
    med = int(opt_params["max_medoids"])
    thr = float(opt_params["match_threshold"])
    ms = int(opt_params["m_split"])
    delta = float(opt_params["delta"])
    tau = float(opt_params["tau_lo"])
    kv = int(opt_params["k"])
    desc = f"med={med},kw={kw},thr={thr:.2f},ms={ms},d={delta:.2f},tau={tau:.2f},k={kv}"

    return [
        AblationSpec(
            exp_id="E5_optimal_combined",
            group="E_calibration",
            subtable="E5_optimal",
            label=f"Optimal Combined ({desc})",
            max_keywords=kw,
            max_medoids=med,
            match_threshold=thr,
            m_split=ms,
            delta=delta,
            tau_lo=tau,
            k=kv,
        ),
        AblationSpec(
            exp_id="E4_opt_wo_split",
            group="E_calibration",
            subtable="E4_opt_components",
            label="Optimal w/o Step 1 Split",
            max_keywords=kw,
            max_medoids=med,
            match_threshold=thr,
            m_split=ms,
            delta=delta,
            tau_lo=tau,
            k=kv,
            enable_split=False,
        ),
        AblationSpec(
            exp_id="E4_opt_wo_merge",
            group="E_calibration",
            subtable="E4_opt_components",
            label="Optimal w/o Step 2 Merge",
            max_keywords=kw,
            max_medoids=med,
            match_threshold=thr,
            m_split=ms,
            delta=delta,
            tau_lo=tau,
            k=kv,
            enable_merge=False,
        ),
        AblationSpec(
            exp_id="E4_opt_wo_cannot_link",
            group="E_calibration",
            subtable="E4_opt_components",
            label="Optimal w/o Cannot-Link",
            max_keywords=kw,
            max_medoids=med,
            match_threshold=thr,
            m_split=ms,
            delta=delta,
            tau_lo=tau,
            k=kv,
            use_cannot_link=False,
        ),
        AblationSpec(
            exp_id="E4_opt_B5000",
            group="E_calibration",
            subtable="E4_opt_budgets",
            label="Optimal B=5,000 (sr=0.20)",
            total_budget=5000,
            split_ratio=0.20,
            max_keywords=kw,
            max_medoids=med,
            match_threshold=thr,
            m_split=ms,
            delta=delta,
            tau_lo=tau,
            k=kv,
        ),
        AblationSpec(
            exp_id="E4_opt_B10000",
            group="E_calibration",
            subtable="E4_opt_budgets",
            label="Optimal B=10,000 (sr=0.20)",
            total_budget=10000,
            split_ratio=0.20,
            max_keywords=kw,
            max_medoids=med,
            match_threshold=thr,
            m_split=ms,
            delta=delta,
            tau_lo=tau,
            k=kv,
        ),
        AblationSpec(
            exp_id="E4_opt_B20000",
            group="E_calibration",
            subtable="E4_opt_budgets",
            label="Optimal B=20,000 (sr=0.20)",
            total_budget=20000,
            split_ratio=0.20,
            max_keywords=kw,
            max_medoids=med,
            match_threshold=thr,
            m_split=ms,
            delta=delta,
            tau_lo=tau,
            k=kv,
        ),
        AblationSpec(
            exp_id="E4_opt_B20000_sr10",
            group="E_calibration",
            subtable="E4_opt_budgets",
            label="Optimal B=20,000 (sr=0.10)",
            total_budget=20000,
            split_ratio=0.10,
            max_keywords=kw,
            max_medoids=med,
            match_threshold=thr,
            m_split=ms,
            delta=delta,
            tau_lo=tau,
            k=kv,
        ),
    ]


def run_optimal_cross_day(
    preloaded_ctx: Dict[str, Dict[str, Any]],
    runs_dir: Path,
    out_dir: Path,
    opt_exp_id: str = "E5_optimal_combined",
) -> Dict[str, Any]:
    """Run zero-token Cross-Day Longitudinal Linking (`M_06+`) for the optimal partition."""
    report: Dict[str, Any] = {}
    for dname, blks in DATASET_BLOCKS.items():
        if dname not in preloaded_ctx:
            continue
        ctx = preloaded_ctx[dname]
        opt_json_p = runs_dir / f"{opt_exp_id}_{dname.lower()}.json"
        opt_npz_p = runs_dir / f"{opt_exp_id}_{dname.lower()}_labels.npz"
        if not opt_json_p.exists() or not opt_npz_p.exists():
            continue
        opt_json = json.loads(opt_json_p.read_text(encoding="utf-8"))
        opt_npz = np.load(opt_npz_p)
        opt_stream = [(bid, ctx["ds"][bid], ctx["emb"][bid], opt_npz[f"M_{bid:02d}"]) for bid in blks]
        cl_map = {
            bid: [tuple(p) for p in opt_json["per_block"][f"M_{bid:02d}"].get("cannot_pairs", [])]
            for bid in blks
        }
        rows: List[Dict[str, Any]] = []
        for mode, tau_p in (
            ("no_link", 0.85),
            ("proto_only", 0.80),
            ("proto_only", 0.85),
            ("proto_only", 0.90),
            ("proto_attr_only", 0.85),
            ("oracle_band", 0.85),
        ):
            res = evaluate_cross_day_stream(
                opt_stream,
                mode=mode,
                eval_start_block=6,
                tau_proto=tau_p,
                block_cannot_links=cl_map,
            )
            rows.append({"source": opt_exp_id, **res})
        report[dname] = rows

    out_path = out_dir / "E5_optimal_cross_day_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def generate_calibration_report(
    all_results: Dict[str, Dict[str, Dict[str, Any]]],
    stage1_winner_id: str,
    stage1_winner_dev: Dict[str, Any],
    factor_map: Dict[str, List[Tuple[Any, str]]],
    opt_params: Dict[str, Any],
    out_dir: Path,
    opt_cross_day: Optional[Dict[str, Any]] = None,
    def_winner_id: Optional[str] = None,
    nokw_winner_id: Optional[str] = None,
    nokw_med_map: Optional[List[Tuple[int, str]]] = None,
) -> Tuple[Path, Path]:
    """Generate dedicated Markdown + CSV calibration and optimal-hyperparameter report."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(eid: str) -> str:
        return stage1_winner_id if eid == "__ANCHOR__" else eid

    e1_ids = [default_thr_exp_id(t) for t in DEFAULT_THR_ALL]
    e2_ids = [nokw_thr_exp_id(t) for t in NOKW_THR_ALL]

    sections: List[Tuple[str, List[str]]] = [
        ("1. Default Summary (2 Medoids + 5 IDF KW) Full Threshold Curve (0.01..0.80)", e1_ids),
        ("2. Medoids-Only Summary (2 Medoids, w/o KW) Full Threshold Curve (0.01..0.70)", e2_ids),
    ]
    if nokw_med_map:
        sections.append(
            (
                f"2b. Pure Medoids-Only (`max_keywords=0`) Medoid-Count Verification (`1, 2, 3, 4` around `{nokw_winner_id}`)",
                [eid for _, eid in nokw_med_map],
            )
        )
    for fname, pairs in factor_map.items():
        sections.append(
            (f"3.{fname}: Synergy Sweep around Dev Anchor (`{stage1_winner_id}`)", [_resolve(e) for _, e in pairs])
        )
    summary_ids = ["A0_step0_2dse", "A1_full_default", "A8_wo_keywords"]
    for extra in (def_winner_id, nokw_winner_id, stage1_winner_id):
        if extra and extra not in summary_ids:
            summary_ids.append(extra)
    summary_ids.extend(
        [
            "E5_optimal_combined",
            "E4_opt_wo_split",
            "E4_opt_wo_merge",
            "E4_opt_wo_cannot_link",
            "E4_opt_B5000",
            "E4_opt_B10000",
            "E4_opt_B20000",
            "E4_opt_B20000_sr10",
        ]
    )
    sections.append(
        (
            "4. Head-to-Head Summary: Default vs Pure Medoids-Only vs Optimal Combined & Component/Budget Check",
            summary_ids,
        )
    )

    md: List[str] = [
        f"# FRAG-SED x `{DEFAULT_RERANKER_MODEL}` Threshold Calibration & Optimal Hyperparameter Report",
        "",
        f"- **Dev-10 Best Default Summary (`2M+5KW`)**: `{def_winner_id}`",
        f"- **Dev-10 Best Pure Medoids-Only (`2M,0KW`)**: `{nokw_winner_id}`",
        f"- **Leak-Free Dev-10 Stage-1 Overall Winner (`M_01..M_05`)**: `{stage1_winner_id}` "
        f"(Dev-10 composite=`{stage1_winner_dev['dev_score']:.3f}`, "
        f"ARI/AMI/MicB3/MacB3=`{stage1_winner_dev['ari']:.2f}/{stage1_winner_dev['ami']:.2f}/"
        f"{stage1_winner_dev['micro_b3']:.2f}/{stage1_winner_dev['macro_b3']:.2f}`)",
        f"- **Dev-10 Selected Optimal Combined Hyperparameters (`E5_optimal_combined`)**: `{opt_params}`",
        "",
    ]

    header = (
        "| Exp ID | Setting | Dev-10 (Score / ARI / AMI) | EN2012 Full (ARI/AMI/MicB3) | "
        "FR2018 Full (ARI/AMI/MicB3) | Pooled-27 HO (ARI/NMI/AMI/MicB3/MacB3) | "
        "Pooled-37 Full (ARI/AMI/MicB3) | Calls (Sp/Mg) | Tokens |"
    )
    sep = "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"

    csv_rows: List[Dict[str, Any]] = []
    seen_csv = set()

    for title, exp_ids in sections:
        present = []
        for eid in exp_ids:
            if eid in all_results and eid not in present:
                present.append(eid)
        if not present:
            continue
        md.append(f"## {title}")
        md.append("")
        md.append(header)
        md.append(sep)
        for eid in present:
            ds_map = all_results[eid]
            en = ds_map.get("Event2012")
            fr = ds_map.get("Event2018")
            ref = en or fr
            assert ref is not None
            dev10 = pool_dev_blocks(en, fr)
            p27 = pool_two_datasets(en, fr, held_out_only=True)
            p37 = pool_two_datasets(en, fr, held_out_only=False)
            en_s = f"{en['mean_full']['ari']:.2f}/{en['mean_full']['ami']:.2f}/{en['mean_full']['micro_b3']:.2f}" if en else "-"
            fr_s = f"{fr['mean_full']['ari']:.2f}/{fr['mean_full']['ami']:.2f}/{fr['mean_full']['micro_b3']:.2f}" if fr else "-"
            sp_c = (en["split_calls"] if en else 0) + (fr["split_calls"] if fr else 0)
            mg_c = (en["merge_calls"] if en else 0) + (fr["merge_calls"] if fr else 0)
            md.append(
                f"| `{eid}` | {ref['label']} | {dev10['dev_score']:.2f} / {dev10['ari']:.2f} / {dev10['ami']:.2f} | "
                f"{en_s} | {fr_s} | "
                f"{p27['ari']:.2f}/{p27['nmi']:.2f}/{p27['ami']:.2f}/{p27['micro_b3']:.2f}/{p27['macro_b3']:.2f} | "
                f"{p37['ari']:.2f}/{p37['ami']:.2f}/{p37['micro_b3']:.2f} | "
                f"{p37['total_calls']} ({sp_c}/{mg_c}) | {p37['total_tokens']:,} |"
            )
            if eid not in seen_csv:
                seen_csv.add(eid)
                csv_rows.append(
                    {
                        "exp_id": eid,
                        "label": ref["label"],
                        "dev10_score": dev10["dev_score"],
                        "dev10_ari": dev10["ari"],
                        "dev10_ami": dev10["ami"],
                        "dev10_micro_b3": dev10["micro_b3"],
                        "dev10_macro_b3": dev10["macro_b3"],
                        "en2012_full_ari": en["mean_full"]["ari"] if en else "",
                        "en2012_full_ami": en["mean_full"]["ami"] if en else "",
                        "en2012_full_micro_b3": en["mean_full"]["micro_b3"] if en else "",
                        "fr2018_full_ari": fr["mean_full"]["ari"] if fr else "",
                        "fr2018_full_ami": fr["mean_full"]["ami"] if fr else "",
                        "fr2018_full_micro_b3": fr["mean_full"]["micro_b3"] if fr else "",
                        "pooled27_ari": p27["ari"],
                        "pooled27_nmi": p27["nmi"],
                        "pooled27_ami": p27["ami"],
                        "pooled27_micro_b3": p27["micro_b3"],
                        "pooled27_macro_b3": p27["macro_b3"],
                        "pooled37_ari": p37["ari"],
                        "pooled37_nmi": p37["nmi"],
                        "pooled37_ami": p37["ami"],
                        "pooled37_micro_b3": p37["micro_b3"],
                        "pooled37_macro_b3": p37["macro_b3"],
                        "total_calls": p37["total_calls"],
                        "split_calls": sp_c,
                        "merge_calls": mg_c,
                        "total_tokens": p37["total_tokens"],
                    }
                )
        md.append("")

    if opt_cross_day:
        md.append("## 5. Zero-Token Cross-Day Longitudinal Linking for Optimal Config (`M_06+`)")
        md.append("")
        md.append("| Dataset | Source | Linking Mode | tau_proto | G-ARI | G-AMI | G-Micro-B3 | G-Macro-B3 | G-Tail-B3 | Pred Events |")
        md.append("| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for dname, rows in opt_cross_day.items():
            for r in rows:
                md.append(
                    f"| `{dname}` | `{r['source']}` | `{r['mode']}` | {r['tau_proto']:.2f} | "
                    f"{r['g_ari']:.2f} | {r['g_ami']:.2f} | {r['g_mic_b3']:.2f} | "
                    f"{r['g_mac_b3']:.2f} | {r['g_tail_b3']:.2f} | {r['n_pred_events']} |"
                )
        md.append("")

    md_path = out_dir / "calibration_optimal_summary.md"
    md_path.write_text("\n".join(md), encoding="utf-8")

    csv_path = out_dir / "calibration_optimal_summary.csv"
    if csv_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    meta_path = out_dir / "calibration_optimal_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "stage1_winner_id": stage1_winner_id,
                "stage1_winner_dev": stage1_winner_dev,
                "optimal_params": opt_params,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return md_path, csv_path


def run_calibration_pipeline(
    preloaded_ctx: Dict[str, Dict[str, Any]],
    datasets: Sequence[str],
    scorer: Any,
    pair_caches: Dict[str, PairScoreCache],
    runs_dir: Path,
    out_dir: Path,
    *,
    model_id: str = DEFAULT_RERANKER_MODEL,
    batch_size: int = 16,
    max_length: int = 2048,
    dev_objective: str = "ami_nmi_ari",
    force_rerun: bool = False,
    sync_cb: Optional[Any] = None,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Run Stages 1 -> 2 -> 3 end-to-end with automatic Dev-10 selection & Drive sync."""
    def _exec(spec_list: Sequence[AblationSpec], save_npz_ids: Sequence[str] = ()) -> None:
        npz_set = set(save_npz_ids)
        for idx, sp in enumerate(spec_list, start=1):
            print(f"\n--- ({idx}/{len(spec_list)}) {sp.exp_id}: {sp.label} ---", flush=True)
            for dname in datasets:
                res = run_single_ablation(
                    sp,
                    dname,
                    preloaded_ctx[dname],
                    DATASET_BLOCKS[dname],
                    scorer,
                    pair_caches[dname],
                    runs_dir,
                    model_id=model_id,
                    batch_size=batch_size,
                    max_length=max_length,
                    save_labels_npz=(sp.exp_id in npz_set),
                    force_rerun=force_rerun,
                )
                if sync_cb is not None and res.get("pair_cache_misses", 0) > 0:
                    sync_cb(dname)

    # Stage 1: Full threshold inflection sweeps for both summary styles
    print("=== Stage 1: Full Threshold Curves (Default & Medoids-Only) ===")
    stage1_specs = build_stage1_specs()
    _exec(stage1_specs)

    all_done = load_all_completed_runs(runs_dir)
    def_candidates = [default_thr_exp_id(t) for t in DEFAULT_THR_ALL]
    nokw_candidates = [nokw_thr_exp_id(t) for t in NOKW_THR_ALL]
    def_winner_id, def_winner_dev = select_best_on_dev(def_candidates, all_done, dev_objective=dev_objective)
    nokw_winner_id, nokw_winner_dev = select_best_on_dev(nokw_candidates, all_done, dev_objective=dev_objective)
    winner_id, winner_dev = select_best_on_dev(
        def_candidates + nokw_candidates, all_done, dev_objective=dev_objective
    )

    nokw_ref = all_done[nokw_winner_id].get("Event2012") or all_done[nokw_winner_id].get("Event2018")
    assert nokw_ref is not None
    nokw_best_thr = float(nokw_ref["spec"].get("match_threshold", 0.20))

    winner_ref = all_done[winner_id].get("Event2012") or all_done[winner_id].get("Event2018")
    assert winner_ref is not None
    anchor_spec_dict = winner_ref["spec"]
    print(f"\n>>> [Dev-10 Best Default (2M+5KW)]     {def_winner_id} | Dev10={def_winner_dev}")
    print(f">>> [Dev-10 Best Pure Medoids (2M,0KW)] {nokw_winner_id} | Dev10={nokw_winner_dev}")
    print(f">>> [Dev-10 Stage-1 Overall Winner]     {winner_id} | Dev10={winner_dev}")

    # Stage 2a: Dedicated Pure Medoids-Only Medoid-Count Sweep (1, 2*, 3, 4)
    print(f"\n=== Stage 2a: Pure Medoids-Only Medoid-Count Verification (thr={nokw_best_thr:.2f}) ===")
    nokw_med_specs, nokw_med_map = build_nokw_medoid_specs(nokw_best_thr)
    _exec(nokw_med_specs)

    # Stage 2b: One-factor synergy sweep around Dev-selected Stage-1 overall anchor
    # (automatically skips any spec already completed in Stage 2a via checkpoint resume)
    print("\n=== Stage 2b: One-Factor Synergy Refinement around Dev-10 Overall Anchor ===")
    stage2_specs, factor_map = build_stage2_synergy_specs(anchor_spec_dict)
    _exec(stage2_specs)

    all_done = load_all_completed_runs(runs_dir)
    opt_params: Dict[str, Any] = {
        "max_keywords": int(anchor_spec_dict.get("max_keywords", 0)),
        "max_medoids": int(anchor_spec_dict.get("max_medoids", 2)),
        "match_threshold": float(anchor_spec_dict.get("match_threshold", 0.20)),
        "m_split": int(anchor_spec_dict.get("m_split", 8)),
        "delta": float(anchor_spec_dict.get("delta", 0.12)),
        "tau_lo": float(anchor_spec_dict.get("tau_lo", 0.50)),
        "k": int(anchor_spec_dict.get("k", 4)),
    }
    for fname, pairs in factor_map.items():
        cands = [winner_id if e == "__ANCHOR__" else e for _, e in pairs]
        best_eid, best_dm = select_best_on_dev(cands, all_done, dev_objective=dev_objective)
        best_val = next(val for val, e in pairs if (winner_id if e == "__ANCHOR__" else e) == best_eid)
        opt_params[fname] = best_val
        print(f"  [Dev-10 Factor Best] {fname:11s} -> {best_val} (from {best_eid}, dev_score={best_dm['dev_score']:.3f})")

    # Stage 3: Optimal Combined Config + Component Re-check + Budget Frontier + Cross-Day
    print(f"\n=== Stage 3: Optimal Combined Verification ({opt_params}) ===")
    stage3_specs = build_stage3_optimal_specs(opt_params)
    _exec(stage3_specs, save_npz_ids=("E5_optimal_combined",))

    all_done = load_all_completed_runs(runs_dir)
    opt_cd = run_optimal_cross_day(preloaded_ctx, runs_dir, out_dir, opt_exp_id="E5_optimal_combined")
    md_path, csv_path = generate_calibration_report(
        all_done,
        winner_id,
        winner_dev,
        factor_map,
        opt_params,
        out_dir,
        opt_cross_day=opt_cd,
        def_winner_id=def_winner_id,
        nokw_winner_id=nokw_winner_id,
        nokw_med_map=nokw_med_map,
    )
    return md_path, csv_path, opt_params


def main() -> None:
    parser = argparse.ArgumentParser(description="Threshold calibration & optimal hyperparameter search.")
    parser.add_argument("--datasets", type=str, default="Event2018,Event2012")
    parser.add_argument("--model", type=str, default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--dev-objective", type=str, default="ami_nmi_ari", choices=DEV_OBJECTIVES)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "ablation_qwen3_reranker_0p6b"))
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    s1 = build_stage1_specs()
    print(f"=== Stage 1 Planned Specs: {len(s1)} (E1 Default Low-Thr + E2 Medoids-Only Full Curve) ===")
    for i, sp in enumerate(s1, start=1):
        print(f"  {i:2d}. {sp.exp_id:22s} | {sp.label}")
    print("Stage 2 (+13 synergy specs around Dev-10 winner) & Stage 3 (+8 optimal combined/component/budget specs + Cross-Day)")
    if args.dry_run:
        return

    out_dir = Path(args.out_dir)
    runs_dir = out_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    preloaded_ctx = {dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname]) for dname in datasets}
    scorer = Qwen3RerankerScorer(model_id=args.model)
    pair_caches = {dname: PairScoreCache(out_dir / f"pair_cache_{dname.lower()}.jsonl") for dname in datasets}

    md_path, csv_path, opt_params = run_calibration_pipeline(
        preloaded_ctx,
        datasets,
        scorer,
        pair_caches,
        runs_dir,
        out_dir,
        model_id=args.model,
        batch_size=args.batch_size,
        max_length=args.max_length,
        dev_objective=args.dev_objective,
        force_rerun=args.force_rerun,
    )
    print(f"\nOptimal params: {opt_params}\nMarkdown: {md_path}\nCSV: {csv_path}")


if __name__ == "__main__":
    main()
