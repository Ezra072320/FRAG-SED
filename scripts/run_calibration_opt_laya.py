"""Multi-stage leak-free hyperparameter search & calibration runner for FRAG-SED x Laya.

Reuses `frag_sed/laya_client.py` (`LayaScorer`, `LayaDecisionClient`), threshold-independent
`PairScoreCache`, and evaluation helpers from `scripts/run_ablation_reranker.py` and
`scripts/run_calibration_opt_reranker.py`:
  - Stage 0 (Dev-10 only, `M_01..M_05`): Screens 10 formulation candidates across
    `(question_mode, prompt_style, state_style, max_keywords)` x calibrated threshold
    grids, saving checkpoints in `runs/dev_stage0/` to prevent Full-37 collisions.
  - Stage 1 (Full-37): Runs anchors (`L0_step0_2dse`, `L1_base_choice_t0p50`,
    `L1_base_noul_t0p50`) + full threshold curves for the Top-2 diverse formulations
    selected strictly on Dev-10.
  - Stage 2 (Full-37): One-factor-at-a-time synergy refinement around the Dev-10 Stage-1
    winner across `max_medoids`, `max_keywords`, `tau_lo`, `m_split`, `delta`, `k`,
    `use_rotation`, and split/merge threshold hysteresis (`split_threshold`, `w/o Split`).
  - Stage 3 (Full-37): Evaluates `L5_optimal_unified` and `L5_optimal_hysteresis`,
    picks the Dev-10 winner (`best_opt_id`), runs component ablations & bounded budget
    frontier (`B=5k, 10k, 20k`), executes zero-token Cross-Day Linking (`M_06+`), and
    generates Markdown/CSV/meta reports including a Global Top-10 Full-37 Leaderboard.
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
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_script_module(module_name: str, file_name: str) -> Any:
    path = ROOT / "scripts" / file_name
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


_ABL = _load_script_module("run_ablation_reranker_laya_base", "run_ablation_reranker.py")
_CAL = _load_script_module("run_calibration_opt_reranker_laya_base", "run_calibration_opt_reranker.py")

DATASET_BLOCKS: Dict[str, List[int]] = _ABL.DATASET_BLOCKS
_prob_quantiles = _ABL._prob_quantiles
aggregate_per_block = _ABL.aggregate_per_block
load_all_completed_runs = _ABL.load_all_completed_runs
pool_two_datasets = _ABL.pool_two_datasets
prepare_dataset_context = _ABL.prepare_dataset_context

pool_dev_blocks = _CAL.pool_dev_blocks
select_best_on_dev = _CAL.select_best_on_dev

from frag_sed.algorithm import run_frag_sed
from frag_sed.anonymizer import AnonymizationAuditStore
from frag_sed.baselines import DEV_OBJECTIVES
from frag_sed.cross_day import evaluate_cross_day_stream
from frag_sed.laya_client import DEFAULT_LAYA_MODEL, LayaDecisionClient, LayaScorer
from frag_sed.metrics import full_partition_audit
from frag_sed.reranker import PairScoreCache, make_frag_anonymized_prompt_builder

DEV_BLOCKS: Dict[str, List[int]] = {
    "Event2018": [1, 2, 3, 4, 5],
    "Event2012": [1, 2, 3, 4, 5],
}

BINARY_THR_GRID: Tuple[float, ...] = (0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95)
MULTI_THR_GRID: Tuple[float, ...] = (0.15, 0.25, 0.35, 0.45, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90)


def thr_grid_for_mode(question_mode: str) -> Tuple[float, ...]:
    """Return the calibration threshold grid suited to binary vs 3-way/ordinal modes."""
    if question_mode in ("choice3", "score"):
        return MULTI_THR_GRID
    return BINARY_THR_GRID


def _thr_tag(val: float) -> str:
    return f"{float(val):.2f}".replace(".", "p")


@dataclass(frozen=True)
class LayaAblationSpec:
    exp_id: str
    group: str
    subtable: str
    label: str
    question_mode: str = "noul"
    prompt_style: str = "event"
    state_style: str = "raw"
    use_rotation: bool = True
    match_threshold: float = 0.50
    split_threshold: Optional[float] = None
    total_budget: Optional[int] = None
    split_ratio: float = 0.20
    k: int = 4
    tau_lo: Optional[float] = 0.50
    m_split: int = 8
    delta: float = 0.12
    enable_split: bool = True
    enable_merge: bool = True
    use_cannot_link: bool = True
    merge_order: str = "utility"
    split_order: str = "suspicion"
    order_seed: int = 42
    max_medoids: int = 2
    max_keywords: int = 5
    use_idf_keywords: bool = True
    anon_mode: Optional[str] = None


@dataclass(frozen=True)
class FormulationDef:
    form_id: str
    label: str
    question_mode: str
    prompt_style: str
    state_style: str
    max_keywords: int
    max_medoids: int = 2
    use_rotation: bool = True


STAGE0_FORMULATIONS: Tuple[FormulationDef, ...] = (
    FormulationDef("F01_noul_def_raw_ev", "noul | event | raw | 2M+5KW", "noul", "event", "raw", 5, 2, True),
    FormulationDef("F02_noul_nokw_cln_ev", "noul | event | clean | 2M+0KW", "noul", "event", "clean", 0, 2, True),
    FormulationDef(
        "F03_noulplain_nokw_cln_con",
        "noul_plain | concise | clean | 2M+0KW",
        "noul_plain",
        "concise",
        "clean",
        0,
        2,
        True,
    ),
    FormulationDef("F04_choice_def_raw_ev", "choice | event | raw | 2M+5KW", "choice", "event", "raw", 5, 2, True),
    FormulationDef("F05_choice_nokw_cln_ev", "choice | event | clean | 2M+0KW", "choice", "event", "clean", 0, 2, True),
    FormulationDef("F06_choice3_nokw_cln_ev", "choice3 | event | clean | 2M+0KW", "choice3", "event", "clean", 0, 2, True),
    FormulationDef("F07_choice3_def_cln_ev", "choice3 | event | clean | 2M+5KW", "choice3", "event", "clean", 5, 2, True),
    FormulationDef("F08_score_nokw_cln_ev", "score | event | clean | 2M+0KW", "score", "event", "clean", 0, 2, False),
    FormulationDef(
        "F09_noul_nokw_plain_con",
        "noul | concise | plain_text | 2M+0KW",
        "noul",
        "concise",
        "plain_text",
        0,
        2,
        True,
    ),
    FormulationDef(
        "F10_choice_nokw_cln_con",
        "choice | concise | clean | 2M+0KW",
        "choice",
        "concise",
        "clean",
        0,
        2,
        True,
    ),
)


def build_stage0_specs() -> List[LayaAblationSpec]:
    """Build Stage-0 Dev-10 screening matrix across all 10 formulations and threshold grids."""
    specs: List[LayaAblationSpec] = []
    for fdef in STAGE0_FORMULATIONS:
        for thr in thr_grid_for_mode(fdef.question_mode):
            specs.append(
                LayaAblationSpec(
                    exp_id=f"{fdef.form_id}_t{_thr_tag(thr)}",
                    group="L0_dev_screen",
                    subtable=fdef.form_id,
                    label=f"{fdef.label} thr={thr:.2f}",
                    question_mode=fdef.question_mode,
                    prompt_style=fdef.prompt_style,
                    state_style=fdef.state_style,
                    use_rotation=fdef.use_rotation,
                    match_threshold=thr,
                    max_medoids=fdef.max_medoids,
                    max_keywords=fdef.max_keywords,
                )
            )
    return specs


def _make_curve_specs(
    fdef: FormulationDef,
    exp_prefix: str,
    subtable: str,
) -> List[LayaAblationSpec]:
    specs: List[LayaAblationSpec] = []
    for thr in thr_grid_for_mode(fdef.question_mode):
        specs.append(
            LayaAblationSpec(
                exp_id=f"{exp_prefix}_t{_thr_tag(thr)}",
                group="L1_calibration",
                subtable=subtable,
                label=f"{fdef.label} thr={thr:.2f}",
                question_mode=fdef.question_mode,
                prompt_style=fdef.prompt_style,
                state_style=fdef.state_style,
                use_rotation=fdef.use_rotation,
                match_threshold=thr,
                max_medoids=fdef.max_medoids,
                max_keywords=fdef.max_keywords,
            )
        )
    return specs


def build_stage1_laya_specs(
    top1_form: FormulationDef,
    top2_form: FormulationDef,
) -> Tuple[List[LayaAblationSpec], List[str], List[str], List[str]]:
    """Build Stage-1 Full-37 anchors + threshold curves for Top-2 Dev-10 formulations."""
    anchors = [
        LayaAblationSpec(
            exp_id="L0_step0_2dse",
            group="L1_anchors",
            subtable="L1_anchors",
            label="Step 0 only (2D-SE, B=0)",
            total_budget=0,
        ),
        LayaAblationSpec(
            exp_id="L1_base_choice_t0p50",
            group="L1_anchors",
            subtable="L1_anchors",
            label="Baseline choice (2M+5KW, raw/event, thr=0.50)",
            question_mode="choice",
            prompt_style="event",
            state_style="raw",
            use_rotation=True,
            match_threshold=0.50,
            max_medoids=2,
            max_keywords=5,
        ),
        LayaAblationSpec(
            exp_id="L1_base_noul_t0p50",
            group="L1_anchors",
            subtable="L1_anchors",
            label="Baseline noul (2M+5KW, raw/event, thr=0.50)",
            question_mode="noul",
            prompt_style="event",
            state_style="raw",
            use_rotation=True,
            match_threshold=0.50,
            max_medoids=2,
            max_keywords=5,
        ),
    ]
    top1_specs = _make_curve_specs(top1_form, "L2_top1", "L2_top1_curve")
    top2_specs = _make_curve_specs(top2_form, "L2_top2", "L2_top2_curve")
    all_specs = anchors + top1_specs + top2_specs
    non_zero_ids = ["L1_base_choice_t0p50", "L1_base_noul_t0p50"] + [s.exp_id for s in top1_specs + top2_specs]
    return all_specs, [s.exp_id for s in top1_specs], [s.exp_id for s in top2_specs], non_zero_ids


def build_stage2_laya_synergy_specs(
    anchor_spec_dict: Dict[str, Any],
) -> Tuple[List[LayaAblationSpec], Dict[str, List[Tuple[Any, str]]]]:
    """Build one-factor-at-a-time synergy sweeps around the Dev-10 Stage-1 anchor."""
    q_mode = str(anchor_spec_dict.get("question_mode", "noul"))
    p_style = str(anchor_spec_dict.get("prompt_style", "event"))
    s_style = str(anchor_spec_dict.get("state_style", "raw"))
    base_rot = False if q_mode == "score" else bool(anchor_spec_dict.get("use_rotation", True))
    base_thr = float(anchor_spec_dict.get("match_threshold", 0.50))
    base_kw = int(anchor_spec_dict.get("max_keywords", 0))
    base_med = int(anchor_spec_dict.get("max_medoids", 2))
    base_ms = int(anchor_spec_dict.get("m_split", 8))
    base_delta = float(anchor_spec_dict.get("delta", 0.12))
    base_tau = float(anchor_spec_dict.get("tau_lo", 0.50))
    base_k = int(anchor_spec_dict.get("k", 4))

    def _make_spec(exp_id: str, subtable: str, label: str, **overrides: Any) -> LayaAblationSpec:
        params: Dict[str, Any] = {
            "question_mode": q_mode,
            "prompt_style": p_style,
            "state_style": s_style,
            "use_rotation": base_rot,
            "match_threshold": base_thr,
            "split_threshold": None,
            "max_medoids": base_med,
            "max_keywords": base_kw,
            "m_split": base_ms,
            "delta": base_delta,
            "tau_lo": base_tau,
            "k": base_k,
            "enable_split": True,
        }
        params.update(overrides)
        return LayaAblationSpec(
            exp_id=exp_id,
            group="L2_synergy",
            subtable=subtable,
            label=label,
            **params,
        )

    specs: List[LayaAblationSpec] = []
    factor_map: Dict[str, List[Tuple[Any, str]]] = {
        "max_medoids": [],
        "max_keywords": [],
        "tau_lo": [],
        "m_split": [],
        "delta": [],
        "k": [],
    }
    if q_mode != "score":
        factor_map["use_rotation"] = []
    factor_map["split_policy"] = []

    for mm in (1, 2, 3, 4):
        if mm == base_med:
            factor_map["max_medoids"].append((mm, "__ANCHOR__"))
            continue
        eid = f"L3_med{mm}"
        factor_map["max_medoids"].append((mm, eid))
        specs.append(_make_spec(eid, "L3_max_medoids", f"Anchor + max_medoids={mm}", max_medoids=mm))

    for kw in (0, 3, 5):
        if kw == base_kw:
            factor_map["max_keywords"].append((kw, "__ANCHOR__"))
            continue
        eid = f"L3_kw{kw}"
        factor_map["max_keywords"].append((kw, eid))
        specs.append(_make_spec(eid, "L3_max_keywords", f"Anchor + max_keywords={kw}", max_keywords=kw))

    for tau in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        if abs(tau - base_tau) < 1e-9:
            factor_map["tau_lo"].append((tau, "__ANCHOR__"))
            continue
        eid = f"L3_tau{_thr_tag(tau)}"
        factor_map["tau_lo"].append((tau, eid))
        specs.append(_make_spec(eid, "L3_tau_lo", f"Anchor + tau_lo={tau:.2f}", tau_lo=tau))

    for ms in (4, 8, 16, 32):
        if ms == base_ms:
            factor_map["m_split"].append((ms, "__ANCHOR__"))
            continue
        eid = f"L3_ms{ms}"
        factor_map["m_split"].append((ms, eid))
        specs.append(_make_spec(eid, "L3_m_split", f"Anchor + m_split={ms}", m_split=ms))

    for d in (0.06, 0.12, 0.18, 0.24):
        if abs(d - base_delta) < 1e-9:
            factor_map["delta"].append((d, "__ANCHOR__"))
            continue
        eid = f"L3_d{_thr_tag(d)}"
        factor_map["delta"].append((d, eid))
        specs.append(_make_spec(eid, "L3_delta", f"Anchor + delta={d:.2f}", delta=d))

    for kv in (1, 2, 4, 6):
        if kv == base_k:
            factor_map["k"].append((kv, "__ANCHOR__"))
            continue
        eid = f"L3_k{kv}"
        factor_map["k"].append((kv, eid))
        specs.append(_make_spec(eid, "L3_k", f"Anchor + k={kv}", k=kv))

    if q_mode != "score":
        for rot in (True, False):
            if rot == base_rot:
                factor_map["use_rotation"].append((rot, "__ANCHOR__"))
                continue
            eid = f"L3_rot{1 if rot else 0}"
            factor_map["use_rotation"].append((rot, eid))
            specs.append(_make_spec(eid, "L3_rotation", f"Anchor + use_rotation={rot}", use_rotation=rot))

    factor_map["split_policy"].append((("unified", None), "__ANCHOR__"))
    for st in (0.15, 0.25, 0.35, 0.50):
        if st < base_thr - 1e-6:
            eid = f"L3_st{_thr_tag(st)}"
            factor_map["split_policy"].append((("hysteresis", st), eid))
            specs.append(
                _make_spec(
                    eid,
                    "L3_split_policy",
                    f"Anchor + split_threshold={st:.2f} (merge={base_thr:.2f})",
                    split_threshold=st,
                )
            )
    factor_map["split_policy"].append((("wo_split", None), "L3_wo_split"))
    specs.append(_make_spec("L3_wo_split", "L3_split_policy", "Anchor w/o Step 1 Split", enable_split=False))

    return specs, factor_map


def _params_desc(params: Dict[str, Any]) -> str:
    st = params.get("split_threshold")
    st_s = f",st={st:.2f}" if st is not None else ""
    sp_s = "" if params.get("enable_split", True) else ",noSplit"
    return (
        f"{params['question_mode']}:{params['prompt_style']}:{params['state_style']},"
        f"rot={int(bool(params['use_rotation']))},med={params['max_medoids']},kw={params['max_keywords']},"
        f"thr={params['match_threshold']:.2f}{st_s}{sp_s},ms={params['m_split']},"
        f"d={params['delta']:.2f},tau={params['tau_lo']:.2f},k={params['k']}"
    )


def _spec_from_params(
    exp_id: str,
    group: str,
    subtable: str,
    label: str,
    params: Dict[str, Any],
    **overrides: Any,
) -> LayaAblationSpec:
    merged: Dict[str, Any] = {
        "question_mode": str(params["question_mode"]),
        "prompt_style": str(params["prompt_style"]),
        "state_style": str(params["state_style"]),
        "use_rotation": bool(params["use_rotation"]),
        "match_threshold": float(params["match_threshold"]),
        "split_threshold": params.get("split_threshold"),
        "max_medoids": int(params["max_medoids"]),
        "max_keywords": int(params["max_keywords"]),
        "m_split": int(params["m_split"]),
        "delta": float(params["delta"]),
        "tau_lo": float(params["tau_lo"]),
        "k": int(params["k"]),
        "enable_split": bool(params.get("enable_split", True)),
        "enable_merge": bool(params.get("enable_merge", True)),
        "use_cannot_link": bool(params.get("use_cannot_link", True)),
    }
    merged.update(overrides)
    return LayaAblationSpec(
        exp_id=exp_id,
        group=group,
        subtable=subtable,
        label=label,
        **merged,
    )


def build_stage3_optimal_laya_specs(
    best_opt_params: Dict[str, Any],
) -> List[LayaAblationSpec]:
    """Build Stage-3 component ablations and bounded budget frontier around `best_opt_params`."""
    return [
        _spec_from_params(
            "L4_opt_wo_split",
            "L3_optimal",
            "L4_opt_components",
            "Optimal w/o Step 1 Split",
            best_opt_params,
            enable_split=False,
            split_threshold=None,
        ),
        _spec_from_params(
            "L4_opt_wo_merge",
            "L3_optimal",
            "L4_opt_components",
            "Optimal w/o Step 2 Merge",
            best_opt_params,
            enable_merge=False,
        ),
        _spec_from_params(
            "L4_opt_wo_cannot_link",
            "L3_optimal",
            "L4_opt_components",
            "Optimal w/o Cannot-Link",
            best_opt_params,
            use_cannot_link=False,
        ),
        _spec_from_params(
            "L4_opt_B5000",
            "L3_optimal",
            "L4_opt_budgets",
            "Optimal B=5,000 (sr=0.20)",
            best_opt_params,
            total_budget=5000,
            split_ratio=0.20,
        ),
        _spec_from_params(
            "L4_opt_B10000",
            "L3_optimal",
            "L4_opt_budgets",
            "Optimal B=10,000 (sr=0.20)",
            best_opt_params,
            total_budget=10000,
            split_ratio=0.20,
        ),
        _spec_from_params(
            "L4_opt_B20000",
            "L3_optimal",
            "L4_opt_budgets",
            "Optimal B=20,000 (sr=0.20)",
            best_opt_params,
            total_budget=20000,
            split_ratio=0.20,
        ),
        _spec_from_params(
            "L4_opt_B20000_sr10",
            "L3_optimal",
            "L4_opt_budgets",
            "Optimal B=20,000 (sr=0.10)",
            best_opt_params,
            total_budget=20000,
            split_ratio=0.10,
        ),
    ]


def run_single_laya_experiment(
    spec: LayaAblationSpec,
    dataset_name: str,
    ctx: Dict[str, Any],
    blocks: Sequence[int],
    scorer: Any,
    pair_cache: PairScoreCache,
    runs_dir: Path,
    *,
    model_id: str = DEFAULT_LAYA_MODEL,
    batch_size: int = 32,
    save_labels_npz: bool = False,
    force_rerun: bool = False,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Execute one `(LayaAblationSpec, dataset)` run with checkpoint resume and block-scope verification."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_json = runs_dir / f"{spec.exp_id}_{dataset_name.lower()}.json"
    labels_npz = runs_dir / f"{spec.exp_id}_{dataset_name.lower()}_labels.npz"
    target_blocks = [int(b) for b in blocks]

    if out_json.exists() and not force_rerun and (not save_labels_npz or labels_npz.exists()):
        try:
            cached_summary = json.loads(out_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cached_summary = {}
        if list(cached_summary.get("blocks", [])) == target_blocks:
            if not quiet:
                mf = cached_summary["mean_full"]
                print(
                    f"[SKIP/RESUME] {spec.exp_id} ({dataset_name}) | "
                    f"ARI/NMI/AMI={mf['ari']:.2f}/{mf['nmi']:.2f}/{mf['ami']:.2f}",
                    flush=True,
                )
            return cached_summary

    client = LayaDecisionClient(
        scorer=scorer,
        ledger=None,
        pair_cache=pair_cache,
        model_id=model_id,
        question_mode=spec.question_mode,
        prompt_style=spec.prompt_style,
        state_style=spec.state_style,
        use_rotation=spec.use_rotation,
        match_threshold=spec.match_threshold,
        split_threshold=spec.split_threshold,
        batch_size=batch_size,
    )

    audit_store: Optional[AnonymizationAuditStore] = None
    prompt_builder = None
    if spec.anon_mode is not None:
        audit_store = AnonymizationAuditStore(max_examples=4)
        prompt_builder = make_frag_anonymized_prompt_builder(
            anon_mode=spec.anon_mode,
            audit_store=audit_store,
            max_medoids=spec.max_medoids,
        )

    t_run = time.perf_counter()
    per_block: Dict[str, Any] = {}
    pred_labels_map: Dict[str, np.ndarray] = {}

    for bid in target_blocks:
        sd = ctx["ds"][bid]
        emb = ctx["emb"][bid]
        lbl0 = ctx["init_2dse"][bid]
        lbl, shown_mask, st = run_frag_sed(
            block_id=bid,
            ds=sd,
            embeddings=emb,
            labels_init=lbl0,
            client=client,
            total_budget=spec.total_budget,
            split_ratio=spec.split_ratio,
            k=spec.k,
            tau_lo=spec.tau_lo,
            m_split=spec.m_split,
            delta=spec.delta,
            strategy_tag=spec.exp_id,
            enable_split=spec.enable_split,
            enable_merge=spec.enable_merge,
            use_cannot_link=spec.use_cannot_link,
            merge_order=spec.merge_order,
            split_order=spec.split_order,
            order_seed=spec.order_seed,
            max_medoids=spec.max_medoids,
            max_keywords=spec.max_keywords,
            use_idf_keywords=spec.use_idf_keywords,
            prompt_builder=prompt_builder,
        )
        au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=shown_mask)
        rec = {
            "ari": round(au["ari"] * 100.0, 2),
            "nmi": round(au["nmi"] * 100.0, 2),
            "ami": round(au["ami"] * 100.0, 2),
            "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"] * 100.0, 2),
            "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"] * 100.0, 2),
            "calls": int(st["total_calls"]),
            "tokens": int(st["total_tokens"]),
            "parse_errors": int(st["parse_errors"]),
            "audit": au,
            **st,
        }
        per_block[f"M_{bid:02d}"] = rec
        if save_labels_npz:
            pred_labels_map[f"M_{bid:02d}"] = lbl.astype(np.int32)

    all_keys = [f"M_{b:02d}" for b in target_blocks]
    ho_keys = [f"M_{b:02d}" for b in target_blocks if b >= 6]
    summary: Dict[str, Any] = {
        "exp_id": spec.exp_id,
        "group": spec.group,
        "subtable": spec.subtable,
        "label": spec.label,
        "dataset": dataset_name,
        "embed_model": ctx["embed_model"],
        "decision_model": model_id,
        "decision_mode": f"{spec.question_mode}:{spec.prompt_style}:{spec.state_style}",
        "spec": asdict(spec),
        "blocks": target_blocks,
        "mean_full": aggregate_per_block(per_block, all_keys),
        "mean_held_out": aggregate_per_block(per_block, ho_keys) if ho_keys else {},
        "prob_quantiles": _prob_quantiles(client.prob_samples),
        "total_calls": sum(int(per_block[k]["calls"]) for k in all_keys),
        "split_calls": sum(int(per_block[k]["split_calls"]) for k in all_keys),
        "split_accepted": sum(int(per_block[k]["split_accepted"]) for k in all_keys),
        "merge_calls": sum(int(per_block[k]["merge_calls"]) for k in all_keys),
        "merge_ops": sum(int(per_block[k]["merge_ops"]) for k in all_keys),
        "blocked_by_cl": sum(int(per_block[k]["blocked_by_cl"]) for k in all_keys),
        "total_tokens": sum(int(per_block[k]["tokens"]) for k in all_keys),
        "split_tokens": sum(int(per_block[k]["split_tokens"]) for k in all_keys),
        "merge_tokens": sum(int(per_block[k]["merge_tokens"]) for k in all_keys),
        "total_parse_errors": sum(int(per_block[k]["parse_errors"]) for k in all_keys),
        "truncated_pairs": client.truncated_pairs,
        "truncated_calls": client.truncated_calls,
        "pair_cache_hits": client.pair_cache_hits,
        "pair_cache_misses": client.pair_cache_misses,
        "elapsed_wall_sec": round(time.perf_counter() - t_run, 2),
        "per_block": per_block,
    }
    if audit_store is not None:
        summary["anonymization_audit"] = audit_store.summarize_for_dataset(dataset_name)

    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if save_labels_npz and pred_labels_map:
        np.savez_compressed(labels_npz, **pred_labels_map)

    if not quiet:
        mf = summary["mean_full"]
        mho = summary["mean_held_out"]
        ho_str = f"HO AMI={mho['ami']:5.2f} | " if mho else ""
        print(
            f"[DONE] {spec.exp_id:28s} ({dataset_name}) | "
            f"ARI/NMI/AMI={mf['ari']:5.2f}/{mf['nmi']:5.2f}/{mf['ami']:5.2f} "
            f"B3={mf['micro_b3']:5.2f}/{mf['macro_b3']:5.2f} | {ho_str}"
            f"calls={summary['total_calls']:4d} tok={summary['total_tokens']:7,d} "
            f"cache={client.pair_cache_hits}/{client.pair_cache_hits + client.pair_cache_misses} "
            f"wall={summary['elapsed_wall_sec']:.1f}s",
            flush=True,
        )
    return summary


def select_top2_formulations(
    stage0_results: Dict[str, Dict[str, Dict[str, Any]]],
    formulations: Sequence[FormulationDef] = STAGE0_FORMULATIONS,
    dev_objective: str = "ami_nmi_ari",
) -> Tuple[FormulationDef, FormulationDef, List[Dict[str, Any]]]:
    """Rank Stage-0 formulations strictly on Dev-10 and pick Top-1 + a diverse Top-2."""
    ranked_rows: List[Tuple[float, str, Dict[str, Any]]] = []
    for fdef in formulations:
        cand_ids = [f"{fdef.form_id}_t{_thr_tag(thr)}" for thr in thr_grid_for_mode(fdef.question_mode)]
        best_eid, best_dev = select_best_on_dev(cand_ids, stage0_results, dev_objective=dev_objective)
        ds_map = stage0_results[best_eid]
        ref = ds_map.get("Event2012") or ds_map.get("Event2018")
        assert ref is not None
        en_s = ds_map.get("Event2012")
        fr_s = ds_map.get("Event2018")
        row = {
            "form_def": fdef,
            "best_exp_id": best_eid,
            "best_thr": float(ref["spec"]["match_threshold"]),
            "dev_metrics": best_dev,
            "en_dev_ami": en_s["mean_full"]["ami"] if en_s else "",
            "en_dev_ari": en_s["mean_full"]["ari"] if en_s else "",
            "fr_dev_ami": fr_s["mean_full"]["ami"] if fr_s else "",
            "fr_dev_ari": fr_s["mean_full"]["ari"] if fr_s else "",
            "en_probs": en_s.get("prob_quantiles", {}) if en_s else {},
            "fr_probs": fr_s.get("prob_quantiles", {}) if fr_s else {},
        }
        ranked_rows.append((float(best_dev["dev_score"]), fdef.form_id, row))

    ranked_rows.sort(key=lambda x: (-x[0], x[1]))
    leaderboard = [row for _, _, row in ranked_rows]
    top1_form: FormulationDef = leaderboard[0]["form_def"]

    top2_form: Optional[FormulationDef] = None
    for row in leaderboard[1:]:
        cand = row["form_def"]
        if (cand.question_mode, cand.max_keywords) != (top1_form.question_mode, top1_form.max_keywords):
            top2_form = cand
            break
    if top2_form is None:
        top2_form = leaderboard[1]["form_def"] if len(leaderboard) > 1 else top1_form

    return top1_form, top2_form, leaderboard


def run_laya_optimal_cross_day(
    preloaded_ctx: Dict[str, Dict[str, Any]],
    runs_dir: Path,
    out_dir: Path,
    opt_exp_ids: Sequence[str],
) -> Dict[str, Any]:
    """Run zero-token Cross-Day Longitudinal Linking (`M_06+`) for optimal Laya partitions."""
    report: Dict[str, Any] = {}
    unique_ids = list(dict.fromkeys(opt_exp_ids))
    for dname, blks in DATASET_BLOCKS.items():
        if dname not in preloaded_ctx:
            continue
        ctx = preloaded_ctx[dname]
        rows: List[Dict[str, Any]] = []
        for eid in unique_ids:
            opt_json_p = runs_dir / f"{eid}_{dname.lower()}.json"
            opt_npz_p = runs_dir / f"{eid}_{dname.lower()}_labels.npz"
            if not opt_json_p.exists() or not opt_npz_p.exists():
                continue
            opt_json = json.loads(opt_json_p.read_text(encoding="utf-8"))
            opt_npz = np.load(opt_npz_p)
            opt_stream = [(bid, ctx["ds"][bid], ctx["emb"][bid], opt_npz[f"M_{bid:02d}"]) for bid in blks]
            cl_map = {
                bid: [tuple(p) for p in opt_json["per_block"][f"M_{bid:02d}"].get("cannot_pairs", [])]
                for bid in blks
            }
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
                rows.append({"source": eid, **res})
        if rows:
            report[dname] = rows

    out_path = out_dir / "L5_optimal_cross_day_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _mean3_pooled(p37: Dict[str, Any]) -> float:
    return round((float(p37["ami"]) + float(p37["nmi"]) + float(p37["ari"])) / 3.0, 2)


def _format_ami_nmi_ari(metrics_dict: Optional[Dict[str, Any]]) -> str:
    if not metrics_dict:
        return "-"
    return f"{metrics_dict['ami']:.2f} / {metrics_dict['nmi']:.2f} / {metrics_dict['ari']:.2f}"


def generate_laya_calibration_report(
    all_results: Dict[str, Dict[str, Dict[str, Any]]],
    stage0_leaderboard: Sequence[Dict[str, Any]],
    top1_form: FormulationDef,
    top2_form: FormulationDef,
    top1_curve_ids: Sequence[str],
    top2_curve_ids: Sequence[str],
    stage1_winner_id: str,
    stage1_winner_dev: Dict[str, Any],
    factor_map: Dict[str, List[Tuple[Any, str]]],
    opt_unified: Dict[str, Any],
    opt_hysteresis: Dict[str, Any],
    best_opt_id: str,
    out_dir: Path,
    *,
    model_id: str = DEFAULT_LAYA_MODEL,
    opt_cross_day: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path]:
    """Generate Markdown, CSV, and metadata reports for the Laya hyperparameter search."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(eid: str) -> str:
        return stage1_winner_id if eid == "__ANCHOR__" else eid

    md: List[str] = [
        f"# FRAG-SED x `{model_id}` Hyperparameter Calibration & Optimal Search Report",
        "",
        f"- **Stage-0 Top-1 Formulation (Dev-10)**: `{top1_form.form_id}` ({top1_form.label})",
        f"- **Stage-0 Diverse Top-2 Formulation (Dev-10)**: `{top2_form.form_id}` ({top2_form.label})",
        f"- **Leak-Free Dev-10 Stage-1 Overall Winner (`M_01..M_05`)**: `{stage1_winner_id}` "
        f"(Dev-10 composite=`{stage1_winner_dev['dev_score']:.3f}`, "
        f"AMI/NMI/ARI=`{stage1_winner_dev['ami']:.2f}/{stage1_winner_dev['nmi']:.2f}/{stage1_winner_dev['ari']:.2f}`)",
        f"- **Dev-10 Optimal Unified Config (`L5_optimal_unified`)**: `{opt_unified}`",
        f"- **Dev-10 Optimal Hysteresis Config (`L5_optimal_hysteresis`)**: `{opt_hysteresis}`",
        f"- **Selected Final Optimal Run (`best_opt_id`)**: `{best_opt_id}`",
        "",
    ]

    if stage0_leaderboard:
        md.append("## 0. Stage-0 Dev-10 10-Formulation Screening Leaderboard (`M_01..M_05`)")
        md.append("")
        md.append(
            "| Rank | Form ID | Formulation | Best Thr | Dev-10 Score | Dev-10 AMI/NMI/ARI | "
            "EN Dev (AMI/ARI) | FR Dev (AMI/ARI) | EN Probs (p25/p50/p75) | FR Probs (p25/p50/p75) |"
        )
        md.append("| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r_idx, row in enumerate(stage0_leaderboard, start=1):
            fd: FormulationDef = row["form_def"]
            dm = row["dev_metrics"]
            en_s = f"{row['en_dev_ami']:.2f}/{row['en_dev_ari']:.2f}" if row["en_dev_ami"] != "" else "-"
            fr_s = f"{row['fr_dev_ami']:.2f}/{row['fr_dev_ari']:.2f}" if row["fr_dev_ami"] != "" else "-"
            ep = row["en_probs"]
            fp = row["fr_probs"]
            ep_s = f"{ep['p25']:.2f}/{ep['p50']:.2f}/{ep['p75']:.2f}" if ep else "-"
            fp_s = f"{fp['p25']:.2f}/{fp['p50']:.2f}/{fp['p75']:.2f}" if fp else "-"
            md.append(
                f"| #{r_idx} | `{fd.form_id}` | {fd.label} | {row['best_thr']:.2f} | "
                f"{dm['dev_score']:.3f} | {dm['ami']:.2f}/{dm['nmi']:.2f}/{dm['ari']:.2f} | "
                f"{en_s} | {fr_s} | {ep_s} | {fp_s} |"
            )
        md.append("")

    sections: List[Tuple[str, List[str]]] = [
        (f"1. Stage-1 Full-37 Threshold Curve: Top-1 (`{top1_form.form_id}`)", list(top1_curve_ids)),
        (f"2. Stage-1 Full-37 Threshold Curve: Top-2 (`{top2_form.form_id}`)", list(top2_curve_ids)),
    ]
    for fname, pairs in factor_map.items():
        sections.append(
            (f"3.{fname}: Synergy Sweep around Dev-10 Anchor (`{stage1_winner_id}`)", [_resolve(e) for _, e in pairs])
        )

    summary_ids: List[str] = ["L0_step0_2dse", "L1_base_choice_t0p50", "L1_base_noul_t0p50", stage1_winner_id, "L5_optimal_unified"]
    if "L5_optimal_hysteresis" in all_results:
        summary_ids.append("L5_optimal_hysteresis")
    summary_ids.extend(
        [
            "L4_opt_wo_split",
            "L4_opt_wo_merge",
            "L4_opt_wo_cannot_link",
            "L4_opt_B5000",
            "L4_opt_B10000",
            "L4_opt_B20000",
            "L4_opt_B20000_sr10",
        ]
    )
    sections.append(
        ("4. Head-to-Head Summary: Step-0 vs Baselines vs Optimal Combined & Component/Budget Check", summary_ids)
    )

    header = (
        "| Exp ID | Setting | Dev-10 (Score / AMI / ARI) | EN2012 Full (AMI/NMI/ARI) | "
        "FR2018 Full (AMI/NMI/ARI) | Pooled-27 HO (AMI/NMI/ARI) | "
        "Pooled-37 Full (AMI/NMI/ARI) | 3-Mean | Calls (Sp/Mg) | Encoder Tokens |"
    )
    sep = "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"

    csv_rows: List[Dict[str, Any]] = []
    seen_csv = set()

    def _row_metrics(eid: str) -> Tuple[Dict[str, Any], str]:
        ds_map = all_results[eid]
        en = ds_map.get("Event2012")
        fr = ds_map.get("Event2018")
        ref = en or fr
        assert ref is not None
        dev10 = pool_dev_blocks(en, fr)
        p27 = pool_two_datasets(en, fr, held_out_only=True)
        p37 = pool_two_datasets(en, fr, held_out_only=False)
        m3 = _mean3_pooled(p37)
        sp_c = (en["split_calls"] if en else 0) + (fr["split_calls"] if fr else 0)
        mg_c = (en["merge_calls"] if en else 0) + (fr["merge_calls"] if fr else 0)
        en_s = _format_ami_nmi_ari(en["mean_full"] if en else None)
        fr_s = _format_ami_nmi_ari(fr["mean_full"] if fr else None)
        line = (
            f"| `{eid}` | {ref['label']} | {dev10['dev_score']:.2f} / {dev10['ami']:.2f} / {dev10['ari']:.2f} | "
            f"{en_s} | {fr_s} | {_format_ami_nmi_ari(p27)} | {_format_ami_nmi_ari(p37)} | "
            f"{m3:.2f} | {p37['total_calls']} ({sp_c}/{mg_c}) | {p37['total_tokens']:,} |"
        )
        csv_row = {
            "exp_id": eid,
            "group": ref.get("group", ""),
            "decision_mode": ref.get("decision_mode", ""),
            "label": ref["label"],
            "dev10_score": dev10["dev_score"],
            "dev10_ami": dev10["ami"],
            "dev10_nmi": dev10["nmi"],
            "dev10_ari": dev10["ari"],
            "en2012_full_ami": en["mean_full"]["ami"] if en else "",
            "en2012_full_nmi": en["mean_full"]["nmi"] if en else "",
            "en2012_full_ari": en["mean_full"]["ari"] if en else "",
            "fr2018_full_ami": fr["mean_full"]["ami"] if fr else "",
            "fr2018_full_nmi": fr["mean_full"]["nmi"] if fr else "",
            "fr2018_full_ari": fr["mean_full"]["ari"] if fr else "",
            "pooled27_ami": p27["ami"],
            "pooled27_nmi": p27["nmi"],
            "pooled27_ari": p27["ari"],
            "pooled37_ami": p37["ami"],
            "pooled37_nmi": p37["nmi"],
            "pooled37_ari": p37["ari"],
            "pooled37_mean3": m3,
            "total_calls": p37["total_calls"],
            "split_calls": sp_c,
            "merge_calls": mg_c,
            "total_tokens": p37["total_tokens"],
        }
        return csv_row, line

    for title, exp_ids in sections:
        present: List[str] = []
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
            csv_row, line = _row_metrics(eid)
            md.append(line)
            if eid not in seen_csv:
                seen_csv.add(eid)
                csv_rows.append(csv_row)
        md.append("")

    # Section 5: Global Top-10 Full-37 Leaderboard across ALL completed runs
    leaderboard_items: List[Tuple[float, float, str, str, Dict[str, Any]]] = []
    for eid in sorted(all_results.keys()):
        csv_row, line = _row_metrics(eid)
        if eid not in seen_csv:
            seen_csv.add(eid)
            csv_rows.append(csv_row)
        leaderboard_items.append(
            (float(csv_row["pooled37_mean3"]), float(csv_row["pooled37_ari"]), eid, line, csv_row)
        )
    leaderboard_items.sort(key=lambda x: (-x[0], -x[1], x[2]))
    if leaderboard_items:
        md.append("## 5. Global Top-10 Full-37 Leaderboard (Ranked by Pooled-37 3-Metric Mean)")
        md.append("")
        md.append(f"| Rank | {header[2:]}")
        md.append(f"| :---: | {sep[2:]}")
        for idx, (_m3, _ari, _eid, line, _csv_row) in enumerate(leaderboard_items[:10], start=1):
            md.append(f"| #{idx} | {line[2:]}")
        md.append("")

    if opt_cross_day:
        md.append("## 6. Zero-Token Cross-Day Longitudinal Linking (`M_06+`)")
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

    md_path = out_dir / "laya_calibration_optimal_summary.md"
    md_path.write_text("\n".join(md), encoding="utf-8")

    csv_path = out_dir / "laya_calibration_optimal_summary.csv"
    if csv_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    meta_path = out_dir / "laya_calibration_optimal_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "model_id": model_id,
                "top1_formulation": asdict(top1_form),
                "top2_formulation": asdict(top2_form),
                "stage1_winner_id": stage1_winner_id,
                "stage1_winner_dev": stage1_winner_dev,
                "optimal_unified": opt_unified,
                "optimal_hysteresis": opt_hysteresis,
                "best_opt_id": best_opt_id,
                "stage0_top10": [
                    {
                        "form_id": row["form_def"].form_id,
                        "label": row["form_def"].label,
                        "best_exp_id": row["best_exp_id"],
                        "best_thr": row["best_thr"],
                        "dev_score": row["dev_metrics"]["dev_score"],
                        "dev_ami": row["dev_metrics"]["ami"],
                        "dev_ari": row["dev_metrics"]["ari"],
                    }
                    for row in stage0_leaderboard
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return md_path, csv_path


def run_laya_calibration_pipeline(
    preloaded_ctx: Dict[str, Dict[str, Any]],
    datasets: Sequence[str],
    scorer: Any,
    pair_caches: Dict[str, PairScoreCache],
    runs_dir: Path,
    out_dir: Path,
    *,
    model_id: str = DEFAULT_LAYA_MODEL,
    batch_size: int = 32,
    dev_objective: str = "ami_nmi_ari",
    force_rerun: bool = False,
    sync_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Run Stages 0 -> 1 -> 2 -> 3 end-to-end with strict Dev-10 selection & pair-cache reuse."""
    dev_runs_dir = runs_dir / "dev_stage0"
    dev_runs_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _exec(
        spec_list: Sequence[LayaAblationSpec],
        blocks_by_ds: Dict[str, List[int]],
        target_runs_dir: Path,
        save_npz_ids: Sequence[str] = (),
        quiet: bool = False,
    ) -> None:
        npz_set = set(save_npz_ids)
        for idx, sp in enumerate(spec_list, start=1):
            if not quiet:
                print(f"\n--- ({idx}/{len(spec_list)}) {sp.exp_id}: {sp.label} ---", flush=True)
            for dname in datasets:
                res = run_single_laya_experiment(
                    sp,
                    dname,
                    preloaded_ctx[dname],
                    blocks_by_ds[dname],
                    scorer,
                    pair_caches[dname],
                    target_runs_dir,
                    model_id=model_id,
                    batch_size=batch_size,
                    save_labels_npz=(sp.exp_id in npz_set),
                    force_rerun=force_rerun,
                    quiet=quiet,
                )
                if sync_cb is not None and res.get("pair_cache_misses", 0) > 0:
                    sync_cb(dname)

    # Stage 0: Dev-10 10-formulation screening (isolated in runs/dev_stage0/)
    stage0_specs = build_stage0_specs()
    print(f"=== Stage 0: Dev-10 10-Formulation Screening ({len(stage0_specs)} specs x Dev-10 blocks) ===", flush=True)
    _exec(stage0_specs, DEV_BLOCKS, dev_runs_dir, quiet=True)
    stage0_done = load_all_completed_runs(dev_runs_dir)
    top1_form, top2_form, stage0_leaderboard = select_top2_formulations(stage0_done, dev_objective=dev_objective)
    print("\n=== Stage-0 Dev-10 Formulation Leaderboard ===", flush=True)
    for idx, row in enumerate(stage0_leaderboard, start=1):
        fd = row["form_def"]
        dm = row["dev_metrics"]
        print(
            f"  #{idx:2d} {fd.form_id:27s} | thr={row['best_thr']:.2f} | "
            f"Dev10={dm['dev_score']:6.3f} (AMI/NMI/ARI={dm['ami']:.2f}/{dm['nmi']:.2f}/{dm['ari']:.2f})",
            flush=True,
        )
    print(f">>> Selected Top-1: {top1_form.form_id} ({top1_form.label})", flush=True)
    print(f">>> Selected Top-2: {top2_form.form_id} ({top2_form.label})", flush=True)

    # Stage 1: Full-37 Anchors + Top-2 Threshold Curves
    stage1_specs, top1_ids, top2_ids, non_zero_stage1_ids = build_stage1_laya_specs(top1_form, top2_form)
    print(f"\n=== Stage 1: Full-37 Anchors + Top-2 Threshold Curves ({len(stage1_specs)} specs) ===", flush=True)
    _exec(stage1_specs, DATASET_BLOCKS, runs_dir)

    all_done = load_all_completed_runs(runs_dir)
    winner_id, winner_dev = select_best_on_dev(non_zero_stage1_ids, all_done, dev_objective=dev_objective)
    winner_ref = all_done[winner_id].get("Event2012") or all_done[winner_id].get("Event2018")
    assert winner_ref is not None
    anchor_spec_dict = winner_ref["spec"]
    print(f"\n>>> [Dev-10 Stage-1 Overall Winner] {winner_id} | Dev10={winner_dev}", flush=True)

    # Stage 2: Full-37 One-Factor Synergy Refinement
    stage2_specs, factor_map = build_stage2_laya_synergy_specs(anchor_spec_dict)
    print(f"\n=== Stage 2: One-Factor Synergy Refinement ({len(stage2_specs)} specs) ===", flush=True)
    _exec(stage2_specs, DATASET_BLOCKS, runs_dir)

    all_done = load_all_completed_runs(runs_dir)
    opt_unified: Dict[str, Any] = {
        "question_mode": str(anchor_spec_dict.get("question_mode", "noul")),
        "prompt_style": str(anchor_spec_dict.get("prompt_style", "event")),
        "state_style": str(anchor_spec_dict.get("state_style", "raw")),
        "use_rotation": False
        if anchor_spec_dict.get("question_mode") == "score"
        else bool(anchor_spec_dict.get("use_rotation", True)),
        "match_threshold": float(anchor_spec_dict.get("match_threshold", 0.50)),
        "split_threshold": None,
        "enable_split": True,
        "max_medoids": int(anchor_spec_dict.get("max_medoids", 2)),
        "max_keywords": int(anchor_spec_dict.get("max_keywords", 0)),
        "tau_lo": float(anchor_spec_dict.get("tau_lo", 0.50)),
        "m_split": int(anchor_spec_dict.get("m_split", 8)),
        "delta": float(anchor_spec_dict.get("delta", 0.12)),
        "k": int(anchor_spec_dict.get("k", 4)),
    }
    for fname in ("max_medoids", "max_keywords", "tau_lo", "m_split", "delta", "k", "use_rotation"):
        if fname not in factor_map:
            continue
        pairs = factor_map[fname]
        cands = [winner_id if e == "__ANCHOR__" else e for _, e in pairs]
        best_eid, best_dm = select_best_on_dev(cands, all_done, dev_objective=dev_objective)
        best_val = next(val for val, e in pairs if (winner_id if e == "__ANCHOR__" else e) == best_eid)
        opt_unified[fname] = best_val
        print(
            f"  [Dev-10 Factor Best] {fname:13s} -> {best_val} (from {best_eid}, dev_score={best_dm['dev_score']:.3f})",
            flush=True,
        )

    opt_hysteresis = dict(opt_unified)
    sp_pairs = factor_map["split_policy"]
    sp_cands = [winner_id if e == "__ANCHOR__" else e for _, e in sp_pairs]
    sp_best_eid, sp_best_dm = select_best_on_dev(sp_cands, all_done, dev_objective=dev_objective)
    sp_kind, sp_val = next(val for val, e in sp_pairs if (winner_id if e == "__ANCHOR__" else e) == sp_best_eid)
    if sp_kind == "hysteresis":
        opt_hysteresis["split_threshold"] = float(sp_val)
        opt_hysteresis["enable_split"] = True
    elif sp_kind == "wo_split":
        opt_hysteresis["split_threshold"] = None
        opt_hysteresis["enable_split"] = False
    print(
        f"  [Dev-10 Factor Best] {'split_policy':13s} -> {(sp_kind, sp_val)} "
        f"(from {sp_best_eid}, dev_score={sp_best_dm['dev_score']:.3f})",
        flush=True,
    )

    # Stage 3: Optimal Combined Verification + Component/Budget Frontier + Cross-Day Linking
    stage3_opt_specs = [
        _spec_from_params(
            "L5_optimal_unified",
            "L3_optimal",
            "L5_optimal",
            f"Optimal Unified ({_params_desc(opt_unified)})",
            opt_unified,
        )
    ]
    save_npz_ids = ["L5_optimal_unified"]
    has_distinct_hysteresis = opt_hysteresis != opt_unified
    if has_distinct_hysteresis:
        stage3_opt_specs.append(
            _spec_from_params(
                "L5_optimal_hysteresis",
                "L3_optimal",
                "L5_optimal",
                f"Optimal Hysteresis ({_params_desc(opt_hysteresis)})",
                opt_hysteresis,
            )
        )
        save_npz_ids.append("L5_optimal_hysteresis")

    print(f"\n=== Stage 3a: Optimal Combined Verification ({len(stage3_opt_specs)} combined config(s)) ===", flush=True)
    _exec(stage3_opt_specs, DATASET_BLOCKS, runs_dir, save_npz_ids=save_npz_ids)

    all_done = load_all_completed_runs(runs_dir)
    if has_distinct_hysteresis:
        best_opt_id, best_opt_dev = select_best_on_dev(
            ["L5_optimal_unified", "L5_optimal_hysteresis"], all_done, dev_objective=dev_objective
        )
        best_opt_params = opt_hysteresis if best_opt_id == "L5_optimal_hysteresis" else opt_unified
    else:
        best_opt_id = "L5_optimal_unified"
        best_opt_dev = pool_dev_blocks(
            all_done[best_opt_id].get("Event2012"),
            all_done[best_opt_id].get("Event2018"),
            dev_objective=dev_objective,
        )
        best_opt_params = opt_unified
    print(f">>> [Dev-10 Selected Best Optimal] {best_opt_id} | Dev10={best_opt_dev}", flush=True)

    stage3_check_specs = build_stage3_optimal_laya_specs(best_opt_params)
    print(f"\n=== Stage 3b: Component & Budget Frontier around {best_opt_id} ({len(stage3_check_specs)} specs) ===", flush=True)
    _exec(stage3_check_specs, DATASET_BLOCKS, runs_dir)

    all_done = load_all_completed_runs(runs_dir)
    cd_ids = [best_opt_id] if best_opt_id == "L5_optimal_unified" else ["L5_optimal_unified", best_opt_id]
    opt_cd = run_laya_optimal_cross_day(preloaded_ctx, runs_dir, out_dir, opt_exp_ids=cd_ids)
    md_path, csv_path = generate_laya_calibration_report(
        all_done,
        stage0_leaderboard,
        top1_form,
        top2_form,
        top1_ids,
        top2_ids,
        winner_id,
        winner_dev,
        factor_map,
        opt_unified,
        opt_hysteresis,
        best_opt_id,
        out_dir,
        model_id=model_id,
        opt_cross_day=opt_cd,
    )
    meta_out = {
        "top1_form": top1_form.form_id,
        "top2_form": top2_form.form_id,
        "stage1_winner_id": winner_id,
        "opt_unified": opt_unified,
        "opt_hysteresis": opt_hysteresis,
        "best_opt_id": best_opt_id,
    }
    return md_path, csv_path, meta_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-stage calibration & optimal hyperparameter search for Laya.")
    parser.add_argument("--datasets", type=str, default="Event2018,Event2012")
    parser.add_argument("--model", type=str, default=DEFAULT_LAYA_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--vegaml", action="store_true", help="Enable vegaml acceleration if supported.")
    parser.add_argument("--dev-objective", type=str, default="ami_nmi_ari", choices=DEV_OBJECTIVES)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "calibration_laya_multilingual"))
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    s0 = build_stage0_specs()
    print(f"=== Stage 0 Planned Screening: {len(STAGE0_FORMULATIONS)} formulations / {len(s0)} Dev-10 specs ===")
    for i, fdef in enumerate(STAGE0_FORMULATIONS, start=1):
        grid = thr_grid_for_mode(fdef.question_mode)
        print(f"  {i:2d}. {fdef.form_id:27s} | {fdef.label:42s} | thr_grid={len(grid)} pts ({grid[0]:.2f}..{grid[-1]:.2f})")
    print("Stage 1: Anchors (L0, L1_base_choice_t0p50, L1_base_noul_t0p50) + Full-37 Top-2 threshold curves")
    print("Stage 2: Full-37 one-factor synergy refinement (max_medoids, max_keywords, tau_lo, m_split, delta, k, use_rotation, split_policy)")
    print("Stage 3: L5_optimal_unified / L5_optimal_hysteresis + L4 component/budget frontier + M_06+ Cross-Day Linking")
    if args.dry_run:
        return

    out_dir = Path(args.out_dir)
    runs_dir = out_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    preloaded_ctx = {dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname]) for dname in datasets}
    scorer = LayaScorer(model_id=args.model, vegaml=bool(args.vegaml))
    pair_caches = {dname: PairScoreCache(out_dir / f"pair_cache_laya_{dname.lower()}.jsonl") for dname in datasets}

    md_path, csv_path, meta_out = run_laya_calibration_pipeline(
        preloaded_ctx,
        datasets,
        scorer,
        pair_caches,
        runs_dir,
        out_dir,
        model_id=args.model,
        batch_size=args.batch_size,
        dev_objective=args.dev_objective,
        force_rerun=args.force_rerun,
    )
    print(f"\nOptimal meta: {meta_out}\nMarkdown: {md_path}\nCSV: {csv_path}")


if __name__ == "__main__":
    main()
