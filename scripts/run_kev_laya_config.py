"""Full-37 runner for FRAG-SED x `jaredpalmer/kev-9b` reusing Laya's calibrated optimal configuration.

Unlike the Laya calibration suite, NO hyperparameter search or prompt ablation is repeated:
shared parameters directly inherit Laya's calibrated optimal configuration:
  - Formulation: `score / event / clean` (`use_rotation=False`)
  - Summary: `max_medoids=1, max_keywords=0` (Medoids-Only clean headers)
  - Thresholds & merge gates: `match_threshold=0.70, tau_lo=0.70, k=2`
  - Three Laya optimal variants + Step-0 anchor:
      1. `K0_step0_2dse`: Step 0 only (2D-SE, B=0)
      2. `K1_laya_opt_wo_split`: Laya Global #1 (`enable_split=False`)
      3. `K2_laya_opt_unified`: Laya Dev-10 Unified (`m_split=32, delta=0.18, enable_split=True`)
      4. `K3_laya_opt_hysteresis`: Laya Hysteresis (`m_split=32, delta=0.18, split_threshold=0.35`)
Kev-specific execution (backbone weights, LoRA + PointerHead, built-in calibrated temperature
`T=2.19`, System-One encoding, and adaptive BF16 / 4-bit NF4 precision) follows `jaredpalmer/kev-9b`.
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


_ABL = _load_script_module("run_ablation_reranker_kev_base", "run_ablation_reranker.py")
_CAL = _load_script_module("run_calibration_opt_reranker_kev_base", "run_calibration_opt_reranker.py")

DATASET_BLOCKS: Dict[str, List[int]] = _ABL.DATASET_BLOCKS
_prob_quantiles = _ABL._prob_quantiles
aggregate_per_block = _ABL.aggregate_per_block
load_all_completed_runs = _ABL.load_all_completed_runs
pool_two_datasets = _ABL.pool_two_datasets
prepare_dataset_context = _ABL.prepare_dataset_context

pool_dev_blocks = _CAL.pool_dev_blocks

from frag_sed.algorithm import run_frag_sed
from frag_sed.anonymizer import AnonymizationAuditStore
from frag_sed.cross_day import evaluate_cross_day_stream
from frag_sed.kev_client import DEFAULT_KEV_MODEL, KEV_QUANTIZATION_MODES, KevDecisionClient, KevScorer
from frag_sed.metrics import full_partition_audit
from frag_sed.reranker import PairScoreCache, make_frag_anonymized_prompt_builder

LAYA_ARCHIVED_REFERENCE_ROWS: Tuple[Dict[str, Any], ...] = (
    {
        "exp_id": "L4_opt_wo_split (Laya ref)",
        "setting": "laya-multilingual Global #1 (score/event/clean, w/o Split)",
        "en_ami_nmi_ari": "86.01 / 87.20 / 69.48",
        "fr_ami_nmi_ari": "75.27 / 76.20 / 54.35",
        "ho_ami_nmi_ari": "83.38 / 84.50 / 64.80",
        "full_ami_nmi_ari": "81.36 / 82.44 / 62.94",
        "mean3": "75.58",
        "calls": "335 (0/335)",
        "tokens": "79,831",
    },
    {
        "exp_id": "L5_optimal_unified (Laya ref)",
        "setting": "laya-multilingual Dev-10 Unified (ms=32, d=0.18, tau=0.70, k=2)",
        "en_ami_nmi_ari": "85.55 / 86.86 / 69.02",
        "fr_ami_nmi_ari": "75.12 / 76.14 / 53.96",
        "ho_ami_nmi_ari": "83.04 / 84.27 / 64.41",
        "full_ami_nmi_ari": "81.04 / 82.22 / 62.51",
        "mean3": "75.26",
        "calls": "788 (447/341)",
        "tokens": "139,514",
    },
    {
        "exp_id": "L5_optimal_hysteresis (Laya ref)",
        "setting": "laya-multilingual Hysteresis (ms=32, d=0.18, st=0.35, tau=0.70, k=2)",
        "en_ami_nmi_ari": "85.89 / 87.12 / 69.28",
        "fr_ami_nmi_ari": "75.12 / 76.10 / 53.79",
        "ho_ami_nmi_ari": "83.29 / 84.45 / 64.64",
        "full_ami_nmi_ari": "81.23 / 82.35 / 62.58",
        "mean3": "75.39",
        "calls": "785 (447/338)",
        "tokens": "139,598",
    },
)


@dataclass(frozen=True)
class KevRunSpec:
    exp_id: str
    group: str
    subtable: str
    label: str
    question_mode: str = "score"
    prompt_style: str = "event"
    state_style: str = "clean"
    use_rotation: bool = False
    match_threshold: float = 0.70
    split_threshold: Optional[float] = None
    total_budget: Optional[int] = None
    split_ratio: float = 0.20
    k: int = 2
    tau_lo: Optional[float] = 0.70
    m_split: int = 32
    delta: float = 0.18
    enable_split: bool = True
    enable_merge: bool = True
    use_cannot_link: bool = True
    merge_order: str = "utility"
    split_order: str = "suspicion"
    order_seed: int = 42
    max_medoids: int = 1
    max_keywords: int = 0
    use_idf_keywords: bool = True
    anon_mode: Optional[str] = None


def build_kev_laya_specs() -> List[KevRunSpec]:
    """Return the exact 4 runs inheriting Laya's optimal configurations (zero ablation)."""
    return [
        KevRunSpec(
            exp_id="K0_step0_2dse",
            group="K_laya_config",
            subtable="K_main",
            label="Step 0 only (2D-SE, B=0)",
            total_budget=0,
        ),
        KevRunSpec(
            exp_id="K1_laya_opt_wo_split",
            group="K_laya_config",
            subtable="K_main",
            label="Laya Global #1 (score/event/clean, med=1, kw=0, thr=0.70, tau=0.70, k=2, w/o Split)",
            enable_split=False,
            split_threshold=None,
        ),
        KevRunSpec(
            exp_id="K2_laya_opt_unified",
            group="K_laya_config",
            subtable="K_main",
            label="Laya Dev-10 Unified (score/event/clean, med=1, kw=0, thr=0.70, ms=32, d=0.18, tau=0.70, k=2)",
            enable_split=True,
            split_threshold=None,
        ),
        KevRunSpec(
            exp_id="K3_laya_opt_hysteresis",
            group="K_laya_config",
            subtable="K_main",
            label="Laya Hysteresis (score/event/clean, med=1, kw=0, thr=0.70, st=0.35, ms=32, d=0.18, tau=0.70, k=2)",
            enable_split=True,
            split_threshold=0.35,
        ),
    ]


def run_single_kev_experiment(
    spec: KevRunSpec,
    dataset_name: str,
    ctx: Dict[str, Any],
    blocks: Sequence[int],
    scorer: Any,
    pair_cache: PairScoreCache,
    runs_dir: Path,
    *,
    model_id: str = DEFAULT_KEV_MODEL,
    batch_size: Optional[int] = None,
    save_labels_npz: bool = True,
    force_rerun: bool = False,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Execute one `(KevRunSpec, dataset)` run with checkpoint resume and NPZ label saving."""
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
                    f"AMI/NMI/ARI={mf['ami']:.2f}/{mf['nmi']:.2f}/{mf['ari']:.2f}",
                    flush=True,
                )
            return cached_summary

    client = KevDecisionClient(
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
        "precision_tag": str(getattr(scorer, "precision_tag", "unknown")),
        "effective_temperature": float(getattr(scorer, "effective_temperature", 1.0)),
        "gpu_name": str(getattr(scorer, "gpu_name", "unknown")),
        "vram_gb": float(getattr(scorer, "vram_gb", 0.0)),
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
            f"[DONE] {spec.exp_id:24s} ({dataset_name}) | "
            f"AMI/NMI/ARI={mf['ami']:5.2f}/{mf['nmi']:5.2f}/{mf['ari']:5.2f} | {ho_str}"
            f"calls={summary['total_calls']:4d} tok={summary['total_tokens']:7,d} "
            f"cache={client.pair_cache_hits}/{client.pair_cache_hits + client.pair_cache_misses} "
            f"wall={summary['elapsed_wall_sec']:.1f}s",
            flush=True,
        )
    return summary


def run_kev_cross_day(
    preloaded_ctx: Dict[str, Dict[str, Any]],
    runs_dir: Path,
    out_dir: Path,
    opt_exp_ids: Sequence[str] = ("K1_laya_opt_wo_split", "K2_laya_opt_unified", "K3_laya_opt_hysteresis"),
    blocks_by_ds: Optional[Dict[str, Sequence[int]]] = None,
) -> Dict[str, Any]:
    """Run zero-token Cross-Day Longitudinal Linking (`M_06+`) for the 3 Kev Laya-config runs."""
    report: Dict[str, Any] = {}
    unique_ids = list(dict.fromkeys(opt_exp_ids))
    ds_blocks_map = blocks_by_ds or DATASET_BLOCKS
    for dname, blks in ds_blocks_map.items():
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
            active_blks = [bid for bid in blks if bid in ctx["ds"] and f"M_{bid:02d}" in opt_npz]
            if not any(bid >= 6 for bid in active_blks):
                continue
            opt_stream = [(bid, ctx["ds"][bid], ctx["emb"][bid], opt_npz[f"M_{bid:02d}"]) for bid in active_blks]
            cl_map = {
                bid: [tuple(p) for p in opt_json["per_block"].get(f"M_{bid:02d}", {}).get("cannot_pairs", [])]
                for bid in active_blks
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

    out_path = out_dir / "K_optimal_cross_day_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _mean3_pooled(p37: Dict[str, Any]) -> float:
    return round((float(p37["ami"]) + float(p37["nmi"]) + float(p37["ari"])) / 3.0, 2)


def _format_ami_nmi_ari(metrics_dict: Optional[Dict[str, Any]]) -> str:
    if not metrics_dict:
        return "-"
    return f"{metrics_dict['ami']:.2f} / {metrics_dict['nmi']:.2f} / {metrics_dict['ari']:.2f}"


def _format_prob_q(qdict: Optional[Dict[str, Any]]) -> str:
    if not qdict:
        return "-"
    return f"{qdict['p25']:.2f}/{qdict['p50']:.2f}/{qdict['p75']:.2f}"


def generate_kev_report(
    all_results: Dict[str, Dict[str, Dict[str, Any]]],
    out_dir: Path,
    *,
    model_id: str = DEFAULT_KEV_MODEL,
    scorer: Optional[Any] = None,
    opt_cross_day: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Generate Markdown, CSV, and metadata reports for the Kev-9B Laya-config evaluation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered_ids = [sp.exp_id for sp in build_kev_laya_specs() if sp.exp_id in all_results]

    sample_ds: Optional[Dict[str, Any]] = None
    for eid in ordered_ids:
        for dname in ("Event2018", "Event2012"):
            if dname in all_results[eid]:
                sample_ds = all_results[eid][dname]
                break
        if sample_ds is not None:
            break

    prec_tag = str(
        getattr(scorer, "precision_tag", sample_ds.get("precision_tag", "unknown") if sample_ds else "unknown")
    )
    eff_temp = float(
        getattr(scorer, "effective_temperature", sample_ds.get("effective_temperature", 2.19) if sample_ds else 2.19)
    )
    gpu_name = str(getattr(scorer, "gpu_name", sample_ds.get("gpu_name", "unknown") if sample_ds else "unknown"))
    vram_gb = float(getattr(scorer, "vram_gb", sample_ds.get("vram_gb", 0.0) if sample_ds else 0.0))

    csv_rows: List[Dict[str, Any]] = []
    md_rows: List[Tuple[str, str, Dict[str, Any], float]] = []

    for eid in ordered_ids:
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
        wall_s = round(
            float(en.get("elapsed_wall_sec", 0.0) if en else 0.0)
            + float(fr.get("elapsed_wall_sec", 0.0) if fr else 0.0),
            2,
        )
        en_s = _format_ami_nmi_ari(en["mean_full"] if en else None)
        fr_s = _format_ami_nmi_ari(fr["mean_full"] if fr else None)
        en_q = _format_prob_q(en.get("prob_quantiles") if en and eid != "K0_step0_2dse" else None)
        fr_q = _format_prob_q(fr.get("prob_quantiles") if fr and eid != "K0_step0_2dse" else None)

        line = (
            f"| `{eid}` | {ref['label']} | {en_s} | {fr_s} | {_format_ami_nmi_ari(p27)} | "
            f"{_format_ami_nmi_ari(p37)} | {m3:.2f} | {p37['total_calls']} ({sp_c}/{mg_c}) | "
            f"{p37['total_tokens']:,} | {wall_s:.1f} | {en_q} / {fr_q} |"
        )
        md_rows.append((eid, line, p37, m3))

        csv_rows.append(
            {
                "exp_id": eid,
                "label": ref["label"],
                "decision_model": model_id,
                "precision_tag": ref.get("precision_tag", prec_tag),
                "effective_temperature": ref.get("effective_temperature", eff_temp),
                "dev10_score": dev10["dev_score"],
                "dev10_ami": dev10["ami"],
                "dev10_nmi": dev10["nmi"],
                "dev10_ari": dev10["ari"],
                "en2012_full_ami": en["mean_full"]["ami"] if en else "",
                "en2012_full_nmi": en["mean_full"]["nmi"] if en else "",
                "en2012_full_ari": en["mean_full"]["ari"] if en else "",
                "en2012_ho_ami": en["mean_held_out"].get("ami", "") if en and en.get("mean_held_out") else "",
                "en2012_ho_ari": en["mean_held_out"].get("ari", "") if en and en.get("mean_held_out") else "",
                "fr2018_full_ami": fr["mean_full"]["ami"] if fr else "",
                "fr2018_full_nmi": fr["mean_full"]["nmi"] if fr else "",
                "fr2018_full_ari": fr["mean_full"]["ari"] if fr else "",
                "fr2018_ho_ami": fr["mean_held_out"].get("ami", "") if fr and fr.get("mean_held_out") else "",
                "fr2018_ho_ari": fr["mean_held_out"].get("ari", "") if fr and fr.get("mean_held_out") else "",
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
                "elapsed_wall_sec": wall_s,
            }
        )

    non_zero_rows = [(eid, m3, p37["ari"]) for eid, _ln, p37, m3 in md_rows if eid != "K0_step0_2dse"]
    if non_zero_rows:
        best_kev_id = max(non_zero_rows, key=lambda x: (x[1], x[2], x[0]))[0]
    else:
        best_kev_id = ordered_ids[0] if ordered_ids else "K1_laya_opt_wo_split"

    best_row_csv = next((r for r in csv_rows if r["exp_id"] == best_kev_id), csv_rows[0] if csv_rows else {})

    md: List[str] = [
        f"# FRAG-SED x `{model_id}` (Laya Calibrated Configuration) Experiment Report",
        "",
        "## 1. Experimental Setup & Inherited Laya Hyperparameters",
        "",
        f"- **Decision Model**: `{model_id}` (`Qwen/Qwen3.5-9B-Base` + LoRA r=16 + `PointerHead`)",
        f"- **Runtime GPU / Precision**: `{gpu_name}` (`{vram_gb:.2f} GB` VRAM) | `precision_tag={prec_tag}` | calibrated `temperature={eff_temp:.4f}` | `completion_tokens=0`",
        "- **Inherited Laya Optimal Shared Hyperparameters (Zero Re-Ablation)**:",
        "  - `question_mode = \"score\"`, `prompt_style = \"event\"`, `state_style = \"clean\"`, `use_rotation = False`",
        "  - `max_medoids = 1`, `max_keywords = 0` (Medoids-Only clean headers)",
        "  - `match_threshold = 0.70`, `tau_lo = 0.70`, `k = 2`",
        "  - Evaluated variants: `K1_laya_opt_wo_split` (`enable_split=False`), `K2_laya_opt_unified` (`m_split=32, delta=0.18`), `K3_laya_opt_hysteresis` (`m_split=32, delta=0.18, split_threshold=0.35`)",
        f"- **Best Kev-9B Configuration (Pooled-37 3-Mean)**: `{best_kev_id}` "
        f"(Pooled-37 AMI/NMI/ARI=`{best_row_csv.get('pooled37_ami', '-')}/{best_row_csv.get('pooled37_nmi', '-')}/{best_row_csv.get('pooled37_ari', '-')}`, "
        f"Pooled-27 HO=`{best_row_csv.get('pooled27_ami', '-')}/{best_row_csv.get('pooled27_nmi', '-')}/{best_row_csv.get('pooled27_ari', '-')}`)",
        "",
        "## 2. Full-37 & Held-Out Summary vs Laya Archived Reference",
        "",
        "| Exp ID | Setting | EN2012 Full (AMI/NMI/ARI) | FR2018 Full (AMI/NMI/ARI) | Pooled-27 HO (AMI/NMI/ARI) | Pooled-37 Full (AMI/NMI/ARI) | 3-Mean | Calls (Sp/Mg) | Input Tokens | Wall(s) | Probs p25/p50/p75 (EN / FR) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _eid, line, _p37, _m3 in md_rows:
        md.append(line)
    for lref in LAYA_ARCHIVED_REFERENCE_ROWS:
        md.append(
            f"| `{lref['exp_id']}` | {lref['setting']} | {lref['en_ami_nmi_ari']} | {lref['fr_ami_nmi_ari']} | "
            f"{lref['ho_ami_nmi_ari']} | {lref['full_ami_nmi_ari']} | {lref['mean3']} | "
            f"{lref['calls']} | {lref['tokens']} | - | - |"
        )
    md.append("")

    # Section 3: Error Transition & Truncation Audit
    md.append("## 3. Error Transition & Safety Audit")
    md.append("")
    md.append("| Exp ID | Dataset | `delta_AMI` (vs Step 0) | Net FS Reduction | Net FM Reduction | Split Accepted / Calls | Merge Ops / Calls | Shown % | Trunc Pairs / Parse Err |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for eid in ordered_ids:
        if eid == "K0_step0_2dse":
            continue
        for dname in ("Event2018", "Event2012"):
            s = all_results[eid].get(dname)
            if not s:
                continue
            mf = s["mean_full"]
            md.append(
                f"| `{eid}` | `{dname}` | {mf['delta_ami']:+.2f} | {mf['net_fs_reduction']:+,} | {mf['net_fm_reduction']:+,} | "
                f"{s['split_accepted']} / {s['split_calls']} | {s['merge_ops']} / {s['merge_calls']} | "
                f"{mf['shown_pct']:.2f}% | {s.get('truncated_pairs', 0)} / {s.get('total_parse_errors', 0)} |"
            )
    md.append("")

    # Section 4: Per-Block Breakdown for Best Kev-9B Run
    if best_kev_id in all_results:
        md.append(f"## 4. Per-Block Breakdown for Best Kev-9B Configuration (`{best_kev_id}`)")
        md.append("")
        for dname in ("Event2018", "Event2012"):
            s = all_results[best_kev_id].get(dname)
            if not s:
                continue
            md.append(f"### 4.{1 if dname == 'Event2018' else 2} {dname}")
            md.append("")
            md.append("| Block | N | K* | K_0 | K_f | AMI | NMI | ARI | Split (calls/acc) | Merge (calls/ops) | Input Tokens |")
            md.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for bname, b in s["per_block"].items():
                au = b["audit"]
                md.append(
                    f"| `{bname}` | {au['n_posts']} | {au['n_true_events']} | {b['n_init_frags']} | {b['n_final_clusters']} | "
                    f"{b['ami']:.2f} | {b['nmi']:.2f} | {b['ari']:.2f} | "
                    f"{b['split_calls']} / {b['split_accepted']} | {b['merge_calls']} / {b['merge_ops']} | {b['tokens']:,} |"
                )
            md.append("")

    # Section 5: Cross-Day Longitudinal Linking
    if opt_cross_day:
        md.append("## 5. Zero-Token Cross-Day Longitudinal Linking (`M_06+`)")
        md.append("")
        md.append("| Dataset | Source | Linking Mode | tau_proto | G-AMI | G-ARI | G-Micro-B3 | G-Macro-B3 | G-Tail-B3 | Pred Events |")
        md.append("| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for dname, rows in opt_cross_day.items():
            for r in rows:
                md.append(
                    f"| `{dname}` | `{r['source']}` | `{r['mode']}` | {r['tau_proto']:.2f} | "
                    f"{r['g_ami']:.2f} | {r['g_ari']:.2f} | {r['g_mic_b3']:.2f} | "
                    f"{r['g_mac_b3']:.2f} | {r['g_tail_b3']:.2f} | {r['n_pred_events']} |"
                )
        md.append("")

    md_path = out_dir / "kev_9b_laya_config_summary.md"
    md_path.write_text("\n".join(md), encoding="utf-8")

    csv_path = out_dir / "kev_9b_laya_config_summary.csv"
    if csv_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    meta_out: Dict[str, Any] = {
        "model_id": model_id,
        "precision_tag": prec_tag,
        "effective_temperature": eff_temp,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "inherited_laya_shared": {
            "question_mode": "score",
            "prompt_style": "event",
            "state_style": "clean",
            "use_rotation": False,
            "max_medoids": 1,
            "max_keywords": 0,
            "match_threshold": 0.70,
            "tau_lo": 0.70,
            "k": 2,
            "m_split": 32,
            "delta": 0.18,
            "hysteresis_split_threshold": 0.35,
        },
        "best_kev_id": best_kev_id,
        "best_kev_metrics": best_row_csv,
    }
    (out_dir / "kev_9b_laya_config_meta.json").write_text(
        json.dumps(meta_out, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return md_path, csv_path, meta_out


def run_kev_laya_pipeline(
    preloaded_ctx: Dict[str, Dict[str, Any]],
    datasets: Sequence[str],
    scorer: Any,
    pair_caches: Dict[str, PairScoreCache],
    runs_dir: Path,
    out_dir: Path,
    *,
    model_id: str = DEFAULT_KEV_MODEL,
    batch_size: Optional[int] = None,
    force_rerun: bool = False,
    sync_cb: Optional[Callable[[str], None]] = None,
    blocks_by_ds: Optional[Dict[str, List[int]]] = None,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Run all 4 Kev-9B Laya-config experiments + Cross-Day Linking + reporting."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = build_kev_laya_specs()
    ds_blocks = blocks_by_ds or DATASET_BLOCKS

    for idx, sp in enumerate(specs, start=1):
        print(f"\n--- ({idx}/{len(specs)}) {sp.exp_id}: {sp.label} ---", flush=True)
        for dname in datasets:
            if dname not in preloaded_ctx:
                continue
            res = run_single_kev_experiment(
                sp,
                dname,
                preloaded_ctx[dname],
                ds_blocks[dname],
                scorer,
                pair_caches[dname],
                runs_dir,
                model_id=model_id,
                batch_size=batch_size,
                save_labels_npz=(sp.exp_id != "K0_step0_2dse"),
                force_rerun=force_rerun,
            )
            if sync_cb is not None and res.get("pair_cache_misses", 0) > 0:
                sync_cb(dname)

    all_done = load_all_completed_runs(runs_dir)
    opt_cd = run_kev_cross_day(
        preloaded_ctx,
        runs_dir,
        out_dir,
        opt_exp_ids=("K1_laya_opt_wo_split", "K2_laya_opt_unified", "K3_laya_opt_hysteresis"),
        blocks_by_ds=ds_blocks,
    )
    md_path, csv_path, meta_out = generate_kev_report(
        all_done,
        out_dir,
        model_id=model_id,
        scorer=scorer,
        opt_cross_day=opt_cd,
    )
    return md_path, csv_path, meta_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run FRAG-SED x jaredpalmer/kev-9b on Full-37 reusing Laya's calibrated optimal configs."
    )
    parser.add_argument("--datasets", type=str, default="Event2018,Event2012")
    parser.add_argument("--model", type=str, default=DEFAULT_KEV_MODEL)
    parser.add_argument("--quantization", type=str, choices=KEV_QUANTIZATION_MODES, default="auto")
    parser.add_argument("--temperature", type=float, default=None, help="Override head temperature (None = use head.pt)")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "kev_9b_laya_config"))
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    specs = build_kev_laya_specs()
    print(f"=== FRAG-SED x {args.model} (Laya Calibrated Optimal Config, {len(specs)} runs x {datasets}) ===")
    print(
        f"Quantization={args.quantization} | Temperature={'head.pt (auto)' if args.temperature is None else args.temperature}"
    )
    for idx, sp in enumerate(specs, start=1):
        print(
            f"  {idx}. {sp.exp_id:24s} | mode={sp.question_mode}:{sp.prompt_style}:{sp.state_style} "
            f"med={sp.max_medoids} kw={sp.max_keywords} thr={sp.match_threshold:.2f} "
            f"st={sp.split_threshold} tau={sp.tau_lo} k={sp.k} split={sp.enable_split}"
        )
    if args.dry_run:
        return

    out_dir = Path(args.out_dir)
    runs_dir = out_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    preloaded_ctx = {dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname]) for dname in datasets}
    scorer = KevScorer(
        model_id=args.model,
        quantization=args.quantization,
        temperature=args.temperature,
    )
    pair_caches = {dname: PairScoreCache(out_dir / f"pair_cache_kev_{dname.lower()}.jsonl") for dname in datasets}

    md_path, csv_path, meta_out = run_kev_laya_pipeline(
        preloaded_ctx,
        datasets,
        scorer,
        pair_caches,
        runs_dir,
        out_dir,
        model_id=args.model,
        batch_size=args.batch_size,
        force_rerun=args.force_rerun,
    )
    print(f"\nMeta: {json.dumps(meta_out, indent=2, ensure_ascii=False)}\nMarkdown: {md_path}\nCSV: {csv_path}")


if __name__ == "__main__":
    main()
