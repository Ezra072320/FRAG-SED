"""Local API + CPU supplemental runner for Chapter 5 experiments.

Executes the local supplemental suites prior to rewriting Chapter 5:
  1. `coarse_wo_merge`: Symmetric `R2_stress_coarse_kmeans_q5_wo_merge` across Full-37
     reusing archived `coarse_kmeans` Step-0 partitions and existing Step-1 caches.
  2. `tau_lo_sweep`: Full-37 sensitivity sweep of `tau_lo` in `{0.70, 0.65, 0.60, 0.40, 0.35}`
     around `Q5_optimal`, preloading all archived `Qwen3-8B` caches through R3 so that
     combined with archived `{0.45, 0.50, 0.55}` it forms an 8-point `{0.35..0.70}` curve.
  3. `delta_sweep`: Full-37 sensitivity sweep of `delta` in `{0.00, 0.06, 0.18, 0.24, 0.30, 0.36, 0.42, 0.48}`
     around `Q5_optimal` (`delta=0.12`), forming a 9-point `{0.00..0.48}` curve.
  4. `q5_cold_full37`: Genuine cold-cache (`cached_calls == 0`) Full-37 runtime benchmark
     of `Q5_optimal` (`Qwen/Qwen3-8B` via API) + local cold Step-0 timing (`embed + graph + 2D-SE`).

Consolidates all local supplemental outputs and matching archived anchors into:
`docs/results/ch5_supplements/ch5_local_supplements_summary.json`.
"""

from __future__ import annotations

import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


_Q8B = _load_script_module("run_cal_q8b_ch5_base", "run_calibration_opt_qwen3_8b.py")
_R2 = _load_script_module("run_r2_ch5_base", "run_r2_paper_hardening.py")

DATASET_BLOCKS: Dict[str, List[int]] = _Q8B.DATASET_BLOCKS
Qwen8BSpec = _Q8B.Qwen8BSpec
aggregate_per_block = _Q8B.aggregate_per_block
prepare_dataset_context = _Q8B.prepare_dataset_context
run_spec_with_init = _R2.run_spec_with_init
_load_or_build_local_step0 = _R2._load_or_build_local_step0
_write_json_atomic = _R2._write_json_atomic

from frag_sed.credentials import load_provider_key
from frag_sed.data import load_socialed_npy, split_daily_blocks
from frag_sed.embeddings import encode_texts_hf
from frag_sed.graph import build_message_graph
from frag_sed.ledger import TokenLedger
from frag_sed.llm_client import BudgetedLLMClient
from frag_sed.metrics import full_partition_audit, weighted_block_average
from frag_sed.structural_entropy import solve_2d_se

ALL_SUITES = ("coarse_wo_merge", "tau_lo_sweep", "delta_sweep", "q5_cold_full37")
TAU_LO_NEW_VALUES: Tuple[float, ...] = (0.70, 0.65, 0.60, 0.40, 0.35)
TAU_LO_ALL_VALUES: Tuple[float, ...] = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
DELTA_NEW_VALUES: Tuple[float, ...] = (0.00, 0.06, 0.18, 0.24, 0.30, 0.36, 0.42, 0.48)
DELTA_ALL_VALUES: Tuple[float, ...] = (0.00, 0.06, 0.12, 0.18, 0.24, 0.30, 0.36, 0.42, 0.48)


def _q5_base_kw() -> Dict[str, Any]:
    return dict(
        prompt_style="inclusive_story",
        max_medoids=2,
        max_keywords=0,
        k=1,
        tau_lo=0.50,
        m_split=8,
        delta=0.12,
    )


def _tau_tag(val: float) -> str:
    return f"{float(val):.2f}".replace(".", "p")


def create_preloaded_client(
    dataset_name: str,
    out_dir: Path,
    *,
    provider: str = "siliconflow",
    model_override: Optional[str] = None,
    pace_sec: float = 0.04,
) -> BudgetedLLMClient:
    """Create a ledger-backed client preloading ALL archived Qwen3-8B caches through R3."""
    base_url, def_model, api_key = load_provider_key(provider)
    model_name = model_override or def_model
    dlow = dataset_name.lower()

    extra_dirs: List[Path] = []
    for cand in (
        ROOT / "results" / f"full_{dlow}_m01_m21" / "ledgers" / "shared_cache.jsonl",
        ROOT / "results" / f"full_{dlow}_m01_m16" / "ledgers" / "shared_cache.jsonl",
        ROOT / "results" / "calibration_qwen3_8b" / "ledgers" / f"shared_cache_{dlow}.jsonl",
        ROOT / "results" / "p0_p1_qwen3_8b" / "ledgers" / f"shared_cache_{dlow}.jsonl",
        ROOT / "results" / "r2_paper_hardening" / "ledgers" / f"shared_cache_{dlow}.jsonl",
        ROOT / "results" / "r3_journal_revision" / "ledgers" / f"shared_cache_{dlow}.jsonl",
    ):
        if cand.exists():
            extra_dirs.append(cand)

    ledger_dir = out_dir / "ledgers" / f"{dlow}_session"
    shared_cache = out_dir / "ledgers" / f"shared_cache_{dlow}.jsonl"
    ledger = TokenLedger(
        ledger_dir,
        extra_cache_dirs=extra_dirs or None,
        shared_cache_file=shared_cache,
    )
    return BudgetedLLMClient(
        model=model_name,
        ledger=ledger,
        base_url=base_url,
        api_key=api_key,
        temperature=0.0,
        max_tokens=384,
        timeout_sec=60.0,
        use_json_mode=True,
        enable_thinking=False,
        min_pace_sec=pace_sec,
    )


def create_isolated_cold_client(
    dataset_name: str,
    cold_ledger_root: Path,
    *,
    provider: str = "siliconflow",
    model_override: Optional[str] = None,
    pace_sec: float = 0.04,
) -> BudgetedLLMClient:
    """Create a strictly isolated empty TokenLedger client guaranteeing zero cache hits."""
    base_url, def_model, api_key = load_provider_key(provider)
    model_name = model_override or def_model
    dlow = dataset_name.lower()
    ledger_dir = cold_ledger_root / f"{dlow}_session"
    if ledger_dir.exists():
        shutil.rmtree(ledger_dir)
    ledger = TokenLedger(ledger_dir, extra_cache_dirs=None, shared_cache_file=None)
    return BudgetedLLMClient(
        model=model_name,
        ledger=ledger,
        base_url=base_url,
        api_key=api_key,
        temperature=0.0,
        max_tokens=384,
        timeout_sec=60.0,
        use_json_mode=True,
        enable_thinking=False,
        min_pace_sec=pace_sec,
    )


def build_ch5_local_plan(suite: str = "all") -> Dict[str, Any]:
    """Build deterministic execution plan for requested Chapter 5 local suites."""
    reqs = ALL_SUITES if suite == "all" else (suite,)
    for s in reqs:
        if s not in ALL_SUITES:
            raise ValueError(f"Unsupported suite={s!r}; expected one of {ALL_SUITES + ('all',)}")

    q5_kw = _q5_base_kw()
    plan: Dict[str, Any] = {
        "coarse_wo_merge_spec": None,
        "tau_lo_specs": [],
        "delta_specs": [],
        "run_q5_cold": "q5_cold_full37" in reqs,
    }
    if "coarse_wo_merge" in reqs:
        plan["coarse_wo_merge_spec"] = Qwen8BSpec(
            exp_id="R2_stress_coarse_kmeans_q5_wo_merge",
            group="R2_coarse_stress",
            subtable="R2_coarse_stress",
            label="Stress coarse_kmeans: Q5 w/o Merge (Split only)",
            enable_split=True,
            enable_merge=False,
            **q5_kw,
        )
    if "tau_lo_sweep" in reqs:
        plan["tau_lo_specs"] = [
            Qwen8BSpec(
                exp_id=f"Q5_tau{_tau_tag(t)}",
                group="R2_sens",
                subtable="R2_sens_tau",
                label=f"Q5 tau_lo={t:.2f}",
                **{**q5_kw, "tau_lo": float(t)},
            )
            for t in TAU_LO_NEW_VALUES
        ]
    if "delta_sweep" in reqs:
        plan["delta_specs"] = [
            Qwen8BSpec(
                exp_id=f"Q5_delta{_tau_tag(d)}",
                group="R2_sens",
                subtable="R2_sens_delta",
                label=f"Q5 delta={d:.2f}",
                **{**q5_kw, "delta": float(d)},
            )
            for d in DELTA_NEW_VALUES
        ]
    return plan


def measure_local_cold_step0(
    dataset_name: str,
    blocks: Sequence[int],
    runs_dir: Path,
    docs_runs_dir: Path,
    *,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """Measure fresh cold-cache Step-0 (embed + graph + 2D-SE) across all blocks of a dataset."""
    import torch

    dlow = dataset_name.lower()
    out_json = runs_dir / f"Ch5_step0_cold_local_{dlow}.json"
    docs_json = docs_runs_dir / f"Ch5_step0_cold_local_{dlow}.json"
    target_blocks = [int(b) for b in blocks]

    if out_json.exists() and not force_rerun:
        cached = json.loads(out_json.read_text(encoding="utf-8"))
        if list(cached.get("blocks", [])) == target_blocks:
            _write_json_atomic(docs_json, cached)
            print(
                f"[SKIP/RESUME] Step0 Cold ({dataset_name}) | total={cached['step0_total_sec']:.2f}s",
                flush=True,
            )
            return cached

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    em = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        if "2018" in dataset_name
        else "sentence-transformers/all-MiniLM-L6-v2"
    )
    ds_full = load_socialed_npy(dataset_name, sort_chronologically=True)
    splits = split_daily_blocks(ds_full, merge_initial_days=7, min_block_size=200)

    t_ld = time.perf_counter()
    _ = encode_texts_hf(["warmup"], model_name=em, batch_size=2, max_length=64, device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    embed_load_sec = round(time.perf_counter() - t_ld, 3)

    per_block: Dict[str, Any] = {}
    for bid in target_blocks:
        _bname, bidx = splits[bid]
        sd = ds_full.subset(bidx, name_suffix=f"_M{bid:02d}")
        t_e0 = time.perf_counter()
        emb = encode_texts_hf(sd.texts, model_name=em, batch_size=64, max_length=256, device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        embed_sec = time.perf_counter() - t_e0

        t_g0 = time.perf_counter()
        g = build_message_graph(sd, emb, knn_k=15, knn_sim_threshold=0.50, attr_alpha=0.50, compute_non_entity_tfidf=False)
        graph_sec = time.perf_counter() - t_g0

        t_se0 = time.perf_counter()
        lbl0, _ = solve_2d_se(g.adj, refine_moves=True)
        se_sec = time.perf_counter() - t_se0

        au = full_partition_audit(sd.labels, lbl0)
        tot_sec = embed_sec + graph_sec + se_sec
        per_block[f"M_{bid:02d}"] = {
            "n_posts": int(len(sd)),
            "ari": round(au["ari"] * 100.0, 2),
            "nmi": round(au["nmi"] * 100.0, 2),
            "ami": round(au["ami"] * 100.0, 2),
            "embed_sec": round(embed_sec, 3),
            "graph_sec": round(graph_sec, 3),
            "se_sec": round(se_sec, 3),
            "step0_total_sec": round(tot_sec, 3),
            "audit": au,
        }

    all_keys = [f"M_{b:02d}" for b in target_blocks]
    ho_keys = [f"M_{b:02d}" for b in target_blocks if b >= 6]
    summary = {
        "exp_id": f"Ch5_step0_cold_local",
        "dataset": dataset_name,
        "embed_model": em,
        "device": gpu_name,
        "embed_model_load_sec": embed_load_sec,
        "blocks": target_blocks,
        "mean_full": aggregate_per_block(per_block, all_keys),
        "mean_held_out": aggregate_per_block(per_block, ho_keys),
        "embed_total_sec": round(sum(per_block[k]["embed_sec"] for k in all_keys), 3),
        "graph_total_sec": round(sum(per_block[k]["graph_sec"] for k in all_keys), 3),
        "se_total_sec": round(sum(per_block[k]["se_sec"] for k in all_keys), 3),
        "step0_total_sec": round(sum(per_block[k]["step0_total_sec"] for k in all_keys), 3),
        "per_block": per_block,
    }
    _write_json_atomic(out_json, summary)
    _write_json_atomic(docs_json, summary)
    print(
        f"[DONE] Step0 Cold ({dataset_name}, {gpu_name}) | "
        f"embed={summary['embed_total_sec']:.2f}s graph={summary['graph_total_sec']:.2f}s "
        f"2DSE={summary['se_total_sec']:.2f}s total={summary['step0_total_sec']:.2f}s",
        flush=True,
    )
    return summary


def _pool_37_from_pair(j_en: Dict[str, Any], j_fr: Dict[str, Any]) -> Dict[str, Any]:
    """Compute Pooled-27 HO and Pooled-37 macro metrics plus totals from EN+FR jsons."""
    en_keys = [f"M_{b:02d}" for b in range(1, 22)]
    fr_keys = [f"M_{b:02d}" for b in range(1, 17)]
    en_ho = [f"M_{b:02d}" for b in range(6, 22)]
    fr_ho = [f"M_{b:02d}" for b in range(6, 17)]

    def _agg(recs: List[Dict[str, Any]]) -> Dict[str, float]:
        n = max(1, len(recs))
        return {
            m: round(sum(r["audit"][m] * 100.0 for r in recs) / n, 2)
            for m in ("ami", "nmi", "ari")
        }

    recs_en = [j_en["per_block"][k] for k in en_keys]
    recs_fr = [j_fr["per_block"][k] for k in fr_keys]
    recs_ho = [j_en["per_block"][k] for k in en_ho] + [j_fr["per_block"][k] for k in fr_ho]
    recs_all = recs_en + recs_fr

    calls = sum(int(r.get("calls", r.get("total_calls", 0))) for r in recs_all)
    tokens = sum(int(r.get("tokens", r.get("total_tokens", 0))) for r in recs_all)
    sp_calls = sum(int(r.get("split_calls", 0)) for r in recs_all)
    sp_acc = sum(int(r.get("split_accepted", 0)) for r in recs_all)
    mg_calls = sum(int(r.get("merge_calls", 0)) for r in recs_all)
    mg_ops = sum(int(r.get("merge_ops", 0)) for r in recs_all)
    return {
        "event2012_full": _agg(recs_en),
        "event2018_full": _agg(recs_fr),
        "pooled27_ho": _agg(recs_ho),
        "pooled37_full": _agg(recs_all),
        "calls": calls,
        "split_calls": sp_calls,
        "split_accepted": sp_acc,
        "merge_calls": mg_calls,
        "merge_ops": mg_ops,
        "tokens": tokens,
        "live_calls": int(j_en.get("live_calls", 0)) + int(j_fr.get("live_calls", 0)),
        "cached_calls": int(j_en.get("cached_calls", 0)) + int(j_fr.get("cached_calls", 0)),
    }


def _find_json(eid: str, dname: str, search_dirs: Sequence[Path]) -> Optional[Dict[str, Any]]:
    fname = f"{eid}_{dname.lower()}.json"
    for d in search_dirs:
        p = d / fname
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def build_consolidated_summary(docs_runs_dir: Path) -> Dict[str, Any]:
    """Assemble consolidated coarse ablation, 8-point tau_lo curve, and cold Q5 timing."""
    dr = ROOT / "docs" / "results"
    search_dirs = (
        docs_runs_dir,
        dr / "r2_paper_hardening" / "runs",
        dr / "calibration_qwen3_8b",
    )

    coarse_rows = []
    for eid in (
        "R2_stress_coarse_kmeans_step0",
        "R2_stress_coarse_kmeans_q5_full",
        "R2_stress_coarse_kmeans_q5_wo_split",
        "R2_stress_coarse_kmeans_q5_wo_merge",
    ):
        je = _find_json(eid, "Event2012", search_dirs)
        jf = _find_json(eid, "Event2018", search_dirs)
        if je and jf:
            row = _pool_37_from_pair(je, jf)
            row["exp_id"] = eid
            coarse_rows.append(row)

    tau_rows = []
    for t in TAU_LO_ALL_VALUES:
        eid = "Q5_optimal_full37" if abs(t - 0.50) < 1e-9 else f"Q5_tau{_tau_tag(t)}"
        je = _find_json(eid, "Event2012", search_dirs)
        jf = _find_json(eid, "Event2018", search_dirs)
        if je and jf:
            row = _pool_37_from_pair(je, jf)
            row["tau_lo"] = t
            row["exp_id"] = eid
            tau_rows.append(row)

    delta_rows = []
    for d in DELTA_ALL_VALUES:
        eid = "Q5_optimal_full37" if abs(d - 0.12) < 1e-9 else f"Q5_delta{_tau_tag(d)}"
        je = _find_json(eid, "Event2012", search_dirs)
        jf = _find_json(eid, "Event2018", search_dirs)
        if je and jf:
            row = _pool_37_from_pair(je, jf)
            row["delta"] = d
            row["exp_id"] = eid
            delta_rows.append(row)

    s0_en = _find_json("Ch5_step0_cold_local", "Event2012", (docs_runs_dir,))
    s0_fr = _find_json("Ch5_step0_cold_local", "Event2018", (docs_runs_dir,))
    q5c_en = _find_json("Ch5_Q5_optimal_cold", "Event2012", (docs_runs_dir,))
    q5c_fr = _find_json("Ch5_Q5_optimal_cold", "Event2018", (docs_runs_dir,))

    cold_timing: Dict[str, Any] = {}
    if s0_en and s0_fr:
        s0_l3 = (
            s0_en["per_block"]["M_01"]["step0_total_sec"]
            + s0_fr["per_block"]["M_01"]["step0_total_sec"]
            + s0_en["per_block"]["M_07"]["step0_total_sec"]
        )
        cold_timing["step0"] = {
            "device": s0_en.get("device"),
            "embed_model_load_sec": {
                "Event2012": s0_en.get("embed_model_load_sec"),
                "Event2018": s0_fr.get("embed_model_load_sec"),
            },
            "full37_embed_sec": round(s0_en["embed_total_sec"] + s0_fr["embed_total_sec"], 3),
            "full37_graph_2dse_sec": round(
                s0_en["graph_total_sec"] + s0_en["se_total_sec"] + s0_fr["graph_total_sec"] + s0_fr["se_total_sec"],
                3,
            ),
            "full37_step0_sec": round(s0_en["step0_total_sec"] + s0_fr["step0_total_sec"], 3),
            "largest3_step0_sec": round(s0_l3, 3),
        }

    if q5c_en and q5c_fr:
        pooled = _pool_37_from_pair(q5c_en, q5c_fr)
        all_blks = list(q5c_en["per_block"].values()) + list(q5c_fr["per_block"].values())
        l3_blks = [q5c_en["per_block"]["M_01"], q5c_fr["per_block"]["M_01"], q5c_en["per_block"]["M_07"]]
        sum_llm_cpu = sum(float(b.get("llm_api_sec", 0.0)) + float(b.get("router_cpu_sec", 0.0)) for b in all_blks)
        sum_api_cpu = sum(float(b.get("api_wall_sec", 0.0)) + float(b.get("router_cpu_sec", 0.0)) for b in all_blks)
        sum_blk_wall = sum(float(b.get("total_wall_sec", 0.0)) for b in all_blks)
        batch_wall = float(q5c_en.get("elapsed_wall_sec", 0.0)) + float(q5c_fr.get("elapsed_wall_sec", 0.0))
        l3_llm_cpu = sum(float(b.get("llm_api_sec", 0.0)) + float(b.get("router_cpu_sec", 0.0)) for b in l3_blks)
        l3_blk_wall = sum(float(b.get("total_wall_sec", 0.0)) for b in l3_blks)
        s0_full = cold_timing.get("step0", {}).get("full37_step0_sec", 0.0)
        s0_l3_v = cold_timing.get("step0", {}).get("largest3_step0_sec", 0.0)
        cold_timing["q5_optimal"] = {
            **pooled,
            "concurrent_batch_wall_sec": round(batch_wall, 2),
            "sum_per_block_llm_plus_cpu_sec": round(sum_llm_cpu, 2),
            "sum_per_block_api_plus_cpu_sec": round(sum_api_cpu, 2),
            "sum_per_block_total_wall_sec": round(sum_blk_wall, 2),
            "full37_e2e_concurrent_sec": round(s0_full + batch_wall, 2),
            "full37_e2e_seq_llm_sec": round(s0_full + sum_llm_cpu, 2),
            "largest3_verif_llm_plus_cpu_sec": round(l3_llm_cpu, 2),
            "largest3_verif_wall_sec": round(l3_blk_wall, 2),
            "largest3_e2e_sec": round(s0_l3_v + l3_blk_wall, 2),
        }

    return {
        "coarse_kmeans_ablation": coarse_rows,
        "tau_lo_sensitivity_curve": tau_rows,
        "delta_sensitivity_curve": delta_rows,
        "cold_runtime": cold_timing,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Chapter 5 supplemental experiments.")
    parser.add_argument("--suite", type=str, default="all", choices=ALL_SUITES + ("all",))
    parser.add_argument("--provider", type=str, default="siliconflow")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--pace-sec", type=float, default=0.04)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "ch5_supplements"))
    parser.add_argument("--docs-dir", type=str, default=str(ROOT / "docs" / "results" / "ch5_supplements"))
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    plan = build_ch5_local_plan(args.suite)
    print(f"=== Planned Chapter 5 Local Supplements (suite={args.suite}, provider={args.provider}) ===")
    print(f"  coarse_wo_merge : {plan['coarse_wo_merge_spec'].exp_id if plan['coarse_wo_merge_spec'] else 'skip'}")
    print(f"  tau_lo_sweep    : {[s.exp_id for s in plan['tau_lo_specs']] or 'skip'}")
    print(f"  delta_sweep     : {[s.exp_id for s in plan['delta_specs']] or 'skip'}")
    print(f"  q5_cold_full37  : {plan['run_q5_cold']} (concurrent max_workers={args.max_workers}, empty ledger)")
    if args.dry_run:
        return

    out_dir = Path(args.out_dir)
    runs_dir = out_dir / "runs"
    docs_dir = Path(args.docs_dir)
    docs_runs_dir = docs_dir / "runs"
    for d in (out_dir, runs_dir, docs_dir, docs_runs_dir):
        d.mkdir(parents=True, exist_ok=True)

    preloaded_ctx = {dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname]) for dname in ("Event2018", "Event2012")}

    # 1 & 2 share archived cache-preloaded clients
    if plan["coarse_wo_merge_spec"] is not None or plan["tau_lo_specs"] or plan["delta_specs"]:
        cached_clients = {
            dname: create_preloaded_client(dname, out_dir, provider=args.provider, model_override=args.model, pace_sec=args.pace_sec)
            for dname in ("Event2018", "Event2012")
        }

        if plan["coarse_wo_merge_spec"] is not None:
            sp = plan["coarse_wo_merge_spec"]
            step0_cache_dir = ROOT / "results" / "r2_paper_hardening" / "step0_cache"
            for dname in ("Event2018", "Event2012"):
                c = preloaded_ctx[dname]
                blocks = DATASET_BLOCKS[dname]
                init_map = _load_or_build_local_step0(
                    step0_cache_dir,
                    "coarse_kmeans",
                    dname,
                    c["ds"],
                    c["emb"],
                    blocks,
                    method="spherical_kmeans",
                    kmeans_scale=0.5,
                )
                run_spec_with_init(
                    sp,
                    dname,
                    c["ds"],
                    c["emb"],
                    init_map,
                    c["embed_model"],
                    blocks,
                    cached_clients[dname],
                    runs_dir,
                    docs_runs_dir,
                    max_workers=args.max_workers,
                    force_rerun=args.force_rerun,
                )

        for sp in plan["tau_lo_specs"] + plan["delta_specs"]:
            for dname in ("Event2018", "Event2012"):
                c = preloaded_ctx[dname]
                run_spec_with_init(
                    sp,
                    dname,
                    c["ds"],
                    c["emb"],
                    c["init_2dse"],
                    c["embed_model"],
                    DATASET_BLOCKS[dname],
                    cached_clients[dname],
                    runs_dir,
                    docs_runs_dir,
                    max_workers=args.max_workers,
                    force_rerun=args.force_rerun,
                )

    # 3. Genuine cold-cache Full-37 runtime benchmark for Step-0 and Q5_optimal
    if plan["run_q5_cold"]:
        for dname in ("Event2018", "Event2012"):
            measure_local_cold_step0(
                dname,
                DATASET_BLOCKS[dname],
                runs_dir,
                docs_runs_dir,
                force_rerun=args.force_rerun,
            )

        cold_ledger_root = out_dir / "cold_ledgers"
        q5_cold_spec = Qwen8BSpec(
            exp_id="Ch5_Q5_optimal_cold",
            group="Ch5_cold_runtime",
            subtable="Ch5_cold_runtime",
            label="Cold-Cache Q5 Optimal (Full-37, empty ledger)",
            **_q5_base_kw(),
        )
        for dname in ("Event2018", "Event2012"):
            dlow = dname.lower()
            out_json = runs_dir / f"{q5_cold_spec.exp_id}_{dlow}.json"
            if out_json.exists() and not args.force_rerun:
                cached = json.loads(out_json.read_text(encoding="utf-8"))
                if list(cached.get("blocks", [])) == [int(b) for b in DATASET_BLOCKS[dname]] and cached.get("cached_calls", -1) == 0:
                    _write_json_atomic(docs_runs_dir / out_json.name, cached)
                    print(f"[SKIP/RESUME] {q5_cold_spec.exp_id} ({dname}) cached_calls=0", flush=True)
                    continue

            client = create_isolated_cold_client(
                dname,
                cold_ledger_root,
                provider=args.provider,
                model_override=args.model,
                pace_sec=args.pace_sec,
            )
            c = preloaded_ctx[dname]
            res = run_spec_with_init(
                q5_cold_spec,
                dname,
                c["ds"],
                c["emb"],
                c["init_2dse"],
                c["embed_model"],
                DATASET_BLOCKS[dname],
                client,
                runs_dir,
                docs_runs_dir,
                max_workers=args.max_workers,
                force_rerun=True,
            )
            if int(res.get("cached_calls", -1)) != 0:
                raise RuntimeError(f"Expected 0 cached_calls in cold run for {dname}, got {res.get('cached_calls')}")

    consolidated = build_consolidated_summary(docs_runs_dir)
    _write_json_atomic(out_dir / "ch5_local_supplements_summary.json", consolidated)
    _write_json_atomic(docs_dir / "ch5_local_supplements_summary.json", consolidated)
    print(f"\n[DONE] Consolidated summary written -> {docs_dir / 'ch5_local_supplements_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
