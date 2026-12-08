"""Local Qwen/Qwen3-8B API P0 & P1 experiments runner (P0-3, P0-4a, P1-1).

Runs strictly scoped follow-up experiments using OpenAI-compatible SiliconFlow API
and `TokenLedger` caching without re-running already archived baselines:
  - Suite `fr_prompt` (P1-1): `Q5_fr_prompt` (`prompt_lang='fr'`) on `Event2018` (`M_01..M_16`).
  - Suite `post_pair` (P0-4a): Matched-budget boundary post-pair active baseline
    (`Q5_post_pair_B20000` -> `B10000` -> `B5000`) on Full-37 (`20k` warms ledger cache for `10k`/`5k`).
  - Suite `anon` (P0-3a): `Q5_anon_pseudonym` & `Q5_anon_blind` on Full-37 with
    `AnonymizationAuditStore` entity/tag/year/URL masking audit.
  - Suite `repeats` (P0-3b): `Q5_rep2_ho27` (`cache_salt='rep2'`) & `Q5_rep3_ho27`
    (`cache_salt='rep3'`) across all 27 Held-Out blocks (`M_06+`) for 3-repeat `mean +- std`.
  - Suite `diag`: Low-cost `Q5` component/scheduling ablations (`Q5_wo_split`, `Q5_wo_cannot_link`,
    `Q5_B10k_random`, `Q5_B5k_random` on Full-37) and `Event2018` 100%-anonymized rubric
    diagnostics (`Q5_anon_pseudonym_balanced`, `Q5_anon_pseudonym_strict`).
"""

from __future__ import annotations

import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


_Q8B = _load_script_module("run_cal_q8b_p0p1_base", "run_calibration_opt_qwen3_8b.py")
DATASET_BLOCKS: Dict[str, List[int]] = _Q8B.DATASET_BLOCKS
HO_BLOCKS: Dict[str, List[int]] = {
    "Event2012": list(range(6, 22)),
    "Event2018": list(range(6, 17)),
}
Qwen8BSpec = _Q8B.Qwen8BSpec
aggregate_per_block = _Q8B.aggregate_per_block
prepare_dataset_context = _Q8B.prepare_dataset_context
run_single_qwen8b_experiment = _Q8B.run_single_qwen8b_experiment

from frag_sed.credentials import load_provider_key
from frag_sed.ledger import TokenLedger
from frag_sed.llm_client import BudgetedLLMClient, make_llm_prompt_builder
from frag_sed.metrics import full_partition_audit
from frag_sed.pairwise_baseline import run_post_pair_active_baseline


def create_p0_p1_client(
    dataset_name: str,
    out_dir: Path,
    *,
    provider: str = "siliconflow",
    model_override: Optional[str] = None,
    pace_sec: float = 0.05,
) -> BudgetedLLMClient:
    """Create a thread-safe ledger-backed API client reusing existing read-only Qwen3-8B caches."""
    base_url, def_model, api_key = load_provider_key(provider)
    model_name = model_override or def_model
    dlow = dataset_name.lower()

    extra_dirs: List[Path] = []
    for cand in [
        ROOT / "results" / f"full_{dlow}_m01_m21" / "ledgers" / "shared_cache.jsonl",
        ROOT / "results" / f"full_{dlow}_m01_m16" / "ledgers" / "shared_cache.jsonl",
        ROOT / "results" / "calibration_qwen3_8b" / "ledgers" / f"shared_cache_{dlow}.jsonl",
    ]:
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


def build_p0_p1_qwen8b_plan(suite: str = "all") -> Dict[str, Any]:
    """Return planned Qwen3-8B API specs grouped by experiment type."""
    if suite not in {"fr_prompt", "post_pair", "anon", "repeats", "diag", "all"}:
        raise ValueError(f"Unsupported suite={suite!r}")

    q5_base_kw = dict(
        prompt_style="inclusive_story",
        max_medoids=2,
        max_keywords=0,
        k=1,
        tau_lo=0.50,
        m_split=8,
        delta=0.12,
    )
    plan: Dict[str, Any] = {
        "fr_specs": [],
        "post_pair_budgets": [],
        "anon_specs": [],
        "repeat_specs": [],
        "diag_full_specs": [],
        "diag_fr_specs": [],
    }
    if suite in {"fr_prompt", "all"}:
        plan["fr_specs"] = [
            Qwen8BSpec(
                exp_id="Q5_fr_prompt",
                group="P1_fr_prompt",
                subtable="P1_fr_prompt",
                label="Q5 Optimal + French rubric (Event2018)",
                prompt_lang="fr",
                **q5_base_kw,
            )
        ]
    if suite in {"post_pair", "all"}:
        plan["post_pair_budgets"] = [20000, 10000, 5000]
    if suite in {"anon", "all"}:
        plan["anon_specs"] = [
            Qwen8BSpec(
                exp_id="Q5_anon_pseudonym",
                group="P0_anon",
                subtable="P0_anon",
                label="Q5 Optimal + Pseudonym Anonymization ([ENT_k])",
                anon_mode="pseudonym",
                **q5_base_kw,
            ),
            Qwen8BSpec(
                exp_id="Q5_anon_blind",
                group="P0_anon",
                subtable="P0_anon",
                label="Q5 Optimal + Blind Redaction ([ENTITY])",
                anon_mode="blind",
                **q5_base_kw,
            ),
        ]
    if suite in {"repeats", "all"}:
        plan["repeat_specs"] = [
            Qwen8BSpec(
                exp_id="Q5_rep2_ho27",
                group="P0_repeats",
                subtable="P0_repeats",
                label="Q5 Optimal Repeat-2 (HO-27, cache_salt=rep2)",
                cache_salt="rep2",
                **q5_base_kw,
            ),
            Qwen8BSpec(
                exp_id="Q5_rep3_ho27",
                group="P0_repeats",
                subtable="P0_repeats",
                label="Q5 Optimal Repeat-3 (HO-27, cache_salt=rep3)",
                cache_salt="rep3",
                **q5_base_kw,
            ),
        ]
    if suite in {"diag", "all"}:
        plan["diag_full_specs"] = [
            Qwen8BSpec(
                exp_id="Q5_wo_split",
                group="P1_diag_ablation",
                subtable="P1_diag_ablation",
                label="Q5 Optimal w/o Step 1 Split (Merge only, Full-37)",
                enable_split=False,
                **q5_base_kw,
            ),
            Qwen8BSpec(
                exp_id="Q5_wo_cannot_link",
                group="P1_diag_ablation",
                subtable="P1_diag_ablation",
                label="Q5 Optimal w/o Hard Cannot-Link (Full-37)",
                use_cannot_link=False,
                **q5_base_kw,
            ),
            Qwen8BSpec(
                exp_id="Q5_B10k_random",
                group="P1_diag_ablation",
                subtable="P1_diag_ablation",
                label="Q5 Budget B=10,000 Random Schedule (seed=42, Full-37)",
                total_budget=10000,
                split_ratio=0.20,
                merge_order="random",
                split_order="random",
                order_seed=42,
                **q5_base_kw,
            ),
            Qwen8BSpec(
                exp_id="Q5_B5k_random",
                group="P1_diag_ablation",
                subtable="P1_diag_ablation",
                label="Q5 Budget B=5,000 Random Schedule (seed=42, Full-37)",
                total_budget=5000,
                split_ratio=0.20,
                merge_order="random",
                split_order="random",
                order_seed=42,
                **q5_base_kw,
            ),
        ]
        plan["diag_fr_specs"] = [
            Qwen8BSpec(
                exp_id="Q5_anon_pseudonym_balanced",
                group="P1_diag_anon_fr",
                subtable="P1_diag_anon_fr",
                label="Q5 Pseudonym + balanced_subevent (Event2018)",
                prompt_style="balanced_subevent",
                anon_mode="pseudonym",
                max_medoids=2,
                max_keywords=0,
                k=1,
                tau_lo=0.50,
                m_split=8,
                delta=0.12,
            ),
            Qwen8BSpec(
                exp_id="Q5_anon_pseudonym_strict",
                group="P1_diag_anon_fr",
                subtable="P1_diag_anon_fr",
                label="Q5 Pseudonym + strict (Event2018)",
                prompt_style="strict",
                anon_mode="pseudonym",
                max_medoids=2,
                max_keywords=0,
                k=1,
                tau_lo=0.50,
                m_split=8,
                delta=0.12,
            ),
        ]
    return plan


def run_post_pair_budget_experiment(
    budget: int,
    dataset_name: str,
    ctx: Dict[str, Any],
    blocks: Sequence[int],
    client: Any,
    runs_dir: Path,
    *,
    max_workers: int = 8,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """Execute one matched-budget post-pair active baseline across `blocks` concurrently."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    exp_id = f"Q5_post_pair_B{int(budget)}"
    out_json = runs_dir / f"{exp_id}_{dataset_name.lower()}.json"
    target_blocks = [int(b) for b in blocks]

    if out_json.exists() and not force_rerun:
        cached = json.loads(out_json.read_text(encoding="utf-8"))
        if list(cached.get("blocks", [])) == target_blocks:
            mf = cached["mean_full"]
            print(
                f"[SKIP/RESUME] {exp_id:24s} ({dataset_name}) | AMI/NMI/ARI={mf['ami']:.2f}/{mf['nmi']:.2f}/{mf['ari']:.2f}",
                flush=True,
            )
            return cached

    pb = make_llm_prompt_builder(
        prompt_style="inclusive_story",
        max_medoids=1,
        max_keywords=0,
        clean_empty_keywords=True,
    )
    ledger = getattr(client, "ledger", None)
    sum0 = ledger.summary() if ledger is not None else {"total_calls": 0, "cached_calls": 0}
    t_run = time.perf_counter()

    def _run_blk(bid: int) -> Tuple[int, Dict[str, Any]]:
        sd = ctx["ds"][bid]
        emb = ctx["emb"][bid]
        lbl0 = ctx["init_2dse"][bid]
        lbl, shown_mask, st = run_post_pair_active_baseline(
            block_id=bid,
            ds=sd,
            embeddings=emb,
            labels_init=lbl0,
            client=client,
            total_budget=int(budget),
            tau_lo=0.50,
            strategy_tag=exp_id,
            prompt_builder=pb,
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
        return bid, rec

    pool_w = max(1, min(int(max_workers), len(target_blocks)))
    if pool_w == 1:
        res_list = [_run_blk(bid) for bid in target_blocks]
    else:
        with ThreadPoolExecutor(max_workers=pool_w) as ex:
            res_list = [f.result() for f in [ex.submit(_run_blk, bid) for bid in target_blocks]]

    per_block = {f"M_{bid:02d}": rec for bid, rec in sorted(res_list, key=lambda x: x[0])}
    sum1 = ledger.summary() if ledger is not None else {"total_calls": 0, "cached_calls": 0}
    exp_ledger_calls = max(0, int(sum1["total_calls"]) - int(sum0["total_calls"]))
    exp_cached_calls = max(0, int(sum1["cached_calls"]) - int(sum0["cached_calls"]))
    all_keys = [f"M_{b:02d}" for b in target_blocks]
    ho_keys = [f"M_{b:02d}" for b in target_blocks if b >= 6]

    summary = {
        "exp_id": exp_id,
        "group": "P0_post_pair",
        "label": f"Post-Pair Active Baseline (Qwen3-8B, B={budget})",
        "dataset": dataset_name,
        "embed_model": ctx["embed_model"],
        "decision_model": getattr(client, "model", "Qwen/Qwen3-8B"),
        "total_budget": int(budget),
        "blocks": target_blocks,
        "mean_full": aggregate_per_block(per_block, all_keys),
        "mean_held_out": aggregate_per_block(per_block, ho_keys) if ho_keys else {},
        "total_calls": sum(int(per_block[k]["calls"]) for k in all_keys),
        "total_tokens": sum(int(per_block[k]["tokens"]) for k in all_keys),
        "prompt_tokens": sum(int(per_block[k]["prompt_tokens"]) for k in all_keys),
        "completion_tokens": sum(int(per_block[k]["completion_tokens"]) for k in all_keys),
        "total_parse_errors": sum(int(per_block[k]["parse_errors"]) for k in all_keys),
        "live_calls": max(0, exp_ledger_calls - exp_cached_calls),
        "cached_calls": exp_cached_calls,
        "elapsed_wall_sec": round(time.perf_counter() - t_run, 2),
        "per_block": per_block,
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    mf = summary["mean_full"]
    mho = summary["mean_held_out"]
    print(
        f"[DONE] {exp_id:24s} ({dataset_name}) | AMI/NMI/ARI={mf['ami']:5.2f}/{mf['nmi']:5.2f}/{mf['ari']:5.2f} | "
        f"HO AMI={mho.get('ami', 0.0):5.2f} | calls={summary['total_calls']} (live={summary['live_calls']}, cache={exp_cached_calls}) "
        f"tok={summary['total_tokens']:,} wall={summary['elapsed_wall_sec']:.1f}s",
        flush=True,
    )
    return summary


def summarize_three_repeats(runs_dir: Path) -> Dict[str, Any]:
    """Compute exact 3-repeat mean +- std across Held-Out 27 blocks (`Q5_optimal_full37` + `rep2` + `rep3`)."""
    rep1_paths = {
        "Event2012": ROOT / "docs" / "results" / "calibration_qwen3_8b" / "Q5_optimal_full37_event2012.json",
        "Event2018": ROOT / "docs" / "results" / "calibration_qwen3_8b" / "Q5_optimal_full37_event2018.json",
    }
    rep_ids = [("rep1", None), ("rep2", "Q5_rep2_ho27"), ("rep3", "Q5_rep3_ho27")]
    run_rows: List[Dict[str, Any]] = []
    for rname, eid in rep_ids:
        loaded: Dict[str, Dict[str, Any]] = {}
        for dname in ("Event2012", "Event2018"):
            p = rep1_paths[dname] if eid is None else (runs_dir / f"{eid}_{dname.lower()}.json")
            if p.exists():
                loaded[dname] = json.loads(p.read_text(encoding="utf-8"))
        if len(loaded) < 2:
            continue
        p27_recs = [loaded["Event2012"]["per_block"][f"M_{b:02d}"] for b in HO_BLOCKS["Event2012"]] + [
            loaded["Event2018"]["per_block"][f"M_{b:02d}"] for b in HO_BLOCKS["Event2018"]
        ]
        en_recs = [loaded["Event2012"]["per_block"][f"M_{b:02d}"] for b in HO_BLOCKS["Event2012"]]
        fr_recs = [loaded["Event2018"]["per_block"][f"M_{b:02d}"] for b in HO_BLOCKS["Event2018"]]

        def _m(rs: Sequence[Dict[str, Any]], k: str) -> float:
            return float(np.mean([float(r[k]) for r in rs]))

        run_rows.append({
            "repeat": rname,
            "en_ho_ami": round(_m(en_recs, "ami"), 2),
            "en_ho_ari": round(_m(en_recs, "ari"), 2),
            "fr_ho_ami": round(_m(fr_recs, "ami"), 2),
            "fr_ho_ari": round(_m(fr_recs, "ari"), 2),
            "p27_ami": round(_m(p27_recs, "ami"), 2),
            "p27_nmi": round(_m(p27_recs, "nmi"), 2),
            "p27_ari": round(_m(p27_recs, "ari"), 2),
        })
    stats: Dict[str, Any] = {}
    if run_rows:
        for k in ("en_ho_ami", "en_ho_ari", "fr_ho_ami", "fr_ho_ari", "p27_ami", "p27_nmi", "p27_ari"):
            vals = np.array([float(r[k]) for r in run_rows], dtype=np.float64)
            stats[k] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 3)}
    return {"repeats": run_rows, "summary_mean_std": stats}


def summarize_diag_runs(runs_dir: Path) -> Dict[str, Any]:
    """Summarize diagnostic Q5 ablation & Event2018 anonymization-rubric JSON files if present."""
    diag_ids = [
        ("Q5_wo_split", ("Event2012", "Event2018")),
        ("Q5_wo_cannot_link", ("Event2012", "Event2018")),
        ("Q5_B10k_random", ("Event2012", "Event2018")),
        ("Q5_B5k_random", ("Event2012", "Event2018")),
        ("Q5_anon_pseudonym_balanced", ("Event2018",)),
        ("Q5_anon_pseudonym_strict", ("Event2018",)),
    ]
    out: Dict[str, Any] = {}
    for eid, datasets in diag_ids:
        entry: Dict[str, Any] = {}
        for dname in datasets:
            p = runs_dir / f"{eid}_{dname.lower()}.json"
            if p.exists():
                j = json.loads(p.read_text(encoding="utf-8"))
                rec: Dict[str, Any] = {
                    "mean_full": j.get("mean_full", {}),
                    "mean_held_out": j.get("mean_held_out", {}),
                    "total_calls": j.get("total_calls", 0),
                    "split_accepted": j.get("split_accepted", 0),
                    "merge_ops": j.get("merge_ops", 0),
                    "blocked_by_cl": j.get("blocked_by_cl", 0),
                    "total_tokens": j.get("total_tokens", 0),
                    "total_parse_errors": j.get("total_parse_errors", 0),
                }
                if "anonymization_audit" in j:
                    rec["anonymization_audit"] = j["anonymization_audit"]
                entry[dname] = rec
        if entry:
            out[eid] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Qwen3-8B API P0 & P1 experiments.")
    parser.add_argument("--suite", type=str, default="all", choices=("fr_prompt", "post_pair", "anon", "repeats", "diag", "all"))
    parser.add_argument("--provider", type=str, default="siliconflow")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--pace-sec", type=float, default=0.05)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "p0_p1_qwen3_8b"))
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    plan = build_p0_p1_qwen8b_plan(args.suite)
    print(f"=== Planned Qwen3-8B P0/P1 API Suite (suite={args.suite}, provider={args.provider}) ===")
    for sp in plan["fr_specs"]:
        print(f"  [fr_prompt] {sp.exp_id} (Event2018 16 blocks, prompt_lang={sp.prompt_lang})")
    for b in plan["post_pair_budgets"]:
        print(f"  [post_pair] Q5_post_pair_B{b} (Full-37, cached across descending B)")
    for sp in plan["anon_specs"]:
        print(f"  [anon]      {sp.exp_id} (Full-37, anon_mode={sp.anon_mode})")
    for sp in plan["repeat_specs"]:
        print(f"  [repeats]   {sp.exp_id} (HO-27 M_06+, cache_salt={sp.cache_salt})")
    for sp in plan["diag_full_specs"]:
        print(
            f"  [diag_full] {sp.exp_id} (Full-37, split={sp.enable_split}, cl={sp.use_cannot_link}, "
            f"B={sp.total_budget}, order={sp.merge_order})"
        )
    for sp in plan["diag_fr_specs"]:
        print(f"  [diag_fr]   {sp.exp_id} (Event2018 16 blocks, prompt={sp.prompt_style}, anon={sp.anon_mode})")
    if args.dry_run:
        return

    out_dir = Path(args.out_dir)
    runs_dir = out_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    preloaded_ctx = {dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname]) for dname in ("Event2018", "Event2012")}
    clients = {
        dname: create_p0_p1_client(dname, out_dir, provider=args.provider, model_override=args.model, pace_sec=args.pace_sec)
        for dname in ("Event2018", "Event2012")
    }

    for sp in plan["fr_specs"]:
        run_single_qwen8b_experiment(
            sp, "Event2018", preloaded_ctx["Event2018"], DATASET_BLOCKS["Event2018"],
            clients["Event2018"], runs_dir, max_workers=args.max_workers, force_rerun=args.force_rerun,
        )

    for sp in plan["repeat_specs"]:
        for dname in ("Event2018", "Event2012"):
            run_single_qwen8b_experiment(
                sp, dname, preloaded_ctx[dname], HO_BLOCKS[dname],
                clients[dname], runs_dir, max_workers=args.max_workers, force_rerun=args.force_rerun,
            )

    for sp in plan["anon_specs"]:
        for dname in ("Event2018", "Event2012"):
            run_single_qwen8b_experiment(
                sp, dname, preloaded_ctx[dname], DATASET_BLOCKS[dname],
                clients[dname], runs_dir, max_workers=args.max_workers, force_rerun=args.force_rerun,
            )

    for b in plan["post_pair_budgets"]:
        for dname in ("Event2018", "Event2012"):
            run_post_pair_budget_experiment(
                b, dname, preloaded_ctx[dname], DATASET_BLOCKS[dname],
                clients[dname], runs_dir, max_workers=args.max_workers, force_rerun=args.force_rerun,
            )

    for sp in plan["diag_full_specs"]:
        for dname in ("Event2018", "Event2012"):
            run_single_qwen8b_experiment(
                sp, dname, preloaded_ctx[dname], DATASET_BLOCKS[dname],
                clients[dname], runs_dir, max_workers=args.max_workers, force_rerun=args.force_rerun,
            )

    for sp in plan["diag_fr_specs"]:
        run_single_qwen8b_experiment(
            sp, "Event2018", preloaded_ctx["Event2018"], DATASET_BLOCKS["Event2018"],
            clients["Event2018"], runs_dir, max_workers=args.max_workers, force_rerun=args.force_rerun,
        )

    rep_summary = summarize_three_repeats(runs_dir)
    diag_summary = summarize_diag_runs(runs_dir)
    meta_out = {
        "suite": args.suite,
        "provider": args.provider,
        "repeat_3run_stats": rep_summary,
        "diag_runs": diag_summary,
    }
    (out_dir / "p0_p1_qwen3_8b_summary.json").write_text(
        json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== Completed P0/P1 Qwen3-8B Suite ===")
    print(json.dumps(meta_out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
