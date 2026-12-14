"""Route-A journal revision experiment runner (`strict_budget` & controlled `evidence_ctrl`).

Runs two strictly scoped `Qwen/Qwen3-8B` suites over Full-37 (`Event2018` + `Event2012`),
preloading ALL archived `Qwen3-8B` caches so unchanged queries hit local cache:
  1. `strict_budget`: Pre-call reserved hard budget capping (`strict_budget_cap=True`) at
     `B in {5000, 10000, 20000}` verifying zero per-block overshoot across all 37 blocks.
  2. `evidence_ctrl`: Single-factor controlled evidence-granularity ablation fixing
     Step-0 `2D-SE`, `enable_split=False`, `merge_order="utility"`, `k=1`, `tau_lo=0.50`,
     `prompt_style="inclusive_story"`, `max_keywords=0`, and `CleanConstraintDSU`,
     comparing `{2-Medoid Frag, 1-Medoid Centroid, 1-Boundary Post, 1-Random Post}` across
     Unbounded -> `B=10k` (strict) -> `B=5k` (strict).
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
import sys
from typing import Any, Dict, List, Optional, Sequence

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


_Q8B = _load_script_module("run_cal_q8b_r3_base", "run_calibration_opt_qwen3_8b.py")
_R2 = _load_script_module("run_r2_r3_base", "run_r2_paper_hardening.py")

DATASET_BLOCKS: Dict[str, List[int]] = _Q8B.DATASET_BLOCKS
Qwen8BSpec = _Q8B.Qwen8BSpec
prepare_dataset_context = _Q8B.prepare_dataset_context
run_spec_with_init = _R2.run_spec_with_init
_write_json_atomic = _R2._write_json_atomic

from frag_sed.credentials import load_provider_key
from frag_sed.ledger import TokenLedger
from frag_sed.llm_client import BudgetedLLMClient

ALL_SUITES = ("strict_budget", "evidence_ctrl")


def create_r3_client(
    dataset_name: str,
    out_dir: Path,
    *,
    provider: str = "siliconflow",
    model_override: Optional[str] = None,
    pace_sec: float = 0.04,
) -> BudgetedLLMClient:
    """Create ledger-backed Qwen3-8B client preloading all archived caches through R2."""
    base_url, def_model, api_key = load_provider_key(provider)
    model_name = model_override or def_model
    dlow = dataset_name.lower()

    extra_dirs: List[Path] = []
    for cand in [
        ROOT / "results" / f"full_{dlow}_m01_m21" / "ledgers" / "shared_cache.jsonl",
        ROOT / "results" / f"full_{dlow}_m01_m16" / "ledgers" / "shared_cache.jsonl",
        ROOT / "results" / "calibration_qwen3_8b" / "ledgers" / f"shared_cache_{dlow}.jsonl",
        ROOT / "results" / "p0_p1_qwen3_8b" / "ledgers" / f"shared_cache_{dlow}.jsonl",
        ROOT / "results" / "r2_paper_hardening" / "ledgers" / f"shared_cache_{dlow}.jsonl",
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


def build_r3_plan(suite: str = "all") -> Dict[str, List[Qwen8BSpec]]:
    """Build deterministic Route-A R3 experiment specs (Unbounded before bounded per arm)."""
    reqs = ALL_SUITES if suite == "all" else (suite,)
    for s in reqs:
        if s not in ALL_SUITES:
            raise ValueError(f"Unsupported suite={s!r}; expected one of {ALL_SUITES + ('all',)}")

    q5_kw = dict(
        prompt_style="inclusive_story",
        max_medoids=2,
        max_keywords=0,
        k=1,
        tau_lo=0.50,
        m_split=8,
        delta=0.12,
    )
    plan: Dict[str, List[Qwen8BSpec]] = {
        "strict_budget": [],
        "evidence_ctrl": [],
    }

    if "strict_budget" in reqs:
        plan["strict_budget"] = [
            Qwen8BSpec(
                exp_id="R3_Q5_B5k_strict",
                group="R3_strict_budget",
                subtable="R3_strict_budget",
                label="Q5 Strict Pre-Call Cap (B=5,000, sr=0.20)",
                total_budget=5000,
                split_ratio=0.20,
                strict_budget_cap=True,
                reserve_completion_tokens=32,
                **q5_kw,
            ),
            Qwen8BSpec(
                exp_id="R3_Q5_B10k_strict",
                group="R3_strict_budget",
                subtable="R3_strict_budget",
                label="Q5 Strict Pre-Call Cap (B=10,000, sr=0.20)",
                total_budget=10000,
                split_ratio=0.20,
                strict_budget_cap=True,
                reserve_completion_tokens=32,
                **q5_kw,
            ),
            Qwen8BSpec(
                exp_id="R3_Q5_B20k_strict",
                group="R3_strict_budget",
                subtable="R3_strict_budget",
                label="Q5 Strict Pre-Call Cap (B=20,000, sr=0.10)",
                total_budget=20000,
                split_ratio=0.10,
                strict_budget_cap=True,
                reserve_completion_tokens=32,
                **q5_kw,
            ),
        ]

    if "evidence_ctrl" in reqs:
        ctrl_base = dict(
            prompt_style="inclusive_story",
            max_keywords=0,
            k=1,
            tau_lo=0.50,
            m_split=8,
            delta=0.12,
            enable_split=False,
            use_cannot_link=True,
            merge_order="utility",
            order_seed=42,
        )
        arms = [
            ("med2", "2-Medoid Fragment (kw=0)", 2, "medoid"),
            ("med1", "1-Medoid Centroid (kw=0)", 1, "medoid"),
            ("boundary", "1-Boundary Post Pair (max cos)", 1, "boundary_post"),
            ("random", "1-Random Post Pair (seed=42)", 1, "random_post"),
        ]
        specs: List[Qwen8BSpec] = []
        # Run Unbounded first per arm so bounded runs (10k, 5k) get 100% cache hits.
        for arm_tag, arm_lbl, n_med, ev_mode in arms:
            for b_tag, b_val, is_strict in (("unb", None, False), ("B10k", 10000, True), ("B5k", 5000, True)):
                specs.append(
                    Qwen8BSpec(
                        exp_id=f"R3_ev_{arm_tag}_{b_tag}",
                        group="R3_evidence_ctrl",
                        subtable=f"R3_ev_{b_tag}",
                        label=f"Evidence Ctrl [{arm_lbl}] ({b_tag})",
                        max_medoids=n_med,
                        evidence_mode=ev_mode,
                        total_budget=b_val,
                        strict_budget_cap=is_strict,
                        reserve_completion_tokens=32,
                        **ctrl_base,
                    )
                )
        plan["evidence_ctrl"] = specs

    return plan


def _audit_budget_compliance(run_json: Dict[str, Any]) -> Dict[str, Any]:
    spec = run_json.get("spec") or {}
    cap = spec.get("total_budget")
    is_strict = bool(spec.get("strict_budget_cap", False))
    per_block = run_json.get("per_block", {})
    toks = [int(rec.get("tokens", rec.get("total_tokens", 0))) for rec in per_block.values()]
    overs = [t - int(cap) for t in toks if cap is not None and t > int(cap)]
    return {
        "cap": cap,
        "strict_budget_cap": is_strict,
        "n_blocks": len(toks),
        "n_over": len(overs),
        "sum_overshoot": int(sum(overs)),
        "max_block_tokens": int(max(toks)) if toks else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run R3 Route-A strict-budget and controlled evidence experiments.")
    parser.add_argument("--suite", type=str, default="all", choices=ALL_SUITES + ("all",))
    parser.add_argument("--provider", type=str, default="siliconflow")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--pace-sec", type=float, default=0.04)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "r3_journal_revision"))
    parser.add_argument("--docs-dir", type=str, default=str(ROOT / "docs" / "results" / "r3_journal_revision"))
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    plan = build_r3_plan(args.suite)
    print(f"=== Planned R3 Journal Revision Suites (suite={args.suite}, provider={args.provider}) ===")
    for k, specs in plan.items():
        print(f"  {k:15s}: {len(specs)} Full-37 configs ({len(specs) * 2} dataset runs)")
    if args.dry_run:
        return

    out_dir = Path(args.out_dir)
    runs_dir = out_dir / "runs"
    docs_dir = Path(args.docs_dir)
    docs_runs_dir = docs_dir / "runs"
    for d in (out_dir, runs_dir, docs_dir, docs_runs_dir):
        d.mkdir(parents=True, exist_ok=True)

    preloaded_ctx = {dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname]) for dname in ("Event2018", "Event2012")}
    clients = {
        dname: create_r3_client(dname, out_dir, provider=args.provider, model_override=args.model, pace_sec=args.pace_sec)
        for dname in ("Event2018", "Event2012")
    }

    for sp in plan["strict_budget"] + plan["evidence_ctrl"]:
        for dname in ("Event2018", "Event2012"):
            c = preloaded_ctx[dname]
            res = run_spec_with_init(
                sp,
                dname,
                c["ds"],
                c["emb"],
                c["init_2dse"],
                c["embed_model"],
                DATASET_BLOCKS[dname],
                clients[dname],
                runs_dir,
                docs_runs_dir,
                max_workers=args.max_workers,
                force_rerun=args.force_rerun,
            )
            comp = _audit_budget_compliance(res)
            if sp.strict_budget_cap and sp.total_budget is not None and comp["n_over"] > 0:
                raise RuntimeError(
                    f"Strict budget overshoot detected on {sp.exp_id} ({dname}): {comp}"
                )

    summary_records: List[Dict[str, Any]] = []
    strict_overshoots: List[Dict[str, Any]] = []
    for p in sorted(docs_runs_dir.glob("*.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        comp = _audit_budget_compliance(j)
        rec = {k: v for k, v in j.items() if k != "per_block"}
        rec["budget_compliance"] = comp
        summary_records.append(rec)
        if comp["strict_budget_cap"] and comp["cap"] is not None:
            strict_overshoots.append({"exp_id": j["exp_id"], "dataset": j["dataset"], **comp})

    total_live = sum(int(r.get("live_calls", 0)) for r in summary_records)
    total_cached = sum(int(r.get("cached_calls", 0)) for r in summary_records)
    summary_out = {
        "suite": args.suite,
        "provider": args.provider,
        "n_run_files": len(summary_records),
        "total_live_calls_session": total_live,
        "total_cached_calls_session": total_cached,
        "strict_cap_compliance": strict_overshoots,
        "runs": summary_records,
    }
    _write_json_atomic(out_dir / "r3_journal_revision_summary.json", summary_out)
    _write_json_atomic(docs_dir / "r3_journal_revision_summary.json", summary_out)
    print(f"\n=== Completed R3 Suite={args.suite} | files={len(summary_records)} | live={total_live:,} | cached={total_cached:,} ===")
    for s in strict_overshoots:
        print(f"  [STRICT] {s['exp_id']} ({s['dataset']}): cap={s['cap']} over={s['n_over']}/{s['n_blocks']} max={s['max_block_tokens']}")


if __name__ == "__main__":
    main()
