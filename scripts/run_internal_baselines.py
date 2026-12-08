"""Internal verification baselines & pluggable Step-0 evaluation harness for FRAG-SED.

Ready-to-run harness covering the non-external internal ablations required by
the experimental protocol (NOT invoked on real datasets automatically):
  1. `cosine_grid`: Zero-model prototype cosine threshold sweep (0 tokens).
  2. `oracle_upper`: Non-deployable gold majority-label upper bound (`is_deployable=False`).
  3. `step0_plug`: Pluggable Step-0 partitions (`2d_se`, `spherical_kmeans`, `hdbscan`)
     combined with paired Wilcoxon / bootstrap CI & weighted micro-average summaries.
"""

from __future__ import annotations

import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import argparse
from dataclasses import asdict, dataclass
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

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


_ABL = _load_script_module("run_ablation_reranker_internal_base", "run_ablation_reranker.py")
DATASET_BLOCKS: Dict[str, List[int]] = _ABL.DATASET_BLOCKS
aggregate_per_block = _ABL.aggregate_per_block
prepare_dataset_context = _ABL.prepare_dataset_context

from frag_sed.algorithm import run_frag_sed
from frag_sed.base_partitioners import SUPPORTED_BASE_METHODS, build_base_partition
from frag_sed.baselines import (
    CosineThresholdClient,
    OracleDecisionClient,
    make_cosine_prompt_builder,
    make_oracle_prompt_builder,
)
from frag_sed.metrics import (
    full_partition_audit,
    paired_bootstrap_ci,
    paired_wilcoxon_test,
    weighted_block_average,
)

DEFAULT_TAU_COS_GRID: Tuple[float, ...] = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)


@dataclass(frozen=True)
class InternalBaselineSpec:
    exp_id: str
    kind: str  # "cosine" | "oracle" | "step0_only"
    label: str
    step0_method: str = "2d_se"
    match_threshold: float = 0.70
    split_threshold: Optional[float] = None
    enable_split: bool = True
    k: int = 4
    tau_lo: Optional[float] = 0.50
    m_split: int = 8
    delta: float = 0.12
    total_budget: Optional[int] = None


def build_internal_baseline_specs(
    *,
    suite: str = "all",
    tau_cos_grid: Sequence[float] = DEFAULT_TAU_COS_GRID,
    step0_methods: Sequence[str] = SUPPORTED_BASE_METHODS,
) -> List[InternalBaselineSpec]:
    """Construct internal baseline & pluggable Step-0 verification specifications."""
    if suite not in {"cosine_grid", "oracle_upper", "step0_plug", "all"}:
        raise ValueError(f"Unsupported suite={suite!r}")

    specs: List[InternalBaselineSpec] = []
    if suite in {"cosine_grid", "all"}:
        for thr in tau_cos_grid:
            t_tag = f"{float(thr):.2f}".replace(".", "p")
            specs.append(
                InternalBaselineSpec(
                    exp_id=f"IB_cosine_t{t_tag}",
                    kind="cosine",
                    label=f"Cosine-Threshold Baseline (thr={float(thr):.2f}, enable_split=True)",
                    match_threshold=float(thr),
                    enable_split=True,
                )
            )
            specs.append(
                InternalBaselineSpec(
                    exp_id=f"IB_cosine_nosplit_t{t_tag}",
                    kind="cosine",
                    label=f"Cosine-Threshold Merge-Only Baseline (thr={float(thr):.2f})",
                    match_threshold=float(thr),
                    enable_split=False,
                )
            )
    if suite in {"oracle_upper", "all"}:
        specs.append(
            InternalBaselineSpec(
                exp_id="IB_oracle_upper",
                kind="oracle",
                label="Oracle Gold-Majority Decision Upper Bound (Non-Deployable)",
                enable_split=True,
            )
        )
    if suite in {"step0_plug", "all"}:
        for m in step0_methods:
            if m not in SUPPORTED_BASE_METHODS:
                raise ValueError(f"Unsupported Step-0 method {m!r}; expected one of {SUPPORTED_BASE_METHODS}")
            specs.append(
                InternalBaselineSpec(
                    exp_id=f"IB_step0_{m}",
                    kind="step0_only",
                    label=f"Pluggable Step-0 Only ({m}, B=0)",
                    step0_method=m,
                    total_budget=0,
                )
            )
    return specs


def run_single_internal_spec(
    spec: InternalBaselineSpec,
    dataset_name: str,
    ctx: Dict[str, Any],
    blocks: Sequence[int],
    runs_dir: Path,
    *,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """Run one internal baseline specification across `blocks` and persist summary JSON."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_json = runs_dir / f"{spec.exp_id}_{dataset_name.lower()}.json"
    target_blocks = [int(b) for b in blocks]
    if out_json.exists() and not force_rerun:
        cached = json.loads(out_json.read_text(encoding="utf-8"))
        if list(cached.get("blocks", [])) == target_blocks:
            return cached

    t0 = time.perf_counter()
    per_block: Dict[str, Any] = {}

    for bid in target_blocks:
        sd = ctx["ds"][bid]
        emb = ctx["emb"][bid]
        if spec.step0_method == "2d_se" and bid in ctx.get("init_2dse", {}):
            lbl0 = ctx["init_2dse"][bid]
        else:
            lbl0 = build_base_partition(spec.step0_method, sd, emb)

        if spec.kind == "step0_only":
            client = CosineThresholdClient(match_threshold=spec.match_threshold)
            p_builder = None
            eff_budget: Optional[int] = 0
        elif spec.kind == "cosine":
            client = CosineThresholdClient(
                match_threshold=spec.match_threshold,
                split_threshold=spec.split_threshold,
            )
            p_builder = make_cosine_prompt_builder(emb)
            eff_budget = spec.total_budget
        elif spec.kind == "oracle":
            client = OracleDecisionClient()
            p_builder = make_oracle_prompt_builder()
            eff_budget = spec.total_budget
        else:
            raise ValueError(f"Unsupported kind={spec.kind!r}")

        lbl, shown_mask, st = run_frag_sed(
            block_id=bid,
            ds=sd,
            embeddings=emb,
            labels_init=lbl0,
            client=client,
            total_budget=eff_budget,
            k=spec.k,
            tau_lo=spec.tau_lo,
            m_split=spec.m_split,
            delta=spec.delta,
            strategy_tag=spec.exp_id,
            enable_split=spec.enable_split,
            prompt_builder=p_builder,
        )
        au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=shown_mask)
        per_block[f"M_{bid:02d}"] = {
            "n_posts": int(len(sd)),
            "ari": round(au["ari"] * 100.0, 2),
            "nmi": round(au["nmi"] * 100.0, 2),
            "ami": round(au["ami"] * 100.0, 2),
            "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"] * 100.0, 2),
            "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"] * 100.0, 2),
            "calls": int(st["total_calls"]),
            "tokens": int(st["total_tokens"]),
            "audit": au,
            **st,
        }

    all_keys = [f"M_{b:02d}" for b in target_blocks]
    ho_keys = [f"M_{b:02d}" for b in target_blocks if b >= 6]
    summary = {
        "exp_id": spec.exp_id,
        "kind": spec.kind,
        "is_deployable": spec.kind != "oracle",
        "label": spec.label,
        "dataset": dataset_name,
        "spec": asdict(spec),
        "blocks": target_blocks,
        "mean_full": aggregate_per_block(per_block, all_keys),
        "mean_held_out": aggregate_per_block(per_block, ho_keys) if ho_keys else {},
        "weighted_full": weighted_block_average(per_block, all_keys),
        "weighted_held_out": weighted_block_average(per_block, ho_keys) if ho_keys else {},
        "elapsed_wall_sec": round(time.perf_counter() - t0, 2),
        "per_block": per_block,
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def compare_two_run_summaries(
    run_a: Dict[str, Any],
    run_b: Dict[str, Any],
    metric: str = "ami",
    held_out_only: bool = True,
) -> Dict[str, Any]:
    """Compute paired Wilcoxon test & bootstrap 95% CI between two saved run JSONs."""
    keys = sorted(
        k
        for k in run_a["per_block"].keys()
        if k in run_b["per_block"] and (not held_out_only or int(k.split("_")[1]) >= 6)
    )
    scores_a = [float(run_a["per_block"][k][metric]) for k in keys]
    scores_b = [float(run_b["per_block"][k][metric]) for k in keys]
    return {
        "metric": metric,
        "held_out_only": bool(held_out_only),
        "n_blocks": len(keys),
        "wilcoxon": paired_wilcoxon_test(scores_a, scores_b),
        "bootstrap_95ci": paired_bootstrap_ci(scores_a, scores_b, n_boot=10000, ci=0.95, seed=42),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Internal verification baselines & pluggable Step-0 harness.")
    parser.add_argument("--datasets", type=str, default="Event2018,Event2012")
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=("cosine_grid", "oracle_upper", "step0_plug", "all"),
    )
    parser.add_argument(
        "--tau-cos-grid",
        type=str,
        default=",".join(f"{t:.2f}" for t in DEFAULT_TAU_COS_GRID),
    )
    parser.add_argument(
        "--step0-methods",
        type=str,
        default=",".join(SUPPORTED_BASE_METHODS),
    )
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "internal_baselines"))
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    tau_grid = [float(x.strip()) for x in args.tau_cos_grid.split(",") if x.strip()]
    step0_methods = [x.strip() for x in args.step0_methods.split(",") if x.strip()]
    specs = build_internal_baseline_specs(
        suite=args.suite,
        tau_cos_grid=tau_grid,
        step0_methods=step0_methods,
    )

    print(f"=== Planned Internal Baselines (suite={args.suite}, datasets={datasets}): {len(specs)} specs ===")
    for idx, sp in enumerate(specs, start=1):
        dep = "non-deployable" if sp.kind == "oracle" else "deployable"
        print(f"  {idx:2d}. {sp.exp_id:28s} | {sp.label} [{dep}]")
    print("Statistical comparison protocol: paired Wilcoxon signed-rank + 10,000-resample bootstrap 95% CI + post-weighted micro avg")
    if args.dry_run:
        return

    out_dir = Path(args.out_dir)
    runs_dir = out_dir / "runs"
    preloaded_ctx = {dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname]) for dname in datasets}
    for sp in specs:
        for dname in datasets:
            res = run_single_internal_spec(
                sp,
                dname,
                preloaded_ctx[dname],
                DATASET_BLOCKS[dname],
                runs_dir,
                force_rerun=args.force_rerun,
            )
            mf = res["mean_full"]
            print(
                f"[DONE] {sp.exp_id:28s} ({dname}) | AMI/NMI/ARI={mf['ami']:.2f}/{mf['nmi']:.2f}/{mf['ari']:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
