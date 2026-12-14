"""Local Qwen/Qwen3-8B API + CPU R2 paper-hardening experiment runner.

Executes all P0 + P1 follow-up suites missing before camera-ready manuscript lock,
with deterministic TokenLedger cache preloading (reusing all existing Qwen3-8B shared
caches), compact JSON archival (capping raw `cannot_pairs` > 300 while preserving counts),
and automatic sync to `docs/results/r2_paper_hardening/`:

  1. `sens`         : Main-model `Q5` Full-37 hyperparameter sensitivity (`k`, `prompt_style`,
                      `max_keywords`, `max_medoids`, `tau_lo`, `split_ratio=0`, `no_rollover`),
                      `Q5_wo_merge`, and `k=4` candidate-order position bias (`sim_asc`, `shuffle`).
  2. `sched`        : Orthogonal scheduling decomposition (`cosine`, `size_only`, and seeds
                      `43..46` combining with archived `seed=42` -> 5-seed mean+-std) at `B=5k, 10k`.
  3. `pair_dsu`     : Matched-budget post-pair evidence + cluster DSU (`cluster_cl=True/False`)
                      at `B=20,000 -> 10,000 -> 5,000` on Full-37 (hits cached `Q5_post_pair`).
  4. `coarse_stress`: Contaminated/coarse Step-0 stress test (`coarse_kmeans`, `noisy_2dse`)
                      testing conditional utility of Step-1 split and `CleanConstraintDSU`.
  5. `step0_sens`   : Full-37 10-point Step-0 graph grid (`k_knn x tau_knn` + `attr_alpha`)
                      paired with default -> Step-0 vs `+ FRAG-SED Q5`.
  6. `anon_leakfree`: Full-37 100%-masked anonymization across `pseudonym` & `blind` and
                      three rubrics with strict leak-free Dev-10 selection -> blind HO-27.
  7. `variance`     : Multi-source variance on `HO-27` (2 `inclusive_story` paraphrases at
                      `temp=0.0` + 3 seeds at `temp=0.3, top_p=0.95`).
  8. `bge_m3_q5`    : Optional suite running `Q5` on exported Colab `BAAI/bge-m3` `.npz` context
                      (`docs/results/r2_gpu/exports/bge_m3_ctx_*.npz`) when available locally.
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
import math
from pathlib import Path
import shutil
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


_Q8B = _load_script_module("run_cal_q8b_r2_base", "run_calibration_opt_qwen3_8b.py")
DATASET_BLOCKS: Dict[str, List[int]] = _Q8B.DATASET_BLOCKS
HO_BLOCKS: Dict[str, List[int]] = {
    "Event2012": list(range(6, 22)),
    "Event2018": list(range(6, 17)),
}
DEV_BLOCKS: Dict[str, List[int]] = {
    "Event2012": list(range(1, 6)),
    "Event2018": list(range(1, 6)),
}
Qwen8BSpec = _Q8B.Qwen8BSpec
_SaltedClientProxy = _Q8B._SaltedClientProxy
aggregate_per_block = _Q8B.aggregate_per_block
prepare_dataset_context = _Q8B.prepare_dataset_context

from frag_sed.algorithm import run_frag_sed
from frag_sed.anonymizer import AnonymizationAuditStore
from frag_sed.base_partitioners import build_base_partition
from frag_sed.baselines import CosineThresholdClient, score_dev_metrics
from frag_sed.credentials import load_provider_key
from frag_sed.ledger import TokenLedger
from frag_sed.llm_client import BudgetedLLMClient, make_llm_prompt_builder
from frag_sed.metrics import full_partition_audit, weighted_block_average
from frag_sed.pairwise_baseline import run_post_pair_cluster_dsu_baseline

ALL_SUITES = (
    "sens",
    "sched",
    "pair_dsu",
    "coarse_stress",
    "step0_sens",
    "anon_leakfree",
    "variance",
    "bge_m3_q5",
)


def _compact_block_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(rec)
    cp = out.get("cannot_pairs")
    if isinstance(cp, list):
        out["cannot_pairs_count"] = len(cp)
        if len(cp) > 300:
            out["cannot_pairs"] = []
    return out


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def create_r2_client(
    dataset_name: str,
    out_dir: Path,
    *,
    provider: str = "siliconflow",
    model_override: Optional[str] = None,
    pace_sec: float = 0.04,
) -> BudgetedLLMClient:
    """Create a ledger-backed client preloading ALL existing read-only Qwen3-8B caches."""
    base_url, def_model, api_key = load_provider_key(provider)
    model_name = model_override or def_model
    dlow = dataset_name.lower()

    extra_dirs: List[Path] = []
    for cand in [
        ROOT / "results" / f"full_{dlow}_m01_m21" / "ledgers" / "shared_cache.jsonl",
        ROOT / "results" / f"full_{dlow}_m01_m16" / "ledgers" / "shared_cache.jsonl",
        ROOT / "results" / "calibration_qwen3_8b" / "ledgers" / f"shared_cache_{dlow}.jsonl",
        ROOT / "results" / "p0_p1_qwen3_8b" / "ledgers" / f"shared_cache_{dlow}.jsonl",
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


def build_r2_plan(suite: str = "all") -> Dict[str, Any]:
    """Build deterministic R2 experiment plan across all requested suites."""
    reqs = ALL_SUITES if suite == "all" else (suite,)
    for s in reqs:
        if s not in ALL_SUITES:
            raise ValueError(f"Unsupported suite={s!r}")

    q5_kw = _q5_base_kw()
    plan: Dict[str, Any] = {
        "sens_specs": [],
        "sched_specs": [],
        "pair_dsu_configs": [],
        "coarse_stress_specs": [],
        "step0_grid_points": [],
        "anon_runs": [],
        "variance_specs": [],
        "bge_m3_q5": "bge_m3_q5" in reqs,
    }

    if "sens" in reqs:
        plan["sens_specs"] = [
            Qwen8BSpec(exp_id="Q5_wo_merge", group="R2_sens", subtable="R2_component", label="Q5 w/o Step 2 Merge (Split only)", enable_merge=False, **q5_kw),
            Qwen8BSpec(exp_id="Q5_k2", group="R2_sens", subtable="R2_sens_k", label="Q5 k=2", **{**q5_kw, "k": 2}),
            Qwen8BSpec(exp_id="Q5_k4", group="R2_sens", subtable="R2_sens_k", label="Q5 k=4 (sim_desc)", **{**q5_kw, "k": 4}),
            Qwen8BSpec(exp_id="Q5_k4_sim_asc", group="R2_sens", subtable="R2_pos_bias", label="Q5 k=4 (sim_asc order)", candidate_order="sim_asc", **{**q5_kw, "k": 4}),
            Qwen8BSpec(exp_id="Q5_k4_shuffle", group="R2_sens", subtable="R2_pos_bias", label="Q5 k=4 (shuffle order)", candidate_order="shuffle", order_seed=42, **{**q5_kw, "k": 4}),
            Qwen8BSpec(exp_id="Q5_rubric_strict_k1", group="R2_sens", subtable="R2_sens_rubric", label="Q5 strict (kw=0, k=1)", **{**q5_kw, "prompt_style": "strict"}),
            Qwen8BSpec(exp_id="Q5_rubric_balanced_k1", group="R2_sens", subtable="R2_sens_rubric", label="Q5 balanced_subevent (kw=0, k=1)", **{**q5_kw, "prompt_style": "balanced_subevent"}),
            Qwen8BSpec(exp_id="Q5_kw2", group="R2_sens", subtable="R2_sens_kw", label="Q5 inclusive_story (med=2, kw=2, k=1)", **{**q5_kw, "max_keywords": 2}),
            Qwen8BSpec(exp_id="Q5_kw5", group="R2_sens", subtable="R2_sens_kw", label="Q5 inclusive_story (med=2, kw=5, k=1)", **{**q5_kw, "max_keywords": 5}),
            Qwen8BSpec(exp_id="Q5_med1", group="R2_sens", subtable="R2_sens_med", label="Q5 max_medoids=1 (kw=0, k=1)", **{**q5_kw, "max_medoids": 1}),
            Qwen8BSpec(exp_id="Q5_med3", group="R2_sens", subtable="R2_sens_med", label="Q5 max_medoids=3 (kw=0, k=1)", **{**q5_kw, "max_medoids": 3}),
            Qwen8BSpec(exp_id="Q5_tau0p45", group="R2_sens", subtable="R2_sens_tau", label="Q5 tau_lo=0.45", **{**q5_kw, "tau_lo": 0.45}),
            Qwen8BSpec(exp_id="Q5_tau0p55", group="R2_sens", subtable="R2_sens_tau", label="Q5 tau_lo=0.55", **{**q5_kw, "tau_lo": 0.55}),
            Qwen8BSpec(exp_id="Q5_B5k_sr0", group="R2_sens", subtable="R2_rollover", label="Q5 B=5,000 (split_ratio=0.0, Merge-only)", total_budget=5000, split_ratio=0.0, **q5_kw),
            Qwen8BSpec(exp_id="Q5_B5k_no_rollover", group="R2_sens", subtable="R2_rollover", label="Q5 B=5,000 (sr=0.20, rollover=False)", total_budget=5000, split_ratio=0.20, rollover_unused_split=False, **q5_kw),
            Qwen8BSpec(exp_id="Q5_B10k_sr0", group="R2_sens", subtable="R2_rollover", label="Q5 B=10,000 (split_ratio=0.0, Merge-only)", total_budget=10000, split_ratio=0.0, **q5_kw),
            Qwen8BSpec(exp_id="Q5_B10k_no_rollover", group="R2_sens", subtable="R2_rollover", label="Q5 B=10,000 (sr=0.20, rollover=False)", total_budget=10000, split_ratio=0.20, rollover_unused_split=False, **q5_kw),
        ]

    if "sched" in reqs:
        specs: List[Qwen8BSpec] = []
        for b, btag in ((5000, "B5k"), (10000, "B10k")):
            specs.append(Qwen8BSpec(exp_id=f"Q5_{btag}_cosine", group="R2_sched", subtable=f"R2_sched_{btag}", label=f"Q5 {btag} Cosine-Only Order", total_budget=b, split_ratio=0.20, merge_order="cosine", split_order="suspicion", **q5_kw))
            specs.append(Qwen8BSpec(exp_id=f"Q5_{btag}_size_only", group="R2_sched", subtable=f"R2_sched_{btag}", label=f"Q5 {btag} Size-Only Order", total_budget=b, split_ratio=0.20, merge_order="size_only", split_order="suspicion", **q5_kw))
            for seed in (43, 44, 45, 46):
                specs.append(Qwen8BSpec(exp_id=f"Q5_{btag}_random_s{seed}", group="R2_sched", subtable=f"R2_sched_{btag}", label=f"Q5 {btag} Random (seed={seed})", total_budget=b, split_ratio=0.20, merge_order="random", split_order="random", order_seed=seed, **q5_kw))
        plan["sched_specs"] = specs

    if "pair_dsu" in reqs:
        plan["pair_dsu_configs"] = [
            (True, 20000),
            (True, 10000),
            (True, 5000),
            (False, 20000),
            (False, 10000),
            (False, 5000),
        ]

    if "coarse_stress" in reqs:
        plan["coarse_stress_specs"] = [
            ("step0", Qwen8BSpec(exp_id="step0", group="R2_coarse_stress", subtable="R2_coarse_stress", label="Step-0 Only (B=0)", total_budget=0)),
            ("q5_full", Qwen8BSpec(exp_id="q5_full", group="R2_coarse_stress", subtable="R2_coarse_stress", label="Q5 Full (inclusive_story)", **q5_kw)),
            ("q5_wo_split", Qwen8BSpec(exp_id="q5_wo_split", group="R2_coarse_stress", subtable="R2_coarse_stress", label="Q5 w/o Split (inclusive_story)", enable_split=False, **q5_kw)),
            ("q5_wo_cl", Qwen8BSpec(exp_id="q5_wo_cl", group="R2_coarse_stress", subtable="R2_coarse_stress", label="Q5 w/o Cannot-Link (inclusive_story)", use_cannot_link=False, **q5_kw)),
            ("q5bal_full", Qwen8BSpec(exp_id="q5bal_full", group="R2_coarse_stress", subtable="R2_coarse_stress", label="Q5 Balanced Full (balanced_subevent)", **{**q5_kw, "prompt_style": "balanced_subevent"})),
            ("q5bal_wo_split", Qwen8BSpec(exp_id="q5bal_wo_split", group="R2_coarse_stress", subtable="R2_coarse_stress", label="Q5 Balanced w/o Split", enable_split=False, **{**q5_kw, "prompt_style": "balanced_subevent"})),
            ("q5bal_wo_cl", Qwen8BSpec(exp_id="q5bal_wo_cl", group="R2_coarse_stress", subtable="R2_coarse_stress", label="Q5 Balanced w/o Cannot-Link", use_cannot_link=False, **{**q5_kw, "prompt_style": "balanced_subevent"})),
        ]

    if "step0_sens" in reqs:
        pts = [
            (kk, tk, 0.50)
            for kk in (10, 15, 25)
            for tk in (0.40, 0.50, 0.60)
            if not (kk == 15 and abs(tk - 0.50) < 1e-9)
        ] + [(15, 0.50, 0.00), (15, 0.50, 1.00)]
        plan["step0_grid_points"] = pts

    if "anon_leakfree" in reqs:
        plan["anon_runs"] = [
            (Qwen8BSpec(exp_id="Q5_anon_pseudonym_balanced", group="R2_anon_leakfree", subtable="R2_anon_leakfree", label="Q5 Pseudonym + balanced_subevent", anon_mode="pseudonym", **{**q5_kw, "prompt_style": "balanced_subevent"}), ("Event2012",)),
            (Qwen8BSpec(exp_id="Q5_anon_pseudonym_strict", group="R2_anon_leakfree", subtable="R2_anon_leakfree", label="Q5 Pseudonym + strict", anon_mode="pseudonym", **{**q5_kw, "prompt_style": "strict"}), ("Event2012",)),
            (Qwen8BSpec(exp_id="Q5_anon_blind_balanced", group="R2_anon_leakfree", subtable="R2_anon_leakfree", label="Q5 Blind + balanced_subevent", anon_mode="blind", **{**q5_kw, "prompt_style": "balanced_subevent"}), ("Event2018", "Event2012")),
            (Qwen8BSpec(exp_id="Q5_anon_blind_strict", group="R2_anon_leakfree", subtable="R2_anon_leakfree", label="Q5 Blind + strict", anon_mode="blind", **{**q5_kw, "prompt_style": "strict"}), ("Event2018", "Event2012")),
        ]

    if "variance" in reqs:
        plan["variance_specs"] = [
            Qwen8BSpec(exp_id="Q5_para1_ho27", group="R2_variance", subtable="R2_var_para", label="Q5 Paraphrase-1 (Newsroom, HO-27)", paraphrase_id="para1", **q5_kw),
            Qwen8BSpec(exp_id="Q5_para2_ho27", group="R2_variance", subtable="R2_var_para", label="Q5 Paraphrase-2 (Timeline, HO-27)", paraphrase_id="para2", **q5_kw),
            Qwen8BSpec(exp_id="Q5_temp0p3_s1_ho27", group="R2_variance", subtable="R2_var_temp", label="Q5 Temp=0.3 Sample-1 (HO-27)", temperature=0.3, top_p=0.95, cache_salt="t03_s1", **q5_kw),
            Qwen8BSpec(exp_id="Q5_temp0p3_s2_ho27", group="R2_variance", subtable="R2_var_temp", label="Q5 Temp=0.3 Sample-2 (HO-27)", temperature=0.3, top_p=0.95, cache_salt="t03_s2", **q5_kw),
            Qwen8BSpec(exp_id="Q5_temp0p3_s3_ho27", group="R2_variance", subtable="R2_var_temp", label="Q5 Temp=0.3 Sample-3 (HO-27)", temperature=0.3, top_p=0.95, cache_salt="t03_s3", **q5_kw),
        ]

    return plan


def run_spec_with_init(
    spec: Qwen8BSpec,
    dataset_name: str,
    ds_map: Dict[int, Any],
    emb_map: Dict[int, np.ndarray],
    init_map: Dict[int, np.ndarray],
    embed_model: str,
    blocks: Sequence[int],
    client: Any,
    runs_dir: Path,
    docs_runs_dir: Path,
    *,
    max_workers: int = 8,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """Run any `(Qwen8BSpec, custom_init_map)` concurrently, writing compacted archive to both dirs."""
    dlow = dataset_name.lower()
    out_json = runs_dir / f"{spec.exp_id}_{dlow}.json"
    docs_json = docs_runs_dir / f"{spec.exp_id}_{dlow}.json"
    target_blocks = [int(b) for b in blocks]

    if out_json.exists() and not force_rerun:
        try:
            cached = json.loads(out_json.read_text(encoding="utf-8"))
            if list(cached.get("blocks", [])) == target_blocks:
                _write_json_atomic(docs_json, cached)
                mf = cached["mean_full"]
                print(f"[SKIP/RESUME] {spec.exp_id:34s} ({dataset_name}) | AMI/NMI/ARI={mf['ami']:.2f}/{mf['nmi']:.2f}/{mf['ari']:.2f}", flush=True)
                return cached
        except Exception:
            pass

    audit_store = AnonymizationAuditStore() if spec.anon_mode is not None else None
    if spec.total_budget == 0:
        eff_client: Any = CosineThresholdClient(match_threshold=0.70)
        prompt_builder = None
    else:
        prompt_builder = None
        if (
            spec.anon_mode is not None
            or spec.prompt_lang != "en"
            or spec.paraphrase_id is not None
            or not (spec.prompt_style == "strict" and int(spec.max_keywords) > 0)
        ):
            prompt_builder = make_llm_prompt_builder(
                prompt_style=spec.prompt_style,
                max_medoids=spec.max_medoids,
                max_keywords=spec.max_keywords,
                clean_empty_keywords=True,
                anon_mode=spec.anon_mode,
                audit_store=audit_store,
                prompt_lang=spec.prompt_lang,
                paraphrase_id=spec.paraphrase_id,
            )
        eff_client = (
            _SaltedClientProxy(
                client,
                cache_salt=spec.cache_salt,
                temperature=spec.temperature,
                top_p=spec.top_p,
            )
            if (spec.cache_salt is not None or spec.temperature is not None or spec.top_p is not None)
            else client
        )

    ledger = getattr(eff_client, "ledger", None)
    sum0 = ledger.summary() if ledger is not None else {"total_calls": 0, "cached_calls": 0}
    t_run = time.perf_counter()

    def _run_blk(bid: int) -> Tuple[int, Dict[str, Any]]:
        sd = ds_map[bid]
        emb = emb_map[bid]
        lbl0 = init_map[bid]
        lbl, shown_mask, st = run_frag_sed(
            block_id=bid,
            ds=sd,
            embeddings=emb,
            labels_init=lbl0,
            client=eff_client,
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
            rollover_unused_split=spec.rollover_unused_split,
            candidate_order=spec.candidate_order,
            prompt_builder=prompt_builder,
            strict_budget_cap=spec.strict_budget_cap,
            reserve_completion_tokens=spec.reserve_completion_tokens,
            evidence_mode=spec.evidence_mode,
        )
        au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=shown_mask)
        rec = _compact_block_record({
            "n_posts": int(len(sd)),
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
        })
        return bid, rec

    pool_w = max(1, min(int(max_workers), len(target_blocks)))
    if pool_w == 1 or spec.total_budget == 0:
        res_list = [_run_blk(b) for b in target_blocks]
    else:
        with ThreadPoolExecutor(max_workers=pool_w) as ex:
            res_list = [f.result() for f in [ex.submit(_run_blk, b) for b in target_blocks]]

    per_block = {f"M_{b:02d}": rec for b, rec in sorted(res_list, key=lambda x: x[0])}
    sum1 = ledger.summary() if ledger is not None else {"total_calls": 0, "cached_calls": 0}
    exp_ledger_calls = max(0, int(sum1["total_calls"]) - int(sum0["total_calls"]))
    exp_cached_calls = max(0, int(sum1["cached_calls"]) - int(sum0["cached_calls"]))
    exp_live_calls = max(0, exp_ledger_calls - exp_cached_calls)

    all_keys = [f"M_{b:02d}" for b in target_blocks]
    dev_keys = [f"M_{b:02d}" for b in target_blocks if b <= 5]
    ho_keys = [f"M_{b:02d}" for b in target_blocks if b >= 6]
    summary: Dict[str, Any] = {
        "exp_id": spec.exp_id,
        "group": spec.group,
        "subtable": spec.subtable,
        "label": spec.label,
        "dataset": dataset_name,
        "embed_model": embed_model,
        "decision_model": getattr(client, "model", "Qwen/Qwen3-8B") if spec.total_budget != 0 else "none",
        "spec": asdict(spec),
        "blocks": target_blocks,
        "mean_dev": aggregate_per_block(per_block, dev_keys) if dev_keys else {},
        "mean_full": aggregate_per_block(per_block, all_keys),
        "mean_held_out": aggregate_per_block(per_block, ho_keys) if ho_keys else {},
        "weighted_full": weighted_block_average(per_block, all_keys),
        "weighted_held_out": weighted_block_average(per_block, ho_keys) if ho_keys else {},
        "total_calls": sum(int(per_block[k]["calls"]) for k in all_keys),
        "split_calls": sum(int(per_block[k]["split_calls"]) for k in all_keys),
        "split_accepted": sum(int(per_block[k]["split_accepted"]) for k in all_keys),
        "merge_calls": sum(int(per_block[k]["merge_calls"]) for k in all_keys),
        "merge_ops": sum(int(per_block[k]["merge_ops"]) for k in all_keys),
        "blocked_by_cl": sum(int(per_block[k]["blocked_by_cl"]) for k in all_keys),
        "total_tokens": sum(int(per_block[k]["tokens"]) for k in all_keys),
        "prompt_tokens": sum(int(per_block[k]["prompt_tokens"]) for k in all_keys),
        "completion_tokens": sum(int(per_block[k]["completion_tokens"]) for k in all_keys),
        "split_tokens": sum(int(per_block[k]["split_tokens"]) for k in all_keys),
        "merge_tokens": sum(int(per_block[k]["merge_tokens"]) for k in all_keys),
        "total_parse_errors": sum(int(per_block[k]["parse_errors"]) for k in all_keys),
        "live_calls": exp_live_calls,
        "cached_calls": exp_cached_calls,
        "elapsed_wall_sec": round(time.perf_counter() - t_run, 2),
        "per_block": per_block,
    }
    if audit_store is not None:
        summary["anonymization_audit"] = audit_store.summarize_for_dataset(dataset_name)

    _write_json_atomic(out_json, summary)
    _write_json_atomic(docs_json, summary)

    mf = summary["mean_full"]
    mho = summary["mean_held_out"]
    ho_s = f"HO AMI/ARI={mho['ami']:5.2f}/{mho['ari']:5.2f} | " if mho else ""
    print(
        f"[DONE] {spec.exp_id:34s} ({dataset_name}) | AMI/NMI/ARI={mf['ami']:5.2f}/{mf['nmi']:5.2f}/{mf['ari']:5.2f} "
        f"| {ho_s}calls={summary['total_calls']:4d} (live={exp_live_calls}, cache={exp_cached_calls}) "
        f"tok={summary['total_tokens']:7,d} err={summary['total_parse_errors']} wall={summary['elapsed_wall_sec']:.1f}s",
        flush=True,
    )
    return summary


def run_post_pair_dsu_budget(
    cl_mode: bool,
    budget: int,
    dataset_name: str,
    ctx: Dict[str, Any],
    blocks: Sequence[int],
    client: Any,
    runs_dir: Path,
    docs_runs_dir: Path,
    *,
    max_workers: int = 8,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """Execute one matched-budget post-pair + cluster DSU baseline concurrently."""
    tag = "dsu" if cl_mode else "dsu_nocl"
    exp_id = f"Q5_post_pair_{tag}_B{int(budget)}"
    dlow = dataset_name.lower()
    out_json = runs_dir / f"{exp_id}_{dlow}.json"
    docs_json = docs_runs_dir / f"{exp_id}_{dlow}.json"
    target_blocks = [int(b) for b in blocks]

    if out_json.exists() and not force_rerun:
        try:
            cached = json.loads(out_json.read_text(encoding="utf-8"))
            if list(cached.get("blocks", [])) == target_blocks:
                _write_json_atomic(docs_json, cached)
                mf = cached["mean_full"]
                print(f"[SKIP/RESUME] {exp_id:34s} ({dataset_name}) | AMI/ARI={mf['ami']:.2f}/{mf['ari']:.2f}", flush=True)
                return cached
        except Exception:
            pass

    pb = make_llm_prompt_builder(prompt_style="inclusive_story", max_medoids=1, max_keywords=0, clean_empty_keywords=True)
    ledger = getattr(client, "ledger", None)
    sum0 = ledger.summary() if ledger is not None else {"total_calls": 0, "cached_calls": 0}
    t_run = time.perf_counter()

    def _run_blk(bid: int) -> Tuple[int, Dict[str, Any]]:
        sd, emb, lbl0 = ctx["ds"][bid], ctx["emb"][bid], ctx["init_2dse"][bid]
        lbl, shown_mask, st = run_post_pair_cluster_dsu_baseline(
            block_id=bid,
            ds=sd,
            embeddings=emb,
            labels_init=lbl0,
            client=client,
            total_budget=int(budget),
            tau_lo=0.50,
            knn_k=15,
            knn_sim_threshold=0.50,
            attr_alpha=0.50,
            cluster_cannot_link=bool(cl_mode),
            strategy_tag=exp_id,
            prompt_builder=pb,
        )
        au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=shown_mask)
        return bid, {
            "n_posts": int(len(sd)),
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

    pool_w = max(1, min(int(max_workers), len(target_blocks)))
    with ThreadPoolExecutor(max_workers=pool_w) as ex:
        res_list = [f.result() for f in [ex.submit(_run_blk, b) for b in target_blocks]]

    per_block = {f"M_{b:02d}": rec for b, rec in sorted(res_list, key=lambda x: x[0])}
    sum1 = ledger.summary() if ledger is not None else {"total_calls": 0, "cached_calls": 0}
    exp_ledger_calls = max(0, int(sum1["total_calls"]) - int(sum0["total_calls"]))
    exp_cached_calls = max(0, int(sum1["cached_calls"]) - int(sum0["cached_calls"]))
    exp_live_calls = max(0, exp_ledger_calls - exp_cached_calls)
    all_keys = [f"M_{b:02d}" for b in target_blocks]
    ho_keys = [f"M_{b:02d}" for b in target_blocks if b >= 6]

    summary = {
        "exp_id": exp_id,
        "group": "R2_pair_dsu",
        "label": f"Post-Pair + Cluster DSU (Qwen3-8B, cluster_cl={cl_mode}, B={budget})",
        "dataset": dataset_name,
        "embed_model": ctx["embed_model"],
        "decision_model": getattr(client, "model", "Qwen/Qwen3-8B"),
        "total_budget": int(budget),
        "cluster_cannot_link": bool(cl_mode),
        "blocks": target_blocks,
        "mean_full": aggregate_per_block(per_block, all_keys),
        "mean_held_out": aggregate_per_block(per_block, ho_keys) if ho_keys else {},
        "weighted_full": weighted_block_average(per_block, all_keys),
        "weighted_held_out": weighted_block_average(per_block, ho_keys) if ho_keys else {},
        "total_calls": sum(int(per_block[k]["calls"]) for k in all_keys),
        "total_tokens": sum(int(per_block[k]["tokens"]) for k in all_keys),
        "prompt_tokens": sum(int(per_block[k]["prompt_tokens"]) for k in all_keys),
        "completion_tokens": sum(int(per_block[k]["completion_tokens"]) for k in all_keys),
        "merge_ops": sum(int(per_block[k]["merge_ops"]) for k in all_keys),
        "blocked_by_cl": sum(int(per_block[k]["blocked_by_cl"]) for k in all_keys),
        "total_parse_errors": sum(int(per_block[k]["parse_errors"]) for k in all_keys),
        "live_calls": exp_live_calls,
        "cached_calls": exp_cached_calls,
        "elapsed_wall_sec": round(time.perf_counter() - t_run, 2),
        "per_block": per_block,
    }
    _write_json_atomic(out_json, summary)
    _write_json_atomic(docs_json, summary)
    mf = summary["mean_full"]
    mho = summary["mean_held_out"]
    print(
        f"[DONE] {exp_id:34s} ({dataset_name}) | AMI/NMI/ARI={mf['ami']:5.2f}/{mf['nmi']:5.2f}/{mf['ari']:5.2f} "
        f"| HO AMI/ARI={mho.get('ami',0):5.2f}/{mho.get('ari',0):5.2f} | calls={summary['total_calls']} (live={exp_live_calls}, cache={exp_cached_calls}) tok={summary['total_tokens']:,}",
        flush=True,
    )
    return summary


def _load_or_build_local_step0(
    cache_dir: Path,
    base_tag: str,
    dname: str,
    ds_map: Dict[int, Any],
    emb_map: Dict[int, np.ndarray],
    blocks: Sequence[int],
    *,
    method: str,
    knn_k: int = 15,
    tau_knn: float = 0.50,
    attr_alpha: float = 0.50,
    kmeans_scale: float = 0.5,
) -> Dict[int, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dlow = dname.lower()
    out: Dict[int, np.ndarray] = {}
    for bid in blocks:
        cpath = cache_dir / f"{dlow}_M{bid:02d}_{base_tag}.npz"
        sd, emb = ds_map[bid], emb_map[bid]
        if cpath.exists():
            try:
                with np.load(cpath, allow_pickle=False) as d:
                    lbl = np.asarray(d["labels"], dtype=np.int64)
                if len(lbl) == len(sd):
                    out[bid] = lbl
                    continue
            except Exception:
                pass
        if method == "spherical_kmeans":
            k_eff = max(2, int(round(float(kmeans_scale) * math.sqrt(len(sd)))))
            lbl = build_base_partition("spherical_kmeans", sd, emb, n_clusters=k_eff, seed=42)
        else:
            lbl = build_base_partition("2d_se", sd, emb, knn_k=knn_k, knn_sim_threshold=tau_knn, attr_alpha=attr_alpha, refine_moves=True)
        tmp = cpath.with_suffix(".npz.tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, labels=np.asarray(lbl, dtype=np.int64))
        os.replace(tmp, cpath)
        out[bid] = lbl
    return out


def _compute_anon_dev10_selection(docs_runs_dir: Path) -> Dict[str, Any]:
    """Select optimal anonymization rubric strictly on Dev-10 (M_01..M_05) -> blind HO-27."""
    p0p1_dir = ROOT / "docs" / "results" / "p0_p1_qwen3_8b" / "runs"

    def _find_json(eid: str, dname: str) -> Optional[Dict[str, Any]]:
        fname = f"{eid}_{dname.lower()}.json"
        for cand in (docs_runs_dir / fname, p0p1_dir / fname):
            if cand.exists():
                return json.loads(cand.read_text(encoding="utf-8"))
        return None

    modes = {
        "pseudonym": [
            ("strict", "Q5_anon_pseudonym_strict"),
            ("balanced_subevent", "Q5_anon_pseudonym_balanced"),
            ("inclusive_story", "Q5_anon_pseudonym"),
        ],
        "blind": [
            ("strict", "Q5_anon_blind_strict"),
            ("balanced_subevent", "Q5_anon_blind_balanced"),
            ("inclusive_story", "Q5_anon_blind"),
        ],
    }
    report: Dict[str, Any] = {}
    for mode, entries in modes.items():
        rows = []
        for rubric, eid in entries:
            j_en = _find_json(eid, "Event2012")
            j_fr = _find_json(eid, "Event2018")
            if j_en is None or j_fr is None:
                continue
            dev_records = [j_en["per_block"][f"M_{b:02d}"] for b in range(1, 6)] + [j_fr["per_block"][f"M_{b:02d}"] for b in range(1, 6)]
            ho_records = [j_en["per_block"][f"M_{b:02d}"] for b in range(6, 22)] + [j_fr["per_block"][f"M_{b:02d}"] for b in range(6, 17)]

            def _avg_obj(recs: List[Dict[str, Any]], obj: str) -> float:
                vals = []
                for r in recs:
                    au = r["audit"]
                    vals.append(score_dev_metrics({
                        "ami": au["ami"] * 100.0,
                        "nmi": au["nmi"] * 100.0,
                        "ari": au["ari"] * 100.0,
                        "micro_b3_f1": au["bcubed_full"]["micro_b3_f1"] * 100.0,
                        "macro_b3_f1": au["bcubed_full"]["macro_b3_f1"] * 100.0,
                    }, obj))
                return round(float(np.mean(vals)), 3)

            def _means(recs: List[Dict[str, Any]]) -> Dict[str, float]:
                return {
                    m: round(float(np.mean([r["audit"][m] * 100.0 for r in recs])), 2)
                    for m in ("ami", "nmi", "ari")
                }

            rows.append({
                "rubric": rubric,
                "exp_id": eid,
                "dev10_ami_nmi_ari": _avg_obj(dev_records, "ami_nmi_ari"),
                "dev10_legacy_5metric": _avg_obj(dev_records, "legacy_5metric"),
                "dev10_means": _means(dev_records),
                "ho27_means": _means(ho_records),
                "full37_means": _means(dev_records + ho_records),
            })
        best_3m = max(rows, key=lambda x: x["dev10_ami_nmi_ari"])["rubric"] if rows else None
        best_5m = max(rows, key=lambda x: x["dev10_legacy_5metric"])["rubric"] if rows else None
        report[mode] = {"candidates": rows, "dev10_winner_3metric": best_3m, "dev10_winner_5metric": best_5m}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local R2 paper-hardening API + CPU suites.")
    parser.add_argument("--suite", type=str, default="all", choices=ALL_SUITES + ("all",))
    parser.add_argument("--provider", type=str, default="siliconflow")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--pace-sec", type=float, default=0.04)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "r2_paper_hardening"))
    parser.add_argument("--docs-dir", type=str, default=str(ROOT / "docs" / "results" / "r2_paper_hardening"))
    parser.add_argument("--gpu-exports-dir", type=str, default=str(ROOT / "docs" / "results" / "r2_gpu" / "exports"))
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    plan = build_r2_plan(args.suite)
    print(f"=== Planned R2 Paper-Hardening Suites (suite={args.suite}, provider={args.provider}) ===")
    print(f"  sens          : {len(plan['sens_specs'])} Full-37 configs")
    print(f"  sched         : {len(plan['sched_specs'])} Full-37 configs")
    print(f"  pair_dsu      : {len(plan['pair_dsu_configs'])} Full-37 configs")
    print(f"  coarse_stress : 2 bases x {len(plan['coarse_stress_specs'])} variants (Full-37)")
    print(f"  step0_sens    : {len(plan['step0_grid_points'])} Step-0 grid points x 2 (Full-37)")
    print(f"  anon_leakfree : {len(plan['anon_runs'])} dataset runs")
    print(f"  variance      : {len(plan['variance_specs'])} HO-27 configs")
    print(f"  bge_m3_q5     : {plan['bge_m3_q5']} (reads exported .npz from {args.gpu_exports_dir})")
    if args.dry_run:
        return

    out_dir = Path(args.out_dir)
    runs_dir = out_dir / "runs"
    step0_cache_dir = out_dir / "step0_cache"
    docs_dir = Path(args.docs_dir)
    docs_runs_dir = docs_dir / "runs"
    for d in (out_dir, runs_dir, step0_cache_dir, docs_dir, docs_runs_dir):
        d.mkdir(parents=True, exist_ok=True)

    preloaded_ctx = {dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname]) for dname in ("Event2018", "Event2012")}
    clients = {
        dname: create_r2_client(dname, out_dir, provider=args.provider, model_override=args.model, pace_sec=args.pace_sec)
        for dname in ("Event2018", "Event2012")
    }

    def _run_default_ctx(sp: Qwen8BSpec, dname: str, blocks: Sequence[int]) -> Dict[str, Any]:
        c = preloaded_ctx[dname]
        return run_spec_with_init(
            sp, dname, c["ds"], c["emb"], c["init_2dse"], c["embed_model"],
            blocks, clients[dname], runs_dir, docs_runs_dir,
            max_workers=args.max_workers, force_rerun=args.force_rerun,
        )

    # 1. sens
    for sp in plan["sens_specs"]:
        for dname in ("Event2018", "Event2012"):
            _run_default_ctx(sp, dname, DATASET_BLOCKS[dname])

    # 2. sched
    for sp in plan["sched_specs"]:
        for dname in ("Event2018", "Event2012"):
            _run_default_ctx(sp, dname, DATASET_BLOCKS[dname])

    # 3. pair_dsu
    for cl_mode, b in plan["pair_dsu_configs"]:
        for dname in ("Event2018", "Event2012"):
            run_post_pair_dsu_budget(
                cl_mode, b, dname, preloaded_ctx[dname], DATASET_BLOCKS[dname],
                clients[dname], runs_dir, docs_runs_dir,
                max_workers=args.max_workers, force_rerun=args.force_rerun,
            )

    # 4. coarse_stress
    if plan["coarse_stress_specs"]:
        stress_bases = (
            ("coarse_kmeans", dict(method="spherical_kmeans", kmeans_scale=0.5)),
            ("noisy_2dse", dict(method="2d_se", knn_k=25, tau_knn=0.38, attr_alpha=1.50)),
        )
        for base_tag, base_kw in stress_bases:
            for dname in ("Event2018", "Event2012"):
                c = preloaded_ctx[dname]
                blocks = DATASET_BLOCKS[dname]
                init_map = _load_or_build_local_step0(step0_cache_dir, base_tag, dname, c["ds"], c["emb"], blocks, **base_kw)
                for vtag, sp_tpl in plan["coarse_stress_specs"]:
                    sp = Qwen8BSpec(**{**asdict(sp_tpl), "exp_id": f"R2_stress_{base_tag}_{vtag}", "label": f"Stress {base_tag}: {sp_tpl.label}"})
                    run_spec_with_init(
                        sp, dname, c["ds"], c["emb"], init_map, c["embed_model"],
                        blocks, clients[dname], runs_dir, docs_runs_dir,
                        max_workers=args.max_workers, force_rerun=args.force_rerun,
                    )

    # 5. step0_sens
    if plan["step0_grid_points"]:
        q5_kw = _q5_base_kw()
        for kk, tk, aa in plan["step0_grid_points"]:
            tag = f"k{kk}_t{f'{tk:.2f}'.replace('.', 'p')}_a{f'{aa:.2f}'.replace('.', 'p')}"
            for dname in ("Event2018", "Event2012"):
                c = preloaded_ctx[dname]
                blocks = DATASET_BLOCKS[dname]
                init_map = _load_or_build_local_step0(
                    step0_cache_dir, tag, dname, c["ds"], c["emb"], blocks,
                    method="2d_se", knn_k=kk, tau_knn=tk, attr_alpha=aa,
                )
                s0_sp = Qwen8BSpec(exp_id=f"R2_s0grid_{tag}_step0", group="R2_step0_sens", subtable="R2_step0_sens", label=f"Step-0 Grid (k={kk}, tau={tk:.2f}, alpha={aa:.2f})", total_budget=0)
                q5_sp = Qwen8BSpec(exp_id=f"R2_s0grid_{tag}_q5", group="R2_step0_sens", subtable="R2_step0_sens", label=f"Step-0 Grid (k={kk}, tau={tk:.2f}, alpha={aa:.2f}) + Q5", **q5_kw)
                run_spec_with_init(s0_sp, dname, c["ds"], c["emb"], init_map, c["embed_model"], blocks, clients[dname], runs_dir, docs_runs_dir, max_workers=args.max_workers, force_rerun=args.force_rerun)
                run_spec_with_init(q5_sp, dname, c["ds"], c["emb"], init_map, c["embed_model"], blocks, clients[dname], runs_dir, docs_runs_dir, max_workers=args.max_workers, force_rerun=args.force_rerun)

    # 6. anon_leakfree
    for sp, dnames in plan["anon_runs"]:
        for dname in dnames:
            _run_default_ctx(sp, dname, DATASET_BLOCKS[dname])

    # 7. variance
    for sp in plan["variance_specs"]:
        for dname in ("Event2018", "Event2012"):
            _run_default_ctx(sp, dname, HO_BLOCKS[dname])

    # 8. optional bge_m3_q5 from Colab exports
    if plan["bge_m3_q5"]:
        exp_dir = Path(args.gpu_exports_dir)
        q5_kw = _q5_base_kw()
        for dname in ("Event2018", "Event2012"):
            dlow = dname.lower()
            npz_path = exp_dir / f"bge_m3_ctx_{dlow}.npz"
            if not npz_path.exists():
                print(f"[SKIP bge_m3_q5] Missing Colab export: {npz_path}")
                continue
            data = np.load(npz_path, allow_pickle=False)
            meta = json.loads(str(data["meta_json"]))
            tau_star = float(meta["tau_knn_star"])
            ds_map = preloaded_ctx[dname]["ds"]
            blocks = DATASET_BLOCKS[dname]
            emb_map = {b: np.asarray(data[f"emb_M{b:02d}"], dtype=np.float32) for b in blocks}
            init_def = {b: np.asarray(data[f"s0_def_M{b:02d}"], dtype=np.int64) for b in blocks}
            init_cal = {b: np.asarray(data[f"s0_cal_M{b:02d}"], dtype=np.int64) for b in blocks}
            for vtag, tk, imap in (("def", 0.50, init_def), ("cal", tau_star, init_cal)):
                sp = Qwen8BSpec(exp_id=f"R2_bge_m3_{vtag}_fragsed_q5", group="R2_bge_m3_q5", subtable="R2_bge_m3_q5", label=f"bge-m3 ({vtag}, tau_knn={tk:.2f}) FRAG-SED x Q5", **{**q5_kw, "tau_lo": tk})
                run_spec_with_init(
                    sp, dname, ds_map, emb_map, imap, "BAAI/bge-m3",
                    blocks, clients[dname], runs_dir, docs_runs_dir,
                    max_workers=args.max_workers, force_rerun=args.force_rerun,
                )

    # Consolidate compact index + leak-free Dev-10 anonymization table
    summary_records = []
    for p in sorted(docs_runs_dir.glob("*.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        summary_records.append({k: v for k, v in j.items() if k != "per_block"})

    total_live = sum(int(r.get("live_calls", 0)) for r in summary_records)
    total_cached = sum(int(r.get("cached_calls", 0)) for r in summary_records)
    anon_dev10 = _compute_anon_dev10_selection(docs_runs_dir)

    summary_out = {
        "suite": args.suite,
        "provider": args.provider,
        "n_run_files": len(summary_records),
        "total_live_calls_session": total_live,
        "total_cached_calls_session": total_cached,
        "anon_dev10_leakfree_selection": anon_dev10,
        "runs": summary_records,
    }
    _write_json_atomic(out_dir / "r2_paper_hardening_summary.json", summary_out)
    _write_json_atomic(docs_dir / "r2_paper_hardening_summary.json", summary_out)
    print(f"\n=== Completed R2 Suite={args.suite} | files={len(summary_records)} | live={total_live:,} | cached={total_cached:,} ===")


if __name__ == "__main__":
    main()
