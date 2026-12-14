"""Leak-free hyperparameter & prompt calibration runner for FRAG-SED x Qwen/Qwen3-8B (API).

Runs Dev-10 (`M_01..M_05`) Prompt x Summary x Structural synergy selection via an
OpenAI-compatible API (default: SiliconFlow `Qwen/Qwen3-8B`), replaying any matching
calls from existing `results/full_event*/ledgers/shared_cache.jsonl` read-only, and
validates the Dev-10 optimal configuration on Full-37 (`M_01..M_21` + `M_01..M_16`),
bounded token budgets (`B=5k, 10k, 20k`), and zero-token Cross-Day Linking (`M_06+`).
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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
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


_ABL = _load_script_module("run_ablation_reranker_q8b_base", "run_ablation_reranker.py")
_CAL = _load_script_module("run_calibration_opt_reranker_q8b_base", "run_calibration_opt_reranker.py")

DATASET_BLOCKS: Dict[str, List[int]] = _ABL.DATASET_BLOCKS
aggregate_per_block = _ABL.aggregate_per_block
load_all_completed_runs = _ABL.load_all_completed_runs
pool_two_datasets = _ABL.pool_two_datasets
prepare_dataset_context = _ABL.prepare_dataset_context

pool_dev_blocks = _CAL.pool_dev_blocks
select_best_on_dev = _CAL.select_best_on_dev

from frag_sed.algorithm import run_frag_sed
from frag_sed.anonymizer import AnonymizationAuditStore
from frag_sed.baselines import DEV_OBJECTIVES
from frag_sed.credentials import load_provider_key
from frag_sed.cross_day import evaluate_cross_day_stream
from frag_sed.ledger import TokenLedger
from frag_sed.llm_client import LLM_PROMPT_LANGS, BudgetedLLMClient, make_llm_prompt_builder
from frag_sed.metrics import full_partition_audit

DEV_BLOCKS: Dict[str, List[int]] = {
    "Event2018": [1, 2, 3, 4, 5],
    "Event2012": [1, 2, 3, 4, 5],
}

DEFAULT_SEED_CACHES: Dict[str, Path] = {
    "Event2012": ROOT / "results" / "full_event2012_m01_m21" / "ledgers" / "shared_cache.jsonl",
    "Event2018": ROOT / "results" / "full_event2018_m01_m16" / "ledgers" / "shared_cache.jsonl",
}


def _tag_num(val: float) -> str:
    return f"{float(val):.2f}".replace(".", "p")


@dataclass(frozen=True)
class Qwen8BSpec:
    exp_id: str
    group: str
    subtable: str
    label: str
    prompt_style: str = "strict"
    max_medoids: int = 2
    max_keywords: int = 5
    use_idf_keywords: bool = True
    k: int = 4
    tau_lo: Optional[float] = 0.50
    m_split: int = 8
    delta: float = 0.12
    total_budget: Optional[int] = None
    split_ratio: float = 0.20
    enable_split: bool = True
    enable_merge: bool = True
    use_cannot_link: bool = True
    merge_order: str = "utility"
    split_order: str = "suspicion"
    order_seed: int = 42
    anon_mode: Optional[str] = None
    prompt_lang: str = "en"
    cache_salt: Optional[str] = None
    rollover_unused_split: bool = True
    candidate_order: str = "sim_desc"
    paraphrase_id: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    strict_budget_cap: bool = False
    reserve_completion_tokens: int = 32
    evidence_mode: str = "medoid"


class _SaltedClientProxy:
    """Delegate calls to an underlying LLM client while injecting salt and sampling overrides."""

    def __init__(
        self,
        inner: Any,
        cache_salt: Optional[str] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> None:
        self._inner = inner
        self._cache_salt = str(cache_salt) if cache_salt is not None else None
        self._temperature = float(temperature) if temperature is not None else None
        self._top_p = float(top_p) if top_p is not None else None
        self.model = getattr(inner, "model", "unknown")
        self.ledger = getattr(inner, "ledger", None)

    def call_json(self, *args: Any, **kwargs: Any) -> Any:
        if self._cache_salt is not None:
            kwargs.setdefault("cache_salt", self._cache_salt)
        if self._temperature is not None:
            kwargs.setdefault("temperature_override", self._temperature)
        if self._top_p is not None:
            kwargs.setdefault("top_p_override", self._top_p)
        return self._inner.call_json(*args, **kwargs)


def build_stage1_qwen8b_specs(mode: str = "compact") -> List[Qwen8BSpec]:
    """Build Stage-1 Dev-10 Prompt x Summary calibration specs."""
    if mode not in {"compact", "full"}:
        raise ValueError(f"Unsupported mode: {mode!r}")

    specs = [
        Qwen8BSpec(
            exp_id="Q0_step0_2dse",
            group="Q1_prompt_summary",
            subtable="Q1_stage1",
            label="Step 0 only (2D-SE, B=0)",
            total_budget=0,
        ),
        Qwen8BSpec(
            exp_id="Q1_base_default",
            group="Q1_prompt_summary",
            subtable="Q1_stage1",
            label="Baseline strict (2M+5KW)",
            prompt_style="strict",
            max_medoids=2,
            max_keywords=5,
        ),
        Qwen8BSpec(
            exp_id="Q1_strict_nokw",
            group="Q1_prompt_summary",
            subtable="Q1_stage1",
            label="strict (2M+0KW, clean headers)",
            prompt_style="strict",
            max_medoids=2,
            max_keywords=0,
        ),
        Qwen8BSpec(
            exp_id="Q1_balanced_def",
            group="Q1_prompt_summary",
            subtable="Q1_stage1",
            label="balanced_subevent (2M+5KW)",
            prompt_style="balanced_subevent",
            max_medoids=2,
            max_keywords=5,
        ),
        Qwen8BSpec(
            exp_id="Q1_balanced_nokw",
            group="Q1_prompt_summary",
            subtable="Q1_stage1",
            label="balanced_subevent (2M+0KW)",
            prompt_style="balanced_subevent",
            max_medoids=2,
            max_keywords=0,
        ),
        Qwen8BSpec(
            exp_id="Q1_asym_nokw",
            group="Q1_prompt_summary",
            subtable="Q1_stage1",
            label="asymmetric (2M+0KW)",
            prompt_style="asymmetric",
            max_medoids=2,
            max_keywords=0,
        ),
        Qwen8BSpec(
            exp_id="Q1_inclusive_nokw",
            group="Q1_prompt_summary",
            subtable="Q1_stage1",
            label="inclusive_story (2M+0KW)",
            prompt_style="inclusive_story",
            max_medoids=2,
            max_keywords=0,
        ),
    ]
    if mode == "full":
        specs.append(
            Qwen8BSpec(
                exp_id="Q1_asym_def",
                group="Q1_prompt_summary",
                subtable="Q1_stage1",
                label="asymmetric (2M+5KW)",
                prompt_style="asymmetric",
                max_medoids=2,
                max_keywords=5,
            )
        )
    return specs


def build_stage2_qwen8b_synergy_specs(
    anchor_spec_dict: Dict[str, Any],
    mode: str = "compact",
) -> Tuple[List[Qwen8BSpec], Dict[str, List[Tuple[Any, str]]]]:
    """Build Stage-2 Dev-10 one-factor structural & packing sweeps around the Stage-1 anchor."""
    if mode not in {"compact", "full"}:
        raise ValueError(f"Unsupported mode: {mode!r}")

    p_style = str(anchor_spec_dict.get("prompt_style", "strict"))
    base_med = int(anchor_spec_dict.get("max_medoids", 2))
    base_kw = int(anchor_spec_dict.get("max_keywords", 0))
    base_k = int(anchor_spec_dict.get("k", 4))
    base_tau = float(anchor_spec_dict.get("tau_lo", 0.50))
    base_ms = int(anchor_spec_dict.get("m_split", 8))
    base_delta = float(anchor_spec_dict.get("delta", 0.12))
    base_es = bool(anchor_spec_dict.get("enable_split", True))
    base_cl = bool(anchor_spec_dict.get("use_cannot_link", True))

    def _make_spec(exp_id: str, subtable: str, label: str, **overrides: Any) -> Qwen8BSpec:
        params: Dict[str, Any] = {
            "prompt_style": p_style,
            "max_medoids": base_med,
            "max_keywords": base_kw,
            "k": base_k,
            "tau_lo": base_tau,
            "m_split": base_ms,
            "delta": base_delta,
            "enable_split": base_es,
            "use_cannot_link": base_cl,
        }
        params.update(overrides)
        return Qwen8BSpec(
            exp_id=exp_id,
            group="Q2_synergy",
            subtable=subtable,
            label=label,
            **params,
        )

    specs: List[Qwen8BSpec] = []
    factor_map: Dict[str, List[Tuple[Any, str]]] = {
        "max_medoids": [],
        "k": [],
        "tau_lo": [],
        "m_split": [],
        "delta": [],
        "enable_split": [],
    }
    if mode == "full":
        factor_map["use_cannot_link"] = []

    med_grid = (1, 2, 3) if mode == "compact" else (1, 2, 3, 4)
    for mm in med_grid:
        if mm == base_med:
            factor_map["max_medoids"].append((mm, "__ANCHOR__"))
            continue
        eid = f"Q2_med{mm}"
        factor_map["max_medoids"].append((mm, eid))
        specs.append(_make_spec(eid, "Q2_max_medoids", f"Anchor + max_medoids={mm}", max_medoids=mm))

    for kv in (1, 2, 4, 6):
        if kv == base_k:
            factor_map["k"].append((kv, "__ANCHOR__"))
            continue
        eid = f"Q2_k{kv}"
        factor_map["k"].append((kv, eid))
        specs.append(_make_spec(eid, "Q2_k", f"Anchor + k={kv}", k=kv))

    for tau in (0.40, 0.45, 0.50, 0.55):
        if abs(tau - base_tau) < 1e-9:
            factor_map["tau_lo"].append((tau, "__ANCHOR__"))
            continue
        eid = f"Q2_tau{_tag_num(tau)}"
        factor_map["tau_lo"].append((tau, eid))
        specs.append(_make_spec(eid, "Q2_tau_lo", f"Anchor + tau_lo={tau:.2f}", tau_lo=tau))

    ms_grid = (8, 16, 32) if mode == "compact" else (4, 8, 16, 32)
    for ms in ms_grid:
        if ms == base_ms:
            factor_map["m_split"].append((ms, "__ANCHOR__"))
            continue
        eid = f"Q2_ms{ms}"
        factor_map["m_split"].append((ms, eid))
        specs.append(_make_spec(eid, "Q2_m_split", f"Anchor + m_split={ms}", m_split=ms))

    delta_grid = (0.12, 0.18, 0.24) if mode == "compact" else (0.06, 0.12, 0.18, 0.24)
    for d in delta_grid:
        if abs(d - base_delta) < 1e-9:
            factor_map["delta"].append((d, "__ANCHOR__"))
            continue
        eid = f"Q2_d{_tag_num(d)}"
        factor_map["delta"].append((d, eid))
        specs.append(_make_spec(eid, "Q2_delta", f"Anchor + delta={d:.2f}", delta=d))

    for es in (True, False):
        if es == base_es:
            factor_map["enable_split"].append((es, "__ANCHOR__"))
            continue
        eid = "Q2_wo_split" if not es else "Q2_with_split"
        lbl = "Anchor w/o Step 1 Split" if not es else "Anchor with Step 1 Split"
        factor_map["enable_split"].append((es, eid))
        specs.append(_make_spec(eid, "Q2_enable_split", lbl, enable_split=es))

    if mode == "full":
        for cl in (True, False):
            if cl == base_cl:
                factor_map["use_cannot_link"].append((cl, "__ANCHOR__"))
                continue
            eid = "Q2_wo_cl" if not cl else "Q2_with_cl"
            lbl = "Anchor w/o Cannot-Link" if not cl else "Anchor with Cannot-Link"
            factor_map["use_cannot_link"].append((cl, eid))
            specs.append(_make_spec(eid, "Q2_use_cannot_link", lbl, use_cannot_link=cl))

    return specs, factor_map


def _params_desc(params: Dict[str, Any]) -> str:
    sp_s = "" if params.get("enable_split", True) else ",noSplit"
    cl_s = "" if params.get("use_cannot_link", True) else ",noCL"
    return (
        f"{params['prompt_style']},med={params['max_medoids']},kw={params['max_keywords']},"
        f"k={params['k']},tau={float(params['tau_lo']):.2f},ms={params['m_split']},"
        f"d={float(params['delta']):.2f}{sp_s}{cl_s}"
    )


def _spec_from_params(
    exp_id: str,
    group: str,
    subtable: str,
    label: str,
    params: Dict[str, Any],
    **overrides: Any,
) -> Qwen8BSpec:
    merged: Dict[str, Any] = {
        "prompt_style": str(params["prompt_style"]),
        "max_medoids": int(params["max_medoids"]),
        "max_keywords": int(params["max_keywords"]),
        "k": int(params["k"]),
        "tau_lo": float(params["tau_lo"]) if params.get("tau_lo") is not None else None,
        "m_split": int(params["m_split"]),
        "delta": float(params["delta"]),
        "enable_split": bool(params.get("enable_split", True)),
        "enable_merge": bool(params.get("enable_merge", True)),
        "use_cannot_link": bool(params.get("use_cannot_link", True)),
    }
    merged.update(overrides)
    return Qwen8BSpec(
        exp_id=exp_id,
        group=group,
        subtable=subtable,
        label=label,
        **merged,
    )


def build_stage3_full37_specs(
    final_opt_params: Dict[str, Any],
    mode: str = "compact",
) -> List[Qwen8BSpec]:
    """Build Stage-3 Full-37 validation specs (Step-0, baseline, optimal, bounded budgets)."""
    specs = [
        Qwen8BSpec(
            exp_id="Q0_step0_2dse_full37",
            group="Q3_full37",
            subtable="Q5_full37",
            label="Step 0 only (2D-SE, B=0)",
            total_budget=0,
        ),
        Qwen8BSpec(
            exp_id="Q5_base_default_full37",
            group="Q3_full37",
            subtable="Q5_full37",
            label="Baseline strict (2M+5KW, k=4, tau=0.50, ms=8, d=0.12)",
            prompt_style="strict",
            max_medoids=2,
            max_keywords=5,
        ),
        _spec_from_params(
            "Q5_optimal_full37",
            "Q3_full37",
            "Q5_full37",
            f"Optimal ({_params_desc(final_opt_params)})",
            final_opt_params,
        ),
        _spec_from_params(
            "Q5_opt_B5000",
            "Q3_full37",
            "Q5_full37_budgets",
            "Optimal B=5,000 (sr=0.20)",
            final_opt_params,
            total_budget=5000,
            split_ratio=0.20,
        ),
        _spec_from_params(
            "Q5_opt_B10000",
            "Q3_full37",
            "Q5_full37_budgets",
            "Optimal B=10,000 (sr=0.20)",
            final_opt_params,
            total_budget=10000,
            split_ratio=0.20,
        ),
        _spec_from_params(
            "Q5_opt_B20000",
            "Q3_full37",
            "Q5_full37_budgets",
            "Optimal B=20,000 (sr=0.20)",
            final_opt_params,
            total_budget=20000,
            split_ratio=0.20,
        ),
        _spec_from_params(
            "Q5_opt_B20000_sr10",
            "Q3_full37",
            "Q5_full37_budgets",
            "Optimal B=20,000 (sr=0.10)",
            final_opt_params,
            total_budget=20000,
            split_ratio=0.10,
        ),
    ]
    if mode == "full" and final_opt_params.get("enable_split", True):
        specs.append(
            _spec_from_params(
                "Q5_opt_wo_split",
                "Q3_full37",
                "Q5_full37_components",
                "Optimal w/o Step 1 Split",
                final_opt_params,
                enable_split=False,
            )
        )
    return specs


def create_dataset_client(
    dataset_name: str,
    out_dir: Path,
    *,
    provider: str = "siliconflow",
    model_override: Optional[str] = None,
    pace_sec: float = 0.08,
    seed_caches: Optional[Dict[str, Path]] = None,
) -> BudgetedLLMClient:
    """Create a thread-safe, ledger-backed `BudgetedLLMClient` preloading read-only seed caches."""
    base_url, def_model, api_key = load_provider_key(provider)
    model_name = model_override or def_model
    cache_map = DEFAULT_SEED_CACHES if seed_caches is None else seed_caches
    seed_path = cache_map.get(dataset_name)
    extra_dirs = [seed_path] if (seed_path is not None and seed_path.exists()) else None

    ledger_dir = out_dir / "ledgers" / f"{dataset_name.lower()}_session"
    shared_cache = out_dir / "ledgers" / f"shared_cache_{dataset_name.lower()}.jsonl"
    ledger = TokenLedger(
        ledger_dir,
        extra_cache_dirs=extra_dirs,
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


def run_single_qwen8b_experiment(
    spec: Qwen8BSpec,
    dataset_name: str,
    ctx: Dict[str, Any],
    blocks: Sequence[int],
    client: Any,
    runs_dir: Path,
    *,
    max_workers: int = 6,
    save_labels_npz: bool = False,
    force_rerun: bool = False,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Execute one `(Qwen8BSpec, dataset)` run across blocks concurrently with exact resume."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_json = runs_dir / f"{spec.exp_id}_{dataset_name.lower()}.json"
    labels_npz = runs_dir / f"{spec.exp_id}_{dataset_name.lower()}_labels.npz"
    target_blocks = [int(b) for b in blocks]

    if out_json.exists() and not force_rerun and (not save_labels_npz or labels_npz.exists()):
        try:
            cached = json.loads(out_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cached = {}
        if list(cached.get("blocks", [])) == target_blocks:
            if not quiet:
                mf = cached["mean_full"]
                print(
                    f"[SKIP/RESUME] {spec.exp_id:24s} ({dataset_name}) | "
                    f"AMI/NMI/ARI={mf['ami']:.2f}/{mf['nmi']:.2f}/{mf['ari']:.2f}",
                    flush=True,
                )
            return cached

    audit_store = AnonymizationAuditStore() if spec.anon_mode is not None else None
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

    def _run_block(bid: int) -> Tuple[int, Dict[str, Any], np.ndarray]:
        sd = ctx["ds"][bid]
        emb = ctx["emb"][bid]
        lbl0 = ctx["init_2dse"][bid]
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
        return bid, rec, lbl

    per_block: Dict[str, Any] = {}
    pred_labels_map: Dict[str, np.ndarray] = {}
    pool_workers = max(1, min(int(max_workers), len(target_blocks)))
    if pool_workers == 1:
        results_list = [_run_block(bid) for bid in target_blocks]
    else:
        with ThreadPoolExecutor(max_workers=pool_workers) as ex:
            futs = [ex.submit(_run_block, bid) for bid in target_blocks]
            results_list = [fut.result() for fut in futs]

    for bid, rec, lbl in sorted(results_list, key=lambda x: x[0]):
        bkey = f"M_{bid:02d}"
        per_block[bkey] = rec
        if save_labels_npz:
            pred_labels_map[bkey] = lbl.astype(np.int32)

    sum1 = ledger.summary() if ledger is not None else {"total_calls": 0, "cached_calls": 0}
    exp_ledger_calls = max(0, int(sum1["total_calls"]) - int(sum0["total_calls"]))
    exp_cached_calls = max(0, int(sum1["cached_calls"]) - int(sum0["cached_calls"]))
    exp_live_calls = max(0, exp_ledger_calls - exp_cached_calls)

    all_keys = [f"M_{b:02d}" for b in target_blocks]
    ho_keys = [f"M_{b:02d}" for b in target_blocks if b >= 6]
    summary: Dict[str, Any] = {
        "exp_id": spec.exp_id,
        "group": spec.group,
        "subtable": spec.subtable,
        "label": spec.label,
        "dataset": dataset_name,
        "embed_model": ctx["embed_model"],
        "decision_model": getattr(client, "model", "Qwen/Qwen3-8B"),
        "decision_mode": f"json_api:{spec.prompt_style}",
        "spec": asdict(spec),
        "blocks": target_blocks,
        "mean_full": aggregate_per_block(per_block, all_keys),
        "mean_held_out": aggregate_per_block(per_block, ho_keys) if ho_keys else {},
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

    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if save_labels_npz and pred_labels_map:
        np.savez_compressed(labels_npz, **pred_labels_map)

    if not quiet:
        mf = summary["mean_full"]
        mho = summary["mean_held_out"]
        ho_str = f"HO AMI={mho['ami']:5.2f} | " if mho else ""
        print(
            f"[DONE] {spec.exp_id:24s} ({dataset_name}) | "
            f"AMI/NMI/ARI={mf['ami']:5.2f}/{mf['nmi']:5.2f}/{mf['ari']:5.2f} "
            f"B3={mf['micro_b3']:5.2f}/{mf['macro_b3']:5.2f} | {ho_str}"
            f"calls={summary['total_calls']:4d} (live={exp_live_calls}, cache={exp_cached_calls}) "
            f"tok={summary['total_tokens']:7,d} err={summary['total_parse_errors']} "
            f"wall={summary['elapsed_wall_sec']:.1f}s",
            flush=True,
        )
    return summary


def run_qwen8b_cross_day_audit(
    preloaded_ctx: Dict[str, Dict[str, Any]],
    full_runs_dir: Path,
    out_dir: Path,
    opt_exp_ids: Sequence[str] = ("Q5_base_default_full37", "Q5_optimal_full37"),
) -> Dict[str, Any]:
    """Run zero-token Cross-Day Longitudinal Linking (`M_06+`) comparing Step-0, Baseline, Optimal."""
    report: Dict[str, Any] = {}
    unique_ids = list(dict.fromkeys(opt_exp_ids))
    for dname, blks in DATASET_BLOCKS.items():
        if dname not in preloaded_ctx:
            continue
        ctx = preloaded_ctx[dname]
        sources: List[Tuple[str, Any, Optional[Dict[int, List[Tuple[int, int]]]]]] = [
            ("Step0_2DSE", [(bid, ctx["ds"][bid], ctx["emb"][bid], ctx["init_2dse"][bid]) for bid in blks], None)
        ]
        for eid in unique_ids:
            jp = full_runs_dir / f"{eid}_{dname.lower()}.json"
            npzp = full_runs_dir / f"{eid}_{dname.lower()}_labels.npz"
            if not jp.exists() or not npzp.exists():
                continue
            jobj = json.loads(jp.read_text(encoding="utf-8"))
            npz_d = np.load(npzp)
            stream = [(bid, ctx["ds"][bid], ctx["emb"][bid], npz_d[f"M_{bid:02d}"]) for bid in blks]
            cl_map = {
                bid: [tuple(p) for p in jobj["per_block"][f"M_{bid:02d}"].get("cannot_pairs", [])]
                for bid in blks
            }
            sources.append((eid, stream, cl_map))

        rows: List[Dict[str, Any]] = []
        for sname, stream, cl_map in sources:
            for mode, tau_p in (
                ("no_link", 0.85),
                ("proto_only", 0.80),
                ("proto_only", 0.85),
                ("proto_only", 0.90),
                ("proto_attr_only", 0.85),
                ("oracle_band", 0.85),
            ):
                res = evaluate_cross_day_stream(
                    stream,
                    mode=mode,
                    eval_start_block=6,
                    tau_proto=tau_p,
                    block_cannot_links=cl_map,
                )
                rows.append({"source": sname, **res})
        report[dname] = rows

    out_path = out_dir / "Q5_optimal_cross_day_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _mean3(m: Dict[str, Any]) -> float:
    return round((float(m["ami"]) + float(m["nmi"]) + float(m["ari"])) / 3.0, 2)


def _fmt_triple(m: Optional[Dict[str, Any]]) -> str:
    if not m:
        return "-"
    return f"{m['ami']:.2f}/{m['nmi']:.2f}/{m['ari']:.2f}"


def generate_qwen8b_calibration_report(
    dev_results: Dict[str, Dict[str, Dict[str, Any]]],
    full_results: Dict[str, Dict[str, Dict[str, Any]]],
    stage1_ids: Sequence[str],
    stage1_winner_id: str,
    stage1_winner_dev: Dict[str, Any],
    factor_map: Dict[str, List[Tuple[Any, str]]],
    opt_combined_candidate: Dict[str, Any],
    final_dev_winner_id: str,
    final_opt_params: Dict[str, Any],
    out_dir: Path,
    *,
    model_name: str = "Qwen/Qwen3-8B",
    cross_day_report: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path]:
    """Generate Markdown, CSV, and metadata reports for the Qwen3-8B calibration search."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(eid: str) -> str:
        return stage1_winner_id if eid == "__ANCHOR__" else eid

    md: List[str] = [
        f"# FRAG-SED x `{model_name}` (API) Hyperparameter Calibration & Optimal Search Report",
        "",
        f"- **Dev-10 Stage-1 Anchor (`M_01..M_05`)**: `{stage1_winner_id}` "
        f"(Dev-10 composite=`{stage1_winner_dev['dev_score']:.3f}`, "
        f"AMI/NMI/ARI=`{stage1_winner_dev['ami']:.2f}/{stage1_winner_dev['nmi']:.2f}/{stage1_winner_dev['ari']:.2f}`)",
        f"- **Stage-2 Per-Factor Combined Candidate**: `{opt_combined_candidate}`",
        f"- **Final Dev-10 Selected Winner (`final_dev_winner_id`)**: `{final_dev_winner_id}` -> `{final_opt_params}`",
        "",
    ]

    csv_rows: List[Dict[str, Any]] = []
    seen_csv: set[Tuple[str, str]] = set()

    def _dev_row(eid: str) -> Tuple[Dict[str, Any], str]:
        ds_map = dev_results[eid]
        en = ds_map.get("Event2012")
        fr = ds_map.get("Event2018")
        ref = en or fr
        assert ref is not None
        dm = pool_dev_blocks(en, fr)
        sp_c = (en["split_calls"] if en else 0) + (fr["split_calls"] if fr else 0)
        sp_a = (en["split_accepted"] if en else 0) + (fr["split_accepted"] if fr else 0)
        mg_c = (en["merge_calls"] if en else 0) + (fr["merge_calls"] if fr else 0)
        mg_o = (en["merge_ops"] if en else 0) + (fr["merge_ops"] if fr else 0)
        tot_c = (en["total_calls"] if en else 0) + (fr["total_calls"] if fr else 0)
        tot_t = (en["total_tokens"] if en else 0) + (fr["total_tokens"] if fr else 0)
        en_s = _fmt_triple(en["mean_full"] if en else None)
        fr_s = _fmt_triple(fr["mean_full"] if fr else None)
        line = (
            f"| `{eid}` | {ref['label']} | {dm['dev_score']:.3f} | "
            f"{_fmt_triple(dm)} | {en_s} | {fr_s} | "
            f"{tot_c} ({sp_c}/{sp_a} -> {mg_c}/{mg_o}) | {tot_t:,} |"
        )
        row = {
            "scope": "Dev-10",
            "exp_id": eid,
            "label": ref["label"],
            "dev10_score": dm["dev_score"],
            "dev10_ami": dm["ami"],
            "dev10_nmi": dm["nmi"],
            "dev10_ari": dm["ari"],
            "en_ami": en["mean_full"]["ami"] if en else "",
            "en_nmi": en["mean_full"]["nmi"] if en else "",
            "en_ari": en["mean_full"]["ari"] if en else "",
            "fr_ami": fr["mean_full"]["ami"] if fr else "",
            "fr_nmi": fr["mean_full"]["nmi"] if fr else "",
            "fr_ari": fr["mean_full"]["ari"] if fr else "",
            "pooled27_ami": "",
            "pooled27_nmi": "",
            "pooled27_ari": "",
            "pooled37_ami": "",
            "pooled37_nmi": "",
            "pooled37_ari": "",
            "total_calls": tot_c,
            "total_tokens": tot_t,
        }
        return row, line

    dev_header = (
        "| Exp ID | Setting | Dev-10 Score | Dev-10 (AMI/NMI/ARI) | "
        "EN Dev (AMI/NMI/ARI) | FR Dev (AMI/NMI/ARI) | Calls (Sp/Acc -> Mg/Ops) | Dev Tokens |"
    )
    dev_sep = "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"

    dev_sections: List[Tuple[str, List[str]]] = [
        ("1. Dev-10 Stage 1: Baseline vs Prompt Rubrics & Medoids-Only (`M_01..M_05`)", list(stage1_ids))
    ]
    for fname, pairs in factor_map.items():
        dev_sections.append(
            (f"2.{fname}: Dev-10 One-Factor Synergy around `{stage1_winner_id}`", [_resolve(e) for _, e in pairs])
        )

    for title, eids in dev_sections:
        present = [eid for eid in dict.fromkeys(eids) if eid in dev_results]
        if not present:
            continue
        md.extend([f"## {title}", "", dev_header, dev_sep])
        for eid in present:
            r, line = _dev_row(eid)
            md.append(line)
            if ("Dev-10", eid) not in seen_csv:
                seen_csv.add(("Dev-10", eid))
                csv_rows.append(r)
        md.append("")

    # Section 3: Dev-10 Global Leaderboard
    dev_ranked: List[Tuple[float, str, str, Dict[str, Any]]] = []
    for eid in sorted(dev_results.keys()):
        r, line = _dev_row(eid)
        if ("Dev-10", eid) not in seen_csv:
            seen_csv.add(("Dev-10", eid))
            csv_rows.append(r)
        dev_ranked.append((float(r["dev10_score"]), eid, line, r))
    dev_ranked.sort(key=lambda x: (-x[0], x[1]))
    if dev_ranked:
        md.extend([
            "## 3. Dev-10 Global Leaderboard (All Stage 1–2b Candidates)",
            "",
            f"| Rank | {dev_header[2:]}",
            f"| :---: | {dev_sep[2:]}",
        ])
        for idx, (_sc, _eid, line, _r) in enumerate(dev_ranked[:12], start=1):
            md.append(f"| #{idx} | {line[2:]}")
        md.append("")

    # Section 4: Full-37 Verification & Bounded Budget Frontier
    full_order = [
        "Q0_step0_2dse_full37",
        "Q5_base_default_full37",
        "Q5_optimal_full37",
        "Q5_opt_wo_split",
        "Q5_opt_B5000",
        "Q5_opt_B10000",
        "Q5_opt_B20000",
        "Q5_opt_B20000_sr10",
    ]
    present_full = [eid for eid in full_order if eid in full_results]
    for eid in sorted(full_results.keys()):
        if eid not in present_full:
            present_full.append(eid)

    if present_full:
        md.extend([
            "## 4. Full-37 Validation & Bounded Budget Frontier (`M_01..M_21` + `M_01..M_16`)",
            "",
            "| Exp ID | Setting | EN2012 Full (AMI/NMI/ARI) | FR2018 Full (AMI/NMI/ARI) | "
            "Pooled-27 HO (AMI/NMI/ARI) | Pooled-37 Full (AMI/NMI/ARI) | 3-Mean | Calls (Sp/Mg) | Tokens (Prompt+Comp) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for eid in present_full:
            ds_map = full_results[eid]
            en = ds_map.get("Event2012")
            fr = ds_map.get("Event2018")
            ref = en or fr
            assert ref is not None
            p27 = pool_two_datasets(en, fr, held_out_only=True)
            p37 = pool_two_datasets(en, fr, held_out_only=False)
            m3 = _mean3(p37)
            sp_c = (en["split_calls"] if en else 0) + (fr["split_calls"] if fr else 0)
            mg_c = (en["merge_calls"] if en else 0) + (fr["merge_calls"] if fr else 0)
            pt_all = (en.get("prompt_tokens", 0) if en else 0) + (fr.get("prompt_tokens", 0) if fr else 0)
            ct_all = (en.get("completion_tokens", 0) if en else 0) + (fr.get("completion_tokens", 0) if fr else 0)
            md.append(
                f"| `{eid}` | {ref['label']} | {_fmt_triple(en['mean_full'] if en else None)} | "
                f"{_fmt_triple(fr['mean_full'] if fr else None)} | {_fmt_triple(p27)} | {_fmt_triple(p37)} | "
                f"{m3:.2f} | {p37['total_calls']} ({sp_c}/{mg_c}) | {p37['total_tokens']:,} ({pt_all:,}+{ct_all:,}) |"
            )
            if ("Full-37", eid) not in seen_csv:
                seen_csv.add(("Full-37", eid))
                dm = pool_dev_blocks(en, fr)
                csv_rows.append(
                    {
                        "scope": "Full-37",
                        "exp_id": eid,
                        "label": ref["label"],
                        "dev10_score": dm["dev_score"],
                        "dev10_ami": dm["ami"],
                        "dev10_nmi": dm["nmi"],
                        "dev10_ari": dm["ari"],
                        "en_ami": en["mean_full"]["ami"] if en else "",
                        "en_nmi": en["mean_full"]["nmi"] if en else "",
                        "en_ari": en["mean_full"]["ari"] if en else "",
                        "fr_ami": fr["mean_full"]["ami"] if fr else "",
                        "fr_nmi": fr["mean_full"]["nmi"] if fr else "",
                        "fr_ari": fr["mean_full"]["ari"] if fr else "",
                        "pooled27_ami": p27["ami"],
                        "pooled27_nmi": p27["nmi"],
                        "pooled27_ari": p27["ari"],
                        "pooled37_ami": p37["ami"],
                        "pooled37_nmi": p37["nmi"],
                        "pooled37_ari": p37["ari"],
                        "total_calls": p37["total_calls"],
                        "total_tokens": p37["total_tokens"],
                    }
                )
        md.append("")

    if cross_day_report:
        md.extend([
            "## 5. Zero-Token Cross-Day Longitudinal Linking (`M_06+`)",
            "",
            "| Dataset | Partition Source | Linking Mode | tau_proto | G-ARI | G-AMI | G-Micro-B3 | G-Macro-B3 | G-Tail-B3 | Pred Events |",
            "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for dname, rows in cross_day_report.items():
            for r in rows:
                md.append(
                    f"| `{dname}` | `{r['source']}` | `{r['mode']}` | {r['tau_proto']:.2f} | "
                    f"{r['g_ari']:.2f} | {r['g_ami']:.2f} | {r['g_mic_b3']:.2f} | "
                    f"{r['g_mac_b3']:.2f} | {r['g_tail_b3']:.2f} | {r['n_pred_events']} |"
                )
        md.append("")

    md_path = out_dir / "qwen3_8b_calibration_optimal_summary.md"
    md_path.write_text("\n".join(md), encoding="utf-8")

    csv_path = out_dir / "qwen3_8b_calibration_optimal_summary.csv"
    if csv_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    meta_path = out_dir / "qwen3_8b_calibration_optimal_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "model_name": model_name,
                "stage1_winner_id": stage1_winner_id,
                "stage1_winner_dev": stage1_winner_dev,
                "opt_combined_candidate": opt_combined_candidate,
                "final_dev_winner_id": final_dev_winner_id,
                "final_opt_params": final_opt_params,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return md_path, csv_path


def _params_signature(params: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        str(params.get("prompt_style", "strict")),
        int(params.get("max_medoids", 2)),
        int(params.get("max_keywords", 5)),
        int(params.get("k", 4)),
        round(float(params["tau_lo"]), 4) if params.get("tau_lo") is not None else None,
        int(params.get("m_split", 8)),
        round(float(params.get("delta", 0.12)), 4),
        bool(params.get("enable_split", True)),
        bool(params.get("use_cannot_link", True)),
    )


def run_qwen8b_calibration_pipeline(
    preloaded_ctx: Dict[str, Dict[str, Any]],
    datasets: Sequence[str],
    clients: Dict[str, Any],
    runs_dir: Path,
    out_dir: Path,
    *,
    mode: str = "compact",
    max_workers: int = 6,
    dev_objective: str = "ami_nmi_ari",
    prompt_lang: str = "en",
    force_rerun: bool = False,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Run Stages 1 -> 2 -> 2b (Dev-10 Guard) -> 3 (Full-37 & Cross-Day) end-to-end."""
    dev_runs_dir = runs_dir / "dev"
    full_runs_dir = runs_dir / "full37"
    dev_runs_dir.mkdir(parents=True, exist_ok=True)
    full_runs_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _exec(
        spec_list: Sequence[Qwen8BSpec],
        blocks_by_ds: Dict[str, List[int]],
        target_runs_dir: Path,
        save_npz_ids: Sequence[str] = (),
    ) -> None:
        npz_set = set(save_npz_ids)
        for idx, sp in enumerate(spec_list, start=1):
            eff_sp = replace(sp, prompt_lang=prompt_lang) if sp.prompt_lang != prompt_lang else sp
            print(f"\n--- ({idx}/{len(spec_list)}) {eff_sp.exp_id}: {eff_sp.label} ---", flush=True)
            for dname in datasets:
                run_single_qwen8b_experiment(
                    eff_sp,
                    dname,
                    preloaded_ctx[dname],
                    blocks_by_ds[dname],
                    clients[dname],
                    target_runs_dir,
                    max_workers=max_workers,
                    save_labels_npz=(eff_sp.exp_id in npz_set),
                    force_rerun=force_rerun,
                )

    # Stage 1: Dev-10 Prompt x Summary Calibration
    stage1_specs = build_stage1_qwen8b_specs(mode=mode)
    print(f"=== Stage 1 (Dev-10): Prompt x Summary Calibration ({len(stage1_specs)} specs) ===", flush=True)
    _exec(stage1_specs, DEV_BLOCKS, dev_runs_dir)

    dev_done = load_all_completed_runs(dev_runs_dir)
    stage1_nz_ids = [s.exp_id for s in stage1_specs if s.total_budget != 0]
    stage1_winner_id, stage1_winner_dev = select_best_on_dev(
        stage1_nz_ids, dev_done, dev_objective=dev_objective
    )
    winner_ref = dev_done[stage1_winner_id].get("Event2012") or dev_done[stage1_winner_id].get("Event2018")
    assert winner_ref is not None
    anchor_spec_dict = winner_ref["spec"]
    print(f"\n>>> [Dev-10 Stage-1 Winner] {stage1_winner_id} | Dev10={stage1_winner_dev}", flush=True)

    # Stage 2: Dev-10 One-Factor Synergy Refinement
    stage2_specs, factor_map = build_stage2_qwen8b_synergy_specs(anchor_spec_dict, mode=mode)
    print(f"\n=== Stage 2 (Dev-10): One-Factor Structural Synergy ({len(stage2_specs)} specs) ===", flush=True)
    _exec(stage2_specs, DEV_BLOCKS, dev_runs_dir)

    dev_done = load_all_completed_runs(dev_runs_dir)
    opt_combined: Dict[str, Any] = {
        "prompt_style": str(anchor_spec_dict.get("prompt_style", "strict")),
        "max_medoids": int(anchor_spec_dict.get("max_medoids", 2)),
        "max_keywords": int(anchor_spec_dict.get("max_keywords", 0)),
        "k": int(anchor_spec_dict.get("k", 4)),
        "tau_lo": float(anchor_spec_dict.get("tau_lo", 0.50)),
        "m_split": int(anchor_spec_dict.get("m_split", 8)),
        "delta": float(anchor_spec_dict.get("delta", 0.12)),
        "enable_split": bool(anchor_spec_dict.get("enable_split", True)),
        "use_cannot_link": bool(anchor_spec_dict.get("use_cannot_link", True)),
    }
    for fname, pairs in factor_map.items():
        cands = [stage1_winner_id if e == "__ANCHOR__" else e for _, e in pairs]
        best_eid, best_dm = select_best_on_dev(cands, dev_done, dev_objective=dev_objective)
        best_val = next(val for val, e in pairs if (stage1_winner_id if e == "__ANCHOR__" else e) == best_eid)
        opt_combined[fname] = best_val
        print(
            f"  [Dev-10 Factor Best] {fname:15s} -> {best_val} (from {best_eid}, dev_score={best_dm['dev_score']:.3f})",
            flush=True,
        )

    # Stage 2b: Dev-10 Guard against Negative Factor Interaction
    existing_sigs = {
        _params_signature((ds_map.get("Event2012") or ds_map.get("Event2018"))["spec"])
        for eid, ds_map in dev_done.items()
        if eid != "Q0_step0_2dse" and (ds_map.get("Event2012") or ds_map.get("Event2018"))
    }
    if _params_signature(opt_combined) not in existing_sigs:
        comb_spec = _spec_from_params(
            "Q3_opt_combined_dev",
            "Q2_synergy",
            "Q3_combined_guard",
            f"Combined Dev Guard ({_params_desc(opt_combined)})",
            opt_combined,
        )
        print(f"\n=== Stage 2b (Dev-10 Guard): Testing Novel Combined Config ===", flush=True)
        _exec([comb_spec], DEV_BLOCKS, dev_runs_dir)
        dev_done = load_all_completed_runs(dev_runs_dir)

    all_dev_nz_ids = [eid for eid in sorted(dev_done.keys()) if eid != "Q0_step0_2dse"]
    final_dev_winner_id, final_dev_metrics = select_best_on_dev(
        all_dev_nz_ids, dev_done, dev_objective=dev_objective
    )
    final_ref = dev_done[final_dev_winner_id].get("Event2012") or dev_done[final_dev_winner_id].get("Event2018")
    assert final_ref is not None
    final_spec = final_ref["spec"]
    final_opt_params: Dict[str, Any] = {
        "prompt_style": str(final_spec.get("prompt_style", "strict")),
        "max_medoids": int(final_spec.get("max_medoids", 2)),
        "max_keywords": int(final_spec.get("max_keywords", 0)),
        "k": int(final_spec.get("k", 4)),
        "tau_lo": float(final_spec.get("tau_lo", 0.50)),
        "m_split": int(final_spec.get("m_split", 8)),
        "delta": float(final_spec.get("delta", 0.12)),
        "enable_split": bool(final_spec.get("enable_split", True)),
        "use_cannot_link": bool(final_spec.get("use_cannot_link", True)),
    }
    print(f"\n>>> [Dev-10 Guarded Final Winner] {final_dev_winner_id} | Dev10={final_dev_metrics}", flush=True)
    print(f">>> Final Optimal Params: {final_opt_params}", flush=True)

    # Stage 3: Full-37 Validation + Bounded Budgets + Zero-Token Cross-Day Linking
    stage3_specs = build_stage3_full37_specs(final_opt_params, mode=mode)
    print(f"\n=== Stage 3 (Full-37): Validation & Budget Frontier ({len(stage3_specs)} specs) ===", flush=True)
    _exec(stage3_specs, DATASET_BLOCKS, full_runs_dir, save_npz_ids=("Q5_base_default_full37", "Q5_optimal_full37"))

    full_done = load_all_completed_runs(full_runs_dir)
    cross_day_rep = run_qwen8b_cross_day_audit(
        preloaded_ctx,
        full_runs_dir,
        out_dir,
        opt_exp_ids=("Q5_base_default_full37", "Q5_optimal_full37"),
    )

    sample_client = next(iter(clients.values()))
    model_name = getattr(sample_client, "model", "Qwen/Qwen3-8B")
    md_path, csv_path = generate_qwen8b_calibration_report(
        dev_done,
        full_done,
        [s.exp_id for s in stage1_specs],
        stage1_winner_id,
        stage1_winner_dev,
        factor_map,
        opt_combined,
        final_dev_winner_id,
        final_opt_params,
        out_dir,
        model_name=model_name,
        cross_day_report=cross_day_rep,
    )
    meta_out = {
        "stage1_winner_id": stage1_winner_id,
        "opt_combined_candidate": opt_combined,
        "final_dev_winner_id": final_dev_winner_id,
        "final_opt_params": final_opt_params,
    }
    return md_path, csv_path, meta_out


def run_smoke_test(provider: str, model_override: Optional[str], out_dir: Path) -> None:
    """Execute one minimal live JSON call to verify provider connectivity without printing secrets."""
    base_url, def_model, api_key = load_provider_key(provider)
    model_name = model_override or def_model
    ledger = TokenLedger(out_dir / "ledgers" / "smoke_test")
    client = BudgetedLLMClient(
        model=model_name,
        ledger=ledger,
        base_url=base_url,
        api_key=api_key,
        temperature=0.0,
        max_tokens=64,
        timeout_sec=30.0,
        use_json_mode=True,
        enable_thinking=False,
        min_pace_sec=0.05,
    )
    sys_msg = 'Return strictly valid JSON: {"matches": [<int id>, ...]}'
    user_msg = (
        "Anchor Fragment (size=2):\n  - Chelsea beat Arsenal 2-1 at Stamford Bridge.\n\n"
        "Candidate Fragments (IDs [1]):\nCandidate [1] (size=2):\n  - Chelsea clinch 2-1 London derby win over Arsenal.\n\n"
        'Return strict JSON: {"matches": [<int>, ...]}'
    )
    res = client.call_json(
        request_id="smoke_test_qwen3_8b",
        block_id=0,
        strategy="smoke_test",
        query_type="frag_merge",
        sys_msg=sys_msg,
        user_msg=user_msg,
    )
    assert res is not None, "Smoke test returned None"
    parsed, pt, ct, lat, status = res
    if not (status.startswith(("OK", "CACHED_REPLAY")) and isinstance(parsed, dict) and "matches" in parsed and pt > 0):
        raise RuntimeError(f"Smoke test failed: status={status!r}, parsed={parsed!r}, pt={pt}, ct={ct}")
    print(
        f"SMOKE_TEST_OK | provider={provider} model={model_name} base_url={base_url} "
        f"status={status} parsed={parsed} pt={pt} ct={ct} lat={lat:.2f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Local API hyperparameter & prompt calibration for Qwen/Qwen3-8B.")
    parser.add_argument("--datasets", type=str, default="Event2018,Event2012")
    parser.add_argument("--mode", type=str, default="compact", choices=["compact", "full"])
    parser.add_argument("--provider", type=str, default="siliconflow")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--pace-sec", type=float, default=0.08)
    parser.add_argument("--dev-objective", type=str, default="ami_nmi_ari", choices=DEV_OBJECTIVES)
    parser.add_argument("--prompt-lang", type=str, default="en", choices=LLM_PROMPT_LANGS)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "calibration_qwen3_8b"))
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.smoke_test:
        run_smoke_test(args.provider, args.model, out_dir)
        return

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    s1 = build_stage1_qwen8b_specs(mode=args.mode)
    print(f"=== Mode={args.mode} | Stage 1 (Dev-10): {len(s1)} specs ===")
    for i, sp in enumerate(s1, start=1):
        print(f"  {i}. {sp.exp_id:20s} | {sp.label}")
    print("Stage 2 (Dev-10): One-factor synergy refinement (max_medoids, k, tau_lo, m_split, delta, enable_split) + Stage 2b Guard")
    print("Stage 3 (Full-37): Q0 Step-0 + Q5 Baseline + Q5 Optimal + Bounded Budgets (5k/10k/20k) + Cross-Day Linking (M_06+)")
    if args.dry_run:
        return

    runs_dir = out_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    preloaded_ctx = {dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname]) for dname in datasets}
    clients = {
        dname: create_dataset_client(
            dname,
            out_dir,
            provider=args.provider,
            model_override=args.model,
            pace_sec=args.pace_sec,
        )
        for dname in datasets
    }

    md_path, csv_path, meta_out = run_qwen8b_calibration_pipeline(
        preloaded_ctx,
        datasets,
        clients,
        runs_dir,
        out_dir,
        mode=args.mode,
        max_workers=args.max_workers,
        dev_objective=args.dev_objective,
        prompt_lang=args.prompt_lang,
        force_rerun=args.force_rerun,
    )
    print(f"\nOptimal meta: {meta_out}\nMarkdown: {md_path}\nCSV: {csv_path}")


if __name__ == "__main__":
    main()
