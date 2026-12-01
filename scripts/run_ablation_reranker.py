"""Full-dataset ablation suite runner for FRAG-SED x Qwen/Qwen3-Reranker-0.6B.

Covers four structured ablation groups across Event2012 (M_01..M_21, 21 blocks)
and Event2018 (M_01..M_16, 16 blocks), with incremental JSON checkpointing,
threshold-independent pair-level probability caching, and automated Markdown/CSV
report generation:
  - A_component  : Core component, ordering, summary & instruction ablations
  - B_hyperparams: Gating (m_split, delta, tau_lo), pack size (k), threshold sweeps
  - C_budget     : Total-budget curve, split:merge ratios, bounded priority ordering
  - D_audit      : Anti-memorization anonymization (pseudonym/blind) + Cross-Day linking
"""

from __future__ import annotations

import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frag_sed.algorithm import run_frag_sed
from frag_sed.anonymizer import AnonymizationAuditStore
from frag_sed.cross_day import evaluate_cross_day_stream
from frag_sed.data import SocialDataset, load_socialed_npy, split_daily_blocks
from frag_sed.embeddings import load_or_extract_block_embeddings
from frag_sed.graph import build_message_graph
from frag_sed.metrics import full_partition_audit
from frag_sed.partition_cache import load_or_solve_2d_se
from frag_sed.reranker import (
    DEFAULT_RERANKER_MODEL,
    EVENT_INSTRUCT,
    MINIMAL_INSTRUCT,
    PairScoreCache,
    Qwen3RerankerClient,
    Qwen3RerankerScorer,
    make_frag_anonymized_prompt_builder,
)

DATASET_BLOCKS: Dict[str, List[int]] = {
    "Event2018": list(range(1, 17)),
    "Event2012": list(range(1, 22)),
}

ALL_GROUPS = ("A_component", "B_hyperparams", "C_budget", "D_audit")


@dataclass(frozen=True)
class AblationSpec:
    exp_id: str
    group: str
    subtable: str
    label: str
    total_budget: Optional[int] = None
    split_ratio: float = 0.20
    k: int = 4
    tau_lo: Optional[float] = 0.50
    m_split: int = 8
    delta: float = 0.12
    match_threshold: float = 0.50
    enable_split: bool = True
    enable_merge: bool = True
    use_cannot_link: bool = True
    merge_order: str = "utility"
    split_order: str = "suspicion"
    order_seed: int = 42
    max_medoids: int = 2
    max_keywords: int = 5
    use_idf_keywords: bool = True
    instruction_mode: str = "event"  # "event" | "minimal"
    anon_mode: Optional[str] = None  # None | "pseudonym" | "blind"


def build_ablation_specs(groups: Sequence[str] = ALL_GROUPS) -> List[AblationSpec]:
    """Return ordered, deduplicated ablation specs for the requested groups.

    `A0_step0_2dse` and `A1_full_default` are always prepended when needed so the
    pair cache is warmed cleanly and every sweep table has its reference anchor.
    """
    req = set(groups)
    specs: List[AblationSpec] = []

    # Always include A0 and A1 first (fast / cache-warmer / global reference)
    specs.append(
        AblationSpec(
            exp_id="A0_step0_2dse",
            group="A_component",
            subtable="A_component",
            label="Step 0 only (2D-SE, B=0)",
            total_budget=0,
        )
    )
    specs.append(
        AblationSpec(
            exp_id="A1_full_default",
            group="A_component",
            subtable="A_component",
            label="Full FRAG-SED (Default)",
        )
    )

    if "A_component" in req:
        specs.extend(
            [
                AblationSpec(
                    exp_id="A2_wo_split",
                    group="A_component",
                    subtable="A_component",
                    label="w/o Step 1 Split (Merge only)",
                    enable_split=False,
                ),
                AblationSpec(
                    exp_id="A3_wo_merge",
                    group="A_component",
                    subtable="A_component",
                    label="w/o Step 2 Merge (Split only)",
                    enable_merge=False,
                ),
                AblationSpec(
                    exp_id="A4_wo_cannot_link",
                    group="A_component",
                    subtable="A_component",
                    label="w/o Cannot-Link Constraints",
                    use_cannot_link=False,
                ),
                AblationSpec(
                    exp_id="A5_order_cosine",
                    group="A_component",
                    subtable="A_component",
                    label="Order: Cosine-Only (Greedy)",
                    merge_order="cosine",
                ),
                AblationSpec(
                    exp_id="A6_order_cosine_sum",
                    group="A_component",
                    subtable="A_component",
                    label="Order: w/o Size Leverage (Sum-Cos)",
                    merge_order="cosine_sum",
                ),
                AblationSpec(
                    exp_id="A7_order_random",
                    group="A_component",
                    subtable="A_component",
                    label="Order: Random (seed=42)",
                    merge_order="random",
                    split_order="random",
                ),
                AblationSpec(
                    exp_id="A8_wo_keywords",
                    group="A_component",
                    subtable="A_summary",
                    label="Summary: Medoids only (w/o KW)",
                    max_keywords=0,
                ),
                AblationSpec(
                    exp_id="A9_wo_medoids",
                    group="A_component",
                    subtable="A_summary",
                    label="Summary: Keywords only (w/o Medoids)",
                    max_medoids=0,
                ),
                AblationSpec(
                    exp_id="A10_medoid_1",
                    group="A_component",
                    subtable="A_summary",
                    label="Summary: 1 Medoid + 5 KW",
                    max_medoids=1,
                ),
                AblationSpec(
                    exp_id="A11_medoid_3",
                    group="A_component",
                    subtable="A_summary",
                    label="Summary: 3 Medoids + 5 KW",
                    max_medoids=3,
                ),
                AblationSpec(
                    exp_id="A12_wo_idf_kw",
                    group="A_component",
                    subtable="A_summary",
                    label="Summary: Raw-TF KW (w/o Cluster-IDF)",
                    use_idf_keywords=False,
                ),
                AblationSpec(
                    exp_id="A13_minimal_instruct",
                    group="A_component",
                    subtable="A_summary",
                    label="Prompt: Minimal Generic Instruction",
                    instruction_mode="minimal",
                ),
            ]
        )

    if "B_hyperparams" in req:
        for ms in (2, 4, 16, 32):
            specs.append(
                AblationSpec(
                    exp_id=f"B1_msplit_{ms}",
                    group="B_hyperparams",
                    subtable="B1_m_split",
                    label=f"m_split={ms}",
                    m_split=ms,
                )
            )
        for d in (0.00, 0.06, 0.18, 0.24):
            d_tag = f"{d:.2f}".replace(".", "p")
            specs.append(
                AblationSpec(
                    exp_id=f"B2_delta_{d_tag}",
                    group="B_hyperparams",
                    subtable="B2_delta",
                    label=f"delta={d:.2f}",
                    delta=d,
                )
            )
        for t in (0.35, 0.40, 0.45, 0.55, 0.60):
            t_tag = f"{t:.2f}".replace(".", "p")
            specs.append(
                AblationSpec(
                    exp_id=f"B3_taulo_{t_tag}",
                    group="B_hyperparams",
                    subtable="B3_tau_lo",
                    label=f"tau_lo={t:.2f}",
                    tau_lo=t,
                )
            )
        for kv in (1, 2, 6):
            specs.append(
                AblationSpec(
                    exp_id=f"B4_k_{kv}",
                    group="B_hyperparams",
                    subtable="B4_k",
                    label=f"k={kv}",
                    k=kv,
                )
            )
        for thr in (0.20, 0.30, 0.40, 0.60, 0.70, 0.80):
            th_tag = f"{thr:.2f}".replace(".", "p")
            specs.append(
                AblationSpec(
                    exp_id=f"B5_thr_{th_tag}",
                    group="B_hyperparams",
                    subtable="B5_threshold",
                    label=f"threshold={thr:.2f}",
                    match_threshold=thr,
                )
            )

    if "C_budget" in req:
        for b in (2000, 5000, 10000, 20000, 50000):
            specs.append(
                AblationSpec(
                    exp_id=f"C1_B{b}",
                    group="C_budget",
                    subtable="C1_budget_curve",
                    label=f"B_total={b:,} (sr=0.20)",
                    total_budget=b,
                    split_ratio=0.20,
                )
            )
        for b, b_tag in ((10000, "B10k"), (20000, "B20k")):
            for sr in (0.00, 0.10, 0.30, 0.50, 0.80):
                sr_pct = int(round(sr * 100))
                specs.append(
                    AblationSpec(
                        exp_id=f"C2_{b_tag}_sr{sr_pct}",
                        group="C_budget",
                        subtable=f"C2_split_ratio_{b_tag}",
                        label=f"{b_tag} split_ratio={sr:.2f}",
                        total_budget=b,
                        split_ratio=sr,
                    )
                )
        for b, b_tag in ((10000, "B10k"), (20000, "B20k")):
            for ord_name, ord_label in (
                ("cosine", "Cosine-Only"),
                ("cosine_sum", "Sum-Cosine (w/o Size)"),
                ("random", "Random"),
            ):
                specs.append(
                    AblationSpec(
                        exp_id=f"C3_{b_tag}_{ord_name}",
                        group="C_budget",
                        subtable=f"C3_order_{b_tag}",
                        label=f"{b_tag} Order={ord_label}",
                        total_budget=b,
                        split_ratio=0.20,
                        merge_order=ord_name,
                        split_order="random" if ord_name == "random" else "suspicion",
                    )
                )

    if "D_audit" in req:
        specs.extend(
            [
                AblationSpec(
                    exp_id="D1_anon_pseudonym",
                    group="D_audit",
                    subtable="D1_anonymization",
                    label="Anonymized: Pseudonym ([ENT_k])",
                    anon_mode="pseudonym",
                ),
                AblationSpec(
                    exp_id="D1_anon_blind",
                    group="D_audit",
                    subtable="D1_anonymization",
                    label="Anonymized: Blind ([ENTITY])",
                    anon_mode="blind",
                ),
            ]
        )

    return specs


def _default_embed_model(dataset_name: str) -> str:
    if "2018" in dataset_name:
        return "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    return "sentence-transformers/all-MiniLM-L6-v2"


def prepare_dataset_context(
    dataset_name: str,
    blocks_to_run: Sequence[int],
    embed_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Load dataset blocks, frozen embeddings, and cached Step-0 2D-SE partitions."""
    em = embed_model or _default_embed_model(dataset_name)
    ds_full = load_socialed_npy(dataset_name, sort_chronologically=True)
    blocks = split_daily_blocks(ds_full, merge_initial_days=7, min_block_size=200)

    ds_map: Dict[int, SocialDataset] = {}
    emb_map: Dict[int, np.ndarray] = {}
    init_2dse_map: Dict[int, np.ndarray] = {}
    for bid in blocks_to_run:
        _bname, bidx = blocks[bid]
        sd = ds_full.subset(bidx, name_suffix=f"_M{bid:02d}")
        emb = load_or_extract_block_embeddings(
            f"{dataset_name}_raw",
            bid,
            sd.texts,
            model_name=em,
            storage_dtype="float32",
            allow_legacy_cache=False,
            max_length=256,
        )
        g = build_message_graph(
            sd,
            emb,
            knn_k=15,
            knn_sim_threshold=0.50,
            attr_alpha=0.5,
            compute_non_entity_tfidf=False,
        )
        lbl0, _ = load_or_solve_2d_se(
            dataset_name=f"{dataset_name}_raw_f32_ml256",
            block_id=bid,
            adj=g.adj,
            knn_k=15,
            knn_sim_threshold=0.50,
            attr_alpha=0.5,
            refine_moves=True,
            embed_model=em,
        )
        ds_map[bid] = sd
        emb_map[bid] = emb
        init_2dse_map[bid] = lbl0
    return {"embed_model": em, "ds": ds_map, "emb": emb_map, "init_2dse": init_2dse_map}


def _prob_quantiles(samples: Sequence[float]) -> Dict[str, float]:
    arr = np.array(samples, dtype=np.float64) if samples else np.array([0.0])
    qs = np.percentile(arr, [10, 25, 50, 75, 90, 95])
    return {k: round(float(v), 4) for k, v in zip(("p10", "p25", "p50", "p75", "p90", "p95"), qs)}


def aggregate_per_block(per_block: Dict[str, Any], keys: Sequence[str]) -> Dict[str, float]:
    """Compute macro-averaged clustering, propagation, and error-transition metrics."""
    n = max(1, len(keys))
    ari = sum(per_block[k]["audit"]["ari"] * 100.0 for k in keys) / n
    nmi = sum(per_block[k]["audit"]["nmi"] * 100.0 for k in keys) / n
    ami = sum(per_block[k]["audit"]["ami"] * 100.0 for k in keys) / n
    mic_b3 = sum(per_block[k]["audit"]["bcubed_full"]["micro_b3_f1"] * 100.0 for k in keys) / n
    mac_b3 = sum(per_block[k]["audit"]["bcubed_full"]["macro_b3_f1"] * 100.0 for k in keys) / n
    d_ami = sum(per_block[k]["audit"].get("delta_ami", 0.0) * 100.0 for k in keys) / n
    shown_pct = sum(float(per_block[k].get("shown_pct", 0.0)) for k in keys) / n
    unq_dm = sum(
        per_block[k]["audit"].get("propagation_audit", {}).get("unqueried_delta_micro_b3_f1", 0.0) * 100.0
        for k in keys
    ) / n
    unq_dM = sum(
        per_block[k]["audit"].get("propagation_audit", {}).get("unqueried_delta_macro_b3_f1", 0.0) * 100.0
        for k in keys
    ) / n
    net_fm = sum(
        int(per_block[k]["audit"].get("error_transition", {}).get("net_false_merge_reduction", 0))
        for k in keys
    )
    net_fs = sum(
        int(per_block[k]["audit"].get("error_transition", {}).get("net_false_split_reduction", 0))
        for k in keys
    )
    return {
        "ari": round(ari, 2),
        "nmi": round(nmi, 2),
        "ami": round(ami, 2),
        "micro_b3": round(mic_b3, 2),
        "macro_b3": round(mac_b3, 2),
        "delta_ami": round(d_ami, 2),
        "shown_pct": round(shown_pct, 2),
        "unq_d_micro_b3": round(unq_dm, 2),
        "unq_d_macro_b3": round(unq_dM, 2),
        "net_fm_reduction": int(net_fm),
        "net_fs_reduction": int(net_fs),
    }


def run_single_ablation(
    spec: AblationSpec,
    dataset_name: str,
    ctx: Dict[str, Any],
    blocks: Sequence[int],
    scorer: Any,
    pair_cache: PairScoreCache,
    runs_dir: Path,
    *,
    model_id: str = DEFAULT_RERANKER_MODEL,
    batch_size: int = 16,
    max_length: int = 2048,
    save_labels_npz: bool = False,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """Execute one `(spec, dataset)` run with automatic checkpoint resume."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_json = runs_dir / f"{spec.exp_id}_{dataset_name.lower()}.json"
    labels_npz = runs_dir / f"{spec.exp_id}_{dataset_name.lower()}_labels.npz"

    if out_json.exists() and not force_rerun and (not save_labels_npz or labels_npz.exists()):
        cached_summary = json.loads(out_json.read_text(encoding="utf-8"))
        print(
            f"[SKIP/RESUME] {spec.exp_id} ({dataset_name}) | "
            f"Full ARI/NMI/AMI={cached_summary['mean_full']['ari']:.2f}/"
            f"{cached_summary['mean_full']['nmi']:.2f}/{cached_summary['mean_full']['ami']:.2f}",
            flush=True,
        )
        return cached_summary

    instruction = EVENT_INSTRUCT if spec.instruction_mode == "event" else MINIMAL_INSTRUCT
    client = Qwen3RerankerClient(
        scorer=scorer,
        ledger=None,
        pair_cache=pair_cache,
        model_id=model_id,
        instruction=instruction,
        match_threshold=spec.match_threshold,
        max_length=max_length,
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

    for bid in blocks:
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

    all_keys = [f"M_{b:02d}" for b in blocks]
    ho_keys = [f"M_{b:02d}" for b in blocks if b >= 6]
    summary: Dict[str, Any] = {
        "exp_id": spec.exp_id,
        "group": spec.group,
        "subtable": spec.subtable,
        "label": spec.label,
        "dataset": dataset_name,
        "embed_model": ctx["embed_model"],
        "decision_model": model_id,
        "decision_mode": "yesno_logit",
        "spec": asdict(spec),
        "blocks": list(blocks),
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

    mf = summary["mean_full"]
    mho = summary["mean_held_out"]
    print(
        f"[DONE] {spec.exp_id:22s} ({dataset_name}) | "
        f"Full ARI/NMI/AMI={mf['ari']:5.2f}/{mf['nmi']:5.2f}/{mf['ami']:5.2f} "
        f"B3={mf['micro_b3']:5.2f}/{mf['macro_b3']:5.2f} | "
        f"HO AMI={mho.get('ami', 0.0):5.2f} | "
        f"calls={summary['total_calls']:4d} tok={summary['total_tokens']:7,d} "
        f"cache={client.pair_cache_hits}/{client.pair_cache_hits + client.pair_cache_misses} "
        f"wall={summary['elapsed_wall_sec']:.1f}s",
        flush=True,
    )
    return summary


def run_cross_day_audit(
    preloaded_ctx: Dict[str, Dict[str, Any]],
    runs_dir: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    """Run zero-token cross-day linking comparing Step-0 (2D-SE) vs A1_full_default partitions."""
    report: Dict[str, Any] = {}
    for dname, blks in DATASET_BLOCKS.items():
        if dname not in preloaded_ctx:
            continue
        ctx = preloaded_ctx[dname]
        a1_json_path = runs_dir / f"A1_full_default_{dname.lower()}.json"
        a1_npz_path = runs_dir / f"A1_full_default_{dname.lower()}_labels.npz"
        if not a1_json_path.exists() or not a1_npz_path.exists():
            continue

        a1_json = json.loads(a1_json_path.read_text(encoding="utf-8"))
        a1_npz = np.load(a1_npz_path)

        step0_stream = [(bid, ctx["ds"][bid], ctx["emb"][bid], ctx["init_2dse"][bid]) for bid in blks]
        fragsed_stream = [(bid, ctx["ds"][bid], ctx["emb"][bid], a1_npz[f"M_{bid:02d}"]) for bid in blks]
        cl_map = {
            bid: [tuple(p) for p in a1_json["per_block"][f"M_{bid:02d}"].get("cannot_pairs", [])]
            for bid in blks
        }

        ds_rows: List[Dict[str, Any]] = []
        for source_name, stream, b_cl in (
            ("Step0_2DSE", step0_stream, None),
            ("FRAG_SED_Qwen3Reranker", fragsed_stream, cl_map),
        ):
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
                    block_cannot_links=b_cl,
                )
                ds_rows.append({"source": source_name, **res})
        report[dname] = ds_rows

    out_path = out_dir / "D2_cross_day_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def pool_two_datasets(
    summ_en: Optional[Dict[str, Any]],
    summ_fr: Optional[Dict[str, Any]],
    held_out_only: bool,
) -> Dict[str, Any]:
    recs: List[Dict[str, Any]] = []
    for s in (summ_en, summ_fr):
        if s is None:
            continue
        for bname, rec in s["per_block"].items():
            bid = int(bname.split("_")[1])
            if held_out_only and bid < 6:
                continue
            recs.append(rec)
    n = max(1, len(recs))
    return {
        "blocks": len(recs),
        "ari": round(sum(r["audit"]["ari"] * 100.0 for r in recs) / n, 2),
        "nmi": round(sum(r["audit"]["nmi"] * 100.0 for r in recs) / n, 2),
        "ami": round(sum(r["audit"]["ami"] * 100.0 for r in recs) / n, 2),
        "micro_b3": round(sum(r["audit"]["bcubed_full"]["micro_b3_f1"] * 100.0 for r in recs) / n, 2),
        "macro_b3": round(sum(r["audit"]["bcubed_full"]["macro_b3_f1"] * 100.0 for r in recs) / n, 2),
        "delta_ami": round(sum(r["audit"].get("delta_ami", 0.0) * 100.0 for r in recs) / n, 2),
        "shown_pct": round(sum(float(r.get("shown_pct", 0.0)) for r in recs) / n, 2),
        "unq_d_micro_b3": round(
            sum(r["audit"].get("propagation_audit", {}).get("unqueried_delta_micro_b3_f1", 0.0) * 100.0 for r in recs)
            / n,
            2,
        ),
        "total_calls": sum(int(r["calls"]) for r in recs),
        "total_tokens": sum(int(r["tokens"]) for r in recs),
    }


def generate_ablation_reports(
    all_results: Dict[str, Dict[str, Dict[str, Any]]],
    out_dir: Path,
    cross_day_report: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path]:
    """Generate publication-ready Markdown and CSV summaries across all completed runs."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ordered sections with explicit reference anchors included in each sweep table
    table_defs: List[Tuple[str, List[str]]] = [
        (
            "1. Core Architecture & Scheduling Ablations (Unbounded)",
            [
                "A0_step0_2dse",
                "A1_full_default",
                "A2_wo_split",
                "A3_wo_merge",
                "A4_wo_cannot_link",
                "A5_order_cosine",
                "A6_order_cosine_sum",
                "A7_order_random",
            ],
        ),
        (
            "2. Fragment Summary & Instruction Ablations (Unbounded)",
            [
                "A1_full_default",
                "A8_wo_keywords",
                "A9_wo_medoids",
                "A10_medoid_1",
                "A11_medoid_3",
                "A12_wo_idf_kw",
                "A13_minimal_instruct",
            ],
        ),
        (
            "3. Split Size Gate Sweep (m_split in {2, 4, 8*, 16, 32})",
            ["B1_msplit_2", "B1_msplit_4", "A1_full_default", "B1_msplit_16", "B1_msplit_32"],
        ),
        (
            "4. Split Separation Gate Sweep (delta in {0.00, 0.06, 0.12*, 0.18, 0.24})",
            ["B2_delta_0p00", "B2_delta_0p06", "A1_full_default", "B2_delta_0p18", "B2_delta_0p24"],
        ),
        (
            "5. Merge Cosine Lower Bound Sweep (tau_lo in {0.35..0.60})",
            [
                "B3_taulo_0p35",
                "B3_taulo_0p40",
                "B3_taulo_0p45",
                "A1_full_default",
                "B3_taulo_0p55",
                "B3_taulo_0p60",
            ],
        ),
        (
            "6. Candidate Pack Size Sweep (k in {1, 2, 4*, 6})",
            ["B4_k_1", "B4_k_2", "A1_full_default", "B4_k_6"],
        ),
        (
            "7. Reranker Decision Threshold Sweep (threshold in {0.20..0.80})",
            [
                "B5_thr_0p20",
                "B5_thr_0p30",
                "B5_thr_0p40",
                "A1_full_default",
                "B5_thr_0p60",
                "B5_thr_0p70",
                "B5_thr_0p80",
            ],
        ),
        (
            "8. Total-Budget Scaling Curve (split_ratio=0.20)",
            ["A0_step0_2dse", "C1_B2000", "C1_B5000", "C1_B10000", "C1_B20000", "C1_B50000", "A1_full_default"],
        ),
        (
            "9. Split:Merge Ratio under Tight Budget (B_total=10,000)",
            ["C2_B10k_sr0", "C2_B10k_sr10", "C1_B10000", "C2_B10k_sr30", "C2_B10k_sr50", "C2_B10k_sr80"],
        ),
        (
            "10. Split:Merge Ratio under Default Budget (B_total=20,000)",
            ["C2_B20k_sr0", "C2_B20k_sr10", "C1_B20000", "C2_B20k_sr30", "C2_B20k_sr50", "C2_B20k_sr80"],
        ),
        (
            "11. Bounded Priority Ordering (B_total=10,000 & 20,000)",
            [
                "C1_B10000",
                "C3_B10k_cosine",
                "C3_B10k_cosine_sum",
                "C3_B10k_random",
                "C1_B20000",
                "C3_B20k_cosine",
                "C3_B20k_cosine_sum",
                "C3_B20k_random",
            ],
        ),
        (
            "12. Anti-Memorization Anonymization Audit (Raw vs Pseudonym vs Blind)",
            ["A1_full_default", "D1_anon_pseudonym", "D1_anon_blind"],
        ),
    ]

    md: List[str] = [
        f"# FRAG-SED x `{DEFAULT_RERANKER_MODEL}` Full-Dataset Ablation Report",
        "",
        "> Full coverage across `Event2012` (`M_01..M_21`, 21 blocks) and `Event2018` (`M_01..M_16`, 16 blocks). "
        "Pooled 27 = Held-Out (`M_06+`, EN 16 + FR 11); Pooled 37 = Full (`EN 21 + FR 16`).",
        "",
    ]

    csv_rows: List[Dict[str, Any]] = []
    seen_csv_ids = set()

    header = (
        "| Exp ID | Setting | EN2012 Full (ARI/AMI/MicB3) | FR2018 Full (ARI/AMI/MicB3) | "
        "Pooled-27 HO (ARI/NMI/AMI/MicB3/MacB3) | Pooled-37 Full (ARI/AMI/MicB3) | "
        "Unq ΔMicB3 | Shown% | Calls (Sp/Mg) | Tokens |"
    )
    sep = "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"

    for title, exp_ids in table_defs:
        present = [eid for eid in exp_ids if eid in all_results]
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
            label = ref["label"]
            p27 = pool_two_datasets(en, fr, held_out_only=True)
            p37 = pool_two_datasets(en, fr, held_out_only=False)
            en_s = (
                f"{en['mean_full']['ari']:.2f}/{en['mean_full']['ami']:.2f}/{en['mean_full']['micro_b3']:.2f}"
                if en
                else "-"
            )
            fr_s = (
                f"{fr['mean_full']['ari']:.2f}/{fr['mean_full']['ami']:.2f}/{fr['mean_full']['micro_b3']:.2f}"
                if fr
                else "-"
            )
            sp_c = (en["split_calls"] if en else 0) + (fr["split_calls"] if fr else 0)
            mg_c = (en["merge_calls"] if en else 0) + (fr["merge_calls"] if fr else 0)
            md.append(
                f"| `{eid}` | {label} | {en_s} | {fr_s} | "
                f"{p27['ari']:.2f}/{p27['nmi']:.2f}/{p27['ami']:.2f}/{p27['micro_b3']:.2f}/{p27['macro_b3']:.2f} | "
                f"{p37['ari']:.2f}/{p37['ami']:.2f}/{p37['micro_b3']:.2f} | "
                f"{p37['unq_d_micro_b3']:+.2f} | {p37['shown_pct']:.2f}% | "
                f"{p37['total_calls']} ({sp_c}/{mg_c}) | {p37['total_tokens']:,} |"
            )

            if eid not in seen_csv_ids:
                seen_csv_ids.add(eid)
                csv_rows.append(
                    {
                        "exp_id": eid,
                        "group": ref["group"],
                        "label": label,
                        "en2012_full_ari": en["mean_full"]["ari"] if en else "",
                        "en2012_full_nmi": en["mean_full"]["nmi"] if en else "",
                        "en2012_full_ami": en["mean_full"]["ami"] if en else "",
                        "en2012_full_micro_b3": en["mean_full"]["micro_b3"] if en else "",
                        "en2012_full_macro_b3": en["mean_full"]["macro_b3"] if en else "",
                        "en2012_ho_ari": en["mean_held_out"].get("ari", "") if en else "",
                        "en2012_ho_ami": en["mean_held_out"].get("ami", "") if en else "",
                        "fr2018_full_ari": fr["mean_full"]["ari"] if fr else "",
                        "fr2018_full_nmi": fr["mean_full"]["nmi"] if fr else "",
                        "fr2018_full_ami": fr["mean_full"]["ami"] if fr else "",
                        "fr2018_full_micro_b3": fr["mean_full"]["micro_b3"] if fr else "",
                        "fr2018_full_macro_b3": fr["mean_full"]["macro_b3"] if fr else "",
                        "fr2018_ho_ari": fr["mean_held_out"].get("ari", "") if fr else "",
                        "fr2018_ho_ami": fr["mean_held_out"].get("ami", "") if fr else "",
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
                        "pooled37_delta_ami": p37["delta_ami"],
                        "pooled37_unq_d_micro_b3": p37["unq_d_micro_b3"],
                        "pooled37_shown_pct": p37["shown_pct"],
                        "total_calls": p37["total_calls"],
                        "split_calls": sp_c,
                        "merge_calls": mg_c,
                        "total_tokens": p37["total_tokens"],
                    }
                )
        md.append("")

    # Anonymization masking coverage details if present
    anon_ids = [eid for eid in ("D1_anon_pseudonym", "D1_anon_blind") if eid in all_results]
    if anon_ids:
        md.append("## 13. Anonymization Masking Coverage Audit")
        md.append("")
        md.append("| Exp ID | Dataset | Queries | Entity Mask% | Hashtag Mask% | Year Mask% | URL Mask% | Placeholder Density |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for eid in anon_ids:
            for dname in ("Event2012", "Event2018"):
                s = all_results[eid].get(dname)
                if not s or "anonymization_audit" not in s:
                    continue
                aa = s["anonymization_audit"]
                md.append(
                    f"| `{eid}` | `{dname}` | {aa['n_queries']} | "
                    f"{aa['entity_mask_rate'] * 100:.1f}% | {aa['hashtag_mask_rate'] * 100:.1f}% | "
                    f"{aa['year_mask_rate'] * 100:.1f}% | {aa['url_mask_rate'] * 100:.1f}% | "
                    f"{aa['placeholder_density'] * 100:.2f}% |"
                )
        md.append("")

    if cross_day_report:
        md.append("## 14. Zero-Token Cross-Day Longitudinal Linking Audit (Held-Out M_06+)")
        md.append("")
        md.append("| Dataset | Partition Source | Linking Mode | tau_proto | G-ARI | G-AMI | G-Micro-B3 | G-Macro-B3 | G-Tail-B3 | Pred Events |")
        md.append("| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for dname, rows in cross_day_report.items():
            for r in rows:
                md.append(
                    f"| `{dname}` | `{r['source']}` | `{r['mode']}` | {r['tau_proto']:.2f} | "
                    f"{r['g_ari']:.2f} | {r['g_ami']:.2f} | {r['g_mic_b3']:.2f} | "
                    f"{r['g_mac_b3']:.2f} | {r['g_tail_b3']:.2f} | {r['n_pred_events']} |"
                )
        md.append("")

    md_path = out_dir / "ablation_summary.md"
    md_path.write_text("\n".join(md), encoding="utf-8")

    csv_path = out_dir / "ablation_summary.csv"
    if csv_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    return md_path, csv_path


def load_all_completed_runs(runs_dir: Path) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load all previously saved `<exp_id>_<dataset>.json` files from `runs_dir`."""
    merged: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if not runs_dir.exists():
        return merged
    for p in sorted(runs_dir.glob("*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        eid = obj.get("exp_id")
        dname = obj.get("dataset")
        if eid and dname:
            merged.setdefault(eid, {})[dname] = obj
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full FRAG-SED x Qwen3-Reranker-0.6B ablation suite.")
    parser.add_argument(
        "--datasets",
        type=str,
        default="Event2018,Event2012",
        help="Comma-separated datasets to run (Event2018, Event2012).",
    )
    parser.add_argument(
        "--groups",
        type=str,
        default=",".join(ALL_GROUPS),
        help="Comma-separated ablation groups: A_component,B_hyperparams,C_budget,D_audit",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "ablation_qwen3_reranker_0p6b"))
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print planned ablation matrix and exit.")
    args = parser.parse_args()

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    groups = [x.strip() for x in args.groups.split(",") if x.strip()]
    specs = build_ablation_specs(groups)

    print(f"=== Planned Ablation Matrix: {len(specs)} experiments x {len(datasets)} datasets ===")
    for i, sp in enumerate(specs, start=1):
        print(f"  {i:2d}. [{sp.group:13s}] {sp.exp_id:22s} | {sp.label}")
    if args.dry_run:
        return

    out_dir = Path(args.out_dir)
    runs_dir = out_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    preloaded_ctx = {
        dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname])
        for dname in datasets
    }
    scorer = Qwen3RerankerScorer(model_id=args.model)
    pair_caches = {
        dname: PairScoreCache(out_dir / f"pair_cache_{dname.lower()}.jsonl")
        for dname in datasets
    }

    all_results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for sp in specs:
        all_results[sp.exp_id] = {}
        for dname in datasets:
            all_results[sp.exp_id][dname] = run_single_ablation(
                sp,
                dname,
                preloaded_ctx[dname],
                DATASET_BLOCKS[dname],
                scorer,
                pair_caches[dname],
                runs_dir,
                model_id=args.model,
                batch_size=args.batch_size,
                max_length=args.max_length,
                save_labels_npz=(sp.exp_id == "A1_full_default"),
                force_rerun=args.force_rerun,
            )

    cross_day_rep = None
    cd_path = out_dir / "D2_cross_day_results.json"
    if "D_audit" in groups:
        cross_day_rep = run_cross_day_audit(preloaded_ctx, runs_dir, out_dir)
    elif cd_path.exists():
        cross_day_rep = json.loads(cd_path.read_text(encoding="utf-8"))

    merged_results = load_all_completed_runs(runs_dir)
    for eid, ds_map in all_results.items():
        merged_results.setdefault(eid, {}).update(ds_map)

    md_path, csv_path = generate_ablation_reports(merged_results, out_dir, cross_day_report=cross_day_rep)
    print(f"\nAblation reports written:\n  Markdown: {md_path}\n  CSV     : {csv_path}")


if __name__ == "__main__":
    main()
