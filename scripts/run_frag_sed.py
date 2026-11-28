"""Standalone CLI runner for FRAG-SED.

Executes Step 0 (2D-SE base partition) -> Step 1 (Split Verification) ->
Step 2 (Utility-Guided k-Way Merge Verification) -> Step 3 (Output & Audit)
either under a block-level total token budget (`--total-budget`, default split:merge = 2:8)
or in unbounded full-verification mode (`--unbounded` / `--total-budget <= 0`).
"""

from __future__ import annotations

import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frag_sed.data import SocialDataset, load_socialed_npy, split_daily_blocks
from frag_sed.graph import build_message_graph
from frag_sed.credentials import load_provider_key
from frag_sed.metrics import full_partition_audit
from frag_sed.partition_cache import load_or_solve_2d_se
from frag_sed.ledger import TokenLedger
from frag_sed.embeddings import load_or_extract_block_embeddings
from frag_sed.algorithm import run_frag_sed
from frag_sed.llm_client import BudgetedLLMClient


def _default_embed_model(dataset_name: str) -> str:
    """Return the default frozen sentence encoder for the given dataset."""
    if "2018" in dataset_name:
        return "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    return "sentence-transformers/all-MiniLM-L6-v2"


def _make_client(
    provider: str,
    ledger_name: str,
    out_dir: Path,
    model_override: Optional[str],
    pace_sec: float,
) -> BudgetedLLMClient:
    """Instantiate a cached, ledger-backed LLM client."""
    base_url, def_model, api_key = load_provider_key(provider)
    model_name = model_override or def_model
    ledger_dir = out_dir / "ledgers" / ledger_name
    shared_cache = out_dir / "ledgers" / "shared_cache.jsonl"
    ledger = TokenLedger(ledger_dir, shared_cache_file=shared_cache)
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


def _prepare_context(
    dataset_name: str,
    blocks_to_run: Sequence[int],
    embed_model: str,
) -> Dict[str, Any]:
    """Load dataset blocks, extract/load L2-normalized embeddings, and solve Step-0 2D-SE."""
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
            model_name=embed_model,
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
            embed_model=embed_model,
        )
        ds_map[bid] = sd
        emb_map[bid] = emb
        init_2dse_map[bid] = lbl0

    return {"ds": ds_map, "emb": emb_map, "init_2dse": init_2dse_map}


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone FRAG-SED streaming SED runner.")
    parser.add_argument("--dataset", type=str, default="Event2012", choices=["Event2012", "Event2018"])
    parser.add_argument("--blocks", type=str, default="2,3,4,5")
    parser.add_argument(
        "--total-budget",
        "--budget",
        dest="total_budget",
        type=int,
        default=20000,
        help="Per-block total token budget (<0 means unbounded; 0 skips LLM steps).",
    )
    parser.add_argument("--unbounded", action="store_true", help="Disable token budget cap (full LLM judgment).")
    parser.add_argument(
        "--split-ratio",
        type=float,
        default=0.20,
        help="Fraction of total budget allocated to Step 1 Split Verification (default 0.20 for 2:8 split:merge).",
    )
    parser.add_argument("--k", type=int, default=4, help="Max candidate fragments packed per Step 2 query.")
    parser.add_argument(
        "--tau-lo",
        type=float,
        default=0.50,
        help="Minimum prototype cosine similarity threshold for Step 2 merge candidates (default 0.50; set < -1.0 to disable).",
    )
    parser.add_argument(
        "--m-split",
        type=int,
        default=8,
        help="Minimum fragment size for Step 1 split proposal (powers of 2 in {2,4,8,16,32}, default 8).",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=0.12,
        help="Minimum semantic separation threshold for Step 1 split proposal (default 0.12).",
    )
    parser.add_argument("--provider", type=str, default="siliconflow")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--embed-model", type=str, default=None)
    parser.add_argument("--pace-sec", type=float, default=0.15)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "frag_sed"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    blocks_to_run = [int(x.strip()) for x in args.blocks.split(",") if x.strip()]
    embed_model = args.embed_model or _default_embed_model(args.dataset)
    unbounded = bool(args.unbounded or args.total_budget < 0)
    budget_val: Optional[int] = None if unbounded else int(args.total_budget)
    tau_lo_val: Optional[float] = None if args.tau_lo < -1.0 else float(args.tau_lo)
    ratio_tag = f"sr{int(round(args.split_ratio * 100))}"
    tau_str = "none" if tau_lo_val is None else f"{tau_lo_val:g}".replace(".", "p")
    d_str = f"{args.delta:g}".replace(".", "p")
    hp_tag = f"t{tau_str}_ms{args.m_split}_d{d_str}"
    tag = f"frag_sed_unbounded_{hp_tag}" if unbounded else f"frag_sed_B{budget_val}_{ratio_tag}_{hp_tag}"
    out_dir = Path(args.out_dir)

    ctx = _prepare_context(args.dataset, blocks_to_run, embed_model=embed_model)
    print(
        f"=== {args.dataset} FRAG-SED ({tag}, k={args.k}, tau_lo={tau_lo_val}, m_split={args.m_split}, delta={args.delta:g}, encoder={embed_model}) ==="
    )
    for bid in blocks_to_run:
        sd = ctx["ds"][bid]
        n_frags = int(len(np.unique(ctx["init_2dse"][bid])))
        print(f"  M_{bid:02d}: N={len(sd)}, K*={len(set(sd.labels.tolist()))}, Step0_frags={n_frags}")

    if args.dry_run:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    client = _make_client(args.provider, tag, out_dir, args.model, args.pace_sec)
    pool_workers = max(1, min(int(args.max_workers), len(blocks_to_run)))

    def _run_block(bid: int) -> Dict[str, Any]:
        sd = ctx["ds"][bid]
        lbl0 = ctx["init_2dse"][bid]
        lbl, shown_mask, st = run_frag_sed(
            block_id=bid,
            ds=sd,
            embeddings=ctx["emb"][bid],
            labels_init=lbl0,
            client=client,
            total_budget=budget_val,
            split_ratio=args.split_ratio,
            k=args.k,
            tau_lo=tau_lo_val,
            m_split=args.m_split,
            delta=args.delta,
            strategy_tag=tag,
        )
        audit = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=shown_mask)
        rec = {
            "ari": round(audit["ari"] * 100.0, 2),
            "nmi": round(audit["nmi"] * 100.0, 2),
            "ami": round(audit["ami"] * 100.0, 2),
            "micro_b3_f1": round(audit["bcubed_full"]["micro_b3_f1"] * 100.0, 2),
            "macro_b3_f1": round(audit["bcubed_full"]["macro_b3_f1"] * 100.0, 2),
            "calls": int(st["total_calls"]),
            "tokens": int(st["total_tokens"]),
            "parse_errors": int(st["parse_errors"]),
            "audit": audit,
            **st,
        }
        print(
            f"  [{tag} M_{bid:02d}] ARI/NMI/AMI={rec['ari']:.2f}/{rec['nmi']:.2f}/{rec['ami']:.2f} "
            f"calls={rec['calls']} tok={rec['tokens']} (split={st['split_tokens']}, merge={st['merge_tokens']})",
            flush=True,
        )
        return rec

    per_block: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=pool_workers) as ex:
        futs = {ex.submit(_run_block, bid): bid for bid in blocks_to_run}
        for fut, bid in futs.items():
            per_block[f"M_{bid:02d}"] = fut.result()

    aris = [per_block[f"M_{b:02d}"]["ari"] for b in blocks_to_run]
    nmis = [per_block[f"M_{b:02d}"]["nmi"] for b in blocks_to_run]
    amis = [per_block[f"M_{b:02d}"]["ami"] for b in blocks_to_run]
    summary = {
        "dataset": args.dataset,
        "embed_model": embed_model,
        "setting": tag,
        "blocks": blocks_to_run,
        "hyperparams": {
            "total_budget": budget_val,
            "split_ratio": args.split_ratio,
            "k": args.k,
            "tau_lo": tau_lo_val,
            "m_split": args.m_split,
            "delta": args.delta,
        },
        "mean": {
            "ari": round(float(np.mean(aris)), 2),
            "nmi": round(float(np.mean(nmis)), 2),
            "ami": round(float(np.mean(amis)), 2),
        },
        "total_calls": sum(int(per_block[f"M_{b:02d}"]["calls"]) for b in blocks_to_run),
        "total_tokens": sum(int(per_block[f"M_{b:02d}"]["tokens"]) for b in blocks_to_run),
        "split_tokens": sum(int(per_block[f"M_{b:02d}"]["split_tokens"]) for b in blocks_to_run),
        "merge_tokens": sum(int(per_block[f"M_{b:02d}"]["merge_tokens"]) for b in blocks_to_run),
        "total_parse_errors": sum(int(per_block[f"M_{b:02d}"]["parse_errors"]) for b in blocks_to_run),
        "per_block": per_block,
    }

    res_path = out_dir / f"{args.dataset.lower()}_{tag}_results.json"
    res_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Mean ARI/NMI/AMI = {summary['mean']} | Saved to {res_path}")


if __name__ == "__main__":
    main()
