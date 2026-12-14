"""GPU cold-cache Full-37 runtime benchmark for FRAG-SED Step-0 and 4 neural verifiers.

Measures genuine zero-cache-hit (`pair_cache=None`, `pair_cache_hits == 0`) inference
wall times across all 37 daily blocks (`Event2018` M_01..M_16 + `Event2012` M_01..M_21)
under each model's optimal configuration:
  - `step0`    : Fresh HF sentence embedding (`batch_size=64, max_length=256`) + kNN/Attr Graph + 2D-SE
  - `laya`     : `convaiinnovations/laya-multilingual` (`L5_optimal_hysteresis`)
  - `reranker` : `Qwen/Qwen3-Reranker-0.6B` (`E5_optimal_combined`)
  - `kev`      : `jaredpalmer/kev-9b` (`K3_laya_opt_hysteresis`)
  - `clef`     : `Cloudflare/clef-flash` (`C3_laya_opt_hysteresis`)
  - `summarize`: Aggregate all JSONs into `ch5_gpu_cold_runtime_summary.{json,md}`
"""

from __future__ import annotations

import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import argparse
import importlib.util
import json
from pathlib import Path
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


_ABL = _load_script_module("run_ablation_reranker_cold_gpu", "run_ablation_reranker.py")
DATASET_BLOCKS: Dict[str, List[int]] = _ABL.DATASET_BLOCKS
aggregate_per_block = _ABL.aggregate_per_block
prepare_dataset_context = _ABL.prepare_dataset_context
_default_embed_model = _ABL._default_embed_model

from frag_sed.algorithm import run_frag_sed
from frag_sed.data import load_socialed_npy, split_daily_blocks
from frag_sed.embeddings import encode_texts_hf
from frag_sed.graph import build_message_graph
from frag_sed.metrics import full_partition_audit, weighted_block_average
from frag_sed.structural_entropy import solve_2d_se

MODEL_CHOICES = ("step0", "laya", "reranker", "kev", "clef", "summarize")

VERIFIER_SPECS: Dict[str, Dict[str, Any]] = {
    "laya": {
        "exp_id": "L5_optimal_hysteresis",
        "model_id": "convaiinnovations/laya-multilingual",
        "family": "System-1 Compact (322M)",
        "frag_kw": {
            "max_medoids": 1,
            "max_keywords": 0,
            "k": 2,
            "tau_lo": 0.70,
            "m_split": 32,
            "delta": 0.18,
            "total_budget": None,
            "split_ratio": 0.20,
            "enable_split": True,
            "enable_merge": True,
            "use_cannot_link": True,
        },
        "client_kw": {
            "question_mode": "score",
            "prompt_style": "event",
            "state_style": "clean",
            "use_rotation": False,
            "match_threshold": 0.70,
            "split_threshold": 0.35,
            "batch_size": 32,
        },
    },
    "reranker": {
        "exp_id": "E5_optimal_combined",
        "model_id": "Qwen/Qwen3-Reranker-0.6B",
        "family": "Cross-Encoder (0.6B)",
        "frag_kw": {
            "max_medoids": 2,
            "max_keywords": 0,
            "k": 4,
            "tau_lo": 0.50,
            "m_split": 8,
            "delta": 0.12,
            "total_budget": None,
            "split_ratio": 0.20,
            "enable_split": True,
            "enable_merge": True,
            "use_cannot_link": True,
        },
        "client_kw": {
            "match_threshold": 0.05,
            "max_length": 2048,
            "batch_size": 16,
        },
    },
    "kev": {
        "exp_id": "K3_laya_opt_hysteresis",
        "model_id": "jaredpalmer/kev-9b",
        "family": "System-1 9B",
        "frag_kw": {
            "max_medoids": 1,
            "max_keywords": 0,
            "k": 2,
            "tau_lo": 0.70,
            "m_split": 32,
            "delta": 0.18,
            "total_budget": None,
            "split_ratio": 0.20,
            "enable_split": True,
            "enable_merge": True,
            "use_cannot_link": True,
        },
        "client_kw": {
            "question_mode": "score",
            "prompt_style": "event",
            "state_style": "clean",
            "use_rotation": False,
            "match_threshold": 0.70,
            "split_threshold": 0.35,
            "batch_size": None,
        },
    },
    "clef": {
        "exp_id": "C3_laya_opt_hysteresis",
        "model_id": "Cloudflare/clef-flash",
        "family": "System-1 9B",
        "frag_kw": {
            "max_medoids": 1,
            "max_keywords": 0,
            "k": 2,
            "tau_lo": 0.70,
            "m_split": 32,
            "delta": 0.18,
            "total_budget": None,
            "split_ratio": 0.20,
            "enable_split": True,
            "enable_merge": True,
            "use_cannot_link": True,
        },
        "client_kw": {
            "question_mode": "score",
            "prompt_style": "event",
            "state_style": "clean",
            "match_threshold": 0.70,
            "split_threshold": 0.35,
            "batch_size": None,
        },
    },
}


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _sync_cuda(torch_mod: Any, device: str) -> None:
    if str(device).startswith("cuda") and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()


def _gpu_info(torch_mod: Any) -> Tuple[str, str, float]:
    if torch_mod.cuda.is_available():
        idx = torch_mod.cuda.current_device()
        return (
            f"cuda:{idx}",
            str(torch_mod.cuda.get_device_name(idx)),
            round(float(torch_mod.cuda.get_device_properties(idx).total_memory) / 1e9, 2),
        )
    return "cpu", "CPU", 0.0


def run_step0_cold(
    out_dir: Path,
    datasets: Sequence[str],
    *,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """Measure cold Step-0 (embed + graph + 2D-SE) per block on the active GPU + CPU."""
    import torch

    device, gpu_name, vram_gb = _gpu_info(torch)
    results: Dict[str, Any] = {}
    for dname in datasets:
        dlow = dname.lower()
        out_json = out_dir / f"Ch5_cold_step0_{dlow}.json"
        target_blocks = [int(b) for b in DATASET_BLOCKS[dname]]
        if out_json.exists() and not force_rerun:
            cached = json.loads(out_json.read_text(encoding="utf-8"))
            if list(cached.get("blocks", [])) == target_blocks:
                print(f"[SKIP/RESUME] step0 ({dname}) | total={cached['step0_total_sec']:.2f}s", flush=True)
                results[dname] = cached
                continue

        em = _default_embed_model(dname)
        ds_full = load_socialed_npy(dname, sort_chronologically=True)
        splits = split_daily_blocks(ds_full, merge_initial_days=7, min_block_size=200)

        _sync_cuda(torch, device)
        t_ld = time.perf_counter()
        _ = encode_texts_hf(["warmup"], model_name=em, batch_size=2, max_length=64, device=device)
        _sync_cuda(torch, device)
        embed_load_sec = round(time.perf_counter() - t_ld, 3)

        per_block: Dict[str, Any] = {}
        for bid in target_blocks:
            _bname, bidx = splits[bid]
            sd = ds_full.subset(bidx, name_suffix=f"_M{bid:02d}")
            _sync_cuda(torch, device)
            t_e0 = time.perf_counter()
            emb = encode_texts_hf(sd.texts, model_name=em, batch_size=64, max_length=256, device=device)
            _sync_cuda(torch, device)
            embed_sec = time.perf_counter() - t_e0

            t_g0 = time.perf_counter()
            g = build_message_graph(sd, emb, knn_k=15, knn_sim_threshold=0.50, attr_alpha=0.50, compute_non_entity_tfidf=False)
            graph_sec = time.perf_counter() - t_g0

            t_se0 = time.perf_counter()
            lbl0, _ = solve_2d_se(g.adj, refine_moves=True)
            se_sec = time.perf_counter() - t_se0

            au = full_partition_audit(sd.labels, lbl0)
            per_block[f"M_{bid:02d}"] = {
                "n_posts": int(len(sd)),
                "ari": round(au["ari"] * 100.0, 2),
                "nmi": round(au["nmi"] * 100.0, 2),
                "ami": round(au["ami"] * 100.0, 2),
                "embed_sec": round(embed_sec, 3),
                "graph_sec": round(graph_sec, 3),
                "se_sec": round(se_sec, 3),
                "step0_total_sec": round(embed_sec + graph_sec + se_sec, 3),
                "audit": au,
            }

        all_keys = [f"M_{b:02d}" for b in target_blocks]
        ho_keys = [f"M_{b:02d}" for b in target_blocks if b >= 6]
        summary = {
            "exp_id": "Ch5_cold_step0",
            "dataset": dname,
            "embed_model": em,
            "device": device,
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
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
        print(
            f"[DONE] step0 ({dname}, {gpu_name}) | load={embed_load_sec:.2f}s "
            f"embed={summary['embed_total_sec']:.2f}s graph+2DSE={summary['graph_total_sec']+summary['se_total_sec']:.2f}s "
            f"total={summary['step0_total_sec']:.2f}s",
            flush=True,
        )
        results[dname] = summary
    return results


def _init_verifier_scorer_and_client_factory(model_key: str, device: str, torch_mod: Any) -> Tuple[Any, str, float, Any]:
    """Load the requested verifier model cleanly once and return `(scorer, precision_tag, load_sec, client_factory)`."""
    spec = VERIFIER_SPECS[model_key]
    model_id = spec["model_id"]
    ckw = spec["client_kw"]

    _sync_cuda(torch_mod, device)
    t_ld = time.perf_counter()

    if model_key == "laya":
        from frag_sed.laya_client import LayaDecisionClient, LayaScorer

        scorer = LayaScorer(model_id=model_id, device=device, vegaml=False)
        precision_tag = "fp32"
        def _factory() -> Any:
            return LayaDecisionClient(scorer=scorer, ledger=None, pair_cache=None, model_id=model_id, **ckw)

    elif model_key == "reranker":
        from frag_sed.reranker import EVENT_INSTRUCT, Qwen3RerankerClient, Qwen3RerankerScorer

        scorer = Qwen3RerankerScorer(model_id=model_id, device=device)
        precision_tag = "fp16" if str(device).startswith("cuda") else "fp32"
        def _factory() -> Any:
            return Qwen3RerankerClient(scorer=scorer, ledger=None, pair_cache=None, model_id=model_id, instruction=EVENT_INSTRUCT, **ckw)

    elif model_key == "kev":
        from frag_sed.kev_client import KevDecisionClient, KevScorer

        scorer = KevScorer(model_id=model_id, device=device, quantization="auto", temperature=None)
        precision_tag = str(getattr(scorer, "precision_tag", "auto"))
        def _factory() -> Any:
            return KevDecisionClient(scorer=scorer, ledger=None, pair_cache=None, model_id=model_id, **ckw)

    elif model_key == "clef":
        from frag_sed.clef_client import ClefDecisionClient, ClefScorer

        scorer = ClefScorer(model_id=model_id, device=device, quantization="auto", max_length=16384, drop_vision_encoder=True)
        precision_tag = str(getattr(scorer, "precision_tag", "auto"))
        def _factory() -> Any:
            return ClefDecisionClient(scorer=scorer, ledger=None, pair_cache=None, model_id=model_id, **ckw)

    else:
        raise ValueError(f"Unknown model_key={model_key!r}")

    _sync_cuda(torch_mod, device)
    load_sec = round(time.perf_counter() - t_ld, 3)
    return scorer, precision_tag, load_sec, _factory


def run_verifier_cold(
    model_key: str,
    out_dir: Path,
    datasets: Sequence[str],
    *,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """Measure zero-cache-hit Full-37 runtime and accuracy for one GPU verifier model."""
    import torch

    spec = VERIFIER_SPECS[model_key]
    device, gpu_name, vram_gb = _gpu_info(torch)

    pending_datasets: List[str] = []
    results: Dict[str, Any] = {}
    for dname in datasets:
        dlow = dname.lower()
        out_json = out_dir / f"Ch5_cold_{model_key}_{dlow}.json"
        target_blocks = [int(b) for b in DATASET_BLOCKS[dname]]
        if out_json.exists() and not force_rerun:
            cached = json.loads(out_json.read_text(encoding="utf-8"))
            if list(cached.get("blocks", [])) == target_blocks and int(cached.get("pair_cache_hits", -1)) == 0:
                mf = cached["mean_full"]
                print(
                    f"[SKIP/RESUME] {model_key} ({dname}) | AMI/NMI/ARI={mf['ami']:.2f}/{mf['nmi']:.2f}/{mf['ari']:.2f} "
                    f"| verif={cached['verif_wall_sec']:.2f}s (hits=0)",
                    flush=True,
                )
                results[dname] = cached
                continue
        pending_datasets.append(dname)

    if not pending_datasets:
        return results

    scorer, precision_tag, load_sec, client_factory = _init_verifier_scorer_and_client_factory(model_key, device, torch)
    print(f"[LOADED] {model_key} ({spec['model_id']}) on {gpu_name} ({precision_tag}) in {load_sec:.2f}s", flush=True)

    fkw = dict(spec["frag_kw"])
    for dname in pending_datasets:
        dlow = dname.lower()
        out_json = out_dir / f"Ch5_cold_{model_key}_{dlow}.json"
        target_blocks = [int(b) for b in DATASET_BLOCKS[dname]]
        ctx = prepare_dataset_context(dname, target_blocks)
        client = client_factory()

        per_block: Dict[str, Any] = {}
        t_ds0 = time.perf_counter()
        for bid in target_blocks:
            sd = ctx["ds"][bid]
            emb = ctx["emb"][bid]
            lbl0 = ctx["init_2dse"][bid]

            hits_before = int(client.pair_cache_hits)
            _sync_cuda(torch, device)
            t_b0 = time.perf_counter()
            lbl, shown_mask, st = run_frag_sed(
                block_id=bid,
                ds=sd,
                embeddings=emb,
                labels_init=lbl0,
                client=client,
                strategy_tag=f"ch5_cold_{model_key}",
                prompt_builder=None,
                **fkw,
            )
            _sync_cuda(torch, device)
            blk_wall = time.perf_counter() - t_b0
            if int(client.pair_cache_hits) != hits_before or int(client.pair_cache_hits) != 0:
                raise RuntimeError(f"Expected 0 pair_cache_hits during cold run of {model_key} on {dname} M_{bid:02d}")

            au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=shown_mask)
            per_block[f"M_{bid:02d}"] = {
                "n_posts": int(len(sd)),
                "ari": round(au["ari"] * 100.0, 2),
                "nmi": round(au["nmi"] * 100.0, 2),
                "ami": round(au["ami"] * 100.0, 2),
                "calls": int(st["total_calls"]),
                "tokens": int(st["total_tokens"]),
                "parse_errors": int(st["parse_errors"]),
                "verif_wall_sec": round(blk_wall, 3),
                "audit": au,
                **st,
            }
        ds_wall = round(time.perf_counter() - t_ds0, 3)

        all_keys = [f"M_{b:02d}" for b in target_blocks]
        ho_keys = [f"M_{b:02d}" for b in target_blocks if b >= 6]
        summary = {
            "exp_id": spec["exp_id"],
            "model_key": model_key,
            "model_id": spec["model_id"],
            "family": spec["family"],
            "dataset": dname,
            "embed_model": ctx["embed_model"],
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "precision_tag": precision_tag,
            "model_load_sec": load_sec,
            "blocks": target_blocks,
            "mean_full": aggregate_per_block(per_block, all_keys),
            "mean_held_out": aggregate_per_block(per_block, ho_keys),
            "weighted_full": weighted_block_average(per_block, all_keys),
            "weighted_held_out": weighted_block_average(per_block, ho_keys),
            "total_calls": sum(int(per_block[k]["calls"]) for k in all_keys),
            "total_tokens": sum(int(per_block[k]["tokens"]) for k in all_keys),
            "total_parse_errors": sum(int(per_block[k]["parse_errors"]) for k in all_keys),
            "pair_cache_hits": int(client.pair_cache_hits),
            "pair_cache_misses": int(client.pair_cache_misses),
            "truncated_pairs": int(getattr(client, "truncated_pairs", 0)),
            "verif_wall_sec": round(sum(per_block[k]["verif_wall_sec"] for k in all_keys), 3),
            "dataset_loop_wall_sec": ds_wall,
            "per_block": per_block,
        }
        _write_json_atomic(out_json, summary)
        mf = summary["mean_full"]
        print(
            f"[DONE] {model_key} ({dname}) | AMI/NMI/ARI={mf['ami']:.2f}/{mf['nmi']:.2f}/{mf['ari']:.2f} "
            f"| calls={summary['total_calls']} tok={summary['total_tokens']:,} "
            f"| cold_verif={summary['verif_wall_sec']:.2f}s (hits={summary['pair_cache_hits']})",
            flush=True,
        )
        results[dname] = summary

    del scorer
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def summarize_cold_runtimes(out_dir: Path) -> Dict[str, Any]:
    """Consolidate GPU cold-cache runs (and optional local Q5 cold run) into JSON + Markdown."""
    s0_en_p = out_dir / "Ch5_cold_step0_event2012.json"
    s0_fr_p = out_dir / "Ch5_cold_step0_event2018.json"
    step0_info: Dict[str, Any] = {}
    if s0_en_p.exists() and s0_fr_p.exists():
        s0_en = json.loads(s0_en_p.read_text(encoding="utf-8"))
        s0_fr = json.loads(s0_fr_p.read_text(encoding="utf-8"))
        step0_l3 = (
            s0_en["per_block"]["M_01"]["step0_total_sec"]
            + s0_fr["per_block"]["M_01"]["step0_total_sec"]
            + s0_en["per_block"]["M_07"]["step0_total_sec"]
        )
        step0_full = s0_en["step0_total_sec"] + s0_fr["step0_total_sec"]
        step0_info = {
            "gpu_name": s0_en.get("gpu_name"),
            "embed_load_sec": {
                "Event2012": s0_en.get("embed_model_load_sec"),
                "Event2018": s0_fr.get("embed_model_load_sec"),
            },
            "full37_step0_sec": round(step0_full, 2),
            "full37_embed_sec": round(s0_en["embed_total_sec"] + s0_fr["embed_total_sec"], 2),
            "full37_graph_2dse_sec": round(
                s0_en["graph_total_sec"] + s0_en["se_total_sec"] + s0_fr["graph_total_sec"] + s0_fr["se_total_sec"],
                2,
            ),
            "largest3_step0_sec": round(step0_l3, 2),
        }

    models_out: List[Dict[str, Any]] = []
    for mk in ("laya", "reranker", "kev", "clef"):
        pen = out_dir / f"Ch5_cold_{mk}_event2012.json"
        pfr = out_dir / f"Ch5_cold_{mk}_event2018.json"
        if not (pen.exists() and pfr.exists()):
            continue
        je = json.loads(pen.read_text(encoding="utf-8"))
        jf = json.loads(pfr.read_text(encoding="utf-8"))
        ho_recs = [je["per_block"][f"M_{b:02d}"] for b in range(6, 22)] + [
            jf["per_block"][f"M_{b:02d}"] for b in range(6, 17)
        ]
        all_recs = [je["per_block"][f"M_{b:02d}"] for b in range(1, 22)] + [
            jf["per_block"][f"M_{b:02d}"] for b in range(1, 17)
        ]

        def _agg(recs: List[Dict[str, Any]]) -> Dict[str, float]:
            n = max(1, len(recs))
            return {m: round(sum(r["audit"][m] * 100.0 for r in recs) / n, 2) for m in ("ami", "nmi", "ari")}

        l3_verif = (
            je["per_block"]["M_01"]["verif_wall_sec"]
            + jf["per_block"]["M_01"]["verif_wall_sec"]
            + je["per_block"]["M_07"]["verif_wall_sec"]
        )
        verif_full = float(je["verif_wall_sec"]) + float(jf["verif_wall_sec"])
        s0_full = float(step0_info.get("full37_step0_sec", 0.0))
        s0_l3 = float(step0_info.get("largest3_step0_sec", 0.0))
        models_out.append({
            "model_key": mk,
            "model_id": je["model_id"],
            "exp_id": je["exp_id"],
            "family": je["family"],
            "gpu_name": je["gpu_name"],
            "precision_tag": je["precision_tag"],
            "model_load_sec": je["model_load_sec"],
            "pair_cache_hits": int(je["pair_cache_hits"]) + int(jf["pair_cache_hits"]),
            "event2012_full": je["mean_full"],
            "event2018_full": jf["mean_full"],
            "pooled27_ho": _agg(ho_recs),
            "pooled37_full": _agg(all_recs),
            "calls_full37": int(je["total_calls"]) + int(jf["total_calls"]),
            "tokens_en": int(je["total_tokens"]),
            "tokens_fr": int(jf["total_tokens"]),
            "tokens_full37": int(je["total_tokens"]) + int(jf["total_tokens"]),
            "verif_wall_sec_full37": round(verif_full, 2),
            "e2e_sec_full37_excl_load": round(s0_full + verif_full, 2) if step0_info else None,
            "largest3_verif_sec": round(l3_verif, 2),
            "largest3_e2e_sec": round(s0_l3 + l3_verif, 2) if step0_info else None,
        })

    payload = {"step0": step0_info, "models": models_out}
    _write_json_atomic(out_dir / "ch5_gpu_cold_runtime_summary.json", payload)

    md = [
        "# Chapter 5 GPU Cold-Cache Runtime Summary",
        "",
        f"- **Step-0 Cold GPU**: `{step0_info.get('gpu_name', 'N/A')}` | "
        f"Full-37 Step-0 = `{step0_info.get('full37_step0_sec', 'N/A')}s` | "
        f"3-Largest Step-0 = `{step0_info.get('largest3_step0_sec', 'N/A')}s`",
        "",
        "| Model (`exp_id`) | GPU / Prec | Load (s) | `Event2012` (`AMI/NMI/ARI`) | `Event2018` (`AMI/NMI/ARI`) | Calls | Tokens | Verif Full-37 (s) | E2E Full-37 (s) | 3-Largest E2E (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in models_out:
        en = r["event2012_full"]
        fr = r["event2018_full"]
        md.append(
            f"| `{r['model_id']}` (`{r['exp_id']}`) | {r['gpu_name']} (`{r['precision_tag']}`) | {r['model_load_sec']:.1f} | "
            f"{en['ami']:.2f}/{en['nmi']:.2f}/{en['ari']:.2f} | {fr['ami']:.2f}/{fr['nmi']:.2f}/{fr['ari']:.2f} | "
            f"{r['calls_full37']:,} | {r['tokens_full37']:,} | {r['verif_wall_sec_full37']:.2f} | "
            f"{r['e2e_sec_full37_excl_load']} | {r['largest3_e2e_sec']} |"
        )
    md.append("")
    (out_dir / "ch5_gpu_cold_runtime_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[DONE] Wrote GPU cold runtime summary -> {out_dir / 'ch5_gpu_cold_runtime_summary.json'}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run genuine cold-cache Full-37 GPU runtime benchmark.")
    parser.add_argument("--model", type=str, required=True, choices=MODEL_CHOICES)
    parser.add_argument("--datasets", type=str, default="Event2018,Event2012")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "docs" / "results" / "ch5_supplements" / "gpu_cold"))
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    if args.dry_run:
        print(f"=== Dry-Run GPU Cold Runtime Benchmark (model={args.model}, datasets={datasets}, out_dir={out_dir}) ===")
        if args.model in VERIFIER_SPECS:
            print("  spec:", json.dumps(VERIFIER_SPECS[args.model], ensure_ascii=False))
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.model == "step0":
        run_step0_cold(out_dir, datasets, force_rerun=args.force_rerun)
    elif args.model == "summarize":
        summarize_cold_runtimes(out_dir)
    else:
        run_verifier_cold(args.model, out_dir, datasets, force_rerun=args.force_rerun)


if __name__ == "__main__":
    main()
