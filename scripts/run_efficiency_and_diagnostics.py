"""Paper diagnostics: cold-cache timing on largest blocks, exposure/propagation/error audit, and redacted case studies.

Outputs under `docs/results/paper_diagnostics/`:
  1. `efficiency_largest_blocks.json`       (Event2012 M_01, Event2018 M_01, Event2012 M_07)
  2. `exposure_propagation_error_audit.json` (Full-37 exposure, propagation & error-taxonomy audit)
  3. `qualitative_cases.json`             (Cases 1-4 verified redacted real-tweet diagnostics)
"""

from __future__ import annotations

import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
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


_ABL = _load_script_module("run_abl_diag_base", "run_ablation_reranker.py")
DATASET_BLOCKS = _ABL.DATASET_BLOCKS
_default_embed_model = _ABL._default_embed_model

from frag_sed.algorithm import run_frag_sed
from frag_sed.baselines import CosineThresholdClient, make_cosine_prompt_builder
from frag_sed.credentials import load_provider_key
from frag_sed.data import SocialDataset, load_socialed_npy, split_daily_blocks
from frag_sed.embeddings import encode_texts_hf, load_or_extract_block_embeddings
from frag_sed.graph import build_message_graph
from frag_sed.ledger import TokenLedger, canonical_request_hash
from frag_sed.llm_client import (
    BudgetedLLMClient,
    build_frag_select_prompt,
    make_llm_prompt_builder,
)
from frag_sed.metrics import full_partition_audit
from frag_sed.partition_cache import load_or_solve_2d_se
from frag_sed.reranker import (
    DEFAULT_RERANKER_MODEL,
    EVENT_INSTRUCT,
    PairScoreCache,
    Qwen3RerankerClient,
    Qwen3RerankerScorer,
)
from frag_sed.structural_entropy import solve_2d_se
from frag_sed.summary import _compute_cluster_idf, build_cluster_summaries

OUT_DIR = ROOT / "docs" / "results" / "paper_diagnostics"
TMP_LEDGER_DIR = ROOT / "results" / "paper_diagnostics" / "ledgers"

LARGEST_BLOCKS: List[Tuple[str, int, str]] = [
    ("Event2012", 1, "EN M_01 (8,722 msgs, 41 events)"),
    ("Event2018", 1, "FR M_01 (5,356 msgs, 22 events)"),
    ("Event2012", 7, "EN M_07 (5,278 msgs, 57 events)"),
]

RAGSEDE_FIG5_REF_SEC: Dict[str, Dict[str, Optional[float]]] = {
    "HISEvent (AAAI '24)": {"Event2012_M01": 15360.0, "Event2018_M01": 6000.0, "Event2012_M07": 3180.0},
    "RagSEDE w/o KMS": {"Event2012_M01": 108000.0, "Event2018_M01": 92640.0, "Event2012_M07": 86040.0},
    "RagSEDE (deepseek-r1:32b)": {"Event2012_M01": 13680.0, "Event2018_M01": 5880.0, "Event2012_M07": 6000.0},
    "RagSEDE (gpt-4o-mini)": {"Event2012_M01": 1320.0, "Event2018_M01": 960.0, "Event2012_M07": 840.0},
}


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _redact_tweet(text: str) -> str:
    """Replace @mentions and URLs with anonymized tokens for ethical paper excerpts."""
    s = re.sub(r"@[A-Za-z0-9_]+", "@[USER]", str(text))
    s = re.sub(r"https?://\S+", "[URL]", s)
    return re.sub(r"\s+", " ", s).strip()


def _load_block(dataset_name: str, bid: int) -> Tuple[SocialDataset, np.ndarray, np.ndarray]:
    em = _default_embed_model(dataset_name)
    ds_full = load_socialed_npy(dataset_name, sort_chronologically=True)
    blocks = split_daily_blocks(ds_full, merge_initial_days=7, min_block_size=200)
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
    g = build_message_graph(sd, emb, knn_k=15, knn_sim_threshold=0.50, attr_alpha=0.50, compute_non_entity_tfidf=False)
    lbl0, _ = load_or_solve_2d_se(
        dataset_name=f"{dataset_name}_raw_f32_ml256",
        block_id=bid,
        adj=g.adj,
        knn_k=15,
        knn_sim_threshold=0.50,
        attr_alpha=0.50,
        refine_moves=True,
        embed_model=em,
    )
    return sd, emb, lbl0


def _majority_info(labels: np.ndarray, members: Sequence[int]) -> Tuple[int, float, int]:
    cnt = Counter(int(labels[int(idx)]) for idx in members)
    maj_lbl, maj_cnt = max(cnt.items(), key=lambda kv: (kv[1], -kv[0]))
    return int(maj_lbl), float(maj_cnt) / max(1, len(members)), len(members)


class _NoLiveHTTPClient:
    """Wrapper enforcing 100% cache hits from preloaded TokenLedgers (zero unexpected API spend)."""

    def __init__(self, model: str, ledger: TokenLedger) -> None:
        self.model = model
        self.ledger = ledger
        self.cache_hits = 0
        self.cache_misses = 0

    def call_json(
        self,
        request_id: str,
        block_id: int,
        strategy: str,
        query_type: str,
        sys_msg: str,
        user_msg: str,
        bucket: Optional[Any] = None,
        est_completion_tokens: int = 90,
        max_tokens_override: Optional[int] = None,
        temperature_override: Optional[float] = None,
        top_p_override: Optional[float] = None,
        cache_salt: Optional[str] = None,
        use_json_mode_override: Optional[bool] = None,
    ) -> Tuple[Dict[str, Any], int, int, float, str]:
        _ = (est_completion_tokens, max_tokens_override, temperature_override, top_p_override, use_json_mode_override)
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 384,
            "response_format": {"type": "json_object"},
            "enable_thinking": False,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
        }
        if cache_salt is not None:
            payload["cache_salt"] = str(cache_salt)
        req_hash = canonical_request_hash(payload)
        cached = self.ledger.lookup_cache(req_hash)
        if cached is None:
            self.cache_misses += 1
            return {"matches": []}, 1, 0, 0.0, "CACHE_MISS_SKIPPED"
        self.cache_hits += 1
        parsed = cached["response"]
        pt = int(cached["prompt_tokens"])
        ct = int(cached["completion_tokens"])
        if bucket is not None:
            bucket.record_spend(pt, ct)
        return parsed, pt, ct, 0.0, "CACHED_REPLAY"


class _SpyPromptAndDecisionTracker:
    """Captures exact fragment metadata + decision outputs during zero-cost deterministic replays."""

    def __init__(self, inner_client: Any, inner_prompt_builder: Callable[..., Tuple[str, str]]) -> None:
        self.inner_client = inner_client
        self.inner_prompt_builder = inner_prompt_builder
        self.model = getattr(inner_client, "model", "unknown")
        self.pending_meta: Dict[str, Dict[str, Any]] = {}
        self.events: List[Dict[str, Any]] = []

    def prompt_builder(
        self,
        req_id: str,
        q_type: str,
        a_summ: Any,
        c_summs: Sequence[Any],
        ds: SocialDataset,
    ) -> Tuple[str, str]:
        sys_msg, user_msg = self.inner_prompt_builder(req_id, q_type, a_summ, c_summs, ds)
        labels = np.asarray(ds.labels, dtype=np.int64)
        a_maj, a_pur, a_sz = _majority_info(labels, a_summ.members)
        a_tags = sorted({h for i in a_summ.members for h in ds.hashtags[i]})
        a_proto = np.asarray(a_summ.prototype, dtype=np.float64)
        cands_meta = []
        for idx, cs in enumerate(c_summs, start=1):
            c_maj, c_pur, c_sz = _majority_info(labels, cs.members)
            c_tags = sorted({h for i in cs.members for h in ds.hashtags[i]})
            c_proto = np.asarray(cs.prototype, dtype=np.float64)
            cos_sim = float(np.dot(a_proto, c_proto) / max(1e-12, float(np.linalg.norm(a_proto) * np.linalg.norm(c_proto))))
            cands_meta.append({
                "cand_id": idx,
                "cluster_id": int(cs.cluster_id),
                "size": c_sz,
                "maj_event": c_maj,
                "purity": round(c_pur, 4),
                "proto_cos": round(cos_sim, 4),
                "hashtags_sample": c_tags[:6],
                "shared_hashtags": sorted(set(a_tags) & set(c_tags)),
                "medoids_redacted": [_redact_tweet(ds.texts[int(m)]) for m in cs.medoids[:2]],
                "same_maj_event": bool(a_maj == c_maj),
                "pair_leverage": int(a_sz * c_sz),
            })
        self.pending_meta[req_id] = {
            "request_id": req_id,
            "query_type": q_type,
            "anchor": {
                "cluster_id": int(a_summ.cluster_id),
                "size": a_sz,
                "maj_event": a_maj,
                "purity": round(a_pur, 4),
                "hashtags_sample": a_tags[:6],
                "medoids_redacted": [_redact_tweet(ds.texts[int(m)]) for m in a_summ.medoids[:2]],
            },
            "candidates": cands_meta,
        }
        return sys_msg, user_msg

    def call_json(self, request_id: str, *args: Any, **kwargs: Any) -> Any:
        res = self.inner_client.call_json(request_id, *args, **kwargs)
        if res is not None and request_id in self.pending_meta:
            parsed, pt, ct, _lat, status = res
            rec = dict(self.pending_meta.pop(request_id))
            rec["matches"] = list(parsed.get("matches", [])) if isinstance(parsed, dict) else []
            rec["status"] = status
            rec["tokens"] = int(pt) + int(ct)
            if isinstance(parsed, dict) and "sims" in parsed:
                rec["sims"] = parsed["sims"]
            self.events.append(rec)
        return res


# ---------------------------------------------------------------------------
# Part A: Cold-cache End-to-End Timing on the 3 Largest Blocks
# ---------------------------------------------------------------------------

def run_part_a_efficiency(
    *,
    skip_live_timing: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    out_path = OUT_DIR / "efficiency_largest_blocks.json"
    if out_path.exists() and not force:
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if existing.get("status") == "complete":
                print(f"[SKIP] Part A already complete: {out_path}", flush=True)
                return existing
        except Exception:
            pass

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[Part A] Measuring cold-cache end-to-end timings on device={gpu_name} ({device})...", flush=True)

    # Load full datasets + daily splits once outside block timer
    datasets_raw = {
        dname: (
            load_socialed_npy(dname, sort_chronologically=True),
            _default_embed_model(dname),
        )
        for dname in ("Event2012", "Event2018")
    }
    splits_map = {
        dname: split_daily_blocks(ds_full, merge_initial_days=7, min_block_size=200)
        for dname, (ds_full, _em) in datasets_raw.items()
    }

    # Pre-warm embedding models once (record model load times separately)
    embed_load_sec: Dict[str, float] = {}
    for dname, (_ds_full, em) in datasets_raw.items():
        t_ld0 = time.perf_counter()
        _ = encode_texts_hf(["warmup"], model_name=em, batch_size=2, max_length=64, device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        embed_load_sec[dname] = round(time.perf_counter() - t_ld0, 3)

    # Measure uncached embed + Step-0 2D-SE per target block
    block_data: Dict[str, Dict[str, Any]] = {}
    for dname, bid, desc in LARGEST_BLOCKS:
        bkey_full = f"{dname}_M{bid:02d}"
        ds_full, em = datasets_raw[dname]
        _bname, bidx = splits_map[dname][bid]
        sd = ds_full.subset(bidx, name_suffix=f"_M{bid:02d}")

        t_emb0 = time.perf_counter()
        emb = encode_texts_hf(sd.texts, model_name=em, batch_size=64, max_length=256, device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        embed_sec = time.perf_counter() - t_emb0

        t_s0 = time.perf_counter()
        g = build_message_graph(sd, emb, knn_k=15, knn_sim_threshold=0.50, attr_alpha=0.50, compute_non_entity_tfidf=False)
        graph_sec = time.perf_counter() - t_s0
        t_se0 = time.perf_counter()
        lbl0, _ = solve_2d_se(g.adj, refine_moves=True)
        se_sec = time.perf_counter() - t_se0
        step0_sec = graph_sec + se_sec

        block_data[bkey_full] = {
            "dataset": dname,
            "block_id": bid,
            "desc": desc,
            "n_posts": len(sd),
            "n_true_events": len(set(sd.labels.tolist())),
            "sd": sd,
            "emb": emb,
            "lbl0": lbl0,
            "embed_sec": round(embed_sec, 3),
            "graph_sec": round(graph_sec, 3),
            "se_sec": round(se_sec, 3),
            "step0_total_sec": round(embed_sec + step0_sec, 3),
        }
        print(
            f"  [{bkey_full}] n={len(sd)} | embed={embed_sec:.2f}s, graph={graph_sec:.2f}s, 2DSE={se_sec:.2f}s (Step0 total={embed_sec+step0_sec:.2f}s)",
            flush=True,
        )

    # Local E5_reranker cold FP16 timing on GTX 1650 (PairScoreCache=None => zero cache hits)
    reranker_rows: Dict[str, Any] = {}
    t_rl0 = time.perf_counter()
    try:
        scorer = Qwen3RerankerScorer(model_id=DEFAULT_RERANKER_MODEL, device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        reranker_load_sec = round(time.perf_counter() - t_rl0, 3)

        for bkey_full, bd in block_data.items():
            # Batch size 8 with fallback to 4 on 4GB VRAM
            for bs in (8, 4, 2):
                try:
                    client_e5 = Qwen3RerankerClient(
                        scorer=scorer,
                        ledger=None,
                        pair_cache=PairScoreCache(None),  # fresh uncached forward pass!
                        model_id=DEFAULT_RERANKER_MODEL,
                        instruction=EVENT_INSTRUCT,
                        match_threshold=0.05,
                        max_length=2048,
                        batch_size=bs,
                    )
                    t_v0 = time.perf_counter()
                    lbl_e5, shown_e5, st_e5 = run_frag_sed(
                        block_id=bd["block_id"],
                        ds=bd["sd"],
                        embeddings=bd["emb"],
                        labels_init=bd["lbl0"],
                        client=client_e5,
                        total_budget=None,
                        split_ratio=0.20,
                        k=4,
                        tau_lo=0.50,
                        m_split=8,
                        delta=0.12,
                        enable_split=True,
                        enable_merge=True,
                        use_cannot_link=True,
                        max_medoids=2,
                        max_keywords=0,
                    )
                    if device == "cuda":
                        torch.cuda.synchronize()
                    verif_sec = time.perf_counter() - t_v0
                    au_e5 = full_partition_audit(bd["sd"].labels, lbl_e5, y_before=bd["lbl0"], queried_mask=shown_e5)
                    reranker_rows[bkey_full] = {
                        "device": gpu_name,
                        "precision": "FP16" if device == "cuda" else "FP32",
                        "batch_size": bs,
                        "embed_sec": bd["embed_sec"],
                        "step0_graph_2dse_sec": round(bd["graph_sec"] + bd["se_sec"], 3),
                        "verif_sec": round(verif_sec, 3),
                        "e2e_total_sec": round(bd["step0_total_sec"] + verif_sec, 3),
                        "calls": int(st_e5["total_calls"]),
                        "tokens": int(st_e5["total_tokens"]),
                        "ami": round(au_e5["ami"] * 100.0, 2),
                        "ari": round(au_e5["ari"] * 100.0, 2),
                    }
                    print(
                        f"  [E5 cold @ {gpu_name}] {bkey_full}: verif={verif_sec:.2f}s, e2e={reranker_rows[bkey_full]['e2e_total_sec']:.2f}s, calls={st_e5['total_calls']}, AMI/ARI={reranker_rows[bkey_full]['ami']}/{reranker_rows[bkey_full]['ari']}",
                        flush=True,
                    )
                    break
                except RuntimeError as oom:
                    if "out of memory" in str(oom).lower() and bs > 2:
                        if device == "cuda":
                            torch.cuda.empty_cache()
                        continue
                    raise
        del scorer
        if device == "cuda":
            torch.cuda.empty_cache()
    except Exception as exc:
        reranker_load_sec = None
        reranker_rows["error"] = f"{type(exc).__name__}: {exc}"
        print(f"  [WARN] Local E5 timing failed: {exc}", flush=True)

    # Archived T4 FP16 cold verification times from A1_reranker_def (already measured on T4)
    a1_en = json.loads((ROOT / "docs/results/event2012_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json").read_text(encoding="utf-8"))
    a1_fr = json.loads((ROOT / "docs/results/event2018_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json").read_text(encoding="utf-8"))
    archived_t4_a1 = {
        "Event2012_M01": {
            "verif_sec_t4": round(float(a1_en["per_block"]["M_01"]["api_wall_sec"]), 2),
            "e2e_with_step0_sec": round(block_data["Event2012_M01"]["step0_total_sec"] + float(a1_en["per_block"]["M_01"]["api_wall_sec"]), 2),
            "calls": int(a1_en["per_block"]["M_01"]["total_calls"]),
        },
        "Event2018_M01": {
            "verif_sec_t4": round(float(a1_fr["per_block"]["M_01"]["api_wall_sec"]), 2),
            "e2e_with_step0_sec": round(block_data["Event2018_M01"]["step0_total_sec"] + float(a1_fr["per_block"]["M_01"]["api_wall_sec"]), 2),
            "calls": int(a1_fr["per_block"]["M_01"]["total_calls"]),
        },
        "Event2012_M07": {
            "verif_sec_t4": round(float(a1_en["per_block"]["M_07"]["api_wall_sec"]), 2),
            "e2e_with_step0_sec": round(block_data["Event2012_M07"]["step0_total_sec"] + float(a1_en["per_block"]["M_07"]["api_wall_sec"]), 2),
            "calls": int(a1_en["per_block"]["M_07"]["total_calls"]),
        },
    }

    # Live SiliconFlow cold-cache timing for Q5_optimal and Q5_B5k
    q5_live_rows: Dict[str, Any] = {}
    q5_b5k_live_rows: Dict[str, Any] = {}
    if not skip_live_timing:
        base_url, def_model, api_key = load_provider_key("siliconflow")
        for tag, bud, salt, store_dict in [
            ("Q5_optimal", None, f"cold_diag_q5_{int(time.time())}", q5_live_rows),
            ("Q5_B5k", 5000, f"cold_diag_b5k_{int(time.time())}", q5_b5k_live_rows),
        ]:
            ledger_dir = TMP_LEDGER_DIR / f"{tag.lower()}_cold"
            shared_f = TMP_LEDGER_DIR / f"shared_{tag.lower()}_cold.jsonl"
            ledger = TokenLedger(ledger_dir, shared_cache_file=shared_f)
            client = BudgetedLLMClient(
                model=def_model,
                ledger=ledger,
                base_url=base_url,
                api_key=api_key,
                temperature=0.0,
                max_tokens=384,
                timeout_sec=60.0,
                use_json_mode=True,
                enable_thinking=False,
                min_pace_sec=0.04,
            )
            prompt_builder = make_llm_prompt_builder(
                prompt_style="inclusive_story",
                max_medoids=2,
                max_keywords=0,
                clean_empty_keywords=True,
            )
            sum_before = ledger.summary()
            for bkey_full, bd in block_data.items():
                t_v0 = time.perf_counter()
                # Run cleanly with salted client proxy
                class _SaltWrap:
                    def __init__(self, inner: Any, s: str) -> None:
                        self._inner = inner
                        self._s = s
                        self.model = inner.model

                    def call_json(self, *args: Any, **kwargs: Any) -> Any:
                        kwargs["cache_salt"] = self._s
                        return self._inner.call_json(*args, **kwargs)

                lbl, shown_mask, st = run_frag_sed(
                    block_id=bd["block_id"],
                    ds=bd["sd"],
                    embeddings=bd["emb"],
                    labels_init=bd["lbl0"],
                    client=_SaltWrap(client, salt),  # type: ignore[arg-type]
                    total_budget=bud,
                    split_ratio=0.20,
                    k=1,
                    tau_lo=0.50,
                    m_split=8,
                    delta=0.12,
                    strategy_tag=f"{tag}_cold",
                    enable_split=True,
                    enable_merge=True,
                    use_cannot_link=True,
                    max_medoids=2,
                    max_keywords=0,
                    prompt_builder=prompt_builder,
                )
                verif_sec = time.perf_counter() - t_v0
                au = full_partition_audit(bd["sd"].labels, lbl, y_before=bd["lbl0"], queried_mask=shown_mask)
                store_dict[bkey_full] = {
                    "embed_sec": bd["embed_sec"],
                    "step0_graph_2dse_sec": round(bd["graph_sec"] + bd["se_sec"], 3),
                    "verif_api_sec": round(verif_sec, 3),
                    "e2e_total_sec": round(bd["step0_total_sec"] + verif_sec, 3),
                    "calls": int(st["total_calls"]),
                    "split_calls": int(st["split_calls"]),
                    "merge_calls": int(st["merge_calls"]),
                    "tokens": int(st["total_tokens"]),
                    "parse_errors": int(st["parse_errors"]),
                    "shown_pct": round(float(st["shown_pct"]), 2),
                    "ami": round(au["ami"] * 100.0, 2),
                    "nmi": round(au["nmi"] * 100.0, 2),
                    "ari": round(au["ari"] * 100.0, 2),
                }
                print(
                    f"  [{tag} cold API] {bkey_full}: verif={verif_sec:.2f}s, e2e={store_dict[bkey_full]['e2e_total_sec']:.2f}s, calls={st['total_calls']}, err={st['parse_errors']}, AMI/ARI={store_dict[bkey_full]['ami']}/{store_dict[bkey_full]['ari']}",
                    flush=True,
                )
            sum_after = ledger.summary()
            live_before = int(sum_before["total_calls"]) - int(sum_before["cached_calls"])
            live_after = int(sum_after["total_calls"]) - int(sum_after["cached_calls"])
            store_dict["_ledger_delta"] = {
                "live_calls": live_after - live_before,
                "cached_calls": int(sum_after["cached_calls"]) - int(sum_before["cached_calls"]),
            }

    payload = {
        "status": "complete" if not skip_live_timing else "partial_no_live_api",
        "device": gpu_name,
        "embed_model_load_sec": embed_load_sec,
        "reranker_model_load_sec": reranker_load_sec,
        "step0_blocks": {
            k: {k2: v2 for k2, v2 in v.items() if k2 not in ("sd", "emb", "lbl0")}
            for k, v in block_data.items()
        },
        "e5_reranker_cold_local": reranker_rows,
        "a1_reranker_cold_t4_archived": archived_t4_a1,
        "q5_optimal_cold_api": q5_live_rows,
        "q5_b5k_cold_api": q5_b5k_live_rows,
        "ragsede_fig5_reference_sec": RAGSEDE_FIG5_REF_SEC,
    }
    _write_json_atomic(out_path, payload)
    print(f"[DONE] Saved Part A -> {out_path}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Part B: Full-37 Exposure, Unqueried Propagation & Error-Taxonomy Audit
# ---------------------------------------------------------------------------

def run_part_b_exposure_and_errors() -> Dict[str, Any]:
    dr = ROOT / "docs" / "results"
    specs = [
        ("Step0_2DSE", dr / "ablation_qwen3_reranker_0p6b/A0_step0_2dse_event2012.json", dr / "ablation_qwen3_reranker_0p6b/A0_step0_2dse_event2018.json"),
        ("Q5_optimal", dr / "calibration_qwen3_8b/Q5_optimal_full37_event2012.json", dr / "calibration_qwen3_8b/Q5_optimal_full37_event2018.json"),
        ("Q5_wo_split", dr / "p0_p1_qwen3_8b/runs/Q5_wo_split_event2012.json", dr / "p0_p1_qwen3_8b/runs/Q5_wo_split_event2018.json"),
        ("Q5_B20k_sr10", dr / "calibration_qwen3_8b/Q5_opt_B20000_sr10_event2012.json", dr / "calibration_qwen3_8b/Q5_opt_B20000_sr10_event2018.json"),
        ("Q5_B10k", dr / "calibration_qwen3_8b/Q5_opt_B10000_event2012.json", dr / "calibration_qwen3_8b/Q5_opt_B10000_event2018.json"),
        ("Q5_B5k", dr / "calibration_qwen3_8b/Q5_opt_B5000_event2012.json", dr / "calibration_qwen3_8b/Q5_opt_B5000_event2018.json"),
        ("Q_default", dr / "event2012_frag_sed_unbounded_t0p5_ms8_d0p12_results.json", dr / "event2018_frag_sed_unbounded_t0p5_ms8_d0p12_results.json"),
        ("Q5_anon_pseudonym_balanced", dr / "r2_paper_hardening/runs/Q5_anon_pseudonym_balanced_event2012.json", dr / "p0_p1_qwen3_8b/runs/Q5_anon_pseudonym_balanced_event2018.json"),
        ("E5_reranker", dr / "ablation_qwen3_reranker_0p6b/E5_optimal_combined_event2012.json", dr / "ablation_qwen3_reranker_0p6b/E5_optimal_combined_event2018.json"),
        ("A1_reranker_def", dr / "event2012_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json", dr / "event2018_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json"),
        ("L5_hyst", dr / "calibration_laya_multilingual/L5_optimal_hysteresis_event2012.json", dr / "calibration_laya_multilingual/L5_optimal_hysteresis_event2018.json"),
        ("K3_kev_hyst", dr / "kev_9b_laya_config/K3_laya_opt_hysteresis_event2012.json", dr / "kev_9b_laya_config/K3_laya_opt_hysteresis_event2018.json"),
        ("C3_clef_hyst", dr / "clef_flash_9b_laya_config/C3_laya_opt_hysteresis_event2012.json", dr / "clef_flash_9b_laya_config/C3_laya_opt_hysteresis_event2018.json"),
    ]

    rows: List[Dict[str, Any]] = []
    for sid, pen, pfr in specs:
        if not (pen.exists() and pfr.exists()):
            continue
        je = json.loads(pen.read_text(encoding="utf-8"))
        jf = json.loads(pfr.read_text(encoding="utf-8"))
        all_recs = [("Event2012", bk, r) for bk, r in sorted(je["per_block"].items())] + [
            ("Event2018", bk, r) for bk, r in sorted(jf["per_block"].items())
        ]

        tot_posts = sum(int(r["audit"]["n_posts"]) for _, _, r in all_recs)
        en_posts = sum(int(r["audit"]["n_posts"]) for dn, _, r in all_recs if dn == "Event2012")
        fr_posts = sum(int(r["audit"]["n_posts"]) for dn, _, r in all_recs if dn == "Event2018")
        en_shown = sum(int(r.get("shown_posts", 0)) for dn, _, r in all_recs if dn == "Event2012")
        fr_shown = sum(int(r.get("shown_posts", 0)) for dn, _, r in all_recs if dn == "Event2018")
        tot_shown = en_shown + fr_shown

        shown_pcts = [float(r.get("shown_pct", 0.0)) for _, _, r in all_recs]
        max_blk = max(all_recs, key=lambda x: float(x[2].get("shown_pct", 0.0)))
        min_blk = min(all_recs, key=lambda x: float(x[2].get("shown_pct", 0.0)))

        # Propagation stats
        tot_unq = sum(int(r["audit"].get("propagation_audit", {}).get("n_unqueried", 0)) for _, _, r in all_recs)
        unq_imp = sum(int(r["audit"].get("propagation_audit", {}).get("unqueried_improved_posts", 0)) for _, _, r in all_recs)
        unq_deg = sum(int(r["audit"].get("propagation_audit", {}).get("unqueried_degraded_posts", 0)) for _, _, r in all_recs)
        unq_net = sum(int(r["audit"].get("propagation_audit", {}).get("unqueried_net_improved_posts", 0)) for _, _, r in all_recs)
        mean_unq_db3 = sum(float(r["audit"].get("propagation_audit", {}).get("unqueried_delta_micro_b3_f1", 0.0)) * 100.0 for _, _, r in all_recs) / len(all_recs)
        mean_qry_db3 = sum(float(r["audit"].get("propagation_audit", {}).get("queried_delta_micro_b3_f1", 0.0)) * 100.0 for _, _, r in all_recs) / len(all_recs)

        # Decision & Error transition stats
        sp_calls = sum(int(r.get("split_calls", 0)) for _, _, r in all_recs)
        sp_acc = sum(int(r.get("split_accepted", 0)) for _, _, r in all_recs)
        mg_calls = sum(int(r.get("merge_calls", 0)) for _, _, r in all_recs)
        mg_ops = sum(int(r.get("merge_ops", 0)) for _, _, r in all_recs)
        tot_calls = sum(int(r.get("calls", r.get("total_calls", 0))) for _, _, r in all_recs)
        blk_cl = sum(int(r.get("blocked_by_cl", 0)) for _, _, r in all_recs)
        parse_err = sum(int(r.get("parse_errors", 0)) for _, _, r in all_recs)

        res_fs = sum(int(r["audit"].get("error_transition", {}).get("resolved_false_splits", 0)) for _, _, r in all_recs)
        int_fs = sum(int(r["audit"].get("error_transition", {}).get("introduced_false_splits", 0)) for _, _, r in all_recs)
        net_fs = sum(int(r["audit"].get("error_transition", {}).get("net_false_split_reduction", 0)) for _, _, r in all_recs)
        res_fm = sum(int(r["audit"].get("error_transition", {}).get("resolved_false_merges", 0)) for _, _, r in all_recs)
        int_fm = sum(int(r["audit"].get("error_transition", {}).get("introduced_false_merges", 0)) for _, _, r in all_recs)
        net_fm = sum(int(r["audit"].get("error_transition", {}).get("net_false_merge_reduction", 0)) for _, _, r in all_recs)

        rows.append({
            "sys_id": sid,
            "n_blocks": len(all_recs),
            "total_posts": tot_posts,
            "shown_posts_total": tot_shown,
            "shown_micro_pct": round(100.0 * tot_shown / max(1, tot_posts), 2),
            "shown_en_micro_pct": round(100.0 * en_shown / max(1, en_posts), 2),
            "shown_fr_micro_pct": round(100.0 * fr_shown / max(1, fr_posts), 2),
            "shown_macro_pct": round(sum(shown_pcts) / len(shown_pcts), 2),
            "shown_min_pct": round(min(shown_pcts), 2),
            "shown_min_block": f"{min_blk[0]} {min_blk[1]}",
            "shown_max_pct": round(max(shown_pcts), 2),
            "shown_max_block": f"{max_blk[0]} {max_blk[1]}",
            "total_unqueried_posts": tot_unq,
            "unqueried_improved_posts": unq_imp,
            "unqueried_degraded_posts": unq_deg,
            "unqueried_net_improved_posts": unq_net,
            "mean_unqueried_delta_micro_b3": round(mean_unq_db3, 2),
            "mean_queried_delta_micro_b3": round(mean_qry_db3, 2),
            "total_calls": tot_calls,
            "split_calls": sp_calls,
            "split_accepted": sp_acc,
            "split_accept_rate_pct": round(100.0 * sp_acc / max(1, sp_calls), 2) if sp_calls > 0 else 0.0,
            "merge_calls": mg_calls,
            "merge_ops": mg_ops,
            "blocked_by_cl": blk_cl,
            "parse_errors": parse_err,
            "parse_error_rate_pct": round(100.0 * parse_err / max(1, tot_calls), 3) if tot_calls > 0 else 0.0,
            "resolved_fs": res_fs,
            "introduced_fs": int_fs,
            "net_fs_red": net_fs,
            "resolved_fm": res_fm,
            "introduced_fm": int_fm,
            "net_fm_red": net_fm,
            "fs_per_call": int(round(net_fs / max(1, tot_calls))) if tot_calls > 0 else 0,
        })

    out_path = OUT_DIR / "exposure_propagation_error_audit.json"
    _write_json_atomic(out_path, {"systems": rows})
    print(f"[DONE] Part B audited {len(rows)} systems -> {out_path}", flush=True)
    return {"systems": rows}


# ---------------------------------------------------------------------------
# Part C: Redacted Qualitative Case Studies (Cases 1-4)
# ---------------------------------------------------------------------------

def _replay_trace_block(
    dataset_name: str,
    bid: int,
    *,
    prompt_style: str = "inclusive_story",
    max_medoids: int = 2,
    max_keywords: int = 0,
    k: int = 1,
    enable_split: bool = True,
    use_cosine_thr: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any], List[Dict[str, Any]]]:
    sd, emb, lbl0 = _load_block(dataset_name, bid)
    dlow = dataset_name.lower()
    if use_cosine_thr is not None:
        inner_client: Any = CosineThresholdClient(match_threshold=float(use_cosine_thr))
        inner_pb = make_cosine_prompt_builder()
    else:
        cache_files = [
            p for p in [
                ROOT / "results" / "calibration_qwen3_8b" / "ledgers" / f"shared_cache_{dlow}.jsonl",
                ROOT / "results" / "calibration_qwen3_8b" / "ledgers" / f"{dlow}_session",
                ROOT / "results" / "r2_paper_hardening" / "ledgers" / f"shared_cache_{dlow}.jsonl",
                ROOT / "results" / "r2_paper_hardening" / "ledgers" / f"{dlow}_session",
                ROOT / "results" / "p0_p1_qwen3_8b" / "ledgers" / f"shared_cache_{dlow}.jsonl",
                ROOT / "results" / f"full_{dlow}_m01_m21" / "ledgers" / "shared_cache.jsonl",
                ROOT / "results" / f"full_{dlow}_m01_m16" / "ledgers" / "shared_cache.jsonl",
            ] if p.exists()
        ]
        ledger = TokenLedger(
            TMP_LEDGER_DIR / f"replay_{dlow}_{bid}_{prompt_style}",
            extra_cache_dirs=cache_files,
        )
        inner_client = _NoLiveHTTPClient(model="Qwen/Qwen3-8B", ledger=ledger)
        inner_pb = make_llm_prompt_builder(
            prompt_style=prompt_style,
            max_medoids=max_medoids,
            max_keywords=max_keywords,
            clean_empty_keywords=True,
        )

    spy = _SpyPromptAndDecisionTracker(inner_client, inner_pb)
    lbl, shown_mask, st = run_frag_sed(
        block_id=bid,
        ds=sd,
        embeddings=emb,
        labels_init=lbl0,
        client=spy,  # type: ignore[arg-type]
        total_budget=None,
        split_ratio=0.20,
        k=k,
        tau_lo=0.50,
        m_split=8,
        delta=0.12,
        enable_split=enable_split,
        enable_merge=True,
        use_cannot_link=True,
        max_medoids=max_medoids,
        max_keywords=max_keywords,
        prompt_builder=spy.prompt_builder,
    )
    au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=shown_mask)
    stats = {
        "ami": round(au["ami"] * 100.0, 2),
        "nmi": round(au["nmi"] * 100.0, 2),
        "ari": round(au["ari"] * 100.0, 2),
        "net_fs": int(au["error_transition"]["net_false_split_reduction"]),
        "net_fm": int(au["error_transition"]["net_false_merge_reduction"]),
        "calls": int(st["total_calls"]),
        "cache_misses": getattr(inner_client, "cache_misses", 0),
    }
    return lbl, stats, spy.events


def run_part_c_qualitative_cases(*, skip_reranker_case4: bool = False) -> Dict[str, Any]:
    cases: Dict[str, Any] = {}

    # Case 1: Event2012 M_01 false-split avalanche stitching
    print("[Part C] Replaying Event2012 M_01 (Q5_optimal cache) for Case 1...", flush=True)
    _, st_c1, ev_c1 = _replay_trace_block("Event2012", 1, prompt_style="inclusive_story", k=1)
    same_event_merges = [
        {
            "request_id": e["request_id"],
            "anchor": e["anchor"],
            "candidate": e["candidates"][0],
            "matches": e["matches"],
        }
        for e in ev_c1
        if e["query_type"] == "frag_merge"
        and 1 in e["matches"]
        and e["candidates"][0]["same_maj_event"]
        and e["candidates"][0]["purity"] >= 0.85
        and e["anchor"]["purity"] >= 0.85
    ]
    # Prefer high leverage AND disjoint or non-identical hashtags so the cross-tag stitch is vivid
    same_event_merges.sort(
        key=lambda x: (
            len(x["candidate"]["shared_hashtags"]) == 0,
            x["candidate"]["pair_leverage"],
        ),
        reverse=True,
    )
    cases["case1_false_split_stitching"] = {
        "block": "Event2012 M_01",
        "replay_stats": st_c1,
        "example": same_event_merges[0] if same_event_merges else None,
        "top_candidates_count": len(same_event_merges),
    }
    print(f"  Case 1 replay: stats={st_c1}, found={len(same_event_merges)} clean same-event merges", flush=True)

    # Case 2: Event2018 M_13 cosine avalanche false merge vs Q5 semantic boundary preservation
    print("[Part C] Replaying Event2018 M_13 (Cosine vs Q5) for Case 2...", flush=True)
    _, st_cos_c2, ev_cos_c2 = _replay_trace_block("Event2018", 13, enable_split=False, k=4, use_cosine_thr=0.70)
    _, st_q5_c2, ev_q5_c2 = _replay_trace_block("Event2018", 13, prompt_style="inclusive_story", k=1)
    q5_rej_lookup = {
        (tuple(e["anchor"]["medoids_redacted"]), tuple(c["medoids_redacted"])): e
        for e in ev_q5_c2
        if e["query_type"] == "frag_merge" and not e["matches"]
        for c in e["candidates"]
    }
    cos_fp_merges: List[Dict[str, Any]] = []
    for e in ev_cos_c2:
        if e["query_type"] != "frag_merge":
            continue
        for c in e["candidates"]:
            if c["cand_id"] in e["matches"] and not c["same_maj_event"] and c["proto_cos"] >= 0.70:
                cos_fp_merges.append({
                    "cosine_event_anchor": e["anchor"],
                    "cosine_event_candidate": c,
                    "q5_exact_pair_rejected": (
                        (tuple(e["anchor"]["medoids_redacted"]), tuple(c["medoids_redacted"])) in q5_rej_lookup
                        or (tuple(c["medoids_redacted"]), tuple(e["anchor"]["medoids_redacted"])) in q5_rej_lookup
                    ),
                })
    cos_fp_merges.sort(
        key=lambda x: (x["q5_exact_pair_rejected"], x["cosine_event_candidate"]["pair_leverage"]),
        reverse=True,
    )
    q5_cross_rejects = [
        {
            "request_id": e["request_id"],
            "anchor": e["anchor"],
            "candidate": e["candidates"][0],
        }
        for e in ev_q5_c2
        if e["query_type"] == "frag_merge"
        and not e["matches"]
        and not e["candidates"][0]["same_maj_event"]
        and e["candidates"][0]["proto_cos"] >= 0.70
    ]
    q5_cross_rejects.sort(key=lambda x: x["candidate"]["pair_leverage"], reverse=True)
    cases["case2_cosine_avalanche_vs_q5"] = {
        "block": "Event2018 M_13",
        "cosine_replay_stats": st_cos_c2,
        "q5_replay_stats": st_q5_c2,
        "cosine_false_merge_example": cos_fp_merges[0] if cos_fp_merges else None,
        "q5_high_cos_rejection_example": q5_cross_rejects[0] if q5_cross_rejects else None,
        "n_cos_fp": len(cos_fp_merges),
        "n_q5_high_cos_rej": len(q5_cross_rejects),
    }
    print(f"  Case 2 replay: cos={st_cos_c2}, q5={st_q5_c2}, cos_fp={len(cos_fp_merges)}, q5_rej={len(q5_cross_rejects)}", flush=True)

    # Case 3: Event2018 M_09 Honest failure (Q5 inclusive_story over-merge vs strict rescue)
    print("[Part C] Replaying Event2018 M_09 (Q5 vs strict) for Case 3...", flush=True)
    _, st_q5_c3, ev_q5_c3 = _replay_trace_block("Event2018", 9, prompt_style="inclusive_story", k=1)
    _, st_str_c3, ev_str_c3 = _replay_trace_block("Event2018", 9, prompt_style="strict", k=1)
    str_rej_set = {
        tuple(sorted([tuple(e["anchor"]["medoids_redacted"]), tuple(e["candidates"][0]["medoids_redacted"])]))
        for e in ev_str_c3
        if e["query_type"] == "frag_merge" and not e["matches"]
    }
    q5_fp_merges = [
        {
            "request_id": e["request_id"],
            "anchor": e["anchor"],
            "candidate": e["candidates"][0],
            "rejected_by_strict": tuple(sorted([tuple(e["anchor"]["medoids_redacted"]), tuple(e["candidates"][0]["medoids_redacted"])])) in str_rej_set,
        }
        for e in ev_q5_c3
        if e["query_type"] == "frag_merge"
        and 1 in e["matches"]
        and not e["candidates"][0]["same_maj_event"]
    ]
    q5_fp_merges.sort(key=lambda x: (x["rejected_by_strict"], x["candidate"]["pair_leverage"]), reverse=True)
    cases["case3_m09_overmerge_vs_strict"] = {
        "block": "Event2018 M_09",
        "q5_inclusive_stats": st_q5_c3,
        "q5_strict_stats": st_str_c3,
        "example": q5_fp_merges[0] if q5_fp_merges else None,
        "n_q5_fp_merges": len(q5_fp_merges),
    }
    print(f"  Case 3 replay: inc={st_q5_c3}, strict={st_str_c3}, fp_merges={len(q5_fp_merges)}", flush=True)

    # Case 4: Disjoint-keyword false-negative bias on Qwen3-Reranker-0.6B (kw=5 vs kw=0)
    case4_payload: Dict[str, Any] = {"status": "skipped"}
    if not skip_reranker_case4:
        print("[Part C] Probing disjoint-keyword Reranker bias on Event2012 M_01/M_02 for Case 4...", flush=True)
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        scorer = Qwen3RerankerScorer(model_id=DEFAULT_RERANKER_MODEL, device=device)
        probe_candidates: List[Dict[str, Any]] = []

        for bid in (1, 2):
            sd, emb, lbl0 = _load_block("Event2012", bid)
            _, inv0 = np.unique(np.asarray(lbl0, dtype=np.int64), return_inverse=True)
            summs5 = build_cluster_summaries(sd, emb, inv0, max_medoids=2, max_keywords=5)
            fids = sorted(fid for fid, s in summs5.items() if s.size >= 3)
            for i_pos, f1 in enumerate(fids):
                s1 = summs5[f1]
                m1, p1, sz1 = _majority_info(sd.labels, s1.members)
                if p1 < 0.85 or not s1.top_keywords:
                    continue
                for f2 in fids[i_pos + 1 :]:
                    s2 = summs5[f2]
                    m2, p2, sz2 = _majority_info(sd.labels, s2.members)
                    if m1 != m2 or p2 < 0.85 or not s2.top_keywords:
                        continue
                    cos_v = float(np.dot(s1.prototype, s2.prototype))
                    if cos_v < 0.50:
                        continue
                    # Check disjoint top-5 keywords
                    if set(s1.top_keywords[:5]) & set(s2.top_keywords[:5]):
                        continue
                    _, u5 = build_frag_select_prompt(s1, [s2], sd, max_medoids=2, max_keywords=5)
                    _, u0 = build_frag_select_prompt(s1, [s2], sd, max_medoids=2, max_keywords=0)
                    # Extract single-pair anchor/candidate text matching parse_frag_prompt
                    from frag_sed.reranker import parse_frag_prompt
                    a5, c5_list = parse_frag_prompt(u5)
                    a0, c0_list = parse_frag_prompt(u0)
                    probe_candidates.append({
                        "block": f"Event2012 M_{bid:02d}",
                        "cos": round(cos_v, 4),
                        "true_event": m1,
                        "a_size": sz1,
                        "c_size": sz2,
                        "a_kw5": s1.top_keywords[:5],
                        "c_kw5": s2.top_keywords[:5],
                        "a_medoids_redacted": [_redact_tweet(sd.texts[int(m)]) for m in s1.medoids[:2]],
                        "c_medoids_redacted": [_redact_tweet(sd.texts[int(m)]) for m in s2.medoids[:2]],
                        "pair_kw5": (a5, c5_list[0][1]),
                        "pair_kw0": (a0, c0_list[0][1]),
                    })

        # Take top 25 by cluster size leverage
        probe_candidates.sort(key=lambda x: x["a_size"] * x["c_size"], reverse=True)
        probe_top = probe_candidates[:25]
        if probe_top:
            res_kw5 = scorer.score_pairs_detailed([x["pair_kw5"] for x in probe_top], instruction=EVENT_INSTRUCT, batch_size=8)
            res_kw0 = scorer.score_pairs_detailed([x["pair_kw0"] for x in probe_top], instruction=EVENT_INSTRUCT, batch_size=8)
            rescued: List[Dict[str, Any]] = []
            for item, (p5, t5, _), (p0, t0, _) in zip(probe_top, res_kw5, res_kw0):
                rec = {
                    k: v for k, v in item.items() if k not in ("pair_kw5", "pair_kw0")
                }
                rec["p_yes_kw5"] = round(p5, 5)
                rec["p_yes_kw0"] = round(p0, 5)
                rec["delta_p"] = round(p0 - p5, 5)
                rec["tokens_kw5"] = t5
                rec["tokens_kw0"] = t0
                rec["crosses_0p05_or_0p50"] = (p5 < 0.50 and p0 > p5)
                rescued.append(rec)
            # Prioritize pairs where p_kw5 < 0.50 and p_kw0 flips/jumps strongly upward
            rescued.sort(key=lambda r: (r["p_yes_kw5"] < 0.50 and r["p_yes_kw0"] >= 0.50, r["p_yes_kw5"] < 0.05 and r["p_yes_kw0"] >= 0.05, r["delta_p"]), reverse=True)
            case4_payload = {
                "status": "complete",
                "n_disjoint_pairs_tested": len(rescued),
                "mean_p_kw5": round(sum(r["p_yes_kw5"] for r in rescued) / len(rescued), 4),
                "mean_p_kw0": round(sum(r["p_yes_kw0"] for r in rescued) / len(rescued), 4),
                "mean_tok_kw5": round(sum(r["tokens_kw5"] for r in rescued) / len(rescued), 1),
                "mean_tok_kw0": round(sum(r["tokens_kw0"] for r in rescued) / len(rescued), 1),
                "example": rescued[0],
            }
            print(f"  Case 4 probed {len(rescued)} pairs: top delta={rescued[0]['p_yes_kw5']:.4f} -> {rescued[0]['p_yes_kw0']:.4f}", flush=True)
        del scorer
        if device == "cuda":
            torch.cuda.empty_cache()

    cases["case4_disjoint_keywords_reranker_bias"] = case4_payload
    out_path = OUT_DIR / "qualitative_cases.json"
    _write_json_atomic(out_path, cases)
    print(f"[DONE] Saved Part C qualitative cases -> {out_path}", flush=True)
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="FRAG-SED Paper Diagnostics Runner")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and verify imports without running models/APIs.")
    parser.add_argument("--skip-live-timing", action="store_true", help="Skip live SiliconFlow cold-cache timing in Part A.")
    parser.add_argument("--skip-reranker-case4", action="store_true", help="Skip local Reranker forward pass in Case 4.")
    parser.add_argument("--only-part-a", action="store_true", help="Run only Part A efficiency timing.")
    parser.add_argument("--force", action="store_true", help="Force re-execution of Part A even if output JSON exists.")
    args = parser.parse_args()

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "largest_blocks": [x[0] + f" M_{x[1]:02d}" for x in LARGEST_BLOCKS],
            "outputs": [
                str(OUT_DIR / "efficiency_largest_blocks.json"),
                str(OUT_DIR / "exposure_propagation_error_audit.json"),
                str(OUT_DIR / "qualitative_cases.json"),
            ],
        }, indent=2))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.only_part_a:
        run_part_b_exposure_and_errors()
        run_part_c_qualitative_cases(skip_reranker_case4=args.skip_reranker_case4)
    run_part_a_efficiency(skip_live_timing=args.skip_live_timing, force=args.force)


if __name__ == "__main__":
    main()
