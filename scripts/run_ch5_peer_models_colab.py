"""Colab GPU / local Ollama peer-model Full-37 runner for Chapter 5 comparison.

Executes four peer-scale baselines under each verifier family's default optimal FRAG-SED settings,
guaranteeing zero-cache cold execution (`pair_cache=None`, `pair_cache_hits == 0`) with atomic
per-block checkpointing and resume support:
  1. `llama31_8b`           : Llama-3.1-8B-Instruct (HF BF16 >=22GB / 4-bit NF4 T4), `Q5_optimal` config
  2. `deepseek_r1_8b`       : Ollama `deepseek-r1:8b` (`"think": false`, `/api/chat`), `Q5_optimal` config
  3. `bge_reranker_v2_m3`   : `BAAI/bge-reranker-v2-m3` FP16 cross-encoder (`E5` structural config + Dev-10 thr)
  4. `mxbai_rerank_base_v2` : `mixedbread-ai/mxbai-rerank-base-v2` FP16 reranker (`E5` structural config + Dev-10 thr)
"""

from __future__ import annotations

import os

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import argparse
import importlib.util
import json
import sys
import time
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


_ABL = _load_script_module("run_ablation_reranker_peer_base", "run_ablation_reranker.py")
DATASET_BLOCKS: Dict[str, List[int]] = _ABL.DATASET_BLOCKS
aggregate_per_block = _ABL.aggregate_per_block
prepare_dataset_context = _ABL.prepare_dataset_context

from frag_sed.algorithm import run_frag_sed
from frag_sed.baselines import score_dev_metrics
from frag_sed.llm_client import make_llm_prompt_builder
from frag_sed.local_verifiers import (
    DEFAULT_BGE_RERANKER_MODEL,
    DEFAULT_LLAMA31_MIRROR_MODEL,
    DEFAULT_MXBAI_RERANKER_MODEL,
    DEFAULT_OLLAMA_DEEPSEEK_MODEL,
    OLLAMA_REQUEST_MODES,
    BgeRerankerScorer,
    LocalHFLLMClient,
    MxbaiRerankV2Scorer,
    OllamaLocalLLMClient,
    resolve_llama31_model_id,
)
from frag_sed.metrics import full_partition_audit, weighted_block_average
from frag_sed.reranker import (
    DEFAULT_RERANKER_8B_MODEL,
    EVENT_INSTRUCT,
    PairScoreCache,
    Qwen3RerankerClient,
    Qwen3RerankerScorer,
)

MODEL_CHOICES = (
    "llama31_8b",
    "deepseek_r1_8b",
    "bge_reranker_v2_m3",
    "mxbai_rerank_base_v2",
    "qwen3_reranker_8b",
)
LLM_MODEL_KEYS = ("llama31_8b", "deepseek_r1_8b")
RERANKER_MODEL_KEYS = ("bge_reranker_v2_m3", "mxbai_rerank_base_v2", "qwen3_reranker_8b")
RERANKER_DEV_THRESHOLDS: Tuple[float, ...] = (0.05, 0.15, 0.30, 0.50, 0.70, 0.85)
T4_REF_STEP0_FULL37_SEC = 193.82
T4_REF_STEP0_LARGEST3_SEC = 38.51

LLM_Q5_OPTIMAL_FRAG_KW: Dict[str, Any] = {
    "max_medoids": 2,
    "max_keywords": 0,
    "k": 1,
    "tau_lo": 0.50,
    "m_split": 8,
    "delta": 0.12,
    "total_budget": None,
    "split_ratio": 0.20,
    "enable_split": True,
    "enable_merge": True,
    "use_cannot_link": True,
}

RERANKER_E5_FRAG_KW: Dict[str, Any] = {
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
}

SANITY_PAIRS_EN_FR: List[Tuple[str, str, str, bool]] = [
    (
        "EN_pos",
        "Anchor Fragment (size=12, keywords: ):\n"
        "  - Chelsea beat Arsenal 2-1 in Premier League London derby at Stamford Bridge",
        "Candidate Fragments (IDs [1]):\n"
        "Candidate [1] (size=8, keywords: ):\n"
        "  - Stamford Bridge erupts as Chelsea clinch 2-1 victory over Arsenal with late winner",
        True,
    ),
    (
        "EN_neg",
        "Anchor Fragment (size=12, keywords: ):\n"
        "  - Chelsea beat Arsenal 2-1 in Premier League London derby at Stamford Bridge",
        "Candidate Fragments (IDs [1]):\n"
        "Candidate [1] (size=8, keywords: ):\n"
        "  - Massive magnitude 7.4 earthquake hits northern Japan triggering tsunami alerts",
        False,
    ),
    (
        "FR_pos",
        "Anchor Fragment (size=10, keywords: ):\n"
        "  - Seisme de magnitude 5.2 ressenti pres de Nice ce matin sans faire de victimes",
        "Candidate Fragments (IDs [1]):\n"
        "Candidate [1] (size=6, keywords: ):\n"
        "  - Tremblement de terre a Nice : secousse de 5,2 enregistree dans les Alpes-Maritimes",
        True,
    ),
    (
        "FR_neg",
        "Anchor Fragment (size=10, keywords: ):\n"
        "  - Seisme de magnitude 5.2 ressenti pres de Nice ce matin sans faire de victimes",
        "Candidate Fragments (IDs [1]):\n"
        "Candidate [1] (size=9, keywords: ):\n"
        "  - Le PSG s'impose 3-0 face a Lyon en Ligue 1 au Parc des Princes",
        False,
    ),
]


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _save_npz_atomic(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def _load_npz_dict(path: Path) -> Dict[str, np.ndarray]:
    if not path.exists():
        return {}
    out: Dict[str, np.ndarray] = {}
    with np.load(path) as data:
        for k in data.files:
            out[k] = data[k]
    return out


def _sync_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _detect_gpu_info() -> Tuple[str, float]:
    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            return (
                str(torch.cuda.get_device_name(idx)),
                round(float(torch.cuda.get_device_properties(idx).total_memory) / 1e9, 2),
            )
    except Exception:
        pass
    return "CPU", 0.0


def _thr_tag(thr: float) -> str:
    return f"{float(thr):.2f}".replace(".", "p")


def _pool_records(records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    n = max(1, len(records))
    return {
        "ami": round(sum(float(r["audit"]["ami"]) * 100.0 for r in records) / n, 2),
        "nmi": round(sum(float(r["audit"]["nmi"]) * 100.0 for r in records) / n, 2),
        "ari": round(sum(float(r["audit"]["ari"]) * 100.0 for r in records) / n, 2),
        "micro_b3": round(
            sum(float(r["audit"]["bcubed_full"]["micro_b3_f1"]) * 100.0 for r in records) / n, 2
        ),
        "macro_b3": round(
            sum(float(r["audit"]["bcubed_full"]["macro_b3_f1"]) * 100.0 for r in records) / n, 2
        ),
    }


def _collect_pooled_summary(per_ds_summaries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compute cross-corpus averages across Event2012, Event2018, Pooled-27 HO, and Pooled-37."""
    all_recs: List[Dict[str, Any]] = []
    ho_recs: List[Dict[str, Any]] = []
    for dname in ("Event2012", "Event2018"):
        s = per_ds_summaries.get(dname)
        if not s:
            continue
        for b in s["blocks"]:
            bkey = f"M_{int(b):02d}"
            rec = s["per_block"][bkey]
            all_recs.append(rec)
            if int(b) >= 6:
                ho_recs.append(rec)

    s_en = per_ds_summaries.get("Event2012")
    s_fr = per_ds_summaries.get("Event2018")
    verif_full = round(sum(float(s["verif_wall_sec"]) for s in per_ds_summaries.values()), 2)
    l3_verif = 0.0
    if s_en and "M_01" in s_en["per_block"] and "M_07" in s_en["per_block"]:
        l3_verif += float(s_en["per_block"]["M_01"]["verif_wall_sec"]) + float(
            s_en["per_block"]["M_07"]["verif_wall_sec"]
        )
    if s_fr and "M_01" in s_fr["per_block"]:
        l3_verif += float(s_fr["per_block"]["M_01"]["verif_wall_sec"])
    l3_verif = round(l3_verif, 2)

    shown_posts = sum(int(s.get("shown_posts", 0)) for s in per_ds_summaries.values())
    total_posts = sum(
        sum(int(s["per_block"][f"M_{int(b):02d}"]["n_posts"]) for b in s["blocks"])
        for s in per_ds_summaries.values()
    )

    return {
        "event2012_full": s_en["mean_full"] if s_en else None,
        "event2018_full": s_fr["mean_full"] if s_fr else None,
        "pooled27_ho": _pool_records(ho_recs) if ho_recs else None,
        "pooled37_full": _pool_records(all_recs) if all_recs else None,
        "calls_full37": sum(int(s["total_calls"]) for s in per_ds_summaries.values()),
        "tokens_en": int(s_en["total_tokens"]) if s_en else 0,
        "tokens_fr": int(s_fr["total_tokens"]) if s_fr else 0,
        "tokens_full37": sum(int(s["total_tokens"]) for s in per_ds_summaries.values()),
        "prompt_tokens": sum(int(s.get("prompt_tokens", s["total_tokens"])) for s in per_ds_summaries.values()),
        "completion_tokens": sum(int(s.get("completion_tokens", 0)) for s in per_ds_summaries.values()),
        "parse_errors": sum(int(s["total_parse_errors"]) for s in per_ds_summaries.values()),
        "thinking_chars": sum(int(s.get("total_thinking_chars", 0)) for s in per_ds_summaries.values()),
        "pair_cache_hits": sum(int(s.get("pair_cache_hits", 0)) for s in per_ds_summaries.values()),
        "shown_posts": shown_posts,
        "total_posts": total_posts,
        "shown_pct": round(100.0 * shown_posts / max(1, total_posts), 2),
        "verif_wall_sec_full37": verif_full,
        "largest3_verif_sec": l3_verif,
        "e2e_t4_ref_full37_sec": round(verif_full + T4_REF_STEP0_FULL37_SEC, 2),
        "e2e_t4_ref_largest3_sec": round(l3_verif + T4_REF_STEP0_LARGEST3_SEC, 2),
    }


def _evaluate_llm_sanity_pairs(client: Any, tag_prefix: str) -> List[Dict[str, Any]]:
    """Run all 4 EN/FR sanity prompts against `client` and log raw snippets on errors."""
    from frag_sed.llm_client import _render_llm_rubric_templates

    sys_msg, tail = _render_llm_rubric_templates("inclusive_story", "en")
    results: List[Dict[str, Any]] = []
    for idx, (tag, anchor_txt, cand_section, expect_match) in enumerate(SANITY_PAIRS_EN_FR, start=1):
        a_clean = anchor_txt.replace(", keywords: ", "")
        c_clean = cand_section.replace(", keywords: ", "")
        user_msg = f"{a_clean}\n\n{c_clean}\n\n{tail}"
        res = client.call_json(
            request_id=f"sanity_{tag_prefix}_{idx}",
            block_id=0,
            strategy="sanity",
            query_type="frag_merge",
            sys_msg=sys_msg,
            user_msg=user_msg,
        )
        assert res is not None
        parsed, pt, ct, lat, status = res
        matched = parsed.get("matches") if isinstance(parsed, dict) else None
        ok_json = isinstance(parsed, dict) and "error" not in parsed and isinstance(matched, list)
        exp_matches = [1] if expect_match else []
        polarity_ok = bool(ok_json and matched == exp_matches)
        print(
            f"[SANITY {tag_prefix} {tag}] expect={expect_match} matches={matched} "
            f"tok={pt}+{ct} status={status} lat={lat:.2f}s",
            flush=True,
        )
        raw_snip = str(parsed.get("raw_snippet", "")) if isinstance(parsed, dict) else ""
        think_snip = str(parsed.get("thinking_snippet", "")) if isinstance(parsed, dict) else ""
        think_ch = int(parsed.get("thinking_chars", 0)) if isinstance(parsed, dict) else 0
        if not ok_json:
            print(
                f"  -> debug raw_snippet={raw_snip!r} thinking_chars={think_ch} thinking_snippet={think_snip!r}",
                flush=True,
            )
        results.append(
            {
                "tag": tag,
                "expect_match": expect_match,
                "matches": matched,
                "polarity_ok": polarity_ok,
                "prompt_tokens": int(pt),
                "completion_tokens": int(ct),
                "latency_sec": round(float(lat), 3),
                "status": status,
                "ok_json": ok_json,
                "raw_snippet": raw_snip,
                "thinking_chars": think_ch,
                "thinking_snippet": think_snip,
            }
        )
    return results


def resolve_ollama_mode_and_sanity(
    *,
    model_id: Optional[str] = None,
    ollama_host: str = "http://127.0.0.1:11434",
    ollama_mode: str = "auto",
    http_fn: Optional[Any] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Probe Ollama request modes on EN/FR sanity pairs and select the cleanest no-think JSON mode."""
    eff_model = model_id or DEFAULT_OLLAMA_DEEPSEEK_MODEL
    if ollama_mode != "auto" and ollama_mode not in OLLAMA_REQUEST_MODES:
        raise ValueError(f"Unsupported ollama_mode={ollama_mode!r}; expected 'auto' or {OLLAMA_REQUEST_MODES}")

    candidates = (
        ("chat_nothink_plain", "generate_raw_prefill", "chat_assistant_prefill", "chat_nothink_schema")
        if ollama_mode == "auto"
        else (ollama_mode,)
    )
    probed: List[Dict[str, Any]] = []
    valid_candidates: List[Tuple[Tuple[int, int, int], str, List[Dict[str, Any]], int]] = []

    for rank_idx, mode in enumerate(candidates):
        client = OllamaLocalLLMClient(
            model=eff_model,
            ledger=None,
            host=ollama_host,
            request_mode=mode,
            enable_thinking=False,
            temperature=0.0,
            max_tokens=128,
            num_ctx=4096,
            http_fn=http_fn,
        )
        cases = _evaluate_llm_sanity_pairs(client, f"deepseek_{mode}")
        think_chars = int(getattr(client, "total_thinking_chars", 0))
        all_ok = all(c["ok_json"] for c in cases)
        pol_hits = sum(1 for c in cases if c["polarity_ok"])
        print(
            f"[PROBE ollama mode={mode}] ok_json={sum(1 for c in cases if c['ok_json'])}/4 "
            f"polarity={pol_hits}/4 total_thinking_chars={think_chars}",
            flush=True,
        )
        probed.append(
            {
                "mode": mode,
                "all_ok_json": all_ok,
                "polarity_hits": pol_hits,
                "thinking_chars": think_chars,
                "cases": cases,
            }
        )
        if all_ok:
            score_key = (1 if think_chars == 0 else 0, pol_hits, -rank_idx)
            valid_candidates.append((score_key, mode, cases, think_chars))
            if think_chars == 0 and pol_hits == len(cases):
                break

    if not valid_candidates:
        raise RuntimeError(f"All Ollama sanity modes failed for {eff_model}: {probed}")

    valid_candidates.sort(key=lambda item: item[0], reverse=True)
    _, selected_mode, best_cases, best_think_chars = valid_candidates[0]
    print(f"[SELECTED OLLAMA_MODE] {selected_mode} (total_thinking_chars={best_think_chars})", flush=True)
    return selected_mode, {
        "model_key": "deepseek_r1_8b",
        "model_id": eff_model,
        "source": "ollama_local",
        "selected_mode": selected_mode,
        "total_thinking_chars": best_think_chars,
        "cases": best_cases,
        "probed_modes": [p["mode"] for p in probed],
    }


def run_sanity_check(
    model_key: str,
    *,
    model_id: Optional[str] = None,
    quantization: str = "auto",
    ollama_host: str = "http://127.0.0.1:11434",
    ollama_mode: str = "auto",
    batch_size: Optional[int] = None,
    hf_token: Optional[str] = None,
    client_override: Optional[Any] = None,
    scorer_override: Optional[Any] = None,
    http_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run a 4-pair EN/FR sanity check validating formatting, JSON parsing, and polarity."""
    if model_key in LLM_MODEL_KEYS:
        if model_key == "deepseek_r1_8b" and client_override is None:
            _, out = resolve_ollama_mode_and_sanity(
                model_id=model_id,
                ollama_host=ollama_host,
                ollama_mode=ollama_mode,
                http_fn=http_fn,
            )
            return out

        if client_override is not None:
            client = client_override
            eff_model = str(getattr(client, "model_id", model_key))
            source = "override"
        else:
            if model_id:
                eff_model, source = model_id, "explicit"
            else:
                eff_model, source = resolve_llama31_model_id(hf_token=hf_token)
            client = LocalHFLLMClient(
                model_id=eff_model,
                ledger=None,
                quantization=quantization,
                max_new_tokens=64,
                temperature=0.0,
                hf_token=hf_token,
            )

        results = _evaluate_llm_sanity_pairs(client, model_key)
        if not all(r["ok_json"] for r in results):
            raise RuntimeError(f"Sanity JSON check failed for {model_key}: {results}")
        if model_key == "deepseek_r1_8b":
            print(f"[SANITY] Ollama total_thinking_chars = {int(getattr(client, 'total_thinking_chars', 0))}", flush=True)
        return {
            "model_key": model_key,
            "model_id": eff_model,
            "source": source,
            "selected_mode": str(getattr(client, "request_mode", source)),
            "cases": results,
        }

    # Rerankers
    if model_key == "bge_reranker_v2_m3":
        eff_model = model_id or DEFAULT_BGE_RERANKER_MODEL
        scorer = scorer_override or BgeRerankerScorer(model_id=eff_model, clean_inputs=True)
        instr = ""
        eff_bs = int(batch_size or 32)
        eff_len = 1024
    elif model_key == "mxbai_rerank_base_v2":
        eff_model = model_id or DEFAULT_MXBAI_RERANKER_MODEL
        scorer = scorer_override or MxbaiRerankV2Scorer(model_id=eff_model, clean_inputs=True)
        instr = EVENT_INSTRUCT
        eff_bs = int(batch_size or 16)
        eff_len = 2048
    elif model_key == "qwen3_reranker_8b":
        eff_model = model_id or DEFAULT_RERANKER_8B_MODEL
        scorer = scorer_override or Qwen3RerankerScorer(model_id=eff_model, quantization=quantization)
        instr = EVENT_INSTRUCT
        eff_bs = int(batch_size or getattr(scorer, "default_batch_size", 4))
        eff_len = 2048
    else:
        raise ValueError(f"Unsupported model_key={model_key!r}")

    pairs = []
    for _tag, anchor_txt, cand_section, _exp in SANITY_PAIRS_EN_FR:
        cand_only = cand_section.split("\n", 1)[1]
        pairs.append((anchor_txt, cand_only))

    scored = scorer.score_pairs_detailed(pairs, instruction=instr, max_length=eff_len, batch_size=eff_bs)
    pos_scores: List[float] = []
    neg_scores: List[float] = []
    cases = []
    for (tag, _a, _c, exp), (prob, toks, trunc) in zip(SANITY_PAIRS_EN_FR, scored):
        (pos_scores if exp else neg_scores).append(float(prob))
        print(f"[SANITY {tag}] expect={exp} prob={prob:.5f} toks={toks} trunc={trunc}", flush=True)
        cases.append({"tag": tag, "expect_match": exp, "prob": round(float(prob), 6), "toks": int(toks), "trunc": bool(trunc)})
    if pos_scores and neg_scores and min(pos_scores) <= max(neg_scores):
        raise RuntimeError(
            f"Reranker sanity polarity failed for {model_key}: min(pos)={min(pos_scores):.4f} <= max(neg)={max(neg_scores):.4f}"
        )
    return {"model_key": model_key, "model_id": eff_model, "cases": cases}


def run_llm_peer_cold(
    model_key: str,
    out_dir: Path,
    datasets: Sequence[str],
    *,
    model_id: Optional[str] = None,
    quantization: str = "auto",
    ollama_host: str = "http://127.0.0.1:11434",
    ollama_mode: str = "auto",
    hf_token: Optional[str] = None,
    force_rerun: bool = False,
    ctx_map: Optional[Dict[str, Dict[str, Any]]] = None,
    client_override: Optional[Any] = None,
    http_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run zero-cache cold Full-37 benchmark for Llama-3.1-8B or Ollama DeepSeek-R1-8B."""
    if model_key not in LLM_MODEL_KEYS:
        raise ValueError(f"Expected LLM model key in {LLM_MODEL_KEYS}, got {model_key!r}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_paths = {d: out_dir / f"Ch5_peer_{model_key}_{d.lower()}.json" for d in datasets}

    pending_datasets: List[str] = []
    per_ds_summaries: Dict[str, Dict[str, Any]] = {}
    for dname in datasets:
        target_blocks = [int(b) for b in DATASET_BLOCKS[dname]]
        p = final_paths[dname]
        if p.exists() and not force_rerun:
            cached = json.loads(p.read_text(encoding="utf-8"))
            if list(cached.get("blocks", [])) == target_blocks and int(cached.get("pair_cache_hits", -1)) == 0:
                mf = cached["mean_full"]
                print(
                    f"[SKIP/RESUME] {model_key} ({dname}) | AMI/NMI/ARI={mf['ami']:.2f}/{mf['nmi']:.2f}/{mf['ari']:.2f} "
                    f"| tok={cached['total_tokens']:,} wall={cached['verif_wall_sec']:.1f}s (hits=0)",
                    flush=True,
                )
                per_ds_summaries[dname] = cached
                continue
        pending_datasets.append(dname)

    if pending_datasets:
        gpu_name, vram_gb = _detect_gpu_info()
        t_ld = time.perf_counter()
        if client_override is not None:
            client = client_override
            eff_model = str(getattr(client, "model_id", getattr(client, "model", model_key)))
            model_source = "override"
            family = "Override LLM"
            resolved_ollama_mode = str(getattr(client, "request_mode", "")) if model_key == "deepseek_r1_8b" else ""
        elif model_key == "llama31_8b":
            if model_id:
                eff_model, model_source = model_id, "explicit"
            else:
                eff_model, model_source = resolve_llama31_model_id(hf_token=hf_token)
            client = LocalHFLLMClient(
                model_id=eff_model,
                ledger=None,
                quantization=quantization,
                max_new_tokens=64,
                temperature=0.0,
                hf_token=hf_token,
            )
            family = "Local Open-Weight LLM (8B HF)"
            resolved_ollama_mode = ""
        else:
            eff_model = model_id or DEFAULT_OLLAMA_DEEPSEEK_MODEL
            model_source = "ollama_local"
            if ollama_mode == "auto":
                resolved_ollama_mode, _ = resolve_ollama_mode_and_sanity(
                    model_id=eff_model,
                    ollama_host=ollama_host,
                    ollama_mode="auto",
                    http_fn=http_fn,
                )
            else:
                resolved_ollama_mode = ollama_mode
            client = OllamaLocalLLMClient(
                model=eff_model,
                ledger=None,
                host=ollama_host,
                request_mode=resolved_ollama_mode,
                enable_thinking=False,
                temperature=0.0,
                max_tokens=128,
                num_ctx=4096,
                http_fn=http_fn,
            )
            family = f"Local Reasoning LLM (Ollama 8B, mode={resolved_ollama_mode})"
        load_sec = round(time.perf_counter() - t_ld, 3)
        precision_tag = str(getattr(client, "precision_tag", "unknown"))
        print(
            f"[LOADED] {model_key} ({eff_model}, source={model_source}, {precision_tag}) "
            f"on {gpu_name} ({vram_gb:.2f} GB) in {load_sec:.2f}s",
            flush=True,
        )

        prompt_builder = make_llm_prompt_builder(
            prompt_style="inclusive_story",
            max_medoids=2,
            max_keywords=0,
            clean_empty_keywords=True,
        )

        for dname in pending_datasets:
            dlow = dname.lower()
            target_blocks = [int(b) for b in DATASET_BLOCKS[dname]]
            ctx = ctx_map[dname] if (ctx_map is not None and dname in ctx_map) else prepare_dataset_context(dname, target_blocks)
            ckpt_path = out_dir / f"ckpt_{model_key}_{dlow}.json"
            npz_path = out_dir / f"labels_{model_key}_{dlow}.npz"

            per_block: Dict[str, Any] = {}
            pred_labels_map = {} if force_rerun else _load_npz_dict(npz_path)
            if ckpt_path.exists() and not force_rerun:
                ckpt_obj = json.loads(ckpt_path.read_text(encoding="utf-8"))
                per_block = dict(ckpt_obj.get("per_block", {}))

            for bid in target_blocks:
                bkey = f"M_{bid:02d}"
                if bkey in per_block and bkey in pred_labels_map:
                    continue

                sd = ctx["ds"][bid]
                emb = ctx["emb"][bid]
                lbl0 = ctx["init_2dse"][bid]

                hits_before = int(getattr(client, "pair_cache_hits", 0))
                think_before = int(getattr(client, "total_thinking_chars", 0))
                _sync_cuda()
                t_b0 = time.perf_counter()
                lbl, shown_mask, st = run_frag_sed(
                    block_id=bid,
                    ds=sd,
                    embeddings=emb,
                    labels_init=lbl0,
                    client=client,
                    strategy_tag=f"ch5_peer_{model_key}",
                    prompt_builder=prompt_builder,
                    **LLM_Q5_OPTIMAL_FRAG_KW,
                )
                _sync_cuda()
                blk_wall = time.perf_counter() - t_b0
                hits_after = int(getattr(client, "pair_cache_hits", 0))
                if hits_after != hits_before or hits_after != 0:
                    raise RuntimeError(f"Expected 0 cache hits during cold run of {model_key} on {dname} {bkey}")
                think_delta = int(getattr(client, "total_thinking_chars", 0)) - think_before

                au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=shown_mask)
                shown_n = int(np.asarray(shown_mask, dtype=bool).sum())
                rec = {
                    "n_posts": int(len(sd)),
                    "ari": round(au["ari"] * 100.0, 2),
                    "nmi": round(au["nmi"] * 100.0, 2),
                    "ami": round(au["ami"] * 100.0, 2),
                    "calls": int(st["total_calls"]),
                    "tokens": int(st["total_tokens"]),
                    "prompt_tokens": int(st["prompt_tokens"]),
                    "completion_tokens": int(st["completion_tokens"]),
                    "parse_errors": int(st["parse_errors"]),
                    "thinking_chars": think_delta,
                    "shown_posts": shown_n,
                    "shown_pct": round(100.0 * shown_n / max(1, len(sd)), 2),
                    "verif_wall_sec": round(blk_wall, 3),
                    "audit": au,
                    **st,
                }
                per_block[bkey] = rec
                pred_labels_map[bkey] = lbl.astype(np.int32)

                _save_npz_atomic(npz_path, pred_labels_map)
                _write_json_atomic(ckpt_path, {"model_key": model_key, "dataset": dname, "per_block": per_block})
                print(
                    f"[{dname} {bkey}] n={len(sd)} AMI/NMI/ARI={rec['ami']:.2f}/{rec['nmi']:.2f}/{rec['ari']:.2f} "
                    f"| calls={rec['calls']} tok={rec['tokens']:,} ({rec['prompt_tokens']}+{rec['completion_tokens']}) "
                    f"err={rec['parse_errors']} wall={rec['verif_wall_sec']:.1f}s",
                    flush=True,
                )

            all_keys = [f"M_{b:02d}" for b in target_blocks]
            ho_keys = [f"M_{b:02d}" for b in target_blocks if b >= 6]
            summary = {
                "exp_id": f"Ch5_peer_{model_key}",
                "model_key": model_key,
                "model_id": eff_model,
                "model_source": model_source,
                "ollama_mode": resolved_ollama_mode or None,
                "family": family,
                "dataset": dname,
                "embed_model": ctx["embed_model"],
                "gpu_name": gpu_name,
                "vram_gb": vram_gb,
                "precision_tag": precision_tag,
                "model_load_sec": load_sec,
                "blocks": target_blocks,
                "config": LLM_Q5_OPTIMAL_FRAG_KW,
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
                "prompt_tokens": sum(int(per_block[k]["prompt_tokens"]) for k in all_keys),
                "completion_tokens": sum(int(per_block[k]["completion_tokens"]) for k in all_keys),
                "total_tokens": sum(int(per_block[k]["tokens"]) for k in all_keys),
                "total_parse_errors": sum(int(per_block[k]["parse_errors"]) for k in all_keys),
                "total_thinking_chars": sum(int(per_block[k]["thinking_chars"]) for k in all_keys),
                "shown_posts": sum(int(per_block[k]["shown_posts"]) for k in all_keys),
                "shown_pct": round(
                    100.0
                    * sum(int(per_block[k]["shown_posts"]) for k in all_keys)
                    / max(1, sum(int(per_block[k]["n_posts"]) for k in all_keys)),
                    2,
                ),
                "pair_cache_hits": 0,
                "verif_wall_sec": round(sum(float(per_block[k]["verif_wall_sec"]) for k in all_keys), 3),
                "per_block": per_block,
            }
            _write_json_atomic(final_paths[dname], summary)
            per_ds_summaries[dname] = summary

    pooled = _collect_pooled_summary(per_ds_summaries)
    sample_ds = next(iter(per_ds_summaries.values()))
    report = {
        "model_key": model_key,
        "model_id": sample_ds["model_id"],
        "model_source": sample_ds.get("model_source", ""),
        "ollama_mode": sample_ds.get("ollama_mode"),
        "family": sample_ds["family"],
        "gpu_name": sample_ds["gpu_name"],
        "precision_tag": sample_ds["precision_tag"],
        "config": LLM_Q5_OPTIMAL_FRAG_KW,
        "pooled": pooled,
        "datasets": {d: {"mean_full": s["mean_full"], "mean_held_out": s["mean_held_out"], "total_calls": s["total_calls"], "total_tokens": s["total_tokens"], "verif_wall_sec": s["verif_wall_sec"]} for d, s in per_ds_summaries.items()},
    }
    _write_json_atomic(out_dir / f"Ch5_peer_{model_key}_summary.json", report)

    en = pooled["event2012_full"] or {}
    fr = pooled["event2018_full"] or {}
    p27 = pooled["pooled27_ho"] or {}
    p37 = pooled["pooled37_full"] or {}
    md_lines = [
        f"# FRAG-SED Peer LLM Cold Summary: `{model_key}` (`{report['model_id']}`)",
        "",
        f"- **Hardware / Precision**: `{report['gpu_name']}` (`{report['precision_tag']}`, source=`{report['model_source']}`, ollama_mode=`{report.get('ollama_mode')}`)",
        f"- **Cache Hits Verified**: `{pooled['pair_cache_hits']}` | **Parse Errors**: `{pooled['parse_errors']}` | **Thinking Chars**: `{pooled['thinking_chars']}`",
        "",
        "| Model | `Event2012` Full-21 | `Event2018` Full-16 | `Pooled-27` HO | `Pooled-37` Avg | Calls | Tokens (`EN / FR / Total`) | Exposure | Verif Cold (`37` / `3L`) | E2E T4-Ref (`37` / `3L`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| `FragSED × {model_key}` | {en.get('ami', 0):.2f}/{en.get('nmi', 0):.2f}/{en.get('ari', 0):.2f} | "
        f"{fr.get('ami', 0):.2f}/{fr.get('nmi', 0):.2f}/{fr.get('ari', 0):.2f} | "
        f"{p27.get('ami', 0):.2f}/{p27.get('nmi', 0):.2f}/{p27.get('ari', 0):.2f} | "
        f"{p37.get('ami', 0):.2f}/{p37.get('nmi', 0):.2f}/{p37.get('ari', 0):.2f} | "
        f"{pooled['calls_full37']:,} | {pooled['tokens_en']:,} / {pooled['tokens_fr']:,} / {pooled['tokens_full37']:,} | "
        f"{pooled['shown_pct']:.2f}% | {pooled['verif_wall_sec_full37']:.2f}s / {pooled['largest3_verif_sec']:.2f}s | "
        f"{pooled['e2e_t4_ref_full37_sec']:.2f}s / {pooled['e2e_t4_ref_largest3_sec']:.2f}s |",
        "",
    ]
    (out_dir / f"Ch5_peer_{model_key}_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    return report


def _run_reranker_single_thr(
    model_key: str,
    model_id: str,
    scorer: Any,
    instruction: str,
    batch_size: int,
    max_length: int,
    match_threshold: float,
    stage_tag: str,
    out_dir: Path,
    datasets: Sequence[str],
    ctx_cache: Dict[str, Dict[str, Any]],
    *,
    gpu_name: str,
    vram_gb: float,
    load_sec: float,
    pair_cache_map: Optional[Dict[str, PairScoreCache]] = None,
    write_only_cache_map: Optional[Dict[str, PairScoreCache]] = None,
    require_cold: bool = True,
    force_rerun: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Execute one Full-37 reranker run (cold or warm) at a fixed threshold with block resume."""
    out_map: Dict[str, Dict[str, Any]] = {}
    precision_tag = str(getattr(scorer, "precision_tag", "unknown"))
    if model_key == "bge_reranker_v2_m3":
        family = "Cross-Encoder (568M XLM-R)"
    elif model_key == "qwen3_reranker_8b":
        family = "Cross-Encoder (8B Qwen3)"
    else:
        family = "Cross-Encoder (0.5B Qwen2)"

    for dname in datasets:
        dlow = dname.lower()
        target_blocks = [int(b) for b in DATASET_BLOCKS[dname]]
        final_p = out_dir / f"Ch5_peer_{model_key}_{stage_tag}_{dlow}.json"
        if final_p.exists() and not force_rerun:
            cached = json.loads(final_p.read_text(encoding="utf-8"))
            hits_val = int(cached.get("pair_cache_hits", -1))
            if list(cached.get("blocks", [])) == target_blocks and (not require_cold or hits_val == 0):
                mf = cached["mean_full"]
                print(
                    f"[SKIP/RESUME] {model_key} {stage_tag} ({dname}) | "
                    f"AMI/NMI/ARI={mf['ami']:.2f}/{mf['nmi']:.2f}/{mf['ari']:.2f} (hits={hits_val})",
                    flush=True,
                )
                out_map[dname] = cached
                continue

        ctx = ctx_cache[dname]
        ckpt_p = out_dir / f"ckpt_{model_key}_{stage_tag}_{dlow}.json"
        npz_p = out_dir / f"labels_{model_key}_{stage_tag}_{dlow}.npz"
        per_block: Dict[str, Any] = {}
        pred_labels_map = {} if force_rerun else _load_npz_dict(npz_p)
        if ckpt_p.exists() and not force_rerun:
            per_block = dict(json.loads(ckpt_p.read_text(encoding="utf-8")).get("per_block", {}))

        pc = pair_cache_map[dname] if pair_cache_map is not None else None
        woc = write_only_cache_map[dname] if write_only_cache_map is not None else None
        client = Qwen3RerankerClient(
            scorer=scorer,
            ledger=None,
            pair_cache=pc,
            write_only_cache=woc,
            model_id=model_id,
            instruction=instruction,
            match_threshold=float(match_threshold),
            max_length=max_length,
            batch_size=batch_size,
        )

        for bid in target_blocks:
            bkey = f"M_{bid:02d}"
            if bkey in per_block and bkey in pred_labels_map:
                continue

            sd = ctx["ds"][bid]
            emb = ctx["emb"][bid]
            lbl0 = ctx["init_2dse"][bid]

            hits_before = int(client.pair_cache_hits)
            _sync_cuda()
            t_b0 = time.perf_counter()
            lbl, shown_mask, st = run_frag_sed(
                block_id=bid,
                ds=sd,
                embeddings=emb,
                labels_init=lbl0,
                client=client,
                strategy_tag=f"ch5_peer_{model_key}_{stage_tag}",
                prompt_builder=None,
                **RERANKER_E5_FRAG_KW,
            )
            _sync_cuda()
            blk_wall = time.perf_counter() - t_b0
            if require_cold and (int(client.pair_cache_hits) != hits_before or int(client.pair_cache_hits) != 0):
                raise RuntimeError(f"Expected 0 pair_cache_hits during cold run {model_key} {stage_tag} {bkey}")

            au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=shown_mask)
            shown_n = int(np.asarray(shown_mask, dtype=bool).sum())
            rec = {
                "n_posts": int(len(sd)),
                "ari": round(au["ari"] * 100.0, 2),
                "nmi": round(au["nmi"] * 100.0, 2),
                "ami": round(au["ami"] * 100.0, 2),
                "calls": int(st["total_calls"]),
                "tokens": int(st["total_tokens"]),
                "parse_errors": int(st["parse_errors"]),
                "shown_posts": shown_n,
                "shown_pct": round(100.0 * shown_n / max(1, len(sd)), 2),
                "verif_wall_sec": round(blk_wall, 3),
                "audit": au,
                **st,
            }
            per_block[bkey] = rec
            pred_labels_map[bkey] = lbl.astype(np.int32)
            _save_npz_atomic(npz_p, pred_labels_map)
            _write_json_atomic(ckpt_p, {"stage": stage_tag, "dataset": dname, "per_block": per_block})

        all_keys = [f"M_{b:02d}" for b in target_blocks]
        ho_keys = [f"M_{b:02d}" for b in target_blocks if b >= 6]
        summary = {
            "exp_id": f"Ch5_peer_{model_key}_{stage_tag}",
            "model_key": model_key,
            "model_id": model_id,
            "family": family,
            "dataset": dname,
            "match_threshold": float(match_threshold),
            "embed_model": ctx["embed_model"],
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "precision_tag": precision_tag,
            "model_load_sec": load_sec,
            "blocks": target_blocks,
            "config": RERANKER_E5_FRAG_KW,
            "mean_full": aggregate_per_block(per_block, all_keys),
            "mean_held_out": aggregate_per_block(per_block, ho_keys) if ho_keys else {},
            "weighted_full": weighted_block_average(per_block, all_keys),
            "weighted_held_out": weighted_block_average(per_block, ho_keys) if ho_keys else {},
            "total_calls": sum(int(per_block[k]["calls"]) for k in all_keys),
            "total_tokens": sum(int(per_block[k]["tokens"]) for k in all_keys),
            "total_parse_errors": sum(int(per_block[k]["parse_errors"]) for k in all_keys),
            "shown_posts": sum(int(per_block[k]["shown_posts"]) for k in all_keys),
            "shown_pct": round(
                100.0
                * sum(int(per_block[k]["shown_posts"]) for k in all_keys)
                / max(1, sum(int(per_block[k]["n_posts"]) for k in all_keys)),
                2,
            ),
            "pair_cache_hits": int(client.pair_cache_hits),
            "truncated_pairs": int(client.truncated_pairs),
            "verif_wall_sec": round(sum(float(per_block[k]["verif_wall_sec"]) for k in all_keys), 3),
            "per_block": per_block,
        }
        _write_json_atomic(final_p, summary)
        mf = summary["mean_full"]
        print(
            f"[DONE] {model_key} {stage_tag} ({dname}, thr={match_threshold:.2f}) | "
            f"AMI/NMI/ARI={mf['ami']:.2f}/{mf['nmi']:.2f}/{mf['ari']:.2f} | "
            f"calls={summary['total_calls']} tok={summary['total_tokens']:,} "
            f"wall={summary['verif_wall_sec']:.1f}s (hits={summary['pair_cache_hits']})",
            flush=True,
        )
        out_map[dname] = summary
    return out_map


def run_reranker_peer_suite(
    model_key: str,
    out_dir: Path,
    datasets: Sequence[str],
    *,
    model_id: Optional[str] = None,
    quantization: str = "auto",
    batch_size: Optional[int] = None,
    force_rerun: bool = False,
    ctx_map: Optional[Dict[str, Dict[str, Any]]] = None,
    scorer_override: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run reranker Full-37 (`thr=0.50`, `thr=0.05`) + leak-free `Dev-10` sweep + Dev-opt Full-37."""
    if model_key not in RERANKER_MODEL_KEYS:
        raise ValueError(f"Expected reranker model key in {RERANKER_MODEL_KEYS}, got {model_key!r}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name, vram_gb = _detect_gpu_info()

    if model_key == "bge_reranker_v2_m3":
        eff_model = model_id or DEFAULT_BGE_RERANKER_MODEL
        t_ld = time.perf_counter()
        scorer = scorer_override or BgeRerankerScorer(model_id=eff_model, clean_inputs=True)
        load_sec = round(time.perf_counter() - t_ld, 3)
        eff_bs = int(batch_size or 32)
        eff_len = 1024
        instr = ""
    elif model_key == "mxbai_rerank_base_v2":
        eff_model = model_id or DEFAULT_MXBAI_RERANKER_MODEL
        t_ld = time.perf_counter()
        scorer = scorer_override or MxbaiRerankV2Scorer(model_id=eff_model, clean_inputs=True)
        load_sec = round(time.perf_counter() - t_ld, 3)
        eff_bs = int(batch_size or 16)
        eff_len = 2048
        instr = EVENT_INSTRUCT
    else:  # qwen3_reranker_8b
        eff_model = model_id or DEFAULT_RERANKER_8B_MODEL
        t_ld = time.perf_counter()
        scorer = scorer_override or Qwen3RerankerScorer(model_id=eff_model, quantization=quantization)
        load_sec = round(time.perf_counter() - t_ld, 3)
        eff_bs = int(batch_size or getattr(scorer, "default_batch_size", 4))
        eff_len = 2048
        instr = EVENT_INSTRUCT

    precision_tag = str(getattr(scorer, "precision_tag", "unknown"))
    print(
        f"[LOADED] {model_key} ({eff_model}, {precision_tag}, bs={eff_bs}) on {gpu_name} ({vram_gb:.2f} GB) in {load_sec:.2f}s",
        flush=True,
    )

    ctx_cache: Dict[str, Dict[str, Any]] = {}
    for dname in datasets:
        target_blocks = [int(b) for b in DATASET_BLOCKS[dname]]
        ctx_cache[dname] = (
            ctx_map[dname] if (ctx_map is not None and dname in ctx_map) else prepare_dataset_context(dname, target_blocks)
        )

    is_8b = model_key == "qwen3_reranker_8b"
    pair_caches = {
        dname: PairScoreCache(
            out_dir / (f"pair_cache_{model_key}_{precision_tag}_{dname.lower()}.jsonl" if is_8b else f"pair_cache_{model_key}_{dname.lower()}.jsonl")
        )
        for dname in datasets
    }

    if is_8b:
        # Stage 1: Genuine zero-cache cold E5 run (thr=0.05) populating precision-scoped PairScoreCache
        runs_005 = _run_reranker_single_thr(
            model_key, eff_model, scorer, instr, eff_bs, eff_len, 0.05, "thr0p05",
            out_dir, datasets, ctx_cache, gpu_name=gpu_name, vram_gb=vram_gb, load_sec=load_sec,
            pair_cache_map=None, write_only_cache_map=pair_caches, require_cold=True, force_rerun=force_rerun,
        )
        src_005 = "cold_thr0p05"
        # Stage 2: Standard thr=0.50 reusing populated PairScoreCache to avoid redundant 8B passes
        runs_050 = _run_reranker_single_thr(
            model_key, eff_model, scorer, instr, eff_bs, eff_len, 0.50, "thr0p50",
            out_dir, datasets, ctx_cache, gpu_name=gpu_name, vram_gb=vram_gb, load_sec=load_sec,
            pair_cache_map=pair_caches, write_only_cache_map=None, require_cold=False, force_rerun=force_rerun,
        )
        src_050 = "warm_thr0p50"
    else:
        runs_050 = _run_reranker_single_thr(
            model_key, eff_model, scorer, instr, eff_bs, eff_len, 0.50, "thr0p50",
            out_dir, datasets, ctx_cache, gpu_name=gpu_name, vram_gb=vram_gb, load_sec=load_sec,
            require_cold=True, force_rerun=force_rerun,
        )
        src_050 = "cold_thr0p50"
        runs_005 = _run_reranker_single_thr(
            model_key, eff_model, scorer, instr, eff_bs, eff_len, 0.05, "thr0p05",
            out_dir, datasets, ctx_cache, gpu_name=gpu_name, vram_gb=vram_gb, load_sec=load_sec,
            require_cold=True, force_rerun=force_rerun,
        )
        src_005 = "cold_thr0p05"

    # Stage 3: Leak-free Dev-10 threshold calibration using persistent threshold-independent PairScoreCache
    sweep_p = out_dir / f"Ch5_peer_{model_key}_dev10_sweep.json"
    if sweep_p.exists() and not force_rerun:
        dev_sweep = json.loads(sweep_p.read_text(encoding="utf-8"))
    else:
        curve: List[Dict[str, Any]] = []
        best_thr: Optional[float] = None
        best_score = -float("inf")

        for thr in RERANKER_DEV_THRESHOLDS:
            dev_recs: List[Dict[str, Any]] = []
            tot_calls = 0
            tot_toks = 0
            for dname in datasets:
                ctx = ctx_cache[dname]
                dev_blocks = [int(b) for b in DATASET_BLOCKS[dname] if int(b) <= 5]
                client = Qwen3RerankerClient(
                    scorer=scorer,
                    ledger=None,
                    pair_cache=pair_caches[dname],
                    model_id=eff_model,
                    instruction=instr,
                    match_threshold=float(thr),
                    max_length=eff_len,
                    batch_size=eff_bs,
                )
                for bid in dev_blocks:
                    sd = ctx["ds"][bid]
                    lbl, shown_mask, st = run_frag_sed(
                        block_id=bid,
                        ds=sd,
                        embeddings=ctx["emb"][bid],
                        labels_init=ctx["init_2dse"][bid],
                        client=client,
                        strategy_tag=f"ch5_dev10_{model_key}_{_thr_tag(thr)}",
                        prompt_builder=None,
                        **RERANKER_E5_FRAG_KW,
                    )
                    au = full_partition_audit(sd.labels, lbl, y_before=ctx["init_2dse"][bid], queried_mask=shown_mask)
                    tot_calls += int(st["total_calls"])
                    tot_toks += int(st["total_tokens"])
                    dev_recs.append({"audit": au})

            dev_metrics = _pool_records(dev_recs)
            dev_score = round(score_dev_metrics(dev_metrics, dev_objective="ami_nmi_ari"), 4)
            entry = {
                "threshold": float(thr),
                "dev_score": dev_score,
                "n_dev_blocks": len(dev_recs),
                "calls": tot_calls,
                "tokens": tot_toks,
                "metrics": dev_metrics,
            }
            curve.append(entry)
            print(
                f"[DEV-10 {model_key}] thr={thr:.2f} | Dev3={dev_score:.3f} "
                f"(AMI/NMI/ARI={dev_metrics['ami']:.2f}/{dev_metrics['nmi']:.2f}/{dev_metrics['ari']:.2f})",
                flush=True,
            )
            if dev_score > best_score + 1e-12 or (abs(dev_score - best_score) <= 1e-12 and (best_thr is None or thr < best_thr)):
                best_score = dev_score
                best_thr = float(thr)

        assert best_thr is not None
        dev_sweep = {
            "model_key": model_key,
            "model_id": eff_model,
            "objective": "ami_nmi_ari",
            "best_threshold": float(best_thr),
            "best_dev_score": float(best_score),
            "curve": curve,
        }
        _write_json_atomic(sweep_p, dev_sweep)

    best_thr = float(dev_sweep["best_threshold"])
    if abs(best_thr - 0.50) <= 1e-9:
        dev_opt_source = src_050
        runs_devopt = runs_050
    elif abs(best_thr - 0.05) <= 1e-9:
        dev_opt_source = src_005
        runs_devopt = runs_005
    elif is_8b:
        dev_opt_source = "warm_devopt"
        runs_devopt = _run_reranker_single_thr(
            model_key, eff_model, scorer, instr, eff_bs, eff_len, best_thr, "devopt",
            out_dir, datasets, ctx_cache, gpu_name=gpu_name, vram_gb=vram_gb, load_sec=load_sec,
            pair_cache_map=pair_caches, require_cold=False, force_rerun=force_rerun,
        )
    else:
        dev_opt_source = "cold_devopt"
        runs_devopt = _run_reranker_single_thr(
            model_key, eff_model, scorer, instr, eff_bs, eff_len, best_thr, "devopt",
            out_dir, datasets, ctx_cache, gpu_name=gpu_name, vram_gb=vram_gb, load_sec=load_sec,
            require_cold=True, force_rerun=force_rerun,
        )

    variants = {
        "thr_0p50": {"threshold": 0.50, "source": src_050, "pooled": _collect_pooled_summary(runs_050)},
        "thr_0p05": {"threshold": 0.05, "source": src_005, "pooled": _collect_pooled_summary(runs_005)},
        "dev_optimal": {"threshold": best_thr, "source": dev_opt_source, "pooled": _collect_pooled_summary(runs_devopt)},
    }
    report = {
        "model_key": model_key,
        "model_id": eff_model,
        "family": next(iter(runs_050.values()))["family"],
        "gpu_name": gpu_name,
        "precision_tag": precision_tag,
        "structural_config": RERANKER_E5_FRAG_KW,
        "dev10_sweep": dev_sweep,
        "variants": variants,
    }
    _write_json_atomic(out_dir / f"Ch5_peer_{model_key}_summary.json", report)

    md_lines = [
        f"# FRAG-SED Peer Reranker Cold + Dev-10 Summary: `{model_key}` (`{eff_model}`)",
        "",
        f"- **Hardware / Precision**: `{gpu_name}` (`{precision_tag}`)",
        f"- **Dev-10 Selected Threshold**: **`{best_thr:.2f}`** (`Dev Score = {dev_sweep['best_dev_score']:.3f}`, source=`{dev_opt_source}`)",
        "",
        "| Setting | `thr` | `Event2012` Full-21 | `Event2018` Full-16 | `Pooled-27` HO | `Pooled-37` Avg | Calls | Tokens (`EN / FR / Total`) | Exposure | Verif Cold (`37` / `3L`) | E2E T4-Ref (`37` / `3L`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, v in (
        ("Default (`thr=0.50`)", variants["thr_0p50"]),
        ("Inherited E5 (`thr=0.05`)", variants["thr_0p05"]),
        (f"Dev-10 Optimal (`thr={best_thr:.2f}`)", variants["dev_optimal"]),
    ):
        p = v["pooled"]
        en = p["event2012_full"] or {}
        fr = p["event2018_full"] or {}
        p27 = p["pooled27_ho"] or {}
        p37 = p["pooled37_full"] or {}
        md_lines.append(
            f"| {label} | {v['threshold']:.2f} | {en.get('ami', 0):.2f}/{en.get('nmi', 0):.2f}/{en.get('ari', 0):.2f} | "
            f"{fr.get('ami', 0):.2f}/{fr.get('nmi', 0):.2f}/{fr.get('ari', 0):.2f} | "
            f"{p27.get('ami', 0):.2f}/{p27.get('nmi', 0):.2f}/{p27.get('ari', 0):.2f} | "
            f"{p37.get('ami', 0):.2f}/{p37.get('nmi', 0):.2f}/{p37.get('ari', 0):.2f} | "
            f"{p['calls_full37']:,} | {p['tokens_en']:,} / {p['tokens_fr']:,} / {p['tokens_full37']:,} | "
            f"{p['shown_pct']:.2f}% | {p['verif_wall_sec_full37']:.2f}s / {p['largest3_verif_sec']:.2f}s | "
            f"{p['e2e_t4_ref_full37_sec']:.2f}s / {p['e2e_t4_ref_largest3_sec']:.2f}s |"
        )
    md_lines.extend(
        [
            "",
            "## Dev-10 Threshold Curve (Leak-Free `M_01..M_05`)",
            "",
            "| `thr` | `Dev-10` 3-Met | `Dev-10` (`AMI / NMI / ARI`) | Calls | Tokens |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in dev_sweep["curve"]:
        m = row["metrics"]
        md_lines.append(
            f"| {row['threshold']:.2f} | {row['dev_score']:.3f} | {m['ami']:.2f} / {m['nmi']:.2f} / {m['ari']:.2f} | {row['calls']:,} | {row['tokens']:,} |"
        )
    md_lines.append("")
    (out_dir / f"Ch5_peer_{model_key}_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run peer-scale Colab local GPU / Ollama FRAG-SED baselines.")
    parser.add_argument("--model", type=str, required=True, choices=MODEL_CHOICES)
    parser.add_argument("--datasets", type=str, default="Event2018,Event2012")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "docs" / "results" / "ch5_supplements" / "peer_models"),
    )
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--quantization", type=str, default="auto")
    parser.add_argument("--ollama-host", type=str, default="http://127.0.0.1:11434")
    parser.add_argument(
        "--ollama-mode",
        type=str,
        default="auto",
        choices=("auto",) + OLLAMA_REQUEST_MODES,
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    out_dir = Path(args.out_dir)

    if args.dry_run:
        cfg = LLM_Q5_OPTIMAL_FRAG_KW if args.model in LLM_MODEL_KEYS else RERANKER_E5_FRAG_KW
        print(
            f"=== Dry-Run Peer Model Benchmark (model={args.model}, datasets={datasets}, "
            f"out_dir={out_dir}, quantization={args.quantization}) ==="
        )
        print("  config:", json.dumps(cfg, ensure_ascii=False))
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.model in LLM_MODEL_KEYS:
        run_llm_peer_cold(
            args.model,
            out_dir,
            datasets,
            model_id=args.model_id,
            quantization=args.quantization,
            ollama_host=args.ollama_host,
            ollama_mode=args.ollama_mode,
            force_rerun=args.force_rerun,
        )
    else:
        run_reranker_peer_suite(
            args.model,
            out_dir,
            datasets,
            model_id=args.model_id,
            quantization=args.quantization,
            batch_size=args.batch_size,
            force_rerun=args.force_rerun,
        )


if __name__ == "__main__":
    main()
