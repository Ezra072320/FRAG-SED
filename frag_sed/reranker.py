"""Qwen3-Reranker decision adapter, pair-level probability cache, and anonymizer bridge.

Provides a drop-in duck-typed replacement for `BudgetedLLMClient` backed by
`Qwen/Qwen3-Reranker-0.6B` (single-forward-pass `yes/no` logit probabilities,
`completion_tokens = 0`) with exact additive input-token accounting and a
threshold-independent pair-level JSONL probability cache for fast ablations.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from frag_sed.anonymizer import (
    AnonymizationAuditStore,
    QueryItem,
    make_anonymized_prompt_fn,
)
from frag_sed.data import SocialDataset
from frag_sed.ledger import TokenLedger, canonical_request_hash
from frag_sed.summary import ClusterSummary

DEFAULT_RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
DEFAULT_RERANKER_8B_MODEL = "Qwen/Qwen3-Reranker-8B"
RERANKER_QUANTIZATION_MODES = ("none", "auto", "bf16", "4bit", "fp16", "fp32")

PREFIX_TEXT = (
    "<|im_start|>system\n"
    'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n"
    "<|im_start|>user\n"
)
SUFFIX_TEXT = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

EVENT_INSTRUCT = (
    "Judge whether the Document (Candidate Fragment) describes the EXACT SAME specific real-world event "
    "(same specific incident, match, announcement, disaster, or developing story) as the Query (Anchor Fragment). "
    "Answer yes ONLY if they refer to the exact same specific event; answer no if they merely share a broad topic, "
    "generic hashtag, or the same public figure on separate occasions."
)

MINIMAL_INSTRUCT = "Judge whether the Document and the Query describe the same event."

_CAND_SECTION = re.compile(r"\n\nCandidate Fragments\s*\(IDs\s*\[([0-9,\s]+)\]\):\n")


def _clean_multiline(raw: str) -> str:
    return re.sub(r"[ \t]*\n+[ \t]*", " ", raw).strip()


def format_rerank_pair(
    anchor_txt: str,
    cand_txt: str,
    instruction: str = EVENT_INSTRUCT,
) -> str:
    """Format an (anchor, candidate) pair using Qwen3-Reranker's official prompt schema."""
    return f"<Instruct>: {instruction}\n<Query>: {anchor_txt}\n<Document>: {cand_txt}"


def parse_frag_prompt(user_msg: str) -> Tuple[str, List[Tuple[int, str]]]:
    """Extract compact anchor & candidate fragment texts from `build_frag_select_prompt` output.

    Supports all summary ablation shapes (default 2 medoids + 5 keywords, 0 keywords,
    0 medoids / keywords-only, 1 or 3 medoids, and anonymized placeholders).
    """
    norm = user_msg.replace("\r\n", "\n").replace("\r", " ")
    m_sec = _CAND_SECTION.search(norm)
    if not m_sec:
        raise ValueError(f"Candidate Fragments section not found in user_msg: {norm[:200]!r}")

    anchor_txt = _clean_multiline(norm[: m_sec.start()])
    expected_ids = [int(x.strip()) for x in m_sec.group(1).split(",") if x.strip()]
    if not expected_ids:
        raise ValueError(f"Empty expected candidate IDs in user_msg: {norm[:200]!r}")

    tail_marker = "\n\nSelect ONLY candidate IDs describing the EXACT SAME"
    tail_idx = norm.find(tail_marker, m_sec.end())
    cands_section = norm[m_sec.end() : (tail_idx if tail_idx != -1 else len(norm))]

    starts: List[Tuple[int, int]] = []
    cursor = 0
    for cid in expected_ids:
        pat = re.compile(rf"(?:\A|\n\n+)(Candidate \[{cid}\] \(size=\d+, keywords:)")
        m_c = pat.search(cands_section, cursor)
        if not m_c:
            raise ValueError(
                f"Candidate [{cid}] header not found after offset {cursor} in cands_section: {cands_section[:240]!r}"
            )
        starts.append((cid, m_c.start(1)))
        cursor = m_c.end(1)

    cands: List[Tuple[int, str]] = []
    for i, (cid, s_pos) in enumerate(starts):
        e_pos = starts[i + 1][1] if i + 1 < len(starts) else len(cands_section)
        c_txt = _clean_multiline(cands_section[s_pos:e_pos])
        cands.append((cid, c_txt))

    if len(cands) != len(expected_ids):
        raise ValueError(f"Parsed {len(cands)} candidates != expected {len(expected_ids)}")
    return anchor_txt, cands


class PairScoreCache:
    """Thread-safe, threshold-independent JSONL cache for individual `(anchor, cand)` reranker scores.

    Stores `(prob, tokens, truncated)` keyed by `(model_id, instruction, max_length, anchor_txt, cand_txt)`.
    Because `match_threshold` is NOT part of the key, sweeps across thresholds, budgets,
    split ratios, pack sizes, and overlapping gating parameters reuse exact probabilities
    while preserving 100% additive input-token accounting.
    """

    def __init__(self, cache_path: Optional[Path | str] = None) -> None:
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._lock = threading.Lock()
        self._store: Dict[str, Tuple[float, int, bool]] = {}
        self.hits = 0
        self.misses = 0

        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._load()

    @staticmethod
    def make_key(
        model_id: str,
        instruction: str,
        max_length: int,
        anchor_txt: str,
        cand_txt: str,
    ) -> str:
        return canonical_request_hash(
            {
                "engine": "qwen3_reranker_pair_v1",
                "model_id": model_id,
                "instruction": instruction,
                "max_length": int(max_length),
                "anchor": anchor_txt,
                "candidate": cand_txt,
            }
        )

    def _load(self) -> None:
        if self.cache_path is None or not self.cache_path.exists():
            return
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    k = obj["k"]
                    self._store[k] = (float(obj["p"]), int(obj["t"]), bool(obj["tr"]))
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue

    def get(self, key: str) -> Optional[Tuple[float, int, bool]]:
        with self._lock:
            val = self._store.get(key)
            if val is not None:
                self.hits += 1
            else:
                self.misses += 1
            return val

    def put_many(self, items: Sequence[Tuple[str, float, int, bool]]) -> None:
        if not items:
            return
        lines: List[str] = []
        with self._lock:
            for key, prob, toks, trunc in items:
                val = (float(prob), int(toks), bool(trunc))
                self._store[key] = val
                lines.append(
                    json.dumps(
                        {"k": key, "p": round(val[0], 7), "t": val[1], "tr": val[2]},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            if self.cache_path is not None and lines:
                with self.cache_path.open("a", encoding="utf-8") as f:
                    f.writelines(lines)

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


class Qwen3RerankerScorer:
    """Lazy-import HuggingFace scorer for `Qwen/Qwen3-Reranker-*` yes/no logit probabilities."""

    def __init__(
        self,
        model_id: str = DEFAULT_RERANKER_MODEL,
        device: Optional[str] = None,
        dtype: Optional[Any] = None,
        quantization: str = "none",
        backend: Optional[Any] = None,
    ) -> None:
        if quantization not in RERANKER_QUANTIZATION_MODES:
            raise ValueError(
                f"Unsupported quantization={quantization!r}; expected one of {RERANKER_QUANTIZATION_MODES}"
            )
        self.model_id = model_id
        self.requested_quantization = quantization
        self._backend = backend

        if backend is not None:
            self.device = device or "mock"
            self.vram_gb = 0.0
            self.gpu_name = "mock"
            self.precision_tag = str(getattr(backend, "precision_tag", "mock"))
            self.default_batch_size = int(getattr(backend, "default_batch_size", 4))
            self.tokenizer = None
            self.model = None
            self.token_false_id = 0
            self.token_true_id = 1
            self.prefix_tokens = []
            self.suffix_tokens = []
            return

        import gc
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if quantization == "none":
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.dtype = dtype if dtype is not None else (torch.float16 if str(self.device).startswith("cuda") else torch.float32)
            self.gpu_name = (
                str(torch.cuda.get_device_name(torch.cuda.current_device()))
                if str(self.device).startswith("cuda") and torch.cuda.is_available()
                else "cpu"
            )
            self.vram_gb = (
                round(float(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory) / 1e9, 2)
                if str(self.device).startswith("cuda") and torch.cuda.is_available()
                else 0.0
            )
            try:
                self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=self.dtype).to(self.device).eval()
            except TypeError:
                self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=self.dtype).to(self.device).eval()
            self.precision_tag = "fp16" if self.dtype == torch.float16 else ("bf16" if self.dtype == torch.bfloat16 else "fp32")
            self.default_batch_size = 16
        else:
            from frag_sed.local_verifiers import _resolve_device_and_precision

            eff_dev, dev_idx, gpu_name, vram_gb, eff_quant, bf16_ok = _resolve_device_and_precision(
                torch, device, quantization
            )
            self.device = eff_dev
            self.gpu_name = gpu_name
            self.vram_gb = vram_gb
            load_kwargs: Dict[str, Any] = {"low_cpu_mem_usage": True}
            if eff_quant == "4bit":
                from transformers import BitsAndBytesConfig

                compute_dtype = torch.bfloat16 if bf16_ok else torch.float16
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                load_kwargs["device_map"] = {"": dev_idx}
                load_kwargs["attn_implementation"] = "sdpa"
                load_kwargs["dtype"] = compute_dtype
                self.precision_tag = "nf4_bf16" if compute_dtype == torch.bfloat16 else "nf4_fp16"
                self.default_batch_size = 4
            else:
                if eff_quant == "bf16":
                    dtype_val = torch.bfloat16
                    self.default_batch_size = 16 if vram_gb >= 38.0 else 8
                elif eff_quant == "fp16":
                    dtype_val = torch.float16
                    self.default_batch_size = 8 if str(eff_dev).startswith("cuda") else 4
                else:
                    dtype_val = torch.float32
                    self.default_batch_size = 4
                load_kwargs["dtype"] = dtype_val
                if str(eff_dev).startswith("cuda"):
                    load_kwargs["device_map"] = {"": dev_idx}
                    load_kwargs["attn_implementation"] = "sdpa"
                self.precision_tag = eff_quant

            try:
                self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
            except TypeError:
                load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
                self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

            if eff_quant != "4bit" and not str(eff_dev).startswith("cuda"):
                self.model = self.model.to(eff_dev)
            self.model.eval()
            gc.collect()
            if str(eff_dev).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        assert isinstance(self.token_false_id, int) and self.token_false_id >= 0, f"Invalid 'no' id: {self.token_false_id}"
        assert isinstance(self.token_true_id, int) and self.token_true_id >= 0, f"Invalid 'yes' id: {self.token_true_id}"

        self.prefix_tokens: List[int] = self.tokenizer.encode(PREFIX_TEXT, add_special_tokens=False)
        self.suffix_tokens: List[int] = self.tokenizer.encode(SUFFIX_TEXT, add_special_tokens=False)

    def _score_wrapped_batch(self, wrapped_ids: List[List[int]], target_dev: Any) -> List[float]:
        import torch

        inputs = self.tokenizer.pad({"input_ids": wrapped_ids}, padding=True, return_tensors="pt")
        inputs = {k: v.to(target_dev) for k, v in inputs.items()}
        logits = self.model(**inputs).logits[:, -1, :]
        false_v = logits[:, self.token_false_id].float()
        true_v = logits[:, self.token_true_id].float()
        probs = torch.nn.functional.log_softmax(torch.stack([false_v, true_v], dim=1), dim=1)[:, 1].exp()
        return [float(x) for x in probs.cpu().tolist()]

    def score_pairs_detailed(
        self,
        pairs: Sequence[Tuple[str, str]],
        instruction: str = EVENT_INSTRUCT,
        max_length: int = 2048,
        batch_size: Optional[int] = None,
    ) -> List[Tuple[float, int, bool]]:
        """Score pairs and return per-pair `(prob_yes, unpadded_input_tokens, was_truncated)`."""
        if not pairs:
            return []

        if self._backend is not None:
            return [
                (float(p), int(toks), bool(tr))
                for p, toks, tr in self._backend.score_pairs(
                    list(pairs), instruction=instruction, max_length=int(max_length)
                )
            ]

        import torch

        eff_bs = max(1, int(batch_size if batch_size is not None else self.default_batch_size))
        max_body_len = max(64, int(max_length) - len(self.prefix_tokens) - len(self.suffix_tokens))
        target_dev = next(self.model.parameters()).device
        results: List[Tuple[float, int, bool]] = []

        with torch.inference_mode():
            for start in range(0, len(pairs), eff_bs):
                chunk = pairs[start : start + eff_bs]
                texts = [format_rerank_pair(a, c, instruction=instruction) for a, c in chunk]
                raw_ids = self.tokenizer(texts, padding=False, truncation=False, return_attention_mask=False)["input_ids"]

                wrapped_ids: List[List[int]] = []
                pair_toks: List[int] = []
                pair_truncs: List[bool] = []
                for ids in raw_ids:
                    trunc = len(ids) > max_body_len
                    if trunc:
                        ids = ids[:max_body_len]
                    full_ids = self.prefix_tokens + ids + self.suffix_tokens
                    wrapped_ids.append(full_ids)
                    pair_toks.append(len(full_ids))
                    pair_truncs.append(trunc)

                try:
                    batch_probs = self._score_wrapped_batch(wrapped_ids, target_dev)
                except torch.OutOfMemoryError:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    batch_probs = []
                    for single_ids in wrapped_ids:
                        batch_probs.extend(self._score_wrapped_batch([single_ids], target_dev))

                for p, tok_len, tr in zip(batch_probs, pair_toks, pair_truncs):
                    results.append((float(p), int(tok_len), bool(tr)))

        return results


class Qwen3RerankerClient:
    """Adapter exposing `BudgetedLLMClient.call_json(...)` backed by a pair scorer & pair cache."""

    def __init__(
        self,
        scorer: Any,
        ledger: Optional[TokenLedger] = None,
        pair_cache: Optional[PairScoreCache] = None,
        write_only_cache: Optional[PairScoreCache] = None,
        model_id: str = DEFAULT_RERANKER_MODEL,
        instruction: str = EVENT_INSTRUCT,
        match_threshold: float = 0.50,
        split_threshold: Optional[float] = None,
        max_length: int = 2048,
        batch_size: int = 16,
    ) -> None:
        self.scorer = scorer
        self.model = f"{model_id}::yesno_logit"
        self.model_id = model_id
        self.ledger = ledger
        self.pair_cache = pair_cache
        self.write_only_cache = write_only_cache
        self.instruction = instruction
        self.match_threshold = float(match_threshold)
        self.split_threshold: Optional[float] = float(split_threshold) if split_threshold is not None else None
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self.truncated_calls = 0
        self.truncated_pairs = 0
        self.prob_samples: List[float] = []
        self.pair_cache_hits = 0
        self.pair_cache_misses = 0

    def _effective_instruction(self, sys_msg: str) -> str:
        """Preserve default instruction verbatim; append anonymization note when present in sys_msg."""
        marker = "\nNote:"
        idx = sys_msg.find(marker)
        if idx == -1:
            return self.instruction
        note_text = sys_msg[idx + 1 :].strip()
        return f"{self.instruction} {note_text}"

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
    ) -> Optional[Tuple[Dict[str, Any], int, int, float, str]]:
        _ = (
            est_completion_tokens,
            max_tokens_override,
            temperature_override,
            top_p_override,
            cache_salt,
            use_json_mode_override,
        )
        anchor_txt, cands = parse_frag_prompt(user_msg)
        pairs = [(anchor_txt, c_txt) for _cid, c_txt in cands]
        eff_instruct = self._effective_instruction(sys_msg)

        pair_keys = [
            PairScoreCache.make_key(self.model_id, eff_instruct, self.max_length, a, c)
            for a, c in pairs
        ]
        resolved: List[Optional[Tuple[float, int, bool]]] = [None] * len(pairs)
        miss_indices: List[int] = []
        if self.pair_cache is not None:
            for i, key in enumerate(pair_keys):
                hit = self.pair_cache.get(key)
                if hit is not None:
                    resolved[i] = hit
                    self.pair_cache_hits += 1
                else:
                    miss_indices.append(i)
                    self.pair_cache_misses += 1
        else:
            miss_indices = list(range(len(pairs)))
            self.pair_cache_misses += len(pairs)

        t0 = time.perf_counter()
        to_store: List[Tuple[str, float, int, bool]] = []
        if miss_indices:
            miss_pairs = [pairs[i] for i in miss_indices]
            scored_misses = self.scorer.score_pairs_detailed(
                miss_pairs,
                instruction=eff_instruct,
                max_length=self.max_length,
                batch_size=self.batch_size,
            )
            for idx_pos, (prob, tok_len, tr) in zip(miss_indices, scored_misses):
                resolved[idx_pos] = (float(prob), int(tok_len), bool(tr))
                to_store.append((pair_keys[idx_pos], float(prob), int(tok_len), bool(tr)))
        latency = (time.perf_counter() - t0) if miss_indices else 0.0
        if to_store:
            if self.pair_cache is not None:
                self.pair_cache.put_many(to_store)
            if self.write_only_cache is not None and self.write_only_cache is not self.pair_cache:
                self.write_only_cache.put_many(to_store)

        eff_thr = (
            self.split_threshold
            if (query_type == "frag_split" and self.split_threshold is not None)
            else self.match_threshold
        )

        matched_ids: List[int] = []
        probs: Dict[str, float] = {}
        pt = 0
        n_trunc = 0
        for (cid, _txt), item in zip(cands, resolved):
            assert item is not None
            p, tok_len, tr = item
            pt += int(tok_len)
            if tr:
                n_trunc += 1
            probs[str(cid)] = round(float(p), 5)
            self.prob_samples.append(float(p))
            if p >= eff_thr:
                matched_ids.append(cid)

        any_trunc = n_trunc > 0
        if any_trunc:
            self.truncated_calls += 1
            self.truncated_pairs += int(n_trunc)
        ct = 0
        parsed = {"matches": matched_ids, "probs": probs, "truncated": any_trunc}
        from_cache = len(miss_indices) == 0
        status = "CACHED_REPLAY" if from_cache else "OK"

        if self.ledger is not None:
            hash_payload: Dict[str, Any] = {
                "engine": "qwen3_reranker_logit",
                "model_id": self.model_id,
                "instruction": eff_instruct,
                "match_threshold": self.match_threshold,
                "max_length": self.max_length,
                "pairs": pairs,
            }
            if self.split_threshold is not None:
                hash_payload["split_threshold"] = self.split_threshold
                hash_payload["effective_threshold"] = eff_thr
            req_hash = canonical_request_hash(hash_payload)
            self.ledger.log_call(
                request_id=request_id,
                block_id=block_id,
                strategy=strategy,
                query_type=query_type,
                model=self.model,
                request_hash=req_hash,
                prompt_tokens=pt,
                completion_tokens=ct,
                latency_sec=latency,
                status=status,
                response_payload=parsed,
                from_cache=from_cache,
                usage_missing=False,
            )

        if bucket is not None:
            bucket.record_spend(pt, ct)

        return parsed, pt, ct, latency, status


def make_frag_anonymized_prompt_builder(
    anon_mode: str = "pseudonym",
    audit_store: Optional[AnonymizationAuditStore] = None,
    max_medoids: int = 2,
) -> Callable[[str, str, ClusterSummary, Sequence[ClusterSummary], SocialDataset], Tuple[str, str]]:
    """Create a `run_frag_sed(..., prompt_builder=...)` callback backed by `QueryAnonymizer`."""
    prompt_fn = make_anonymized_prompt_fn(anon_mode=anon_mode, audit_store=audit_store)
    eff_m = max(1, int(max_medoids))

    def _builder(
        request_id: str,
        query_type: str,
        anchor_summ: ClusterSummary,
        cand_summs: Sequence[ClusterSummary],
        ds: SocialDataset,
    ) -> Tuple[str, str]:
        _ = query_type
        summaries: Dict[int, ClusterSummary] = {int(anchor_summ.cluster_id): anchor_summ}
        cids: List[int] = [int(anchor_summ.cluster_id)]
        meds: List[int] = list(anchor_summ.medoids[:eff_m])
        for cs in cand_summs:
            summaries[int(cs.cluster_id)] = cs
            cids.append(int(cs.cluster_id))
            meds.extend(cs.medoids[:eff_m])
        q = QueryItem(
            query_id=request_id,
            query_type="star_merge",
            primary_nodes=meds,
            candidate_clusters=cids,
        )
        return prompt_fn(q, ds, summaries)

    return _builder
