"""Cloudflare/clef-flash (9B) System-One decision adapter & pair-level probability cache.

Provides a drop-in duck-typed replacement for `BudgetedLLMClient` backed by
`Cloudflare/clef-flash` (`Qwen/Qwen3.5-9B` + `JointSchemaHead`, single
prefill-only forward pass via `joint_schema_model.py`, `output_tokens = 0`)
with exact additive input-token accounting, optional split/merge threshold
hysteresis, GPU VRAM adaptive BF16 / 4-bit NF4 loading, and precision/max_length-
scoped JSONL caching.
"""

from __future__ import annotations

import gc
import importlib.machinery
import importlib.util
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from frag_sed.laya_client import (
    LAYA_PROMPT_STYLES,
    LAYA_QUESTION_MODES,
    LAYA_STATE_STYLES,
    build_laya_state,
    clean_fragment_text,
)
from frag_sed.ledger import TokenLedger, canonical_request_hash
from frag_sed.reranker import PairScoreCache, parse_frag_prompt

DEFAULT_CLEF_MODEL = "Cloudflare/clef-flash"
DEFAULT_CLEF_MAX_LENGTH = 16384
CLEF_QUESTION_MODES = LAYA_QUESTION_MODES
CLEF_PROMPT_STYLES = LAYA_PROMPT_STYLES
CLEF_STATE_STYLES = LAYA_STATE_STYLES
CLEF_QUANTIZATION_MODES = ("auto", "bf16", "4bit", "fp32")
BF16_VRAM_THRESHOLD_GB = 22.0

build_clef_state = build_laya_state


def _validate_clef_options(
    question_mode: str,
    prompt_style: str,
    state_style: str,
    quantization: str = "auto",
) -> None:
    if question_mode not in CLEF_QUESTION_MODES:
        raise ValueError(f"Unsupported question_mode: {question_mode!r}; expected one of {CLEF_QUESTION_MODES}")
    if prompt_style not in CLEF_PROMPT_STYLES:
        raise ValueError(f"Unsupported prompt_style: {prompt_style!r}; expected one of {CLEF_PROMPT_STYLES}")
    if state_style not in CLEF_STATE_STYLES:
        raise ValueError(f"Unsupported state_style: {state_style!r}; expected one of {CLEF_STATE_STYLES}")
    if quantization not in CLEF_QUANTIZATION_MODES:
        raise ValueError(f"Unsupported quantization: {quantization!r}; expected one of {CLEF_QUANTIZATION_MODES}")


def clef_question_options(question: Dict[str, Any]) -> List[Tuple[str, Any]]:
    """Mirror `joint_schema_model.question_options` exact option ordering.

    Note: `noul` returns `[("true", ...), ("false", ...)]` (index 0 is `"true"`),
    `choice` sorts criteria keys alphabetically, and `score` indexes `"0".."L-1"`.
    """
    qtype = str(question["type"])
    if qtype == "noul":
        criteria = {
            "true": "The proposition is true or the answer is yes.",
            "false": "The proposition is false or the answer is no.",
        }
        criteria.update(question.get("criteria") or {})
        return [(key, criteria[key]) for key in ("true", "false")]
    if qtype == "choice":
        return sorted((str(key), value) for key, value in question["criteria"].items())
    return [(str(idx), value) for idx, value in enumerate(question["criteria"])]


def make_clef_questions(
    mode: str = "score",
    prompt_style: str = "event",
    state_style: str = "clean",
    instruction_note: str = "",
) -> Dict[str, Dict[str, Any]]:
    """Build System-One schema questions compatible with `Cloudflare/clef-flash`.

    Uses identical `instructions` and `criteria` text to `make_laya_questions` /
    `make_kev_questions` (zero Laya-only `option_order`/`labels` keys). Always emits
    a single `"same_event"` question because Clef sorts `choice` criteria keys
    alphabetically and `score`/`noul` have canonical option order.
    """
    _validate_clef_options(mode, prompt_style, state_style)
    subj = "anchor_fragment and candidate_fragment" if state_style in {"raw", "clean"} else "Fragment A and Fragment B"

    if prompt_style == "event":
        if mode in ("noul", "noul_plain"):
            base: Dict[str, Any] = {
                "type": "noul",
                "instructions": (
                    f"Do {subj} describe the EXACT SAME specific real-world event "
                    "(same incident, match, announcement, disaster, or developing story)?"
                ),
                "criteria": {
                    "false": "different events, or merely a broad shared topic or same person on separate occasions",
                    "true": "exact same specific real-world incident, match, announcement, disaster, or developing story",
                },
            }
        elif mode == "choice":
            base = {
                "type": "choice",
                "instructions": f"Do {subj} describe the EXACT SAME specific real-world event?",
                "criteria": {
                    "same_event": "yes, the exact same specific incident, match, announcement, disaster, or developing story",
                    "different_event": "no, different events or only a broad shared topic or unrelated occasion",
                },
            }
        elif mode == "choice3":
            base = {
                "type": "choice",
                "instructions": f"How are {subj} related in terms of real-world news events?",
                "criteria": {
                    "same_event": "exact same specific real-world incident, match, announcement, disaster, or developing story",
                    "same_topic_different_event": "different specific events sharing a broad topic, hashtag, location, or public figure",
                    "unrelated": "completely unrelated topics and events",
                },
            }
        else:  # mode == "score"
            base = {
                "type": "score",
                "instructions": f"Rate how closely {subj} refer to the exact same specific real-world event.",
                "criteria": [
                    "unrelated different events",
                    "same broad topic, hashtag, or public figure on separate occasions",
                    "exact same specific real-world event",
                ],
            }
    else:  # prompt_style == "concise"
        if mode in ("noul", "noul_plain"):
            base = {
                "type": "noul",
                "instructions": f"Are {subj} about the exact same specific news event?",
                "criteria": {
                    "false": "different events or broad shared topic",
                    "true": "same specific real-world event",
                },
            }
        elif mode == "choice":
            base = {
                "type": "choice",
                "instructions": f"Are {subj} about the exact same specific news event?",
                "criteria": {
                    "same_event": "same specific real-world event",
                    "different_event": "different events or broad shared topic",
                },
            }
        elif mode == "choice3":
            base = {
                "type": "choice",
                "instructions": f"Classify the event relationship between {subj}.",
                "criteria": {
                    "same_event": "same specific real-world event",
                    "same_topic_different_event": "different events on a shared topic",
                    "unrelated": "unrelated topics and events",
                },
            }
        else:  # mode == "score"
            base = {
                "type": "score",
                "instructions": f"Rate event identity between {subj}.",
                "criteria": [
                    "unrelated events",
                    "shared topic but different events",
                    "exact same specific event",
                ],
            }

    note = instruction_note.strip()
    if note:
        base["instructions"] = f"{base['instructions']} {note}"
    return {"same_event": base}


def extract_clef_prob(
    option_ids: Sequence[str],
    probs: Sequence[float],
    mode: str,
) -> float:
    """Extract normalized match probability in `[0.0, 1.0]` keyed explicitly by `option_ids`."""
    if mode not in CLEF_QUESTION_MODES:
        raise ValueError(f"Unsupported question_mode: {mode!r}")
    if not option_ids or len(option_ids) != len(probs):
        raise ValueError(f"Mismatched Clef option_ids ({len(option_ids)}) and probs ({len(probs)})")

    prob_map = {str(k): float(v) for k, v in zip(option_ids, probs)}
    if mode == "score":
        denom = float(max(1, len(option_ids) - 1))
        val = sum(i * prob_map[str(i)] for i in range(len(option_ids))) / denom
    elif mode in ("noul", "noul_plain"):
        val = prob_map["true"]
    else:  # choice / choice3
        val = prob_map["same_event"]
    return min(1.0, max(0.0, float(val)))


def _load_joint_schema_module(snapshot_dir: Path) -> Any:
    """Load `joint_schema_model.py` dynamically from the local HF snapshot directory."""
    jsm_path = snapshot_dir / "joint_schema_model.py"
    if not jsm_path.exists():
        raise FileNotFoundError(f"Missing joint_schema_model.py in Clef snapshot: {snapshot_dir}")
    # Preserve symlink filename (`.py`); HF Hub Linux cache symlinks resolve to extensionless blobs.
    jsm_str = os.path.abspath(str(jsm_path))
    mod_name = f"clef_joint_schema_{abs(hash(jsm_str))}"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    loader = importlib.machinery.SourceFileLoader(mod_name, jsm_str)
    spec = importlib.util.spec_from_file_location(mod_name, jsm_str, loader=loader)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return mod


class ClefScorer:
    """Lazy-import HuggingFace/Clef scorer wrapping `Cloudflare/clef-flash` (`joint_schema_model.py`)."""

    def __init__(
        self,
        model_id: str = DEFAULT_CLEF_MODEL,
        device: Optional[str] = None,
        quantization: str = "auto",
        max_length: int = DEFAULT_CLEF_MAX_LENGTH,
        drop_vision_encoder: bool = True,
        backend: Optional[Any] = None,
    ) -> None:
        if quantization not in CLEF_QUANTIZATION_MODES:
            raise ValueError(f"Unsupported quantization: {quantization!r}; expected one of {CLEF_QUANTIZATION_MODES}")
        self.model_id = model_id
        self.requested_quantization = quantization
        self.max_length = int(max_length)
        self._backend = backend
        self._jsm = None
        self.processor = None
        self.tokenizer = None
        self.model = None
        self.pad_token_id = 0

        if backend is not None:
            self.device = device or "mock"
            self.vram_gb = 0.0
            self.gpu_name = "mock"
            self.precision_tag = str(getattr(backend, "precision_tag", quantization if quantization != "auto" else "mock"))
            self.default_batch_size = 8
            return

        import torch
        from huggingface_hub import snapshot_download

        has_cuda = torch.cuda.is_available()
        dev_idx = torch.cuda.current_device() if has_cuda else 0
        if device is None:
            self.device = f"cuda:{dev_idx}" if has_cuda else "cpu"
        elif device == "cuda" and has_cuda:
            self.device = f"cuda:{dev_idx}"
        else:
            self.device = str(device)
            if self.device.startswith("cuda:") and ":" in self.device:
                try:
                    dev_idx = int(self.device.split(":", 1)[1])
                except ValueError:
                    pass

        if has_cuda and self.device.startswith("cuda"):
            props = torch.cuda.get_device_properties(dev_idx)
            self.vram_gb = round(float(props.total_memory) / 1e9, 2)
            self.gpu_name = str(props.name)
            bf16_ok = bool(torch.cuda.is_bf16_supported())
        else:
            self.vram_gb = 0.0
            self.gpu_name = "cpu"
            bf16_ok = False

        if quantization == "auto":
            if self.device.startswith("cuda") and self.vram_gb >= BF16_VRAM_THRESHOLD_GB and bf16_ok:
                eff_quant = "bf16"
            elif self.device.startswith("cuda"):
                eff_quant = "4bit"
            else:
                eff_quant = "fp32"
        else:
            eff_quant = quantization

        snap_dir = Path(model_id) if Path(model_id).is_dir() else Path(snapshot_download(model_id))
        jsm = _load_joint_schema_module(snap_dir)
        self._jsm = jsm

        attn_impl = "sdpa" if self.device.startswith("cuda") else "eager"
        extra_kwargs: Dict[str, Any] = {
            "low_cpu_mem_usage": True,
            "attn_implementation": attn_impl,
        }
        if eff_quant == "bf16":
            load_dtype = torch.bfloat16
            self.precision_tag = "bf16"
            self.default_batch_size = 16 if self.vram_gb >= 38.0 else 8
        elif eff_quant == "fp32":
            load_dtype = torch.float32
            self.precision_tag = "fp32"
            self.default_batch_size = 4
        else:  # "4bit"
            if not self.device.startswith("cuda"):
                raise RuntimeError("4-bit NF4 bitsandbytes loading requires a CUDA device")
            from transformers import BitsAndBytesConfig

            load_dtype = torch.bfloat16 if bf16_ok else torch.float16
            extra_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=load_dtype,
            )
            self.precision_tag = "nf4_bf16" if load_dtype == torch.bfloat16 else "nf4_fp16"
            self.default_batch_size = 4

        model, processor = jsm.load_release_model(
            snap_dir,
            device=self.device,
            dtype=load_dtype,
            **extra_kwargs,
        )

        # Free unused vision tower for text-only FRAG-SED (~1 GB VRAM saved on 24GB L4 / 15GB T4)
        base_model = model.language_model.get_base_model() if hasattr(model.language_model, "get_base_model") else model.language_model
        if drop_vision_encoder and hasattr(base_model, "model") and hasattr(base_model.model, "visual"):
            if base_model.model.visual is not None:
                base_model.model.visual = None
                gc.collect()
                if has_cuda:
                    torch.cuda.empty_cache()

        # Align `lm_head` & `JointSchemaHead` dtypes cleanly (important under 4-bit compute_dtype=float16)
        out_emb = base_model.get_output_embeddings() if hasattr(base_model, "get_output_embeddings") else None
        if out_emb is not None and hasattr(out_emb, "weight") and out_emb.weight is not None:
            head_dtype = next(model.head.parameters()).dtype
            if out_emb.weight.dtype != head_dtype:
                if not hasattr(out_emb.weight, "quant_state"):
                    out_emb.to(dtype=head_dtype)
                else:
                    model.head = model.head.to(device=self.device, dtype=out_emb.weight.dtype)

        def _align_head_inputs(module: Any, args: Tuple[Any, ...]) -> Tuple[Any, ...]:
            if len(args) != 5:
                return args
            head_dtype = next(module.parameters()).dtype
            hidden_states, input_ids, attention_mask, records, out_emb_w = args
            if hasattr(hidden_states, "dtype") and hidden_states.dtype != head_dtype:
                hidden_states = hidden_states.to(dtype=head_dtype)
            if hasattr(out_emb_w, "dtype") and out_emb_w.dtype != head_dtype:
                out_emb_w = out_emb_w.to(dtype=head_dtype)
            return (hidden_states, input_ids, attention_mask, records, out_emb_w)

        if hasattr(model, "head") and hasattr(model.head, "register_forward_pre_hook"):
            model.head.register_forward_pre_hook(_align_head_inputs)

        tokenizer = getattr(processor, "tokenizer", processor)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            eos_id = getattr(tokenizer, "eos_token_id", None)
            pad_id = int(eos_id) if eos_id is not None else 0

        self.model = model.eval()
        self.processor = processor
        self.tokenizer = tokenizer
        self.pad_token_id = int(pad_id)

    def _run_batch(self, encoded_chunk: Sequence[Any]) -> List[List[float]]:
        import torch

        assert self.model is not None and self._jsm is not None
        device_obj = torch.device(self.device)
        batch = self._jsm.collate_records(list(encoded_chunk), self.pad_token_id, device_obj)
        logits_list = self.model(batch)
        return [rec_logits[0].float().softmax(-1).cpu().tolist() for rec_logits in logits_list]

    def score_pairs_detailed(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        question_mode: str = "score",
        prompt_style: str = "event",
        state_style: str = "clean",
        instruction_note: str = "",
        batch_size: Optional[int] = None,
    ) -> List[Tuple[float, int, bool]]:
        """Score pairs and return per-pair `(prob_match, input_tokens, was_truncated)`."""
        if not pairs:
            return []
        _validate_clef_options(question_mode, prompt_style, state_style)
        questions = make_clef_questions(
            mode=question_mode,
            prompt_style=prompt_style,
            state_style=state_style,
            instruction_note=instruction_note,
        )
        records = [
            {
                "id": f"pair_{idx}",
                "state": build_clef_state(a, c, state_style=state_style),
                "questions": questions,
            }
            for idx, (a, c) in enumerate(pairs)
        ]

        if self._backend is not None:
            outs = self._backend.score_records(records)
            results: List[Tuple[float, int, bool]] = []
            for rec, out in zip(records, outs):
                opt_ids = [oid for oid, _ in clef_question_options(rec["questions"]["same_event"])]
                p = extract_clef_prob(opt_ids, out["probs"], question_mode)
                results.append((float(p), int(out["input_tokens"]), bool(out.get("truncated", False))))
            return results

        import torch

        assert self.model is not None and self.tokenizer is not None and self._jsm is not None
        encoded_records: List[Any] = []
        trunc_flags: List[bool] = []
        for rec in records:
            enc = self._jsm.encode_record(
                self.tokenizer,
                rec,
                max_length=self.max_length,
                processor=None,
            )
            was_trunc = False
            if len(enc.input_ids) >= self.max_length:
                enc_full = self._jsm.encode_record(
                    self.tokenizer,
                    rec,
                    max_length=self.max_length * 2,
                    processor=None,
                )
                was_trunc = len(enc_full.input_ids) > len(enc.input_ids)
            encoded_records.append(enc)
            trunc_flags.append(was_trunc)

        bs = max(1, int(batch_size if batch_size is not None else self.default_batch_size))
        all_probs: List[Optional[List[float]]] = [None] * len(encoded_records)
        with torch.inference_mode():
            for start in range(0, len(encoded_records), bs):
                chunk = encoded_records[start : start + bs]
                try:
                    chunk_probs = self._run_batch(chunk)
                except torch.OutOfMemoryError:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    chunk_probs = [self._run_batch([single_enc])[0] for single_enc in chunk]
                for offset, probs_vec in enumerate(chunk_probs):
                    all_probs[start + offset] = probs_vec

        out_results: List[Tuple[float, int, bool]] = []
        for enc, probs_vec, was_trunc in zip(encoded_records, all_probs, trunc_flags):
            assert probs_vec is not None
            opt_ids = enc.questions[0].option_ids
            p = extract_clef_prob(opt_ids, probs_vec, question_mode)
            out_results.append((float(p), int(len(enc.input_ids)), bool(was_trunc)))
        return out_results


class ClefDecisionClient:
    """Adapter exposing `BudgetedLLMClient.call_json(...)` backed by `Cloudflare/clef-flash`."""

    def __init__(
        self,
        scorer: Any,
        ledger: Optional[TokenLedger] = None,
        pair_cache: Optional[PairScoreCache] = None,
        model_id: str = DEFAULT_CLEF_MODEL,
        question_mode: str = "score",
        prompt_style: str = "event",
        state_style: str = "clean",
        match_threshold: float = 0.70,
        split_threshold: Optional[float] = None,
        batch_size: Optional[int] = None,
    ) -> None:
        _validate_clef_options(question_mode, prompt_style, state_style)
        self.scorer = scorer
        self.model = f"{model_id}::{question_mode}"
        self.model_id = model_id
        self.ledger = ledger
        self.pair_cache = pair_cache
        self.question_mode = question_mode
        self.prompt_style = prompt_style
        self.state_style = state_style
        self.match_threshold = float(match_threshold)
        self.split_threshold: Optional[float] = float(split_threshold) if split_threshold is not None else None
        self.batch_size = int(batch_size) if batch_size is not None else int(getattr(scorer, "default_batch_size", 8))
        self.precision_tag = str(getattr(scorer, "precision_tag", "unknown"))
        self.max_length = int(getattr(scorer, "max_length", DEFAULT_CLEF_MAX_LENGTH))
        self.truncated_calls = 0
        self.truncated_pairs = 0
        self.prob_samples: List[float] = []
        self.pair_cache_hits = 0
        self.pair_cache_misses = 0

    @staticmethod
    def _extract_note(sys_msg: str) -> str:
        marker = "\nNote:"
        idx = sys_msg.find(marker)
        if idx == -1:
            return ""
        return sys_msg[idx + 1 :].strip()

    @staticmethod
    def make_pair_key(
        model_id: str,
        precision_tag: str,
        max_length: int,
        question_mode: str,
        prompt_style: str,
        state_style: str,
        instruction_note: str,
        anchor_txt: str,
        cand_txt: str,
    ) -> str:
        """Build a threshold-independent, precision/max_length-scoped SHA-256 pair key."""
        return canonical_request_hash(
            {
                "engine": "clef_pair_v1",
                "model_id": model_id,
                "precision": str(precision_tag),
                "max_length": int(max_length),
                "question_mode": question_mode,
                "prompt_style": prompt_style,
                "state_style": state_style,
                "instruction_note": instruction_note,
                "anchor": anchor_txt,
                "candidate": cand_txt,
            }
        )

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
        note = self._extract_note(sys_msg)

        pair_keys = [
            self.make_pair_key(
                self.model_id,
                self.precision_tag,
                self.max_length,
                self.question_mode,
                self.prompt_style,
                self.state_style,
                note,
                a,
                c,
            )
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
        if miss_indices:
            miss_pairs = [pairs[i] for i in miss_indices]
            scored_misses = self.scorer.score_pairs_detailed(
                miss_pairs,
                question_mode=self.question_mode,
                prompt_style=self.prompt_style,
                state_style=self.state_style,
                instruction_note=note,
                batch_size=self.batch_size,
            )
            to_store: List[Tuple[str, float, int, bool]] = []
            for idx_pos, (prob, tok_len, tr) in zip(miss_indices, scored_misses):
                resolved[idx_pos] = (float(prob), int(tok_len), bool(tr))
                to_store.append((pair_keys[idx_pos], float(prob), int(tok_len), bool(tr)))
            if self.pair_cache is not None:
                self.pair_cache.put_many(to_store)
        latency = (time.perf_counter() - t0) if miss_indices else 0.0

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
            req_hash = canonical_request_hash(
                {
                    "engine": "clef",
                    "model_id": self.model_id,
                    "precision": self.precision_tag,
                    "max_length": self.max_length,
                    "question_mode": self.question_mode,
                    "prompt_style": self.prompt_style,
                    "state_style": self.state_style,
                    "instruction_note": note,
                    "match_threshold": self.match_threshold,
                    "split_threshold": self.split_threshold,
                    "effective_threshold": eff_thr,
                    "pairs": pairs,
                }
            )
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
