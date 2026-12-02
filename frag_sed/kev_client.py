"""Kev-9B System-One decision adapter & pair-level probability cache.

Provides a drop-in duck-typed replacement for `BudgetedLLMClient` backed by
`jaredpalmer/kev-9b` (`Qwen/Qwen3.5-9B-Base` + rank-16 LoRA + `PointerHead`,
single-forward-pass prefill-only typed primitives: `noul`, `noul_plain`,
`choice`, `choice3`, `score`, `completion_tokens = 0`) with exact additive
input-token accounting, optional split/merge threshold hysteresis, GPU VRAM
adaptive BF16/4-bit NF4 loading, and precision/temperature-scoped JSONL caching.
"""

from __future__ import annotations

import gc
import time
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

DEFAULT_KEV_MODEL = "jaredpalmer/kev-9b"
KEV_QUESTION_MODES = LAYA_QUESTION_MODES
KEV_PROMPT_STYLES = LAYA_PROMPT_STYLES
KEV_STATE_STYLES = LAYA_STATE_STYLES
KEV_QUANTIZATION_MODES = ("auto", "bf16", "4bit", "fp32")
BF16_VRAM_THRESHOLD_GB = 22.0

build_kev_state = build_laya_state


def _validate_kev_options(
    question_mode: str,
    prompt_style: str,
    state_style: str,
    quantization: str = "auto",
) -> None:
    if question_mode not in KEV_QUESTION_MODES:
        raise ValueError(f"Unsupported question_mode: {question_mode!r}; expected one of {KEV_QUESTION_MODES}")
    if prompt_style not in KEV_PROMPT_STYLES:
        raise ValueError(f"Unsupported prompt_style: {prompt_style!r}; expected one of {KEV_PROMPT_STYLES}")
    if state_style not in KEV_STATE_STYLES:
        raise ValueError(f"Unsupported state_style: {state_style!r}; expected one of {KEV_STATE_STYLES}")
    if quantization not in KEV_QUANTIZATION_MODES:
        raise ValueError(f"Unsupported quantization: {quantization!r}; expected one of {KEV_QUANTIZATION_MODES}")


def _render_kev_content(v: Any, indent: int = 0) -> str:
    """Mirror `kev.api.render` for offline validation & mock compatibility."""
    pad = "  " * indent
    if v is None:
        return ""
    if isinstance(v, (str, int, float, bool)):
        return str(v)
    if isinstance(v, list):
        return "\n".join(
            f"{pad}- {x if isinstance(x, str) else _render_kev_content(x, indent + 1).lstrip()}"
            for x in v
        )
    return "\n".join(
        f"{pad}{k}:\n{_render_kev_content(x, indent + 1)}"
        if isinstance(x, (dict, list))
        else f"{pad}{k}: {_render_kev_content(x)}"
        for k, x in v.items()
    )


def _kev_option_text(name: str, desc: Any) -> str:
    if desc is None or desc == "":
        return name
    return f"{name}: {_render_kev_content(desc)}"


def make_kev_questions(
    mode: str = "score",
    prompt_style: str = "event",
    state_style: str = "clean",
    use_rotation: bool = False,
    instruction_note: str = "",
) -> Dict[str, Dict[str, Any]]:
    """Build TypeSafe System-One question specs compatible with `kev.api.SystemOneRequest`.

    Never emits Laya-specific `option_order` or `labels` keys. For `score`, `noul`, and
    `noul_plain`, canonicalizes to a single `"same_event"` question. For `choice` and
    `choice3` with `use_rotation=True`, rotates option ordering via dict insertion order.
    """
    _validate_kev_options(mode, prompt_style, state_style)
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

    if mode in ("score", "noul", "noul_plain") or not use_rotation:
        return {"same_event": base}

    crit_items = list(base["criteria"].items())
    if mode == "choice":
        rev_items = [crit_items[1], crit_items[0]]
        return {
            "q_fwd": {**base, "criteria": dict(crit_items)},
            "q_rev": {**base, "criteria": dict(rev_items)},
        }

    # mode == "choice3"
    return {
        "q_r0": {**base, "criteria": dict(crit_items)},
        "q_r1": {**base, "criteria": dict([crit_items[1], crit_items[2], crit_items[0]])},
        "q_r2": {**base, "criteria": dict([crit_items[2], crit_items[0], crit_items[1]])},
    }


def kev_questions_to_record(
    state: Union[str, Dict[str, Any], List[Any]],
    questions: Dict[str, Dict[str, Any]],
    model_name: str = "kev-latest",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Validate and lower `(state, questions)` to Kev's internal `(rec, meta)` format."""
    try:
        from kev.api import SystemOneRequest, to_record

        req = SystemOneRequest(state=state, model=model_name, questions=questions)
        return to_record(req)
    except ImportError:
        pass

    qs: List[Dict[str, Any]] = []
    meta: List[Dict[str, Any]] = []
    for qid, q in questions.items():
        qtype = q["type"]
        if qtype == "noul":
            crit = q.get("criteria") or {}
            keys = ["false", "true"]
            opts = [_kev_option_text("no", crit.get("false")), _kev_option_text("yes", crit.get("true"))]
            m: Dict[str, Any] = {"id": qid, "type": qtype, "keys": keys}
        elif qtype == "choice":
            crit = q["criteria"]
            keys = list(crit.keys())
            opts = [_kev_option_text(k, v) for k, v in crit.items()]
            m = {"id": qid, "type": qtype, "keys": keys}
        elif qtype == "score":
            crit = q["criteria"]
            keys = [str(i) for i in range(len(crit))]
            opts = [_render_kev_content(x) for x in crit]
            m = {"id": qid, "type": qtype, "keys": keys, "legend": dict(zip(keys, opts))}
        else:
            raise ValueError(f"Unsupported Kev question type: {qtype!r}")
        qs.append({"instr": _render_kev_content(q.get("instructions")), "options": opts, "label": 0})
        meta.append(m)
    return {"state": _render_kev_content(state), "questions": qs}, meta


def extract_kev_prob(
    probs_per_q: Sequence[Sequence[float]],
    meta: Sequence[Dict[str, Any]],
    mode: str,
) -> float:
    """Extract normalized match probability in `[0.0, 1.0]` from Kev pointer-head probabilities."""
    if mode not in KEV_QUESTION_MODES:
        raise ValueError(f"Unsupported question_mode: {mode!r}")
    if not probs_per_q or len(probs_per_q) != len(meta):
        raise ValueError(f"Mismatched Kev probs ({len(probs_per_q)}) and meta ({len(meta)})")

    vals: List[float] = []
    for p, m in zip(probs_per_q, meta):
        p_list = [float(x) for x in p]
        if mode == "score":
            denom = float(max(1, len(p_list) - 1))
            val = sum(i * pi for i, pi in enumerate(p_list)) / denom
        elif mode in ("noul", "noul_plain"):
            val = p_list[1]
        else:  # choice / choice3
            idx = m["keys"].index("same_event")
            val = p_list[idx]
        vals.append(min(1.0, max(0.0, float(val))))
    return sum(vals) / float(len(vals))


class KevScorer:
    """Lazy-import HuggingFace/Kev scorer wrapping `jaredpalmer/kev-9b` (`Checkpoint.load` / 4-bit NF4)."""

    def __init__(
        self,
        model_id: str = DEFAULT_KEV_MODEL,
        device: Optional[str] = None,
        quantization: str = "auto",
        temperature: Optional[float] = None,
        cuda_graphs: bool = False,
        fused: bool = False,
        backend: Optional[Any] = None,
    ) -> None:
        if quantization not in KEV_QUANTIZATION_MODES:
            raise ValueError(f"Unsupported quantization: {quantization!r}; expected one of {KEV_QUANTIZATION_MODES}")
        self.model_id = model_id
        self.requested_quantization = quantization
        self._backend = backend

        if backend is not None:
            self.device = device or "mock"
            self.vram_gb = 0.0
            self.gpu_name = "mock"
            self.precision_tag = str(getattr(backend, "precision_tag", quantization if quantization != "auto" else "mock"))
            default_t = float(getattr(backend, "temperature", 2.19))
            self.effective_temperature = default_t if temperature is None else float(temperature)
            self.default_batch_size = 8
            self.tokenizer = None
            self.model = None
            self.meta = None
            return

        import torch
        from kev.checkpoint import Checkpoint, LoadOptions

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

        if eff_quant in ("bf16", "fp32"):
            load_dtype = torch.bfloat16 if eff_quant == "bf16" else torch.float32
            attn_impl = "sdpa" if self.device.startswith("cuda") else "eager"
            ck = Checkpoint(model_id)
            opts = LoadOptions(
                dtype=load_dtype,
                merge=True,
                attn=attn_impl,
                temperature=temperature,
                backend="torch",
                cuda_graphs=bool(cuda_graphs) if self.device.startswith("cuda") else False,
                fused=bool(fused) if self.device.startswith("cuda") else False,
            )
            tok, model = ck.load(self.device, opts)
            model.eval()
            self.tokenizer = tok
            self.model = model
            self.meta = ck.meta
            self.precision_tag = eff_quant
            self.default_batch_size = 16 if self.vram_gb >= 38.0 else 8
        else:
            if not self.device.startswith("cuda"):
                raise RuntimeError("4-bit NF4 bitsandbytes loading requires a CUDA device")
            import torch.nn as nn
            from kev.model import DecisionModel, PointerHead, is_hybrid, load_tokenizer, pad_id
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, BitsAndBytesConfig

            ck = Checkpoint(model_id)
            meta = ck.meta
            tok = load_tokenizer(meta.base, revision=meta.base_revision)
            compute_dtype = torch.bfloat16 if bf16_ok else torch.float16
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            load_kwargs: Dict[str, Any] = {
                "revision": meta.base_revision,
                "quantization_config": bnb_cfg,
                "device_map": {"": dev_idx},
                "low_cpu_mem_usage": True,
                "attn_implementation": "sdpa",
                "dtype": compute_dtype,
            }
            try:
                base_causal = AutoModelForCausalLM.from_pretrained(meta.base, **load_kwargs)
            except TypeError:
                load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
                base_causal = AutoModelForCausalLM.from_pretrained(meta.base, **load_kwargs)

            lm = base_causal.model
            del base_causal
            gc.collect()
            torch.cuda.empty_cache()

            lm = PeftModel.from_pretrained(lm, ck.path, torch_device=self.device)
            lm.eval()

            model = DecisionModel.__new__(DecisionModel)
            nn.Module.__init__(model)
            model.lm = lm
            model.pad_id = pad_id(tok)
            text_cfg = lm.config.get_text_config() if hasattr(lm.config, "get_text_config") else lm.config
            hidden_size = getattr(text_cfg, "hidden_size", None) or lm.config.hidden_size
            model.hybrid = is_hybrid(text_cfg)
            model.option_isolation = bool(meta.option_isolation)
            head = PointerHead(hidden_size, dp=meta.head_dim)
            if meta.head is not None:
                head.load_state_dict(meta.head)
            head.temperature = float(meta.temperature if temperature is None else temperature)
            model.head = head.to(device=self.device, dtype=torch.float32)
            model.device = self.device
            model.eval()

            self.tokenizer = tok
            self.model = model
            self.meta = meta
            self.precision_tag = "nf4_bf16" if compute_dtype == torch.bfloat16 else "nf4_fp16"
            self.default_batch_size = 4

        self.effective_temperature = float(self.model.head.temperature)

    def _run_chunk(self, chunk_encs: Sequence[Dict[str, Any]]) -> List[List[List[float]]]:
        import torch
        import torch.nn.functional as F

        assert self.model is not None
        if len(chunk_encs) == 1:
            ps = self.model.probs(chunk_encs[0])
            return [[p.tolist() for p in ps]]
        logits_batch = self.model.forward_rows_batch(list(chunk_encs))
        return [[F.softmax(z, dim=-1).cpu().tolist() for z in rec_logits] for rec_logits in logits_batch]

    def score_pairs_detailed(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        question_mode: str = "score",
        prompt_style: str = "event",
        state_style: str = "clean",
        use_rotation: bool = False,
        instruction_note: str = "",
        batch_size: Optional[int] = None,
    ) -> List[Tuple[float, int, bool]]:
        """Score pairs and return per-pair `(prob_match, input_tokens, was_truncated)`."""
        if not pairs:
            return []
        _validate_kev_options(question_mode, prompt_style, state_style)
        eff_rot = False if question_mode in ("score", "noul", "noul_plain") else bool(use_rotation)
        questions = make_kev_questions(
            mode=question_mode,
            prompt_style=prompt_style,
            state_style=state_style,
            use_rotation=eff_rot,
            instruction_note=instruction_note,
        )
        states = [build_kev_state(a, c, state_style=state_style) for a, c in pairs]
        recs_and_meta = [kev_questions_to_record(st, questions) for st in states]

        if self._backend is not None:
            backend_outs = self._backend.score_records(recs_and_meta)
            results: List[Tuple[float, int, bool]] = []
            for (_rec, meta), out in zip(recs_and_meta, backend_outs):
                p = extract_kev_prob(out["probs"], meta, question_mode)
                results.append((float(p), int(out["input_tokens"]), bool(out.get("truncated", False))))
            return results

        import torch
        from kev.model import SERVE_MAX_BRANCH, SERVE_MAX_STATE

        assert self.model is not None and self.tokenizer is not None
        encs: List[Dict[str, Any]] = []
        metas: List[List[Dict[str, Any]]] = []
        for rec, meta in recs_and_meta:
            enc = self.model.encode(
                self.tokenizer,
                rec,
                max_state=SERVE_MAX_STATE,
                max_branch=SERVE_MAX_BRANCH,
                strict=False,
            )
            encs.append(enc)
            metas.append(meta)

        row_budget = max(1, int(batch_size if batch_size is not None else self.default_batch_size))
        chunks: List[List[int]] = []
        cur_chunk: List[int] = []
        cur_rows = 0
        for idx, enc in enumerate(encs):
            n_q = max(1, len(enc["decide_idx"]))
            if cur_chunk and cur_rows + n_q > row_budget:
                chunks.append(cur_chunk)
                cur_chunk = [idx]
                cur_rows = n_q
            else:
                cur_chunk.append(idx)
                cur_rows += n_q
        if cur_chunk:
            chunks.append(cur_chunk)

        all_probs: List[Optional[List[List[float]]]] = [None] * len(encs)
        with torch.inference_mode():
            for chunk_idxs in chunks:
                chunk_encs = [encs[i] for i in chunk_idxs]
                try:
                    chunk_probs = self._run_chunk(chunk_encs)
                except torch.OutOfMemoryError:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    chunk_probs = []
                    for enc_single in chunk_encs:
                        ps = self.model.probs(enc_single)
                        chunk_probs.append([p.tolist() for p in ps])
                for pos_i, p_list in zip(chunk_idxs, chunk_probs):
                    all_probs[pos_i] = p_list

        out_results: List[Tuple[float, int, bool]] = []
        for enc, meta, probs_q in zip(encs, metas, all_probs):
            assert probs_q is not None
            p = extract_kev_prob(probs_q, meta, question_mode)
            toks = int(len(enc["ids"]))
            trunc = bool(enc.get("state_truncated", False))
            out_results.append((float(p), toks, trunc))
        return out_results


class KevDecisionClient:
    """Adapter exposing `BudgetedLLMClient.call_json(...)` backed by a Kev-9B scorer & pair cache."""

    def __init__(
        self,
        scorer: Any,
        ledger: Optional[TokenLedger] = None,
        pair_cache: Optional[PairScoreCache] = None,
        model_id: str = DEFAULT_KEV_MODEL,
        question_mode: str = "score",
        prompt_style: str = "event",
        state_style: str = "clean",
        use_rotation: bool = False,
        match_threshold: float = 0.70,
        split_threshold: Optional[float] = None,
        batch_size: Optional[int] = None,
    ) -> None:
        _validate_kev_options(question_mode, prompt_style, state_style)
        self.scorer = scorer
        self.model = f"{model_id}::{question_mode}"
        self.model_id = model_id
        self.ledger = ledger
        self.pair_cache = pair_cache
        self.question_mode = question_mode
        self.prompt_style = prompt_style
        self.state_style = state_style
        self.use_rotation = False if question_mode in ("score", "noul", "noul_plain") else bool(use_rotation)
        self.match_threshold = float(match_threshold)
        self.split_threshold: Optional[float] = float(split_threshold) if split_threshold is not None else None
        self.batch_size = int(batch_size) if batch_size is not None else int(getattr(scorer, "default_batch_size", 8))
        self.precision_tag = str(getattr(scorer, "precision_tag", "unknown"))
        self.effective_temperature = float(getattr(scorer, "effective_temperature", 1.0))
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
        effective_temperature: float,
        question_mode: str,
        prompt_style: str,
        state_style: str,
        use_rotation: bool,
        instruction_note: str,
        anchor_txt: str,
        cand_txt: str,
    ) -> str:
        """Build a threshold-independent, precision/temperature-scoped SHA-256 pair key."""
        eff_rot = False if question_mode in ("score", "noul", "noul_plain") else bool(use_rotation)
        return canonical_request_hash(
            {
                "engine": "kev_pair_v1",
                "model_id": model_id,
                "precision": str(precision_tag),
                "temperature": round(float(effective_temperature), 4),
                "question_mode": question_mode,
                "prompt_style": prompt_style,
                "state_style": state_style,
                "use_rotation": eff_rot,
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
                self.effective_temperature,
                self.question_mode,
                self.prompt_style,
                self.state_style,
                self.use_rotation,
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
                use_rotation=self.use_rotation,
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
                    "engine": "kev",
                    "model_id": self.model_id,
                    "precision": self.precision_tag,
                    "temperature": round(self.effective_temperature, 4),
                    "question_mode": self.question_mode,
                    "prompt_style": self.prompt_style,
                    "state_style": self.state_style,
                    "use_rotation": self.use_rotation,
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
