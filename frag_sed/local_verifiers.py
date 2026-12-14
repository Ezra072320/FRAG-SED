"""Local GPU and Ollama verifier adapters for peer-scale FRAG-SED baselines.

Provides duck-typed `BudgetedLLMClient` and reranker-scorer implementations for:
  - `LocalHFLLMClient`: HuggingFace `Llama-3.1-8B-Instruct` (BF16 on >=22GB GPU / 4-bit NF4 on T4)
  - `OllamaLocalLLMClient`: Local Ollama `/api/chat` (`deepseek-r1:8b` with `"think": false`)
  - `BgeRerankerScorer`: `BAAI/bge-reranker-v2-m3` cross-encoder with sigmoid probabilities
  - `MxbaiRerankV2Scorer`: `mixedbread-ai/mxbai-rerank-base-v2` binary `"0"`/`"1"` logit probabilities
"""

from __future__ import annotations

import gc
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from frag_sed.laya_client import clean_fragment_text
from frag_sed.ledger import TokenLedger, canonical_request_hash
from frag_sed.llm_client import EST_CHARS_PER_TOKEN, _extract_json, estimate_tokens
from frag_sed.reranker import EVENT_INSTRUCT

DEFAULT_LLAMA31_OFFICIAL_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_LLAMA31_MIRROR_MODEL = "NousResearch/Meta-Llama-3.1-8B-Instruct"
DEFAULT_OLLAMA_DEEPSEEK_MODEL = "deepseek-r1:8b"
DEFAULT_BGE_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_MXBAI_RERANKER_MODEL = "mixedbread-ai/mxbai-rerank-base-v2"
BF16_VRAM_THRESHOLD_GB = 22.0
LOCAL_LLM_QUANTIZATION_MODES = ("auto", "bf16", "4bit", "fp16", "fp32")
OLLAMA_REQUEST_MODES = (
    "chat_nothink_plain",
    "generate_raw_prefill",
    "chat_assistant_prefill",
    "chat_nothink_schema",
    "chat_nothink_json",
)
OLLAMA_MATCHES_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {"matches": {"type": "array", "items": {"type": "integer"}}},
    "required": ["matches"],
}
DEEPSEEK_R1_RAW_BOS = "<\uff5cbegin\u2581of\u2581sentence\uff5c>"
DEEPSEEK_R1_RAW_USER = "<\uff5cUser\uff5c>"
DEEPSEEK_R1_RAW_ASST = "<\uff5cAssistant\uff5c>"
DEEPSEEK_R1_RAW_EOS = "<\uff5cend\u2581of\u2581sentence\uff5c>"

MXBAI_PREFIX_TEXT = (
    "<|endoftext|><|im_start|>system\n"
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.\n"
    "<|im_end|>\n"
    "<|im_start|>user\n"
)
MXBAI_SUFFIX_TEXT = (
    "\nYou are a search relevance expert who evaluates how well documents match search queries. "
    "For each query-document pair, carefully analyze the semantic relationship between them, "
    "then provide your binary relevance judgment (0 for not relevant, 1 for relevant).\n"
    "Relevance:<|im_end|>\n"
    "<|im_start|>assistant\n"
)

_EMPTY_KW_HEADER_RE = re.compile(
    r"^(?:Anchor Fragment|Candidate\s*\[\d+\])\s*\(size=\d+\):\s*"
)


def _clean_pair_side(raw_txt: str) -> str:
    cleaned = clean_fragment_text(raw_txt)
    if cleaned != raw_txt.strip():
        return cleaned
    m = _EMPTY_KW_HEADER_RE.match(cleaned)
    if not m:
        return cleaned
    body = cleaned[m.end() :].strip()
    if not body:
        return ""
    parts = [p.strip() for p in re.split(r"(?:^|\s+)-\s+", body) if p.strip()]
    return " | ".join(parts) if parts else body


def resolve_llama31_model_id(
    hf_token: Optional[str] = None,
    official_model: str = DEFAULT_LLAMA31_OFFICIAL_MODEL,
    mirror_model: str = DEFAULT_LLAMA31_MIRROR_MODEL,
    probe_fn: Optional[Callable[[str, str], bool]] = None,
) -> Tuple[str, str]:
    """Select official gated Llama-3.1 when authorized by `HF_TOKEN`, else ungated mirror."""
    tok = (hf_token or os.environ.get("HF_TOKEN") or "").strip()
    if not tok:
        return mirror_model, "ungated_mirror_fallback"
    try:
        if probe_fn is not None:
            ok = bool(probe_fn(official_model, tok))
        else:
            from huggingface_hub import HfApi

            HfApi(token=tok).model_info(official_model)
            ok = True
    except Exception:
        ok = False
    if ok:
        return official_model, "official_with_token"
    return mirror_model, "ungated_mirror_fallback"


def _resolve_device_and_precision(
    torch_mod: Any,
    device: Optional[str],
    quantization: str,
) -> Tuple[str, int, str, float, str, bool]:
    if quantization not in LOCAL_LLM_QUANTIZATION_MODES:
        raise ValueError(
            f"Unsupported quantization: {quantization!r}; expected one of {LOCAL_LLM_QUANTIZATION_MODES}"
        )
    has_cuda = bool(torch_mod.cuda.is_available())
    dev_idx = int(torch_mod.cuda.current_device()) if has_cuda else 0
    if device is None:
        eff_dev = f"cuda:{dev_idx}" if has_cuda else "cpu"
    elif device == "cuda" and has_cuda:
        eff_dev = f"cuda:{dev_idx}"
    else:
        eff_dev = str(device)
        if eff_dev.startswith("cuda:") and ":" in eff_dev:
            try:
                dev_idx = int(eff_dev.split(":", 1)[1])
            except ValueError:
                pass

    if has_cuda and eff_dev.startswith("cuda"):
        props = torch_mod.cuda.get_device_properties(dev_idx)
        vram_gb = round(float(props.total_memory) / 1e9, 2)
        gpu_name = str(props.name)
        bf16_ok = bool(torch_mod.cuda.is_bf16_supported())
    else:
        vram_gb = 0.0
        gpu_name = "cpu"
        bf16_ok = False

    if quantization == "auto":
        if eff_dev.startswith("cuda") and vram_gb >= BF16_VRAM_THRESHOLD_GB and bf16_ok:
            eff_quant = "bf16"
        elif eff_dev.startswith("cuda"):
            eff_quant = "4bit"
        else:
            eff_quant = "fp32"
    else:
        eff_quant = quantization

    if eff_quant == "4bit" and not eff_dev.startswith("cuda"):
        raise RuntimeError("4-bit NF4 bitsandbytes loading requires a CUDA device")
    return eff_dev, dev_idx, gpu_name, vram_gb, eff_quant, bf16_ok


class LocalHFLLMClient:
    """Local HuggingFace causal-LM JSON client matching `BudgetedLLMClient.call_json`."""

    def __init__(
        self,
        model_id: str = DEFAULT_LLAMA31_MIRROR_MODEL,
        ledger: Optional[TokenLedger] = None,
        device: Optional[str] = None,
        quantization: str = "auto",
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        assistant_prefill: str = "",
        hf_token: Optional[str] = None,
        backend: Optional[Any] = None,
    ) -> None:
        self.model = model_id
        self.model_id = model_id
        self.ledger = ledger
        self.temperature = float(temperature)
        self.max_tokens = int(max_new_tokens)
        self.assistant_prefill = str(assistant_prefill)
        self._backend = backend
        self.pair_cache_hits = 0
        self.pair_cache_misses = 0
        self.cached_calls = 0
        self.live_calls = 0
        self.total_thinking_chars = 0

        if backend is not None:
            self.device = device or "mock"
            self.gpu_name = str(getattr(backend, "gpu_name", "mock"))
            self.vram_gb = float(getattr(backend, "vram_gb", 0.0))
            self.precision_tag = str(
                getattr(backend, "precision_tag", quantization if quantization != "auto" else "mock")
            )
            self.tokenizer = None
            self.hf_model = None
            self.eos_token_ids: List[int] = []
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        eff_dev, dev_idx, gpu_name, vram_gb, eff_quant, bf16_ok = _resolve_device_and_precision(
            torch, device, quantization
        )
        self.device = eff_dev
        self.gpu_name = gpu_name
        self.vram_gb = vram_gb

        eff_tok = (hf_token or os.environ.get("HF_TOKEN") or "").strip() or None
        tok_kwargs: Dict[str, Any] = {}
        if eff_tok is not None:
            tok_kwargs["token"] = eff_tok
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs: Dict[str, Any] = {"low_cpu_mem_usage": True}
        if eff_tok is not None:
            load_kwargs["token"] = eff_tok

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
        else:
            if eff_quant == "bf16":
                dtype_val = torch.bfloat16
            elif eff_quant == "fp16":
                dtype_val = torch.float16
            else:
                dtype_val = torch.float32
            load_kwargs["dtype"] = dtype_val
            if eff_dev.startswith("cuda"):
                load_kwargs["device_map"] = {"": dev_idx}
                load_kwargs["attn_implementation"] = "sdpa"
            self.precision_tag = eff_quant

        try:
            self.hf_model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        except TypeError:
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            self.hf_model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

        if eff_quant != "4bit" and not eff_dev.startswith("cuda"):
            self.hf_model = self.hf_model.to(eff_dev)
        self.hf_model.eval()
        gc.collect()
        if eff_dev.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

        eos_ids: List[int] = []
        raw_eos = self.tokenizer.eos_token_id
        if isinstance(raw_eos, int) and raw_eos >= 0:
            eos_ids.append(int(raw_eos))
        elif isinstance(raw_eos, (list, tuple)):
            eos_ids.extend(int(x) for x in raw_eos if isinstance(x, int) and x >= 0)
        eot_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        if isinstance(eot_id, int) and eot_id >= 0 and eot_id != unk_id and eot_id not in eos_ids:
            eos_ids.append(int(eot_id))
        self.eos_token_ids = eos_ids

    def _format_messages(self, messages: List[Dict[str, str]]) -> str:
        assert self.tokenizer is not None
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return str(prompt) + self.assistant_prefill
        chunks = [f"[{m['role'].upper()}]\n{m['content']}" for m in messages]
        chunks.append("[ASSISTANT]\n" + self.assistant_prefill)
        return "\n\n".join(chunks)

    def _generate_live(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: Optional[float],
    ) -> Tuple[str, int, int, float, str]:
        t0 = time.perf_counter()
        if self._backend is not None:
            raw_text, pt, ct = self._backend.generate(
                messages,
                max_new_tokens=max_tokens,
                temperature=temperature,
                assistant_prefill=self.assistant_prefill,
            )
            return str(raw_text), int(pt), int(ct), time.perf_counter() - t0, "stop"

        import torch

        assert self.tokenizer is not None and self.hf_model is not None
        prompt_text = self._format_messages(messages)
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        target_dev = next(self.hf_model.parameters()).device
        inputs = {k: v.to(target_dev) for k, v in inputs.items()}
        pt = int(inputs["input_ids"].shape[1])

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(max_tokens),
            "pad_token_id": int(self.tokenizer.pad_token_id),
        }
        if self.eos_token_ids:
            gen_kwargs["eos_token_id"] = self.eos_token_ids if len(self.eos_token_ids) > 1 else self.eos_token_ids[0]
        if float(temperature) > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
            if top_p is not None:
                gen_kwargs["top_p"] = float(top_p)
        else:
            gen_kwargs["do_sample"] = False
            if getattr(self.hf_model, "generation_config", None) is not None:
                cfg = self.hf_model.generation_config
                if getattr(cfg, "do_sample", False):
                    cfg.do_sample = False
                if hasattr(cfg, "temperature"):
                    cfg.temperature = None
                if hasattr(cfg, "top_p"):
                    cfg.top_p = None
                if hasattr(cfg, "top_k"):
                    cfg.top_k = None

        with torch.inference_mode():
            out_ids = self.hf_model.generate(**inputs, **gen_kwargs)
        gen_ids = out_ids[0, pt:]
        ct = int(gen_ids.shape[0])
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        finish_reason = "length" if ct >= int(max_tokens) else "stop"
        return str(raw_text), pt, ct, time.perf_counter() - t0, finish_reason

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
        """Execute one local HF causal-LM JSON adjudication call."""
        _ = use_json_mode_override
        if bucket is not None:
            est_toks = estimate_tokens(sys_msg, user_msg, est_completion_tokens)
            if not bucket.can_spend(est_toks):
                return None

        eff_max_tokens = self.max_tokens if max_tokens_override is None else int(max_tokens_override)
        eff_temp = self.temperature if temperature_override is None else float(temperature_override)
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]
        req_payload: Dict[str, Any] = {
            "engine": "local_hf_llm_v1",
            "model": self.model_id,
            "precision": self.precision_tag,
            "temperature": eff_temp,
            "max_new_tokens": eff_max_tokens,
            "assistant_prefill": self.assistant_prefill,
            "messages": messages,
        }
        if top_p_override is not None:
            req_payload["top_p"] = float(top_p_override)
        if cache_salt is not None:
            req_payload["cache_salt"] = str(cache_salt)
        req_hash = canonical_request_hash(req_payload)

        cached = self.ledger.lookup_cache(req_hash) if self.ledger is not None else None
        if cached is not None:
            self.pair_cache_hits += 1
            self.cached_calls += 1
            parsed = cached["response"]
            pt = int(cached["prompt_tokens"])
            ct = int(cached["completion_tokens"])
            latency = 0.0
            status = "CACHED_REPLAY"
            if self.ledger is not None:
                self.ledger.log_call(
                    request_id=request_id,
                    block_id=block_id,
                    strategy=strategy,
                    query_type=query_type,
                    model=self.model,
                    request_hash=req_hash,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_sec=0.0,
                    status=status,
                    response_payload=parsed,
                    from_cache=True,
                    usage_missing=False,
                )
        else:
            self.pair_cache_misses += 1
            self.live_calls += 1
            raw_text, pt, ct, latency, finish_reason = self._generate_live(
                messages, eff_max_tokens, eff_temp, top_p_override
            )
            try:
                parsed = _extract_json(raw_text)
                status = "OK"
            except Exception as parse_exc:
                parsed = {
                    "error": str(parse_exc),
                    "finish_reason": finish_reason,
                    "raw_snippet": raw_text[:140],
                }
                status = f"PARSE_ERROR:{type(parse_exc).__name__}"
            if self.ledger is not None:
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
                    from_cache=False,
                    usage_missing=False,
                )

        if bucket is not None:
            bucket.record_spend(pt, ct)
        return parsed, pt, ct, latency, status


class OllamaLocalLLMClient:
    """Native Ollama client supporting no-think chat, raw DeepSeek-R1 prefill, and JSON schema modes."""

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_DEEPSEEK_MODEL,
        ledger: Optional[TokenLedger] = None,
        host: str = "http://127.0.0.1:11434",
        request_mode: str = "chat_nothink_plain",
        enable_thinking: bool = False,
        use_json_mode: Optional[bool] = None,
        temperature: float = 0.0,
        max_tokens: int = 128,
        num_ctx: int = 4096,
        timeout_sec: float = 120.0,
        keep_alive: str = "30m",
        http_fn: Optional[Callable[[str, Dict[str, Any], float], Dict[str, Any]]] = None,
    ) -> None:
        if request_mode not in OLLAMA_REQUEST_MODES:
            raise ValueError(
                f"Unsupported Ollama request_mode={request_mode!r}; expected one of {OLLAMA_REQUEST_MODES}"
            )
        self.model = model
        self.model_id = model
        self.ledger = ledger
        self.host = str(host).rstrip("/")
        self.request_mode = str(request_mode)
        self.enable_thinking = bool(enable_thinking)
        if use_json_mode is None:
            self.use_json_mode = self.request_mode in ("chat_nothink_schema", "chat_nothink_json")
        else:
            self.use_json_mode = bool(use_json_mode)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.num_ctx = int(num_ctx)
        self.timeout_sec = float(timeout_sec)
        self.keep_alive = str(keep_alive)
        self._http_fn = http_fn
        self.precision_tag = "ollama_gguf"
        self.pair_cache_hits = 0
        self.pair_cache_misses = 0
        self.cached_calls = 0
        self.live_calls = 0
        self.total_thinking_chars = 0

    def _post_chat(
        self,
        messages: List[Dict[str, str]],
        use_json_mode: bool,
        max_tokens: int,
        temperature: float,
        top_p: Optional[float],
        max_retries: int = 5,
    ) -> Tuple[str, str, int, int, float, str, bool]:
        options: Dict[str, Any] = {
            "temperature": float(temperature),
            "num_predict": int(max_tokens),
            "num_ctx": int(self.num_ctx),
        }
        if top_p is not None:
            options["top_p"] = float(top_p)

        mode = self.request_mode
        if mode == "generate_raw_prefill":
            url = f"{self.host}/api/generate"
            sys_txt = "\n\n".join(m["content"] for m in messages if m.get("role") == "system").strip()
            user_txt = "\n\n".join(m["content"] for m in messages if m.get("role") == "user").strip()
            raw_prompt = (
                f"{DEEPSEEK_R1_RAW_BOS}{sys_txt}{DEEPSEEK_R1_RAW_USER}{user_txt}"
                f"{DEEPSEEK_R1_RAW_ASST}<think>\n\n</think>\n\n"
            )
            gen_options = {
                **options,
                "stop": [DEEPSEEK_R1_RAW_EOS, "<|im_end|>", "<|endoftext|>"],
            }
            payload: Dict[str, Any] = {
                "model": self.model,
                "prompt": raw_prompt,
                "raw": True,
                "stream": False,
                "keep_alive": self.keep_alive,
                "options": gen_options,
            }
        else:
            url = f"{self.host}/api/chat"
            chat_msgs = (
                list(messages) + [{"role": "assistant", "content": "<think>\n\n</think>\n\n"}]
                if mode == "chat_assistant_prefill"
                else messages
            )
            payload = {
                "model": self.model,
                "messages": chat_msgs,
                "think": self.enable_thinking,
                "stream": False,
                "keep_alive": self.keep_alive,
                "options": options,
            }
            if mode == "chat_nothink_schema":
                payload["format"] = OLLAMA_MATCHES_JSON_SCHEMA
            elif mode == "chat_nothink_json" or (mode == "chat_nothink_plain" and use_json_mode):
                payload["format"] = "json"

        last_exc: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                if self._http_fn is not None:
                    body = self._http_fn(url, payload, self.timeout_sec)
                else:
                    req = urllib.request.Request(
                        url,
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                latency = time.perf_counter() - t0
                if mode == "generate_raw_prefill":
                    content = str(body.get("response") or "")
                    thinking = str(body.get("thinking") or "")
                else:
                    msg = body.get("message") or {}
                    content = str(msg.get("content") or "")
                    thinking = str(msg.get("thinking") or "")
                done_reason = str(body.get("done_reason") or ("stop" if body.get("done", True) else ""))
                pt = int(body.get("prompt_eval_count") or 0)
                ct = int(body.get("eval_count") or 0)
                usage_missing = (pt == 0) or (bool(content) and ct == 0)
                return content, thinking, pt, ct, latency, done_reason, usage_missing
            except urllib.error.HTTPError as he:
                last_exc = he
                if he.code == 400 and "format" in payload:
                    payload.pop("format", None)
                    continue
                if attempt < max_retries:
                    time.sleep(min(10.0, 1.5 * (attempt + 1)))
                    continue
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(min(10.0, 1.5 * (attempt + 1)))
                    continue
                raise
        raise last_exc  # type: ignore[misc]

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
        """Execute one cached or live Ollama verification call."""
        if bucket is not None:
            est_toks = estimate_tokens(sys_msg, user_msg, est_completion_tokens)
            if not bucket.can_spend(est_toks):
                return None

        eff_max_tokens = self.max_tokens if max_tokens_override is None else int(max_tokens_override)
        eff_temp = self.temperature if temperature_override is None else float(temperature_override)
        eff_json = self.use_json_mode if use_json_mode_override is None else bool(use_json_mode_override)
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]
        req_payload: Dict[str, Any] = {
            "engine": "ollama_chat_v2",
            "request_mode": self.request_mode,
            "model": self.model,
            "think": self.enable_thinking,
            "format": "schema" if self.request_mode == "chat_nothink_schema" else ("json" if eff_json else None),
            "temperature": eff_temp,
            "max_tokens": eff_max_tokens,
            "num_ctx": self.num_ctx,
            "messages": messages,
        }
        if top_p_override is not None:
            req_payload["top_p"] = float(top_p_override)
        if cache_salt is not None:
            req_payload["cache_salt"] = str(cache_salt)
        req_hash = canonical_request_hash(req_payload)

        cached = self.ledger.lookup_cache(req_hash) if self.ledger is not None else None
        if cached is not None:
            self.pair_cache_hits += 1
            self.cached_calls += 1
            parsed = cached["response"]
            pt = int(cached["prompt_tokens"])
            ct = int(cached["completion_tokens"])
            usage_missing = bool(cached.get("usage_missing", False))
            latency = 0.0
            status = "CACHED_REPLAY|USAGE_MISSING" if usage_missing else "CACHED_REPLAY"
            if self.ledger is not None:
                self.ledger.log_call(
                    request_id=request_id,
                    block_id=block_id,
                    strategy=strategy,
                    query_type=query_type,
                    model=self.model,
                    request_hash=req_hash,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_sec=0.0,
                    status=status,
                    response_payload=parsed,
                    from_cache=True,
                    usage_missing=usage_missing,
                )
        else:
            self.pair_cache_misses += 1
            self.live_calls += 1
            pt, ct, latency = 0, 0, 0.0
            usage_missing = False
            try:
                raw_text, thinking, pt, ct, latency, done_reason, usage_missing = self._post_chat(
                    messages, eff_json, eff_max_tokens, eff_temp, top_p_override
                )
                self.total_thinking_chars += len(thinking)
                if pt == 0:
                    pt = max(1, int((len(sys_msg) + len(user_msg)) / EST_CHARS_PER_TOKEN))
                if ct == 0 and raw_text:
                    ct = max(1, int(len(raw_text) / EST_CHARS_PER_TOKEN))
                try:
                    parsed = _extract_json(raw_text)
                    status = "OK"
                except Exception as parse_exc:
                    parsed = {
                        "error": str(parse_exc),
                        "finish_reason": done_reason,
                        "raw_snippet": raw_text[:140],
                        "thinking_chars": len(thinking),
                        "thinking_snippet": thinking[:140],
                    }
                    status = f"PARSE_ERROR:{type(parse_exc).__name__}"
                if usage_missing:
                    status = f"{status}|USAGE_MISSING"
                    if isinstance(parsed, dict):
                        parsed["usage_missing"] = True
            except Exception as http_exc:
                parsed = {"error": str(http_exc)}
                status = f"HTTP_ERROR:{type(http_exc).__name__}"

            if self.ledger is not None:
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
                    from_cache=False,
                    usage_missing=usage_missing,
                )

        if bucket is not None:
            bucket.record_spend(pt, ct)
        return parsed, pt, ct, latency, status


class BgeRerankerScorer:
    """HuggingFace sequence-classification scorer for `BAAI/bge-reranker-v2-m3`."""

    def __init__(
        self,
        model_id: str = DEFAULT_BGE_RERANKER_MODEL,
        device: Optional[str] = None,
        dtype: Optional[Any] = None,
        clean_inputs: bool = True,
        backend: Optional[Any] = None,
    ) -> None:
        self.model_id = model_id
        self.clean_inputs = bool(clean_inputs)
        self._backend = backend

        if backend is not None:
            self.device = device or "mock"
            self.precision_tag = str(getattr(backend, "precision_tag", "mock"))
            self.tokenizer = None
            self.model = None
            return

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        has_cuda = bool(torch.cuda.is_available())
        self.device = device or ("cuda" if has_cuda else "cpu")
        if dtype is not None:
            self.dtype = dtype
        elif str(self.device).startswith("cuda"):
            self.dtype = torch.float16
        else:
            self.dtype = torch.float32
        self.precision_tag = "fp16" if self.dtype == torch.float16 else ("bf16" if self.dtype == torch.bfloat16 else "fp32")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(model_id, dtype=self.dtype).to(self.device).eval()
        except TypeError:
            self.model = (
                AutoModelForSequenceClassification.from_pretrained(model_id, torch_dtype=self.dtype)
                .to(self.device)
                .eval()
            )

    def _prepare_pair(self, anchor_txt: str, cand_txt: str) -> Tuple[str, str]:
        if self.clean_inputs:
            return _clean_pair_side(anchor_txt), _clean_pair_side(cand_txt)
        return anchor_txt.strip(), cand_txt.strip()

    def score_pairs_detailed(
        self,
        pairs: Sequence[Tuple[str, str]],
        instruction: str = "",
        max_length: int = 1024,
        batch_size: int = 32,
    ) -> List[Tuple[float, int, bool]]:
        """Score pairs and return `(sigmoid_prob, unpadded_tokens, was_truncated)`."""
        _ = instruction
        if not pairs:
            return []
        cleaned_pairs = [self._prepare_pair(a, c) for a, c in pairs]

        if self._backend is not None:
            return [
                (float(p), int(toks), bool(tr))
                for p, toks, tr in self._backend.score_pairs(cleaned_pairs, max_length=int(max_length))
            ]

        import torch

        assert self.tokenizer is not None and self.model is not None
        eff_max = int(max_length)
        results: List[Tuple[float, int, bool]] = []
        with torch.inference_mode():
            for start in range(0, len(cleaned_pairs), int(batch_size)):
                chunk = cleaned_pairs[start : start + int(batch_size)]
                queries = [a for a, _ in chunk]
                docs = [c for _, c in chunk]

                raw_enc = self.tokenizer(
                    queries, docs, padding=False, truncation=False, return_attention_mask=False
                )
                tok_lens: List[int] = []
                truncs: List[bool] = []
                for ids in raw_enc["input_ids"]:
                    tr = len(ids) > eff_max
                    tok_lens.append(min(len(ids), eff_max))
                    truncs.append(tr)

                inputs = self.tokenizer(
                    queries,
                    docs,
                    padding=True,
                    truncation=True,
                    max_length=eff_max,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
                logits = self.model(**inputs, return_dict=True).logits.view(-1).float()
                probs = torch.sigmoid(logits).cpu().tolist()
                for p, tlen, tr in zip(probs, tok_lens, truncs):
                    results.append((float(p), int(tlen), bool(tr)))
        return results


class MxbaiRerankV2Scorer:
    """HuggingFace causal-LM scorer for `mixedbread-ai/mxbai-rerank-base-v2`."""

    def __init__(
        self,
        model_id: str = DEFAULT_MXBAI_RERANKER_MODEL,
        device: Optional[str] = None,
        dtype: Optional[Any] = None,
        clean_inputs: bool = True,
        backend: Optional[Any] = None,
    ) -> None:
        self.model_id = model_id
        self.clean_inputs = bool(clean_inputs)
        self._backend = backend

        if backend is not None:
            self.device = device or "mock"
            self.precision_tag = str(getattr(backend, "precision_tag", "mock"))
            self.tokenizer = None
            self.model = None
            self.token_false_id = 0
            self.token_true_id = 1
            self.prefix_tokens: List[int] = []
            self.suffix_tokens: List[int] = []
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        has_cuda = bool(torch.cuda.is_available())
        self.device = device or ("cuda" if has_cuda else "cpu")
        if dtype is not None:
            self.dtype = dtype
        elif str(self.device).startswith("cuda"):
            self.dtype = torch.float16
        else:
            self.dtype = torch.float32
        self.precision_tag = "fp16" if self.dtype == torch.float16 else ("bf16" if self.dtype == torch.bfloat16 else "fp32")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=self.dtype).to(self.device).eval()
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=self.dtype).to(self.device).eval()

        zero_ids = self.tokenizer.encode("0", add_special_tokens=False)
        one_ids = self.tokenizer.encode("1", add_special_tokens=False)
        assert len(zero_ids) == 1 and len(one_ids) == 1, f"Unexpected '0'/'1' token ids: {zero_ids}, {one_ids}"
        self.token_false_id = int(zero_ids[0])
        self.token_true_id = int(one_ids[0])
        self.prefix_tokens = self.tokenizer.encode(MXBAI_PREFIX_TEXT, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(MXBAI_SUFFIX_TEXT, add_special_tokens=False)

    @staticmethod
    def format_pair(
        anchor_txt: str,
        cand_txt: str,
        instruction: str = EVENT_INSTRUCT,
        clean_inputs: bool = True,
    ) -> str:
        """Format a pair matching the `mxbai-rerank-v2` user block body."""
        q = _clean_pair_side(anchor_txt) if clean_inputs else anchor_txt.strip()
        d = _clean_pair_side(cand_txt) if clean_inputs else cand_txt.strip()
        inst = instruction.strip()
        if inst:
            return f"instruction: {inst}\nquery: {q}\ndocument: {d}"
        return f"query: {q}\ndocument: {d}"

    def score_pairs_detailed(
        self,
        pairs: Sequence[Tuple[str, str]],
        instruction: str = EVENT_INSTRUCT,
        max_length: int = 2048,
        batch_size: int = 16,
    ) -> List[Tuple[float, int, bool]]:
        """Score pairs via 2-way log-softmax over tokens `\"0\"` and `\"1\"`."""
        if not pairs:
            return []

        if self._backend is not None:
            formatted = [
                self.format_pair(a, c, instruction=instruction, clean_inputs=self.clean_inputs)
                for a, c in pairs
            ]
            return [
                (float(p), int(toks), bool(tr))
                for p, toks, tr in self._backend.score_texts(formatted, max_length=int(max_length))
            ]

        import torch

        assert self.tokenizer is not None and self.model is not None
        max_body_len = max(64, int(max_length) - len(self.prefix_tokens) - len(self.suffix_tokens))
        results: List[Tuple[float, int, bool]] = []

        with torch.inference_mode():
            for start in range(0, len(pairs), int(batch_size)):
                chunk = pairs[start : start + int(batch_size)]
                texts = [
                    self.format_pair(a, c, instruction=instruction, clean_inputs=self.clean_inputs)
                    for a, c in chunk
                ]
                raw_ids = self.tokenizer(
                    texts, padding=False, truncation=False, return_attention_mask=False
                )["input_ids"]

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

                inputs = self.tokenizer.pad({"input_ids": wrapped_ids}, padding=True, return_tensors="pt")
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
                logits = self.model(**inputs).logits[:, -1, :]
                false_v = logits[:, self.token_false_id].float()
                true_v = logits[:, self.token_true_id].float()
                probs = torch.nn.functional.log_softmax(torch.stack([false_v, true_v], dim=1), dim=1)[:, 1].exp()
                for p, tok_len, tr in zip(probs.cpu().tolist(), pair_toks, pair_truncs):
                    results.append((float(p), int(tok_len), bool(tr)))
        return results
