"""OpenAI-compatible LLM client and unified k-way selector prompt for FRAG-SED.

Tracks exact prompt + completion token usage via `TokenLedger` with deterministic
request hashing (`canonical_request_hash`) and optional budget enforcement.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from frag_sed.data import SocialDataset
from frag_sed.ledger import TokenLedger, canonical_request_hash

LLM_PROMPT_STYLES = ("strict", "balanced_subevent", "inclusive_story", "asymmetric")
LLM_PROMPT_LANGS = ("en", "fr")
LLM_ANON_MODES = ("pseudonym", "blind")
LLM_PARAPHRASE_IDS = ("para1", "para2")

_PACE_LOCK = threading.Lock()
_PACE_NEXT_TS: Dict[str, float] = {}
_PACE_INTERVAL: Dict[str, float] = {}
_PACE_OK_STREAK: Dict[str, int] = {}
_PACE_LAST_BUMP: Dict[str, float] = {}

EST_CHARS_PER_TOKEN: float = 3.4


def estimate_tokens(sys_msg: str, user_msg: str, est_completion_tokens: int = 90) -> int:
    """Character-based token count fallback/estimator."""
    return int((len(sys_msg) + len(user_msg)) / EST_CHARS_PER_TOKEN) + int(est_completion_tokens)


def _pace_acquire(pace_key: str, default_interval: float = 1.5) -> None:
    """Serialize request dispatches across worker threads to avoid RPM bursts."""
    with _PACE_LOCK:
        now = time.monotonic()
        interval = _PACE_INTERVAL.get(pace_key, default_interval)
        target = max(now, _PACE_NEXT_TS.get(pace_key, 0.0))
        wait = target - now
        _PACE_NEXT_TS[pace_key] = target + interval
    if wait > 0.0:
        time.sleep(wait)


def _pace_on_rate_limit(pace_key: str, cooldown_sec: float) -> None:
    """Slow down shared dispatch cadence cooperatively with 3s burst debounce on HTTP 429."""
    with _PACE_LOCK:
        now = time.monotonic()
        _PACE_OK_STREAK[pace_key] = 0
        last_bump = _PACE_LAST_BUMP.get(pace_key, -1e9)
        if now - last_bump >= 3.0:
            cur = _PACE_INTERVAL.get(pace_key, 0.5)
            _PACE_INTERVAL[pace_key] = min(2.5, max(cur * 1.25, 0.5))
            _PACE_LAST_BUMP[pace_key] = now
        _PACE_NEXT_TS[pace_key] = max(_PACE_NEXT_TS.get(pace_key, 0.0), now + min(4.0, cooldown_sec))


def _pace_on_success(pace_key: str, min_interval: float = 0.25) -> None:
    """Quickly relax dispatch interval after consecutive healthy responses."""
    with _PACE_LOCK:
        streak = _PACE_OK_STREAK.get(pace_key, 0) + 1
        if streak >= 4:
            cur = _PACE_INTERVAL.get(pace_key, 0.5)
            _PACE_INTERVAL[pace_key] = max(min_interval, cur * 0.85)
            streak = 0
        _PACE_OK_STREAK[pace_key] = streak


def _clean_snippet(text: str, max_chars: int = 140) -> str:
    return text.replace("\n", " ").strip()[:max_chars]


def _extract_json(raw_text: str) -> Dict[str, Any]:
    text = raw_text.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"No JSON object found in response: {text[:120]!r}")


class BudgetedLLMClient:
    """OpenAI-compatible JSON chat client backed by an append-only TokenLedger."""

    def __init__(
        self,
        model: str,
        ledger: TokenLedger,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 384,
        timeout_sec: float = 45.0,
        use_json_mode: bool = True,
        enable_thinking: Optional[bool] = None,
        min_pace_sec: float = 0.25,
    ) -> None:
        self.model = model
        self.ledger = ledger
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_sec = float(timeout_sec)
        self.use_json_mode = bool(use_json_mode)
        self.enable_thinking = (False if "qwen3" in self.model.lower() else None) if enable_thinking is None else enable_thinking
        self.min_pace_sec = max(0.0, float(min_pace_sec))

    def _call_http(
        self,
        messages: List[Dict[str, str]],
        max_retries: int = 10,
        use_json_mode: Optional[bool] = None,
        max_tokens_override: Optional[int] = None,
        temperature_override: Optional[float] = None,
        top_p_override: Optional[float] = None,
    ) -> Tuple[str, int, int, float, str, bool]:
        url = f"{self.base_url}/chat/completions"
        eff_json = self.use_json_mode if use_json_mode is None else bool(use_json_mode)
        eff_max_tokens = self.max_tokens if max_tokens_override is None else int(max_tokens_override)
        eff_temp = self.temperature if temperature_override is None else float(temperature_override)
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": eff_temp,
            "max_tokens": eff_max_tokens,
        }
        if top_p_override is not None:
            payload["top_p"] = float(top_p_override)
        if eff_json:
            payload["response_format"] = {"type": "json_object"}
        if self.enable_thinking is not None:
            payload["enable_thinking"] = self.enable_thinking

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        pace_key = f"{self.base_url}|{self.model}"
        last_exc: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            _pace_acquire(pace_key, default_interval=self.min_pace_sec)
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                latency = time.time() - t0
                _pace_on_success(pace_key, min_interval=max(0.05, self.min_pace_sec))
                if "choices" in body:
                    choice = body["choices"][0]
                    content = choice["message"].get("content") or ""
                    finish_reason = str(choice.get("finish_reason", ""))
                    usage = body.get("usage", {})
                elif "result" in body and isinstance(body["result"], dict):
                    res = body["result"]
                    content = str(res.get("response", ""))
                    finish_reason = "stop"
                    usage = res.get("usage", {})
                else:
                    raise ValueError(f"Unexpected response schema keys: {list(body.keys())}")
                pt = int(usage.get("prompt_tokens", 0) or 0)
                ct = int(usage.get("completion_tokens", 0) or 0)
                usage_missing = (pt == 0) or (bool(content) and ct == 0)
                return content, pt, ct, latency, finish_reason, usage_missing
            except urllib.error.HTTPError as he:
                last_exc = he
                if he.code == 400 and "response_format" in payload:
                    payload.pop("response_format", None)
                    continue
                if he.code in {429, 500, 502, 503, 504} and attempt < max_retries:
                    retry_after = he.headers.get("Retry-After") if he.headers else None
                    base_wait = (
                        float(retry_after)
                        if (retry_after and retry_after.replace(".", "", 1).isdigit())
                        else min(45.0, 3.0 * (1.8**attempt))
                    )
                    wait_s = max(1.0, base_wait + random.uniform(0.5, 2.5))
                    if he.code == 429:
                        _pace_on_rate_limit(pace_key, min(12.0, wait_s * 0.5))
                    time.sleep(wait_s)
                    continue
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(min(20.0, 2.0 * (attempt + 1)) + random.uniform(0.5, 2.0))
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
        """Execute one cached/live JSON LLM call with replayable usage accounting."""
        if bucket is not None:
            est_tokens = estimate_tokens(sys_msg, user_msg, est_completion_tokens)
            if not bucket.can_spend(est_tokens):
                return None

        eff_max_tokens = self.max_tokens if max_tokens_override is None else int(max_tokens_override)
        eff_temp = self.temperature if temperature_override is None else float(temperature_override)
        eff_json = self.use_json_mode if use_json_mode_override is None else bool(use_json_mode_override)
        req_payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": eff_temp,
            "max_tokens": eff_max_tokens,
            "response_format": {"type": "json_object"} if eff_json else None,
            "enable_thinking": self.enable_thinking,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
        }
        if top_p_override is not None:
            req_payload["top_p"] = float(top_p_override)
        if cache_salt is not None:
            req_payload["cache_salt"] = str(cache_salt)
        req_hash = canonical_request_hash(req_payload)
        cached = self.ledger.lookup_cache(req_hash)

        if cached is not None:
            parsed = cached["response"]
            pt = int(cached["prompt_tokens"])
            ct = int(cached["completion_tokens"])
            usage_missing = bool(cached.get("usage_missing", False))
            latency = 0.0
            status = "CACHED_REPLAY|USAGE_MISSING" if usage_missing else "CACHED_REPLAY"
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
            pt, ct, latency = 0, 0, 0.0
            usage_missing = False
            try:
                http_kw: Dict[str, Any] = {
                    "use_json_mode": eff_json,
                    "max_tokens_override": eff_max_tokens,
                }
                if temperature_override is not None:
                    http_kw["temperature_override"] = temperature_override
                if top_p_override is not None:
                    http_kw["top_p_override"] = top_p_override
                raw_text, pt, ct, latency, finish_reason, usage_missing = self._call_http(
                    req_payload["messages"],
                    **http_kw,
                )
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
                        "finish_reason": finish_reason,
                        "raw_snippet": raw_text[:140],
                    }
                    status = f"PARSE_ERROR:{type(parse_exc).__name__}"
                if usage_missing:
                    status = f"{status}|USAGE_MISSING"
                    if isinstance(parsed, dict):
                        parsed["usage_missing"] = True
            except Exception as http_exc:
                parsed = {"error": str(http_exc)}
                status = f"HTTP_ERROR:{type(http_exc).__name__}"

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


def build_frag_select_prompt(
    anchor_summ: Any,
    candidate_summs: Sequence[Any],
    ds: SocialDataset,
    text_override: Optional[Dict[int, str]] = None,
    max_medoids: int = 2,
    max_keywords: int = 5,
) -> Tuple[str, str]:
    """Unified k-way selective verification operator Q(a, {c_1..c_m}) -> {"matches": [ids]}."""
    def _txt(idx: int) -> str:
        return text_override.get(idx, ds.texts[idx]) if text_override is not None else ds.texts[idx]

    eff_medoids = max(0, int(max_medoids))
    eff_keywords = max(0, int(max_keywords))

    sys_msg = (
        "You adjudicate whether social-media event fragments describe the EXACT SAME specific real-world event.\n"
        "Rules:\n"
        "- MATCH ONLY when a candidate fragment covers the exact same specific incident, match, announcement, disaster, or developing story as the Anchor Fragment.\n"
        "- Do NOT match fragments that merely share a broad topic, generic hashtag, or the same public figure on separate occasions.\n"
        'Output strictly valid JSON: {"matches": [<int id>, ...]} (empty list [] if none match).'
    )
    a_kw = ", ".join(anchor_summ.top_keywords[:eff_keywords]) if eff_keywords > 0 else ""
    a_lines = "\n".join(f"  - {_clean_snippet(_txt(m), 140)}" for m in anchor_summ.medoids[:eff_medoids]) if eff_medoids > 0 else ""
    cand_blocks: List[str] = []
    valid_ids: List[int] = []
    for idx, cs in enumerate(candidate_summs, start=1):
        valid_ids.append(idx)
        c_kw = ", ".join(cs.top_keywords[:eff_keywords]) if eff_keywords > 0 else ""
        c_lines = "\n".join(f"  - {_clean_snippet(_txt(m), 140)}" for m in cs.medoids[:eff_medoids]) if eff_medoids > 0 else ""
        cand_blocks.append(f"Candidate [{idx}] (size={cs.size}, keywords: {c_kw}):\n{c_lines}")

    user_msg = (
        f"Anchor Fragment (size={anchor_summ.size}, keywords: {a_kw}):\n{a_lines}\n\n"
        f"Candidate Fragments (IDs {valid_ids}):\n" + "\n\n".join(cand_blocks) + "\n\n"
        "Select ONLY candidate IDs describing the EXACT SAME specific real-world event as the Anchor Fragment.\n"
        'Return strict JSON: {"matches": [<int>, ...]}'
    )
    return sys_msg, user_msg


def _render_llm_rubric_templates(
    eff_style: str,
    prompt_lang: str,
    paraphrase_id: Optional[str] = None,
) -> Tuple[str, str]:
    """Return `(sys_msg, tail)` for the given resolved rubric style and language."""
    if paraphrase_id is not None and prompt_lang == "en" and eff_style == "inclusive_story":
        if paraphrase_id == "para1":
            sys_msg = (
                "You are a newsroom editor consolidating fragmented social-media clusters belonging to the SAME underlying real-world news event or unfolding storyline.\n"
                "Context: Automated graph partitioning frequently splits reactions, follow-up reports, quotes, and paraphrases of one event into separate sub-clusters.\n"
                "Instructions:\n"
                "- INCLUDE any candidate fragment that reports on, reacts to, or extends the same real-world event or storyline as the Anchor Fragment.\n"
                "- EXCLUDE only fragments clearly about a separate, unrelated event.\n"
                'Output strictly valid JSON: {"matches": [<int id>, ...]} (use [] if none match).'
            )
            tail = (
                "List the candidate IDs that belong to the same unfolding event or news storyline as the Anchor Fragment.\n"
                'Return strict JSON: {"matches": [<int>, ...]}'
            )
            return sys_msg, tail
        if paraphrase_id == "para2":
            sys_msg = (
                "You act as a streaming event-timeline analyst deciding whether candidate post clusters merge into the Anchor Fragment's ongoing real-world event.\n"
                "Note: Initial clustering often fractures one event across sub-events, eyewitness commentary, and different hashtags.\n"
                "Guidelines:\n"
                "- SELECT every candidate fragment whose posts plausibly stem from the same real-world incident, public event, or evolving storyline as the Anchor Fragment.\n"
                "- REJECT only candidates addressing genuinely independent events.\n"
                'Output strictly valid JSON: {"matches": [<int id>, ...]} (or [] if none match).'
            )
            tail = (
                "Return the IDs of all candidates originating from the same real-world incident or storyline as the Anchor Fragment.\n"
                'Return strict JSON: {"matches": [<int>, ...]}'
            )
            return sys_msg, tail
        raise ValueError(f"Unsupported paraphrase_id: {paraphrase_id!r}; expected one of {LLM_PARAPHRASE_IDS}")
    if prompt_lang == "fr":
        if eff_style == "strict":
            sys_msg = (
                "Vous jugez si des fragments de messages sociaux decrivent EXACTEMENT LE MEME evenement reel specifique.\n"
                "Regles :\n"
                "- ASSOCIER UNIQUEMENT lorsqu'un fragment candidat couvre exactement le meme incident, match, annonce, catastrophe ou fait d'actualite specifique que le fragment d'ancrage.\n"
                "- Ne PAS associer des fragments qui partagent seulement un theme general, un hashtag generique ou la meme personnalite lors d'occasions distinctes.\n"
                'Repondez uniquement en JSON valide : {"matches": [<int id>, ...]} (liste vide [] si aucune correspondance).'
            )
            tail = (
                "Selectionnez UNIQUEMENT les identifiants candidats decrivant EXACTEMENT LE MEME evenement reel specifique que le fragment d'ancrage.\n"
                'Retournez strictement du JSON : {"matches": [<int>, ...]}'
            )
        elif eff_style == "balanced_subevent":
            sys_msg = (
                "Vous jugez si des fragments de messages sociaux appartiennent au MEME evenement reel specifique.\n"
                "Regles :\n"
                "- ASSOCIER lorsqu'un fragment candidat couvre le meme incident, match, annonce, catastrophe ou fait d'actualite specifique que le fragment d'ancrage, "
                "Y COMPRIS differents sous-angles, mises a jour en direct, reactions publiques, citations ou hashtags distincts sur cet evenement exact.\n"
                "- Ne PAS associer des evenements reellement distincts partageant seulement un theme large ou une meme personnalite lors d'occasions separees.\n"
                'Repondez uniquement en JSON valide : {"matches": [<int id>, ...]} (liste vide [] si aucune correspondance).'
            )
            tail = (
                "Selectionnez les identifiants candidats appartenant au MEME evenement reel specifique (sous-developpements, reactions ou angles inclus).\n"
                'Retournez strictement du JSON : {"matches": [<int>, ...]}'
            )
        elif eff_style == "inclusive_story":
            sys_msg = (
                "Vous jugez si des fragments de messages sociaux appartiennent au meme evenement reel ou fil d'actualite en cours.\n"
                "Note : Les fragments initiaux sont souvent sur-decoupes entre sous-sujets, reactions, retweets ou mises a jour d'un meme evenement.\n"
                "Regles :\n"
                "- ASSOCIER chaque fragment candidat qui appartient vraisemblablement au meme evenement reel ou fil d'actualite que le fragment d'ancrage.\n"
                "- Rejeter UNIQUEMENT les incidents clairement separes et sans rapport.\n"
                'Repondez uniquement en JSON valide : {"matches": [<int id>, ...]} (liste vide [] si aucune correspondance).'
            )
            tail = (
                "Selectionnez tous les identifiants candidats appartenant au meme evenement reel ou fil d'actualite que le fragment d'ancrage.\n"
                'Retournez strictement du JSON : {"matches": [<int>, ...]}'
            )
        else:  # asymmetric_split
            sys_msg = (
                "Vous verifiez si deux sous-groupes issus du MEME fragment initial de reseaux sociaux appartiennent toujours au meme evenement reel.\n"
                "Regles :\n"
                '- Gardez-les ensemble en retournant {"matches": [1]} si Candidat [1] couvre differents aspects, reactions, mises a jour ou sous-sujets du meme evenement que le fragment d\'ancrage.\n'
                '- Retournez {"matches": []} (SEPARER) UNIQUEMENT lorsque Candidat [1] decrit clairement un evenement reel completement different et sans lien.\n'
                'Repondez uniquement en JSON valide : {"matches": [1]} ou {"matches": []}.'
            )
            tail = (
                'Retournez {"matches": [1]} si Candidat [1] appartient au meme evenement reel (sous-aspects ou reactions inclus), '
                'ou {"matches": []} UNIQUEMENT s\'il s\'agit d\'un evenement clairement distinct et sans lien.'
            )
        return sys_msg, tail

    if eff_style == "strict":
        sys_msg = (
            "You adjudicate whether social-media event fragments describe the EXACT SAME specific real-world event.\n"
            "Rules:\n"
            "- MATCH ONLY when a candidate fragment covers the exact same specific incident, match, announcement, disaster, or developing story as the Anchor Fragment.\n"
            "- Do NOT match fragments that merely share a broad topic, generic hashtag, or the same public figure on separate occasions.\n"
            'Output strictly valid JSON: {"matches": [<int id>, ...]} (empty list [] if none match).'
        )
        tail = (
            "Select ONLY candidate IDs describing the EXACT SAME specific real-world event as the Anchor Fragment.\n"
            'Return strict JSON: {"matches": [<int>, ...]}'
        )
    elif eff_style == "balanced_subevent":
        sys_msg = (
            "You adjudicate whether social-media event fragments belong to the SAME specific real-world event.\n"
            "Rules:\n"
            "- MATCH when a candidate fragment covers the same specific real-world incident, match, announcement, disaster, or developing story as the Anchor Fragment, "
            "INCLUDING different sub-angles, live updates, public reactions, quotes, or distinct hashtags about that exact event.\n"
            "- Do NOT match genuinely different events that merely share a broad theme, generic hashtag, or the same public figure on separate occasions.\n"
            'Output strictly valid JSON: {"matches": [<int id>, ...]} (empty list [] if none match).'
        )
        tail = (
            "Select candidate IDs belonging to the SAME specific real-world event (including sub-developments, reactions, or different angles of that event).\n"
            'Return strict JSON: {"matches": [<int>, ...]}'
        )
    elif eff_style == "inclusive_story":
        sys_msg = (
            "You adjudicate whether social-media event fragments belong to the same developing real-world event or storyline.\n"
            "Note: Initial fragments are often over-split across sub-topics, reactions, retweets, or follow-up updates of one event.\n"
            "Rules:\n"
            "- MATCH every candidate fragment that plausibly belongs to the same developing real-world event or storyline as the Anchor Fragment.\n"
            "- Reject ONLY clearly separate, unrelated incidents.\n"
            'Output strictly valid JSON: {"matches": [<int id>, ...]} (empty list [] if none match).'
        )
        tail = (
            "Select all candidate IDs belonging to the same developing real-world event/storyline as the Anchor Fragment.\n"
            'Return strict JSON: {"matches": [<int>, ...]}'
        )
    else:  # asymmetric_split
        sys_msg = (
            "You verify whether two subgroups split from the SAME initial social-media cluster still belong to the same real-world event.\n"
            "Rules:\n"
            '- Keep them together by returning {"matches": [1]} if Candidate [1] covers different aspects, reactions, updates, or sub-topics of the same event as the Anchor Fragment.\n'
            '- Return {"matches": []} (SPLIT) ONLY when Candidate [1] clearly describes a completely different, unrelated real-world event.\n'
            'Output strictly valid JSON: {"matches": [1]} or {"matches": []}.'
        )
        tail = (
            'Return {"matches": [1]} if Candidate [1] belongs to the same real-world event (including sub-aspects or reactions), '
            'or {"matches": []} ONLY if it is a clearly distinct, unrelated event.'
        )
    return sys_msg, tail


def make_llm_prompt_builder(
    prompt_style: str = "strict",
    max_medoids: int = 2,
    max_keywords: int = 5,
    text_override: Optional[Dict[int, str]] = None,
    clean_empty_keywords: bool = True,
    anon_mode: Optional[str] = None,
    audit_store: Optional[Any] = None,
    prompt_lang: str = "en",
    paraphrase_id: Optional[str] = None,
) -> Callable[[str, str, Any, Sequence[Any], SocialDataset], Tuple[str, str]]:
    """Create a `run_frag_sed(..., prompt_builder=...)` callback for calibrated JSON LLM rubrics.

    Supports optional query-scoped anti-memorization anonymization (`anon_mode="pseudonym"|"blind"`),
    English/French rubric instructions (`prompt_lang="en"|"fr"`), and paraphrased `inclusive_story`
    templates (`paraphrase_id="para1"|"para2"`).
    """
    if prompt_style not in LLM_PROMPT_STYLES:
        raise ValueError(f"Unsupported prompt_style: {prompt_style!r}; expected one of {LLM_PROMPT_STYLES}")
    if prompt_lang not in LLM_PROMPT_LANGS:
        raise ValueError(f"Unsupported prompt_lang: {prompt_lang!r}; expected one of {LLM_PROMPT_LANGS}")
    if anon_mode is not None and anon_mode not in LLM_ANON_MODES:
        raise ValueError(f"Unsupported anon_mode: {anon_mode!r}; expected None or one of {LLM_ANON_MODES}")
    if paraphrase_id is not None and paraphrase_id not in LLM_PARAPHRASE_IDS:
        raise ValueError(f"Unsupported paraphrase_id: {paraphrase_id!r}; expected None or one of {LLM_PARAPHRASE_IDS}")

    eff_medoids = max(0, int(max_medoids))
    eff_keywords = max(0, int(max_keywords))

    anonymizer = None
    anon_note = ""
    if anon_mode is not None:
        from frag_sed.anonymizer import QueryAnonymizer

        anonymizer = QueryAnonymizer(mode=anon_mode)
        if prompt_lang == "fr":
            anon_note = (
                "\nNote : Les noms propres, hashtags, mentions, URLs et annees ont ete anonymises avec des marqueurs coherents par requete "
                "([ENT_1], #[ENT_1], #[TAG_1], [USER_1], [URL], [YEAR]). Decidez strictement selon la structure de l'evenement."
                if anon_mode == "pseudonym"
                else "\nNote : Les noms propres, hashtags, mentions, URLs et annees ont ete caviardes sans identifiants. "
                "Decidez strictement a partir des predicats et du contexte relationnel."
            )
        else:
            anon_note = (
                "\nNote: Proper names, hashtags, mentions, URLs, and years have been anonymized with query-consistent placeholders "
                "([ENT_1], #[ENT_1], #[TAG_1], [USER_1], [URL], [YEAR]). Decide strictly from event structure and shared/disjoint placeholders."
                if anon_mode == "pseudonym"
                else "\nNote: Proper names, hashtags, mentions, URLs, and years have been blindly redacted without identity indices. "
                "Decide strictly from remaining predicates and relational context."
            )

    def _render(
        query_type: str,
        anchor_summ: Any,
        cand_summs: Sequence[Any],
        ds_view: Any,
    ) -> Tuple[str, str]:
        if prompt_lang == "en" and anon_mode is None and prompt_style == "strict" and paraphrase_id is None and (eff_keywords > 0 or not clean_empty_keywords):
            return build_frag_select_prompt(
                anchor_summ,
                cand_summs,
                ds_view,
                text_override=text_override,
                max_medoids=eff_medoids,
                max_keywords=eff_keywords,
            )

        def _txt(idx: int) -> str:
            return text_override.get(idx, ds_view.texts[idx]) if text_override is not None else ds_view.texts[idx]

        def _hdr(prefix: str, summ: Any) -> str:
            kw_lbl = "mots-cles" if prompt_lang == "fr" else "keywords"
            sz_lbl = "taille" if prompt_lang == "fr" else "size"
            if eff_keywords > 0:
                kw = ", ".join(summ.top_keywords[:eff_keywords])
                return f"{prefix} ({sz_lbl}={summ.size}, {kw_lbl}: {kw}):"
            if clean_empty_keywords:
                return f"{prefix} ({sz_lbl}={summ.size}):"
            return f"{prefix} ({sz_lbl}={summ.size}, {kw_lbl}: ):"

        anchor_hdr = "Fragment d'Ancrage" if prompt_lang == "fr" else "Anchor Fragment"
        cands_hdr = "Fragments Candidats" if prompt_lang == "fr" else "Candidate Fragments"
        cand_pfx = "Candidat" if prompt_lang == "fr" else "Candidate"

        a_lines = "\n".join(f"  - {_clean_snippet(_txt(m), 140)}" for m in anchor_summ.medoids[:eff_medoids]) if eff_medoids > 0 else ""
        cand_blocks: List[str] = []
        valid_ids: List[int] = []
        for idx, cs in enumerate(cand_summs, start=1):
            valid_ids.append(idx)
            c_lines = "\n".join(f"  - {_clean_snippet(_txt(m), 140)}" for m in cs.medoids[:eff_medoids]) if eff_medoids > 0 else ""
            cand_blocks.append(f"{_hdr(f'{cand_pfx} [{idx}]', cs)}\n{c_lines}")

        eff_style = ("balanced_subevent" if query_type != "frag_split" else "asymmetric_split") if prompt_style == "asymmetric" else prompt_style
        sys_msg, tail = _render_llm_rubric_templates(eff_style, prompt_lang, paraphrase_id=paraphrase_id)
        user_msg = (
            f"{_hdr(anchor_hdr, anchor_summ)}\n{a_lines}\n\n"
            f"{cands_hdr} (IDs {valid_ids}):\n" + "\n\n".join(cand_blocks) + f"\n\n{tail}"
        )
        return sys_msg, user_msg

    def _builder(
        request_id: str,
        query_type: str,
        anchor_summ: Any,
        cand_summs: Sequence[Any],
        ds: SocialDataset,
    ) -> Tuple[str, str]:
        if anonymizer is None:
            return _render(query_type, anchor_summ, cand_summs, ds)

        from frag_sed.anonymizer import QueryItem, _DatasetPromptProxy, _MappingTextView

        summaries = {int(anchor_summ.cluster_id): anchor_summ}
        cids = [int(anchor_summ.cluster_id)]
        meds = list(anchor_summ.medoids[: max(1, eff_medoids)])
        for cs in cand_summs:
            summaries[int(cs.cluster_id)] = cs
            cids.append(int(cs.cluster_id))
            meds.extend(cs.medoids[: max(1, eff_medoids)])
        q = QueryItem(
            query_id=request_id,
            query_type=query_type,
            primary_nodes=meds,
            candidate_clusters=cids,
        )
        _, raw_user = _render(query_type, anchor_summ, cand_summs, ds)
        anon_texts, anon_summaries, audit = anonymizer.build_query_anonymized_inputs(q, ds, summaries)
        proxy_ds = _DatasetPromptProxy(
            name=ds.name,
            texts=_MappingTextView(anon_texts, ds.texts),
            dates=["[DATE]"] * len(ds.dates),
        )
        anon_anchor = anon_summaries[int(anchor_summ.cluster_id)]
        anon_cands = [anon_summaries[int(cs.cluster_id)] for cs in cand_summs]
        sys_msg, anon_user = _render(query_type, anon_anchor, anon_cands, proxy_ds)
        if audit_store is not None:
            audit_store.record(ds.name, request_id, audit, raw_user, anon_user)
        return sys_msg + anon_note, anon_user

    return _builder
