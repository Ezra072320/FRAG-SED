"""Laya non-autoregressive System-1 decision adapter & pair-level probability cache.

Provides a drop-in duck-typed replacement for `BudgetedLLMClient` backed by
`convaiinnovations/laya-multilingual` (single-forward-pass typed primitives:
`noul`, `noul_plain`, `choice`, `choice3`, `score`, `completion_tokens = 0`)
with exact additive encoder-token accounting, optional split/merge threshold
hysteresis, and a threshold-independent pair-level JSONL probability cache.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from frag_sed.ledger import TokenLedger, canonical_request_hash
from frag_sed.reranker import PairScoreCache, parse_frag_prompt

DEFAULT_LAYA_MODEL = "convaiinnovations/laya-multilingual"
LAYA_QUESTION_MODES = ("noul", "noul_plain", "choice", "choice3", "score")
LAYA_PROMPT_STYLES = ("event", "concise")
LAYA_STATE_STYLES = ("raw", "clean", "plain_text")

_HEADER_RE = re.compile(
    r"^(?:Anchor Fragment|Candidate\s*\[\d+\])\s*\(size=\d+,\s*keywords:\s*([^)]*)\):\s*"
)


def _validate_laya_options(question_mode: str, prompt_style: str, state_style: str) -> None:
    if question_mode not in LAYA_QUESTION_MODES:
        raise ValueError(f"Unsupported question_mode: {question_mode!r}; expected one of {LAYA_QUESTION_MODES}")
    if prompt_style not in LAYA_PROMPT_STYLES:
        raise ValueError(f"Unsupported prompt_style: {prompt_style!r}; expected one of {LAYA_PROMPT_STYLES}")
    if state_style not in LAYA_STATE_STYLES:
        raise ValueError(f"Unsupported state_style: {state_style!r}; expected one of {LAYA_STATE_STYLES}")


def clean_fragment_text(raw_txt: str) -> str:
    """Strip LLM-oriented `Anchor Fragment` / `Candidate [i]` headers and normalize post bullets."""
    stripped = raw_txt.strip()
    m = _HEADER_RE.match(stripped)
    if not m:
        return stripped
    kw_str = m.group(1).strip()
    raw_body = stripped[m.end() :].strip()
    if raw_body:
        parts = [p.strip() for p in re.split(r"(?:^|\s+)-\s+", raw_body) if p.strip()]
        body = " | ".join(parts) if parts else raw_body
    else:
        body = ""
    if body and kw_str:
        return f"{body} [keywords: {kw_str}]"
    if kw_str:
        return f"keywords: {kw_str}"
    return body


def build_laya_state(
    anchor_txt: str,
    cand_txt: str,
    state_style: str = "raw",
) -> Dict[str, str]:
    """Format an `(anchor, candidate)` pair as a Laya input state dictionary."""
    if state_style == "raw":
        return {"anchor_fragment": anchor_txt, "candidate_fragment": cand_txt}
    if state_style == "clean":
        return {
            "anchor_fragment": clean_fragment_text(anchor_txt),
            "candidate_fragment": clean_fragment_text(cand_txt),
        }
    if state_style == "plain_text":
        return {
            "text": (
                f"Fragment A: {clean_fragment_text(anchor_txt)}\n"
                f"Fragment B: {clean_fragment_text(cand_txt)}"
            )
        }
    raise ValueError(f"Unsupported state_style: {state_style!r}; expected one of {LAYA_STATE_STYLES}")


def make_laya_questions(
    mode: str = "noul",
    prompt_style: str = "event",
    state_style: str = "raw",
    use_rotation: bool = True,
    instruction_note: str = "",
) -> Dict[str, Dict[str, Any]]:
    """Build typed Laya question specifications with optional slot-bias rotations."""
    _validate_laya_options(mode, prompt_style, state_style)
    subj = "anchor_fragment and candidate_fragment" if state_style in {"raw", "clean"} else "Fragment A and Fragment B"

    if prompt_style == "event":
        if mode == "noul":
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
                "labels": {"false": "B", "true": "A"},
            }
        elif mode == "noul_plain":
            base = {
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
        if mode == "noul":
            base = {
                "type": "noul",
                "instructions": f"Are {subj} about the exact same specific news event?",
                "criteria": {
                    "false": "different events or broad shared topic",
                    "true": "same specific real-world event",
                },
                "labels": {"false": "B", "true": "A"},
            }
        elif mode == "noul_plain":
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

    if mode == "score" or not use_rotation:
        return {"same_event": base}
    if mode in ("noul", "noul_plain", "choice"):
        return {
            "q_fwd": {**base, "option_order": [0, 1]},
            "q_rev": {**base, "option_order": [1, 0]},
        }
    return {
        "q_r0": {**base, "option_order": [0, 1, 2]},
        "q_r1": {**base, "option_order": [1, 2, 0]},
        "q_r2": {**base, "option_order": [2, 0, 1]},
    }


def extract_laya_prob(
    answers: Dict[str, Any],
    mode: str,
    n_levels: int = 3,
) -> float:
    """Extract normalized match probability in `[0.0, 1.0]` across question rotations."""
    if mode not in LAYA_QUESTION_MODES:
        raise ValueError(f"Unsupported question_mode: {mode!r}")
    keys = ["same_event"] if "same_event" in answers else sorted(answers.keys())
    if not keys:
        raise ValueError("Empty answers dictionary from Laya agent")

    denom = float(max(1, int(n_levels) - 1))
    vals: List[float] = []
    for k in keys:
        ans = answers[k]
        if mode in ("noul", "noul_plain"):
            if "noul" in ans:
                p = float(ans["noul"])
            else:
                probs = ans.get("probabilities", {})
                p = float(probs.get("true", probs.get(True, 0.0)))
        elif mode in ("choice", "choice3"):
            p = float(ans["probabilities"]["same_event"])
        else:  # mode == "score"
            if "score" in ans:
                p = float(ans["score"]) / denom
            else:
                probs = ans.get("probabilities", {})
                expected = sum(int(lv) * float(pv) for lv, pv in probs.items())
                p = expected / denom
        vals.append(min(1.0, max(0.0, p)))
    return sum(vals) / float(len(vals))


class LayaScorer:
    """Lazy-import HuggingFace/Laya scorer wrapping `laya.load(...)` and `predict_batch(...)`."""

    def __init__(
        self,
        model_id: str = DEFAULT_LAYA_MODEL,
        device: Optional[str] = None,
        vegaml: bool = False,
        agent: Optional[Any] = None,
    ) -> None:
        self.model_id = model_id
        self.vegaml = bool(vegaml)
        if agent is not None:
            self.device = device or "mock"
            self.agent = agent
            return

        import laya
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.agent = laya.load(model_id, device=self.device, vegaml=self.vegaml)

    def score_pairs_detailed(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        question_mode: str = "noul",
        prompt_style: str = "event",
        state_style: str = "raw",
        use_rotation: bool = True,
        instruction_note: str = "",
        batch_size: int = 32,
    ) -> List[Tuple[float, int, bool]]:
        """Score pairs and return per-pair `(prob_match, input_tokens, was_truncated)`."""
        if not pairs:
            return []
        _validate_laya_options(question_mode, prompt_style, state_style)
        eff_rot = False if question_mode == "score" else bool(use_rotation)
        questions = make_laya_questions(
            mode=question_mode,
            prompt_style=prompt_style,
            state_style=state_style,
            use_rotation=eff_rot,
            instruction_note=instruction_note,
        )
        n_levels = 3 if question_mode == "score" else 2
        if question_mode == "score":
            n_levels = len(next(iter(questions.values()))["criteria"])
        states = [build_laya_state(a, c, state_style=state_style) for a, c in pairs]
        outs = self.agent.predict_batch(states, questions, batch_size=int(batch_size))

        results: List[Tuple[float, int, bool]] = []
        for out in outs:
            p = extract_laya_prob(out["answers"], question_mode, n_levels=n_levels)
            u = out.get("usage") or {}
            toks = int(u.get("input_tokens", 0) or 0)
            trunc = bool(u.get("truncated", False))
            results.append((float(p), toks, trunc))
        return results


class LayaDecisionClient:
    """Adapter exposing `BudgetedLLMClient.call_json(...)` backed by a Laya scorer & pair cache."""

    def __init__(
        self,
        scorer: Any,
        ledger: Optional[TokenLedger] = None,
        pair_cache: Optional[PairScoreCache] = None,
        model_id: str = DEFAULT_LAYA_MODEL,
        question_mode: str = "noul",
        prompt_style: str = "event",
        state_style: str = "raw",
        use_rotation: bool = True,
        match_threshold: float = 0.50,
        split_threshold: Optional[float] = None,
        batch_size: int = 32,
    ) -> None:
        _validate_laya_options(question_mode, prompt_style, state_style)
        self.scorer = scorer
        self.model = f"{model_id}::{question_mode}"
        self.model_id = model_id
        self.ledger = ledger
        self.pair_cache = pair_cache
        self.question_mode = question_mode
        self.prompt_style = prompt_style
        self.state_style = state_style
        self.use_rotation = False if question_mode == "score" else bool(use_rotation)
        self.match_threshold = float(match_threshold)
        self.split_threshold: Optional[float] = float(split_threshold) if split_threshold is not None else None
        self.batch_size = int(batch_size)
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
        question_mode: str,
        prompt_style: str,
        state_style: str,
        use_rotation: bool,
        instruction_note: str,
        anchor_txt: str,
        cand_txt: str,
    ) -> str:
        """Build a threshold-independent SHA-256 cache key for a single `(anchor, cand)` pair."""
        eff_rot = False if question_mode == "score" else bool(use_rotation)
        return canonical_request_hash(
            {
                "engine": "laya_pair_v1",
                "model_id": model_id,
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
                    "engine": "laya",
                    "model_id": self.model_id,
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
