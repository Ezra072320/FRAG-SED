"""Unit tests for the total-budget and unbounded FRAG-SED framework (Algorithm 1)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frag_sed.data import SocialDataset
from frag_sed.algorithm import (
    CleanConstraintDSU,
    deterministic_spherical_2means,
    run_frag_sed,
)
from frag_sed.anonymizer import AnonymizationAuditStore
from frag_sed.llm_client import build_frag_select_prompt
from frag_sed.reranker import (
    EVENT_INSTRUCT,
    MINIMAL_INSTRUCT,
    PairScoreCache,
    Qwen3RerankerClient,
    make_frag_anonymized_prompt_builder,
    parse_frag_prompt,
)
from frag_sed.summary import _summarize_members


def _make_synthetic_dataset() -> Tuple[SocialDataset, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    # 3 true events:
    # Event 0 (posts 0..11) split into 3 initial fragments: 0..3, 4..7, 8..11 (moderate sim ~0.7-0.8)
    # Event 1 (posts 12..19) merged with Event 2 (posts 20..23) into 1 mixed fragment (size 12)
    d = 32
    b0 = rng.normal(size=d); b0 /= np.linalg.norm(b0)
    b1 = rng.normal(size=d); b1 /= np.linalg.norm(b1)
    b2 = rng.normal(size=d); b2 /= np.linalg.norm(b2)
    b1 = b1 - np.dot(b1, b0) * b0; b1 /= np.linalg.norm(b1)
    b2 = b2 - np.dot(b2, b0) * b0 - np.dot(b2, b1) * b1; b2 /= np.linalg.norm(b2)

    emb = np.zeros((24, d), dtype=np.float32)
    for i in range(4):
        v = b0 + 0.04 * rng.normal(size=d)
        emb[i] = v / np.linalg.norm(v)
    for i in range(4, 8):
        v = 0.88 * b0 + 0.30 * b1 + 0.04 * rng.normal(size=d)
        emb[i] = v / np.linalg.norm(v)
    for i in range(8, 12):
        v = 0.84 * b0 + 0.35 * b2 + 0.04 * rng.normal(size=d)
        emb[i] = v / np.linalg.norm(v)
    for i in range(12, 20):
        v = b1 + 0.04 * rng.normal(size=d)
        emb[i] = v / np.linalg.norm(v)
    for i in range(20, 24):
        v = b2 + 0.04 * rng.normal(size=d)
        emb[i] = v / np.linalg.norm(v)

    texts = (
        [f"Alpha earthquake tremor hits town partA {i}" for i in range(4)]
        + [f"Alpha quake rescue teams arrive partB {i}" for i in range(4, 8)]
        + [f"Alpha seismic aftershock damage report partC {i}" for i in range(8, 12)]
        + [f"Beta election debate live results {i}" for i in range(12, 20)]
        + [f"Gamma hurricane flood warning coast {i}" for i in range(20, 24)]
    )
    ds = SocialDataset(
        name="synth",
        tweet_ids=np.array([str(i) for i in range(24)], dtype=object),
        texts=texts,
        labels=np.array([0] * 12 + [1] * 8 + [2] * 4, dtype=np.int64),
        tokens_lemma=[[w.lower() for w in t.split()] for t in texts],
        entities=[["Alpha"] if i < 12 else (["Beta"] if i < 20 else ["Gamma"]) for i in range(24)],
        hashtags=[[] for _ in range(24)],
        user_ids=[f"u{i}" for i in range(24)],
        mentioned_users=[[] for _ in range(24)],
        timestamps=np.arange(24, dtype=np.float64) * 60.0,
        dates=["2012-10-18"] * 24,
    )
    labels_init = np.array([0] * 4 + [1] * 4 + [2] * 4 + [3] * 8 + [3] * 4, dtype=np.int64)
    return ds, emb, labels_init


class _MockClient:
    def __init__(self, fail_first_merge: bool = False, fixed_pt: Optional[int] = None, fixed_ct: int = 12) -> None:
        self.fail_first_merge = fail_first_merge
        self.fixed_pt = fixed_pt
        self.fixed_ct = int(fixed_ct)
        self.merge_calls_seen = 0
        self.requests: list[Tuple[str, str]] = []

    def call_json(
        self,
        *,
        request_id: str,
        block_id: int,
        strategy: str,
        query_type: str,
        sys_msg: str,
        user_msg: str,
        bucket: Optional[Any] = None,
        est_completion_tokens: int = 90,
    ) -> Optional[Tuple[Dict[str, Any], int, int, float, str]]:
        _ = (request_id, block_id, strategy, est_completion_tokens)
        if bucket is not None:
            est = int((len(sys_msg) + len(user_msg)) / 3.4) + est_completion_tokens
            if not bucket.can_spend(est):
                return None
        self.requests.append((query_type, user_msg))
        pt = self.fixed_pt if self.fixed_pt is not None else int((len(sys_msg) + len(user_msg)) / 3.4)
        ct = self.fixed_ct
        if bucket is not None:
            bucket.record_spend(pt, ct)

        if query_type == "frag_split":
            # Different events (Gamma vs Beta) -> empty matches [] -> split!
            if "Gamma" in user_msg and "Beta" in user_msg:
                return {"matches": []}, pt, ct, 0.01, "OK"
            return {"matches": [1]}, pt, ct, 0.01, "OK"

        # Merge verification
        self.merge_calls_seen += 1
        if self.fail_first_merge and self.merge_calls_seen == 1:
            return {"error": "simulated parse failure"}, pt, ct, 0.01, "PARSE_ERROR"

        # Match candidates that share Alpha with Anchor
        lines = user_msg.split("Candidate Fragments")[1].split("Candidate [")
        matches = []
        for idx, blk in enumerate(lines[1:], start=1):
            if "Alpha" in user_msg.split("Candidate Fragments")[0] and "Alpha" in blk:
                matches.append(idx)
        return {"matches": matches}, pt, ct, 0.01, "OK"


def test_clean_dsu_remapping_and_cl_priority() -> None:
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(5, 8))
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    dsu = CleanConstraintDSU({0: [0, 1], 1: [2], 2: [3], 3: [4]}, emb, initial_cannot_links=[(0, 2)])
    dsu.add_queried(1, 3)
    dsu.add_queried(0, 3)

    r_new = dsu.union(0, 1)
    assert r_new == 0
    assert 1 not in dsu.active_roots
    assert dsu.N_CL[0] == {2} and dsu.N_CL[2] == {0}
    assert dsu.N_Q[0] == {3} and dsu.N_Q[3] == {0}
    assert not dsu.can_merge(0, 2)
    assert dsu.union(0, 2) is None
    assert dsu.blocked_by_cl == 1
    np.testing.assert_allclose(dsu.comp_vec[0], emb[[0, 1, 2]].sum(axis=0))


def test_spherical_2means_deterministic() -> None:
    _ds, emb, _ = _make_synthetic_dataset()
    r1, p1 = deterministic_spherical_2means(emb[12:24])
    r2, p2 = deterministic_spherical_2means(emb[12:24])
    assert np.array_equal(r1, r2) and np.array_equal(p1, p2)
    assert len(p1) == 4 and len(r1) == 8


def test_unbounded_full_fragment_traversal_and_error_isolation() -> None:
    ds, emb, labels_init = _make_synthetic_dataset()

    # 1. Default hyperparameters (m_split=8, delta=0.12) under unbounded mode skip small size=4
    #    fragments and verify only the suspicious size=12 Beta+Gamma mixed fragment.
    cli_def = _MockClient(fail_first_merge=False)
    y_def, _, st_def = run_frag_sed(
        block_id=2,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=cli_def,
        total_budget=None,
        k=4,
    )
    assert st_def["tau_lo"] == 0.50 and st_def["m_split"] == 8 and st_def["delta"] == 0.12
    assert st_def["split_calls"] == 1
    assert st_def["split_accepted"] == 1
    assert st_def["merge_ops"] == 2
    assert len(set(y_def)) == 3

    # 2. Setting m_split=2, delta=0.0 traverses ALL 4 fragments with size >= 2; tau_lo=0.99 skips all merges
    _, _, st_t99 = run_frag_sed(
        block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=_MockClient(), total_budget=None, tau_lo=0.99
    )
    assert st_t99["merge_calls"] == 0
    cli_unb = _MockClient(fail_first_merge=False)
    y_unb, shown_unb, st_unb = run_frag_sed(
        block_id=2,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=cli_unb,
        total_budget=None,
        k=4,
        tau_lo=None,
        m_split=2,
        delta=0.0,
    )
    assert st_unb["total_budget"] is None
    assert st_unb["stopped_by_budget"] is False
    assert st_unb["split_calls"] == 4
    assert st_unb["split_accepted"] == 1
    assert st_unb["merge_ops"] == 2
    assert len(set(y_unb[:12])) == 1
    assert len(set(y_unb[12:20])) == 1
    assert len(set(y_unb[20:24])) == 1
    assert len(set(y_unb)) == 3
    assert int(shown_unb.sum()) > 0

    # 3. High m_split=16 skips size=12 fragment; high delta=1.50 filters out split proposals
    _, _, st_m16 = run_frag_sed(
        block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=_MockClient(), total_budget=None, m_split=16
    )
    assert st_m16["split_calls"] == 0
    _, _, st_d150 = run_frag_sed(
        block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=_MockClient(), total_budget=None, m_split=8, delta=1.50
    )
    assert st_d150["split_calls"] == 0

    # 4. Parse failure isolation preserves clean merge recovery without corrupting DSU state
    cli_err = _MockClient(fail_first_merge=True)
    y_err, _, st_err = run_frag_sed(
        block_id=2,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=cli_err,
        total_budget=20000,
        split_ratio=0.20,
        k=4,
    )
    assert st_err["parse_errors"] == 1
    assert st_err["split_accepted"] == 1
    assert st_err["merge_ops"] >= 1
    assert len(set(y_err[:12])) <= 2
    assert len(set(y_err[12:20])) == 1
    assert len(set(y_err[20:24])) == 1


def test_total_budget_2_to_8_ratio_and_boundaries() -> None:
    ds, emb, labels_init = _make_synthetic_dataset()

    # 1. Fixed 100 tokens/call with k=1: total_budget=500 with 2:8 ratio -> split_budget=100, merge_budget=400.
    #    Step 1 stops after 1 call (100 tokens -> split_remaining=0 <= 0), leaving 400 tokens for Step 2.
    #    With k=1, Step 2 consumes all remaining 400 tokens across 4 calls and stops with stopped_by_budget=True.
    cli_100 = _MockClient(fixed_pt=88, fixed_ct=12)
    y_500, _, st_500 = run_frag_sed(
        block_id=2,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=cli_100,
        total_budget=500,
        split_ratio=0.20,
        k=1,
        tau_lo=None,
    )
    assert st_500["split_budget"] == 100 and st_500["merge_budget"] == 400
    assert st_500["split_calls"] == 1 and st_500["split_tokens"] == 100
    assert st_500["merge_calls"] == 4 and st_500["merge_tokens"] == 400
    assert st_500["total_tokens"] == 500
    assert st_500["remaining_tokens"] == 0
    assert st_500["stopped_by_budget"] is True
    assert len(y_500) == len(ds)

    # 2. No preflight blockage: even if remaining split budget (50) is smaller than 1 prompt (~100),
    #    remaining > 0 still allows the call, and stops immediately after remaining <= 0.
    cli_tight = _MockClient(fixed_pt=88, fixed_ct=12)
    _, _, st_250 = run_frag_sed(
        block_id=2,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=cli_tight,
        total_budget=250,
        split_ratio=0.20,  # split_budget = 50 > 0
        k=1,
        tau_lo=None,
    )
    assert st_250["split_calls"] == 1
    assert st_250["merge_calls"] == 2
    assert st_250["stopped_by_budget"] is True

    # 3. Leftover split tokens carry over to Merge within total_budget when Step 1 exhausts queue early
    cli_carry = _MockClient(fixed_pt=40, fixed_ct=10)  # 50 tok/call -> 4 split calls = 200 tok < 1000
    _, _, st_carry = run_frag_sed(
        block_id=2,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=cli_carry,
        total_budget=5000,
        split_ratio=0.20,  # split_budget = 1000, only spends 200
        k=4,
        tau_lo=None,
        m_split=2,
        delta=0.0,
    )
    assert st_carry["split_calls"] == 4 and st_carry["split_tokens"] == 200
    assert st_carry["merge_tokens"] <= 4800 and st_carry["remaining_tokens"] >= 0

    # 4. split_ratio=0.0 gives 0 split calls and allocates 100% of total_budget to Merge
    cli_no_split = _MockClient(fixed_pt=88, fixed_ct=12)
    _, _, st_ns = run_frag_sed(
        block_id=2,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=cli_no_split,
        total_budget=300,
        split_ratio=0.0,
        k=1,
        tau_lo=None,
    )
    assert st_ns["split_calls"] == 0 and st_ns["split_tokens"] == 0
    assert st_ns["merge_calls"] == 3 and st_ns["merge_tokens"] == 300
    assert st_ns["stopped_by_budget"] is True

    # 5. total_budget=0 returns Step 0 labels immediately with 0 LLM calls
    cli_zero = _MockClient()
    y_zero, shown_zero, st_zero = run_frag_sed(
        block_id=2,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=cli_zero,
        total_budget=0,
        split_ratio=0.20,
    )
    assert st_zero["total_calls"] == 0 and st_zero["total_tokens"] == 0
    assert st_zero["stopped_by_budget"] is True
    assert int(shown_zero.sum()) == 0
    assert np.array_equal(y_zero, labels_init)


def test_medoid_dedup_tfidf_text_override_and_cannot_pairs() -> None:
    ds, emb, labels_init = _make_synthetic_dataset()

    texts_dup = list(ds.texts)
    texts_dup[0] = "RT breaking news earthquake alert  "
    texts_dup[1] = "rt BREAKING news earthquake alert"
    texts_dup[2] = "rt breaking news   earthquake alert"
    texts_dup[3] = "Distinct rescue team update on scene"
    ds_dup = SocialDataset(
        name="dup",
        tweet_ids=ds.tweet_ids,
        texts=texts_dup,
        labels=ds.labels,
        tokens_lemma=ds.tokens_lemma,
        entities=ds.entities,
        hashtags=ds.hashtags,
        user_ids=ds.user_ids,
        mentioned_users=ds.mentioned_users,
        timestamps=ds.timestamps,
        dates=ds.dates,
    )
    emb_dup = emb.copy()
    emb_dup[0:3] = emb[0]
    summ_dedup = _summarize_members(0, [0, 1, 2, 3], ds_dup, emb_dup, max_medoids=2, max_keywords=5)
    assert len(summ_dedup.medoids) == 2
    assert ds_dup.texts[summ_dedup.medoids[1]] == "Distinct rescue team update on scene"
    summ_single_txt = _summarize_members(0, [0, 1, 2], ds_dup, emb_dup, max_medoids=2, max_keywords=5)
    assert len(summ_single_txt.medoids) == 1

    ents_tfidf = [list(e) + ["CommonGlobal", "CommonGlobal", "CommonGlobal"] for e in ds.entities]
    for i in range(20, 24):
        ents_tfidf[i] = ["RareCyclone", "Gamma", "CommonGlobal", "CommonGlobal", "CommonGlobal"]
    ds_tfidf = SocialDataset(
        name="tfidf",
        tweet_ids=ds.tweet_ids,
        texts=ds.texts,
        labels=ds.labels,
        tokens_lemma=ds.tokens_lemma,
        entities=ents_tfidf,
        hashtags=ds.hashtags,
        user_ids=ds.user_ids,
        mentioned_users=ds.mentioned_users,
        timestamps=ds.timestamps,
        dates=ds.dates,
    )

    override_map = {i: f"[ANON_{i}] {ds_tfidf.texts[i]}" for i in range(len(ds_tfidf))}
    cli = _MockClient(fail_first_merge=False)
    y_hat, _shown, st = run_frag_sed(
        block_id=2,
        ds=ds_tfidf,
        embeddings=emb,
        labels_init=labels_init,
        client=cli,
        total_budget=None,
        text_override=override_map,
    )
    split_reqs = [u for qt, u in cli.requests if qt == "frag_split"]
    merge_reqs = [u for qt, u in cli.requests if qt == "frag_merge"]
    assert split_reqs
    # Pick the split request corresponding to the Beta/Gamma mixed fragment
    gamma_req = [u for u in split_reqs if "rarecyclone" in u.lower()]
    assert gamma_req
    cand_sec = gamma_req[0].lower().split("candidate [1]")[1]
    assert "rarecyclone" in cand_sec
    if "commonglobal" in cand_sec:
        assert cand_sec.find("rarecyclone") < cand_sec.find("commonglobal")
    assert all("[ANON_" in u for _, u in cli.requests) and merge_reqs

    cl_pair = (min(int(y_hat[12]), int(y_hat[20])), max(int(y_hat[12]), int(y_hat[20])))
    assert "cannot_pairs" in st and cl_pair in st["cannot_pairs"]
    assert all(0 <= a < b <= int(y_hat.max()) for a, b in st["cannot_pairs"])


class _MockRerankerScorer:
    """Deterministic mock scorer returning high prob when Alpha appears in both sides."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[tuple[str, str]]]] = []

    def score_pairs_detailed(
        self,
        pairs: list[tuple[str, str]],
        instruction: str = EVENT_INSTRUCT,
        max_length: int = 2048,
        batch_size: int = 16,
    ) -> list[tuple[float, int, bool]]:
        _ = (max_length, batch_size)
        self.calls.append((instruction, list(pairs)))
        out: list[tuple[float, int, bool]] = []
        for a, c in pairs:
            tok = max(16, (len(instruction) + len(a) + len(c)) // 4)
            if "Alpha" in a and "Alpha" in c:
                out.append((0.92, tok, False))
            elif "Beta" in a and "Gamma" in c:
                out.append((0.03, tok, False))
            elif "Gamma" in a and "Beta" in c:
                out.append((0.03, tok, False))
            elif "[ENT_" in a and "[ENT_" in c:
                # Anonymized pseudonym path: match if they share [ENT_1]
                p = 0.85 if ("[ENT_1]" in a and "[ENT_1]" in c) else 0.10
                out.append((p, tok, False))
            else:
                out.append((0.40, tok, False))
        return out


def test_ablation_switches_and_summary_shapes() -> None:
    ds, emb, labels_init = _make_synthetic_dataset()

    # 1. w/o Step 1 Split (Merge-only)
    y_ns, _, st_ns = run_frag_sed(
        block_id=2,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=_MockClient(),
        total_budget=None,
        enable_split=False,
    )
    assert st_ns["split_calls"] == 0 and st_ns["split_accepted"] == 0
    assert st_ns["merge_ops"] == 2
    assert len(set(y_ns[:12])) == 1
    assert len(set(y_ns[12:24])) == 1  # Beta+Gamma stayed merged because Step 1 was disabled

    # 2. w/o Step 2 Merge (Split-only)
    y_nm, _, st_nm = run_frag_sed(
        block_id=2,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=_MockClient(),
        total_budget=None,
        enable_merge=False,
    )
    assert st_nm["split_calls"] == 1 and st_nm["split_accepted"] == 1
    assert st_nm["merge_calls"] == 0 and st_nm["merge_ops"] == 0
    assert len(set(y_nm)) == 5  # 3 Alpha frags + Beta + Gamma

    # 3. w/o Cannot-Link allows transitive merge whereas use_cannot_link=True blocks it
    #    Create 3 close fragments: f0 (BridgeA, size 4), f1 (BridgeB, size 4), f2 (BridgeC, size 3)
    #    where f0 & f1 have highest utility/cosine so (f0, f1) is queried & rejected first (writing CL),
    #    and then f2 (or f0+f2) attempts transitive merge across f0, f1, f2.
    #    With k=2 and f2 sized largest (size 5) vs f0(3), f1(3), test initial Step-1 split CL (or k=2 pack):
    #    Here f0+f1 start in ONE mixed fragment of size 8 (split in Step 1 -> CL(f0, f1)),
    #    while f2 (BridgeC, size 4) matches BOTH f0 and f1 in Step 2 pack [f0, f1]!
    rng = np.random.default_rng(11)
    d = 16
    u = rng.normal(size=d); u /= np.linalg.norm(u)
    v = rng.normal(size=d); v = v - np.dot(v, u) * u; v /= np.linalg.norm(v)
    emb3 = np.zeros((12, d), dtype=np.float32)
    for i in range(4):  # f0: BridgeA (slightly +v)
        x = 0.88 * u + 0.47 * v + 0.01 * rng.normal(size=d)
        emb3[i] = x / np.linalg.norm(x)
    for i in range(4, 8):  # f1: BridgeB (slightly -v)
        x = 0.88 * u - 0.47 * v + 0.01 * rng.normal(size=d)
        emb3[i] = x / np.linalg.norm(x)
    for i in range(8, 12):  # f2: BridgeC (aligned with u -> high cosine to both f0 and f1!)
        x = u + 0.01 * rng.normal(size=d)
        emb3[i] = x / np.linalg.norm(x)
    texts3 = ["BridgeA post"] * 4 + ["BridgeB post"] * 4 + ["BridgeC post"] * 4
    ds3 = SocialDataset(
        name="cl_test",
        tweet_ids=np.array([str(i) for i in range(12)], dtype=object),
        texts=texts3,
        labels=np.array([0] * 12, dtype=np.int64),
        tokens_lemma=[t.lower().split() for t in texts3],
        entities=[["BridgeA"] if i < 4 else (["BridgeB"] if i < 8 else ["BridgeC"]) for i in range(12)],
        hashtags=[[] for _ in range(12)],
        user_ids=[f"u{i}" for i in range(12)],
        mentioned_users=[[] for _ in range(12)],
        timestamps=np.arange(12, dtype=np.float64),
        dates=["2012-10-18"] * 12,
    )
    lbl3 = np.array([0] * 8 + [1] * 4, dtype=np.int64)

    class _TransitiveCLClient:
        def call_json(self, *, user_msg: str, **kwargs: Any) -> Tuple[Dict[str, Any], int, int, float, str]:
            _ = kwargs
            anchor, cands = parse_frag_prompt(user_msg)
            matches = []
            for cid, ctxt in cands:
                # Reject (A, B), accept (A, C) and (B, C)
                pair_ab = ("BridgeA" in anchor and "BridgeB" in ctxt) or ("BridgeB" in anchor and "BridgeA" in ctxt)
                if not pair_ab:
                    matches.append(cid)
            return {"matches": matches}, 50, 0, 0.0, "OK"

    y_cl_on, _, st_cl_on = run_frag_sed(
        block_id=1, ds=ds3, embeddings=emb3, labels_init=lbl3, client=_TransitiveCLClient(),
        total_budget=None, k=2, m_split=8, delta=0.12, use_cannot_link=True,
    )
    y_cl_off, _, st_cl_off = run_frag_sed(
        block_id=1, ds=ds3, embeddings=emb3, labels_init=lbl3, client=_TransitiveCLClient(),
        total_budget=None, k=2, m_split=8, delta=0.12, use_cannot_link=False,
    )
    assert st_cl_on["split_accepted"] == 1 and st_cl_off["split_accepted"] == 1
    assert len(set(y_cl_on)) == 2 and st_cl_on["blocked_by_cl"] >= 1 and st_cl_on["cannot_pairs"]
    assert len(set(y_cl_off)) == 1 and st_cl_off["blocked_by_cl"] == 0 and not st_cl_off["cannot_pairs"]

    # 4. Ordering modes (cosine, cosine_sum, random) & Summary shapes (0 medoids, 0 keywords, 3 medoids, raw TF)
    for ord_mode in ("cosine", "cosine_sum", "random"):
        y_o, _, st_o = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=_MockClient(),
            total_budget=None, merge_order=ord_mode, split_order="random" if ord_mode == "random" else "suspicion",
        )
        assert st_o["merge_order"] == ord_mode
        assert len(set(y_o)) == 3

    # Keywords-only (max_medoids=0): zero shown posts, prompt still parseable
    cli_kw = _MockClient()
    _, shown_kw, st_kw = run_frag_sed(
        block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli_kw,
        total_budget=None, max_medoids=0, max_keywords=5,
    )
    assert int(shown_kw.sum()) == 0 and st_kw["shown_posts"] == 0
    for _, umsg in cli_kw.requests:
        a_txt, c_list = parse_frag_prompt(umsg)
        assert "Anchor Fragment" in a_txt and len(c_list) >= 1

    # Medoids-only (max_keywords=0) and 3 medoids (max_medoids=3) and raw TF (use_idf_keywords=False)
    for mm, mk, use_idf in ((2, 0, True), (1, 5, True), (3, 5, True), (2, 5, False)):
        cli_s = _MockClient()
        _, _, st_s = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli_s,
            total_budget=None, max_medoids=mm, max_keywords=mk, use_idf_keywords=use_idf,
        )
        assert st_s["max_medoids"] == mm and st_s["max_keywords"] == mk and st_s["use_idf_keywords"] == use_idf
        for _, umsg in cli_s.requests:
            a_txt, c_list = parse_frag_prompt(umsg)
            assert a_txt and c_list


def test_reranker_client_pair_cache_and_anonymization() -> None:
    import tempfile

    ds, emb, labels_init = _make_synthetic_dataset()
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_file = Path(tmpdir) / "pairs.jsonl"
        cache1 = PairScoreCache(cache_file)
        scorer1 = _MockRerankerScorer()

        # Pass 1: threshold=0.50 populates pair cache
        cli1 = Qwen3RerankerClient(scorer=scorer1, pair_cache=cache1, match_threshold=0.50)
        y1, _, st1 = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli1, total_budget=None
        )
        assert len(set(y1)) == 3
        assert st1["completion_tokens"] == 0 and st1["prompt_tokens"] > 0
        assert cli1.pair_cache_misses > 0 and len(cache1) > 0

        # Pass 2: reload cache from disk with a DIFFERENT threshold (0.80) -> hits cache on overlapping pairs
        cache2 = PairScoreCache(cache_file)
        assert len(cache2) == len(cache1)
        scorer2 = _MockRerankerScorer()
        cli2 = Qwen3RerankerClient(scorer=scorer2, pair_cache=cache2, match_threshold=0.80)
        y2, _, st2 = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli2, total_budget=None
        )
        assert len(set(y2)) == 3
        assert cli2.pair_cache_hits > 0 and cli2.pair_cache_misses == 0
        assert len(scorer2.calls) == 0  # 100% cache hit despite threshold change!
        assert st2["prompt_tokens"] == st1["prompt_tokens"]  # exact additive token accounting

        # Pass 3: MINIMAL_INSTRUCT uses distinct cache key and invokes scorer
        scorer3 = _MockRerankerScorer()
        cli3 = Qwen3RerankerClient(scorer=scorer3, pair_cache=cache2, instruction=MINIMAL_INSTRUCT)
        run_frag_sed(block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli3, total_budget=None)
        assert len(scorer3.calls) > 0 and scorer3.calls[0][0] == MINIMAL_INSTRUCT

        # Pass 4: Query-scoped anonymization bridge (pseudonym + blind) forwards Note to instruction
        for anon_mode in ("pseudonym", "blind"):
            audit_store = AnonymizationAuditStore()
            p_builder = make_frag_anonymized_prompt_builder(anon_mode=anon_mode, audit_store=audit_store)
            scorer_a = _MockRerankerScorer()
            cli_a = Qwen3RerankerClient(scorer=scorer_a, pair_cache=None)
            run_frag_sed(
                block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli_a,
                total_budget=None, prompt_builder=p_builder,
            )
            assert len(scorer_a.calls) > 0
            assert "Note:" in scorer_a.calls[0][0]
            aa = audit_store.summarize_for_dataset("synth")
            assert aa["n_queries"] > 0 and aa["entity_mask_rate"] > 0.0

    # 5. Verify ablation spec suite deduplication
    from scripts.run_ablation_reranker import ALL_GROUPS, build_ablation_specs

    specs = build_ablation_specs(ALL_GROUPS)
    ids = [s.exp_id for s in specs]
    assert len(ids) == len(set(ids)), "Duplicate exp_id in ablation specs!"
    assert "A0_step0_2dse" in ids and "A1_full_default" in ids and "D1_anon_pseudonym" in ids


if __name__ == "__main__":
    test_clean_dsu_remapping_and_cl_priority()
    test_spherical_2means_deterministic()
    test_unbounded_full_fragment_traversal_and_error_isolation()
    test_total_budget_2_to_8_ratio_and_boundaries()
    test_medoid_dedup_tfidf_text_override_and_cannot_pairs()
    test_ablation_switches_and_summary_shapes()
    test_reranker_client_pair_cache_and_anonymization()
    print("ALL test_frag_sed.py CHECKS PASSED!")
