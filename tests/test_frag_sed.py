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


class _MockLayaAgent:
    """Deterministic mock Laya agent supporting noul, noul_plain, choice, choice3, and score."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[dict[str, str]], dict[str, dict[str, Any]]]] = []

    def predict_batch(
        self,
        states: list[dict[str, str]],
        questions: dict[str, dict[str, Any]],
        batch_size: int = 32,
    ) -> list[dict[str, Any]]:
        _ = batch_size
        self.calls.append((list(states), dict(questions)))
        outs: list[dict[str, Any]] = []
        for st in states:
            if "text" in st:
                blob_a = st["text"].split("Fragment B:")[0]
                blob_c = st["text"].split("Fragment B:")[1]
            else:
                blob_a = st["anchor_fragment"]
                blob_c = st["candidate_fragment"]

            if ("Alpha" in blob_a and "Alpha" in blob_c) or ("[ENT_1]" in blob_a and "[ENT_1]" in blob_c):
                p = 0.90
            elif ("Beta" in blob_a and "Gamma" in blob_c) or ("Gamma" in blob_a and "Beta" in blob_c):
                p = 0.35
            else:
                p = 0.15

            answers: dict[str, Any] = {}
            for qk, qspec in questions.items():
                qt = qspec["type"]
                if qt == "noul":
                    answers[qk] = {"noul": p, "probabilities": {"true": p, "false": 1.0 - p}}
                elif qt == "choice":
                    if "same_topic_different_event" in qspec["criteria"]:
                        answers[qk] = {
                            "probabilities": {
                                "same_event": p,
                                "same_topic_different_event": (1.0 - p) * 0.6,
                                "unrelated": (1.0 - p) * 0.4,
                            }
                        }
                    else:
                        answers[qk] = {"probabilities": {"same_event": p, "different_event": 1.0 - p}}
                else:  # score
                    answers[qk] = {"score": p * float(max(1, len(qspec["criteria"]) - 1))}
            toks = max(16, (len(blob_a) + len(blob_c)) // 4)
            outs.append({"answers": answers, "usage": {"input_tokens": toks, "truncated": False}})
        return outs


def test_laya_client_modes_clean_cache_and_hysteresis() -> None:
    import tempfile
    from frag_sed.laya_client import (
        LayaDecisionClient,
        LayaScorer,
        build_laya_state,
        clean_fragment_text,
        extract_laya_prob,
        make_laya_questions,
    )

    # 1. Text cleaning & state styles
    raw_anchor = (
        "Anchor Fragment (size=12, keywords: alpha, covid-19):\n"
        "  - Covid-19 hits city 2-1\n"
        "  - Aftershock update"
    )
    cleaned = clean_fragment_text(" ".join(line.strip() for line in raw_anchor.splitlines()))
    assert cleaned == "Covid-19 hits city 2-1 | Aftershock update [keywords: alpha, covid-19]"

    raw_nokw = "Candidate [1] (size=4, keywords: ): - First post - Second post"
    assert clean_fragment_text(raw_nokw) == "First post | Second post"

    raw_nomed = "Anchor Fragment (size=3, keywords: alpha, quake): "
    assert clean_fragment_text(raw_nomed) == "keywords: alpha, quake"
    assert clean_fragment_text("plain untagged text") == "plain untagged text"

    st_plain = build_laya_state(raw_anchor, raw_nokw, state_style="plain_text")
    assert "Fragment A:" in st_plain["text"] and "Fragment B:" in st_plain["text"]

    # 2. Question construction & probability extraction across all 5 modes
    q_choice = make_laya_questions("choice", prompt_style="event", state_style="raw", use_rotation=True)
    assert set(q_choice.keys()) == {"q_fwd", "q_rev"}
    assert q_choice["q_fwd"]["option_order"] == [0, 1] and q_choice["q_rev"]["option_order"] == [1, 0]
    assert set(q_choice["q_fwd"]["criteria"].keys()) == {"same_event", "different_event"}

    q_noul = make_laya_questions("noul", prompt_style="event", state_style="raw", use_rotation=True)
    assert q_noul["q_fwd"]["labels"] == {"false": "B", "true": "A"}
    q_noul_plain = make_laya_questions("noul_plain", prompt_style="concise", state_style="clean", use_rotation=True)
    assert "labels" not in q_noul_plain["q_fwd"]

    q_c3 = make_laya_questions("choice3", prompt_style="event", state_style="clean", use_rotation=True)
    assert set(q_c3.keys()) == {"q_r0", "q_r1", "q_r2"}
    assert q_c3["q_r2"]["option_order"] == [2, 0, 1]

    q_score = make_laya_questions("score", prompt_style="concise", state_style="plain_text", use_rotation=True)
    assert list(q_score.keys()) == ["same_event"]

    assert abs(extract_laya_prob({"q_fwd": {"noul": 0.8}, "q_rev": {"noul": 0.6}}, "noul_plain") - 0.7) < 1e-6
    assert abs(extract_laya_prob({"same_event": {"probabilities": {"same_event": 0.42}}}, "choice3") - 0.42) < 1e-6
    assert abs(extract_laya_prob({"same_event": {"score": 1.5}}, "score", n_levels=3) - 0.75) < 1e-6
    assert (
        abs(extract_laya_prob({"same_event": {"probabilities": {"0": 0.0, "1": 0.5, "2": 0.5}}}, "score", n_levels=3) - 0.75)
        < 1e-6
    )

    # 3. PairScoreCache threshold independence + split_threshold hysteresis + anonymizer Note forwarding
    ds, emb, labels_init = _make_synthetic_dataset()
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_path = Path(tmpdir) / "laya_pairs.jsonl"
        cache1 = PairScoreCache(cache_path)
        agent1 = _MockLayaAgent()
        scorer1 = LayaScorer(agent=agent1)

        cli1 = LayaDecisionClient(
            scorer=scorer1,
            pair_cache=cache1,
            question_mode="noul",
            prompt_style="event",
            state_style="clean",
            use_rotation=True,
            match_threshold=0.50,
        )
        y1, _, st1 = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli1, total_budget=None, max_keywords=0
        )
        assert len(set(y1)) == 3
        assert st1["split_accepted"] == 1 and st1["merge_ops"] == 2
        assert st1["completion_tokens"] == 0 and st1["prompt_tokens"] > 0
        assert cli1.pair_cache_misses > 0

        # Reload cache with higher match_threshold=0.80 -> 100% cache hit, exact prompt tokens
        cache2 = PairScoreCache(cache_path)
        agent2 = _MockLayaAgent()
        cli2 = LayaDecisionClient(
            scorer=LayaScorer(agent=agent2),
            pair_cache=cache2,
            question_mode="noul",
            prompt_style="event",
            state_style="clean",
            use_rotation=True,
            match_threshold=0.80,
        )
        y2, _, st2 = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli2, total_budget=None, max_keywords=0
        )
        assert len(set(y2)) == 3
        assert len(agent2.calls) == 0 and cli2.pair_cache_misses == 0 and cli2.pair_cache_hits > 0
        assert st2["prompt_tokens"] == st1["prompt_tokens"]

        # Enable hysteresis split_threshold=0.20 (Beta/Gamma prob=0.35 >= 0.20 -> no split!) while merge=0.80
        cli3 = LayaDecisionClient(
            scorer=LayaScorer(agent=agent2),
            pair_cache=cache2,
            question_mode="noul",
            prompt_style="event",
            state_style="clean",
            use_rotation=True,
            match_threshold=0.80,
            split_threshold=0.20,
        )
        y3, _, st3 = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli3, total_budget=None, max_keywords=0
        )
        assert len(agent2.calls) == 0 and cli3.pair_cache_misses == 0
        assert st3["split_accepted"] == 0 and st3["merge_ops"] == 2
        assert len(set(y3)) == 2

        # Score mode canonicalizes rotation=False and forwards anonymizer Note:
        audit_store = AnonymizationAuditStore()
        p_builder = make_frag_anonymized_prompt_builder(anon_mode="pseudonym", audit_store=audit_store)
        agent_score = _MockLayaAgent()
        cli_score = LayaDecisionClient(
            scorer=LayaScorer(agent=agent_score),
            pair_cache=None,
            question_mode="score",
            prompt_style="concise",
            state_style="plain_text",
            use_rotation=True,
            match_threshold=0.70,
        )
        assert cli_score.use_rotation is False
        run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli_score,
            total_budget=None, prompt_builder=p_builder,
        )
        assert len(agent_score.calls) > 0
        q_seen = agent_score.calls[0][1]
        assert list(q_seen.keys()) == ["same_event"]
        assert "Note:" in q_seen["same_event"]["instructions"]


def test_laya_calibration_specs_and_pipeline_helpers() -> None:
    import importlib.util
    import tempfile

    script_path = ROOT / "scripts" / "run_calibration_opt_laya.py"
    spec = importlib.util.spec_from_file_location("run_calibration_opt_laya_test", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    assert len(mod.STAGE0_FORMULATIONS) == 10
    s0 = mod.build_stage0_specs()
    s0_ids = [s.exp_id for s in s0]
    assert len(s0_ids) == len(set(s0_ids))
    assert {s.question_mode for s in s0} == {"noul", "noul_plain", "choice", "choice3", "score"}

    f1, f2 = mod.STAGE0_FORMULATIONS[0], mod.STAGE0_FORMULATIONS[4]
    s1, top1_ids, top2_ids, nz_ids = mod.build_stage1_laya_specs(f1, f2)
    s1_ids = [s.exp_id for s in s1]
    assert len(s1_ids) == len(set(s1_ids))
    assert set(top1_ids + top2_ids).issubset(set(nz_ids))

    anchor_dict = {
        "question_mode": f2.question_mode,
        "prompt_style": f2.prompt_style,
        "state_style": f2.state_style,
        "use_rotation": f2.use_rotation,
        "match_threshold": 0.80,
        "max_medoids": 2,
        "max_keywords": f2.max_keywords,
        "m_split": 8,
        "delta": 0.12,
        "tau_lo": 0.50,
        "k": 4,
    }
    s2, factor_map = mod.build_stage2_laya_synergy_specs(anchor_dict)
    s2_ids = [s.exp_id for s in s2]
    assert len(s2_ids) == len(set(s2_ids))
    assert "split_policy" in factor_map and any(e == "L3_wo_split" for _, e in factor_map["split_policy"])

    s3 = mod.build_stage3_optimal_laya_specs({**anchor_dict, "split_threshold": 0.25, "enable_split": True})
    s3_ids = [s.exp_id for s in s3]
    assert len(s3_ids) == len(set(s3_ids)) and len(s3_ids) == 7

    # Run end-to-end synthetic blocks [1, 6] + resume + selection + report generation
    ds, emb, labels_init = _make_synthetic_dataset()
    ctx = {
        "embed_model": "mock-emb",
        "ds": {1: ds, 6: ds},
        "emb": {1: emb, 6: emb},
        "init_2dse": {1: labels_init, 6: labels_init},
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        runs_dir = tmp / "runs"
        out_dir = tmp / "out"
        cache = PairScoreCache(tmp / "laya_cache.jsonl")
        scorer = mod.LayaScorer(agent=_MockLayaAgent())

        stage0_res: dict[str, dict[str, Any]] = {}
        for sp in s0:
            if sp.match_threshold not in (0.50, 0.80):
                continue
            r = mod.run_single_laya_experiment(
                sp, "Event2012", ctx, [1], scorer, cache, runs_dir / "dev", quiet=True
            )
            stage0_res.setdefault(sp.exp_id, {})["Event2012"] = r

        # Re-build complete stage0_res subset restricted to matching forms
        test_forms = (mod.STAGE0_FORMULATIONS[1], mod.STAGE0_FORMULATIONS[4])
        for fdef in test_forms:
            for thr in mod.thr_grid_for_mode(fdef.question_mode):
                eid = f"{fdef.form_id}_t{mod._thr_tag(thr)}"
                if eid not in stage0_res:
                    sp = mod.LayaAblationSpec(
                        exp_id=eid,
                        group="L0_dev_screen",
                        subtable=fdef.form_id,
                        label=fdef.label,
                        question_mode=fdef.question_mode,
                        prompt_style=fdef.prompt_style,
                        state_style=fdef.state_style,
                        use_rotation=fdef.use_rotation,
                        match_threshold=thr,
                        max_medoids=fdef.max_medoids,
                        max_keywords=fdef.max_keywords,
                    )
                    stage0_res.setdefault(eid, {})["Event2012"] = mod.run_single_laya_experiment(
                        sp, "Event2012", ctx, [1], scorer, cache, runs_dir / "dev", quiet=True
                    )

        top1, top2, lb = mod.select_top2_formulations(stage0_res, formulations=test_forms)
        assert len(lb) == 2 and top1.form_id != top2.form_id

        full_all: dict[str, dict[str, Any]] = {}
        for sp in s1[:3]:
            r1 = mod.run_single_laya_experiment(
                sp, "Event2012", ctx, [1, 6], scorer, cache, runs_dir, save_labels_npz=(sp.exp_id == "L1_base_choice_t0p50"), quiet=True
            )
            # Test checkpoint resume on identical blocks
            r1_resumed = mod.run_single_laya_experiment(
                sp, "Event2012", ctx, [1, 6], scorer, cache, runs_dir, save_labels_npz=(sp.exp_id == "L1_base_choice_t0p50"), quiet=True
            )
            assert r1_resumed["mean_full"] == r1["mean_full"]
            full_all.setdefault(sp.exp_id, {})["Event2012"] = r1

        opt_sp = mod._spec_from_params("L5_optimal_unified", "L3_optimal", "L5_optimal", "Optimal Unified", anchor_dict)
        full_all.setdefault("L5_optimal_unified", {})["Event2012"] = mod.run_single_laya_experiment(
            opt_sp, "Event2012", ctx, [1, 6], scorer, cache, runs_dir, save_labels_npz=True, quiet=True
        )
        md_p, csv_p = mod.generate_laya_calibration_report(
            full_all,
            lb,
            top1,
            top2,
            top1_ids,
            top2_ids,
            "L1_base_choice_t0p50",
            {"blocks": 1, "ari": 100.0, "nmi": 100.0, "ami": 100.0, "micro_b3": 100.0, "macro_b3": 100.0, "dev_score": 100.0},
            factor_map,
            anchor_dict,
            anchor_dict,
            "L5_optimal_unified",
            out_dir,
        )
        assert md_p.exists() and csv_p.exists() and (out_dir / "laya_calibration_optimal_meta.json").exists()
        assert "Global Top-10 Full-37 Leaderboard" in md_p.read_text(encoding="utf-8")


def test_llm_prompt_styles_and_qwen8b_calibration_helpers() -> None:
    import importlib.util
    import tempfile
    from frag_sed.ledger import TokenLedger
    from frag_sed.llm_client import LLM_PROMPT_STYLES, make_llm_prompt_builder

    ds, emb, labels_init = _make_synthetic_dataset()
    s0 = _summarize_members(0, [0, 1, 2, 3], ds, emb, max_medoids=2, max_keywords=5)
    s1 = _summarize_members(1, [4, 5, 6, 7], ds, emb, max_medoids=2, max_keywords=5)

    # 1. strict with keywords>0 matches build_frag_select_prompt byte-for-byte
    ref_sys, ref_usr = build_frag_select_prompt(s0, [s1], ds, max_medoids=2, max_keywords=5)
    pb_strict = make_llm_prompt_builder("strict", max_medoids=2, max_keywords=5)
    b_sys, b_usr = pb_strict("r1", "frag_merge", s0, [s1], ds)
    assert b_sys == ref_sys and b_usr == ref_usr

    # 2. clean_empty_keywords=True omits "keywords:" when max_keywords=0
    pb_clean = make_llm_prompt_builder("strict", max_medoids=2, max_keywords=0, clean_empty_keywords=True)
    _, c_usr = pb_clean("r2", "frag_merge", s0, [s1], ds)
    assert "keywords:" not in c_usr and "(size=4):" in c_usr

    # 3. balanced_subevent, inclusive_story, and asymmetric (frag_split != frag_merge)
    assert set(LLM_PROMPT_STYLES) == {"strict", "balanced_subevent", "inclusive_story", "asymmetric"}
    pb_bal = make_llm_prompt_builder("balanced_subevent", max_medoids=2, max_keywords=0)
    pb_inc = make_llm_prompt_builder("inclusive_story", max_medoids=2, max_keywords=0)
    pb_asym = make_llm_prompt_builder("asymmetric", max_medoids=2, max_keywords=0)

    bal_sys, _ = pb_bal("r3", "frag_merge", s0, [s1], ds)
    inc_sys, _ = pb_inc("r4", "frag_merge", s0, [s1], ds)
    sp_sys, sp_usr = pb_asym("r5", "frag_split", s0, [s1], ds)
    mg_sys, _ = pb_asym("r6", "frag_merge", s0, [s1], ds)
    assert bal_sys != ref_sys and inc_sys != bal_sys
    assert sp_sys != mg_sys and '{"matches": [1]}' in sp_usr

    # 4. Run FRAG-SED with asymmetric prompt builder
    y_asym, _, st_asym = run_frag_sed(
        block_id=2,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=_MockClient(),
        total_budget=None,
        max_medoids=2,
        max_keywords=0,
        prompt_builder=pb_asym,
    )
    assert len(set(y_asym)) == 3 and st_asym["merge_ops"] == 2

    # 5. Calibration runner spec deduplication + synthetic run/resume/report
    script_path = ROOT / "scripts" / "run_calibration_opt_qwen3_8b.py"
    spec = importlib.util.spec_from_file_location("run_calibration_opt_qwen3_8b_test", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    for mode_name in ("compact", "full"):
        s1_specs = mod.build_stage1_qwen8b_specs(mode=mode_name)
        assert len(s1_specs) == len({s.exp_id for s in s1_specs})
        anchor_dict = {
            "prompt_style": "balanced_subevent",
            "max_medoids": 2,
            "max_keywords": 0,
            "k": 4,
            "tau_lo": 0.50,
            "m_split": 8,
            "delta": 0.12,
            "enable_split": True,
            "use_cannot_link": True,
        }
        s2_specs, fmap = mod.build_stage2_qwen8b_synergy_specs(anchor_dict, mode=mode_name)
        assert len(s2_specs) == len({s.exp_id for s in s2_specs})
        assert "enable_split" in fmap and any(e == "Q2_wo_split" for _, e in fmap["enable_split"])
        s3_specs = mod.build_stage3_full37_specs(anchor_dict, mode=mode_name)
        assert len(s3_specs) == len({s.exp_id for s in s3_specs})

    class _LedgerMockClient(_MockClient):
        def __init__(self, ledger_obj: TokenLedger) -> None:
            super().__init__()
            self.model = "mock-qwen3-8b"
            self.ledger = ledger_obj

        def call_json(self, **kwargs: Any) -> Optional[Tuple[Dict[str, Any], int, int, float, str]]:
            res = super().call_json(**kwargs)
            if res is not None:
                parsed, pt, ct, lat, status = res
                self.ledger.log_call(
                    request_id=kwargs["request_id"],
                    block_id=kwargs["block_id"],
                    strategy=kwargs["strategy"],
                    query_type=kwargs["query_type"],
                    model=self.model,
                    request_hash=f"{kwargs['request_id']}_{kwargs['block_id']}",
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_sec=lat,
                    status=status,
                    response_payload=parsed,
                    from_cache=False,
                )
            return res

    ctx = {
        "embed_model": "mock-emb",
        "ds": {1: ds, 6: ds},
        "emb": {1: emb, 6: emb},
        "init_2dse": {1: labels_init, 6: labels_init},
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        runs_dir = tmp / "runs"
        out_dir = tmp / "out"
        cli = _LedgerMockClient(TokenLedger(tmp / "ledger"))
        s1_specs = mod.build_stage1_qwen8b_specs(mode="compact")
        dev_res: dict[str, dict[str, Any]] = {}
        for sp in s1_specs[:3]:
            r = mod.run_single_qwen8b_experiment(
                sp, "Event2012", ctx, [1], cli, runs_dir / "dev", max_workers=2, quiet=True
            )
            r_resumed = mod.run_single_qwen8b_experiment(
                sp, "Event2012", ctx, [1], cli, runs_dir / "dev", max_workers=2, quiet=True
            )
            assert r_resumed["mean_full"] == r["mean_full"]
            dev_res.setdefault(sp.exp_id, {})["Event2012"] = r

        anchor_dict = {
            "prompt_style": "strict",
            "max_medoids": 2,
            "max_keywords": 0,
            "k": 4,
            "tau_lo": 0.50,
            "m_split": 8,
            "delta": 0.12,
            "enable_split": True,
            "use_cannot_link": True,
        }
        _, fmap = mod.build_stage2_qwen8b_synergy_specs(anchor_dict, mode="compact")
        full_res: dict[str, dict[str, Any]] = {}
        for sp in mod.build_stage3_full37_specs(anchor_dict, mode="compact")[:3]:
            full_res.setdefault(sp.exp_id, {})["Event2012"] = mod.run_single_qwen8b_experiment(
                sp,
                "Event2012",
                ctx,
                [1, 6],
                cli,
                runs_dir / "full37",
                max_workers=2,
                save_labels_npz=(sp.exp_id in ("Q5_base_default_full37", "Q5_optimal_full37")),
                quiet=True,
            )
        md_p, csv_p = mod.generate_qwen8b_calibration_report(
            dev_res,
            full_res,
            [s.exp_id for s in s1_specs[:3]],
            "Q1_strict_nokw",
            {"blocks": 1, "ari": 100.0, "nmi": 100.0, "ami": 100.0, "micro_b3": 100.0, "macro_b3": 100.0, "dev_score": 100.0},
            fmap,
            anchor_dict,
            "Q1_strict_nokw",
            anchor_dict,
            out_dir,
        )
        assert md_p.exists() and csv_p.exists() and (out_dir / "qwen3_8b_calibration_optimal_meta.json").exists()
        assert "Full-37 Validation" in md_p.read_text(encoding="utf-8")


class _MockKevBackend:
    """Deterministic offline Kev backend scoring lowered `(rec, meta)` records."""

    def __init__(self, precision_tag: str = "bf16", temperature: float = 2.19) -> None:
        self.precision_tag = precision_tag
        self.temperature = temperature
        self.calls: list[list[tuple[dict[str, Any], list[dict[str, Any]]]]] = []

    def score_records(
        self,
        recs_and_meta: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    ) -> list[dict[str, Any]]:
        self.calls.append(list(recs_and_meta))
        outs: list[dict[str, Any]] = []
        for rec, meta in recs_and_meta:
            state_txt = rec["state"]
            if "candidate_fragment:" in state_txt:
                blob_a, blob_c = state_txt.split("candidate_fragment:", 1)
            elif "Fragment B:" in state_txt:
                blob_a, blob_c = state_txt.split("Fragment B:", 1)
            else:
                blob_a, blob_c = state_txt, ""

            if ("Alpha" in blob_a and "Alpha" in blob_c) or ("[ENT_1]" in blob_a and "[ENT_1]" in blob_c):
                p = 0.90
            elif ("Beta" in blob_a and "Gamma" in blob_c) or ("Gamma" in blob_a and "Beta" in blob_c):
                p = 0.35
            else:
                p = 0.15

            q_probs: list[list[float]] = []
            for m in meta:
                qt = m["type"]
                if qt == "score":
                    # Calibrated distribution whose expected level / 2 equals `p`
                    q_probs.append([max(0.0, 1.0 - p), 0.0, p])
                elif qt == "noul":
                    q_probs.append([1.0 - p, p])
                else:  # choice / choice3 keyed dynamically by meta["keys"]
                    vec: list[float] = []
                    rem = max(1, len(m["keys"]) - 1)
                    for kname in m["keys"]:
                        vec.append(p if kname == "same_event" else (1.0 - p) / float(rem))
                    q_probs.append(vec)
            toks = max(24, len(state_txt) // 4 + 16)
            outs.append({"probs": q_probs, "input_tokens": toks, "truncated": False})
        return outs


def test_kev_client_and_laya_config_runner() -> None:
    import importlib.util
    import tempfile
    from frag_sed.kev_client import (
        DEFAULT_KEV_MODEL,
        KevDecisionClient,
        KevScorer,
        build_kev_state,
        extract_kev_prob,
        kev_questions_to_record,
        make_kev_questions,
    )
    from frag_sed.laya_client import build_laya_state, make_laya_questions

    # 1. Question specs for all 5 modes: no Laya-only keys, proper dict rotations, Laya parity
    for mode in ("score", "noul", "noul_plain", "choice", "choice3"):
        for pstyle in ("event", "concise"):
            qmap = make_kev_questions(
                mode=mode,
                prompt_style=pstyle,
                state_style="clean",
                use_rotation=True,
                instruction_note="Note: anon",
            )
            for qspec in qmap.values():
                assert "option_order" not in qspec and "labels" not in qspec
                assert "Note: anon" in qspec["instructions"]
            if mode in ("score", "noul", "noul_plain"):
                assert list(qmap.keys()) == ["same_event"]
            elif mode == "choice":
                assert list(qmap.keys()) == ["q_fwd", "q_rev"]
                assert list(qmap["q_fwd"]["criteria"].keys()) == ["same_event", "different_event"]
                assert list(qmap["q_rev"]["criteria"].keys()) == ["different_event", "same_event"]
            else:
                assert list(qmap.keys()) == ["q_r0", "q_r1", "q_r2"]
                assert list(qmap["q_r1"]["criteria"].keys())[0] == "same_topic_different_event"

    # Parity between Laya & Kev optimal score/event/clean formulation
    k_opt_q = make_kev_questions("score", prompt_style="event", state_style="clean", use_rotation=False)
    l_opt_q = make_laya_questions("score", prompt_style="event", state_style="clean", use_rotation=False)
    assert k_opt_q["same_event"]["instructions"] == l_opt_q["same_event"]["instructions"]
    assert k_opt_q["same_event"]["criteria"] == l_opt_q["same_event"]["criteria"]
    sample_a = "Anchor Fragment (size=2, keywords: ): - Alpha one"
    sample_c = "Candidate [1] (size=2, keywords: ): - Alpha two"
    assert build_kev_state(sample_a, sample_c, "clean") == build_laya_state(sample_a, sample_c, "clean")

    # 2. Record lowering & probability extraction across modes
    rec_s, meta_s = kev_questions_to_record(build_kev_state(sample_a, sample_c, "clean"), k_opt_q)
    assert len(meta_s) == 1 and meta_s[0]["type"] == "score" and rec_s["questions"][0]["options"] == l_opt_q["same_event"]["criteria"]
    assert abs(extract_kev_prob([[0.0, 0.5, 0.5]], meta_s, "score") - 0.75) < 1e-6

    q_n = make_kev_questions("noul", prompt_style="event", state_style="clean")
    _, meta_n = kev_questions_to_record({"anchor_fragment": "a", "candidate_fragment": "b"}, q_n)
    assert abs(extract_kev_prob([[0.25, 0.75]], meta_n, "noul") - 0.75) < 1e-6

    q_c = make_kev_questions("choice", prompt_style="event", state_style="clean", use_rotation=True)
    _, meta_c = kev_questions_to_record({"anchor_fragment": "a", "candidate_fragment": "b"}, q_c)
    assert abs(extract_kev_prob([[0.8, 0.2], [0.4, 0.6]], meta_c, "choice") - 0.70) < 1e-6

    q_c3 = make_kev_questions("choice3", prompt_style="event", state_style="clean", use_rotation=True)
    _, meta_c3 = kev_questions_to_record({"anchor_fragment": "a", "candidate_fragment": "b"}, q_c3)
    expected_c3 = (0.4 + 0.5 + 0.5) / 3.0
    assert abs(extract_kev_prob([[0.4, 0.4, 0.2], [0.3, 0.2, 0.5], [0.1, 0.5, 0.4]], meta_c3, "choice3") - expected_c3) < 1e-6

    # 3. PairScoreCache threshold independence + precision/temperature key isolation + hysteresis + anonymizer Note
    assert KevDecisionClient.make_pair_key(
        DEFAULT_KEV_MODEL, "bf16", 2.19, "score", "event", "clean", False, "", "a", "c"
    ) != KevDecisionClient.make_pair_key(
        DEFAULT_KEV_MODEL, "nf4_fp16", 2.19, "score", "event", "clean", False, "", "a", "c"
    )
    assert KevDecisionClient.make_pair_key(
        DEFAULT_KEV_MODEL, "bf16", 2.19, "score", "event", "clean", False, "", "a", "c"
    ) != KevDecisionClient.make_pair_key(
        DEFAULT_KEV_MODEL, "bf16", 1.0, "score", "event", "clean", False, "", "a", "c"
    )

    ds, emb, labels_init = _make_synthetic_dataset()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cache_path = tmp / "kev_pairs.jsonl"
        cache1 = PairScoreCache(cache_path)
        backend_bf16 = _MockKevBackend(precision_tag="bf16", temperature=2.19)
        scorer_bf16 = KevScorer(backend=backend_bf16)

        cli1 = KevDecisionClient(
            scorer=scorer_bf16,
            pair_cache=cache1,
            question_mode="score",
            prompt_style="event",
            state_style="clean",
            match_threshold=0.50,
        )
        y1, _, st1 = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli1, total_budget=None, max_medoids=1, max_keywords=0
        )
        assert len(set(y1)) == 3
        assert st1["split_accepted"] == 1 and st1["merge_ops"] == 2
        assert st1["completion_tokens"] == 0 and st1["prompt_tokens"] > 0
        assert cli1.pair_cache_misses > 0

        # Higher threshold with same precision -> 100% cache hit & identical prompt_tokens
        cache2 = PairScoreCache(cache_path)
        backend_bf16_idle = _MockKevBackend(precision_tag="bf16", temperature=2.19)
        cli2 = KevDecisionClient(
            scorer=KevScorer(backend=backend_bf16_idle),
            pair_cache=cache2,
            question_mode="score",
            prompt_style="event",
            state_style="clean",
            match_threshold=0.80,
        )
        y2, _, st2 = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli2, total_budget=None, max_medoids=1, max_keywords=0
        )
        assert len(set(y2)) == 3
        assert len(backend_bf16_idle.calls) == 0 and cli2.pair_cache_misses == 0 and cli2.pair_cache_hits > 0
        assert st2["prompt_tokens"] == st1["prompt_tokens"]

        # Different precision_tag -> cache miss (no cross-precision leakage!)
        backend_4bit = _MockKevBackend(precision_tag="nf4_fp16", temperature=2.19)
        cli_4bit = KevDecisionClient(
            scorer=KevScorer(backend=backend_4bit),
            pair_cache=cache2,
            question_mode="score",
            prompt_style="event",
            state_style="clean",
            match_threshold=0.80,
        )
        run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli_4bit, total_budget=None, max_medoids=1, max_keywords=0
        )
        assert len(backend_4bit.calls) > 0 and cli_4bit.pair_cache_misses > 0

        # Hysteresis split_threshold=0.20 suppresses split while keeping merge=0.80
        cli_hyst = KevDecisionClient(
            scorer=KevScorer(backend=backend_bf16_idle),
            pair_cache=cache2,
            question_mode="score",
            prompt_style="event",
            state_style="clean",
            match_threshold=0.80,
            split_threshold=0.20,
        )
        y3, _, st3 = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli_hyst, total_budget=None, max_medoids=1, max_keywords=0
        )
        assert len(backend_bf16_idle.calls) == 0 and st3["split_accepted"] == 0 and st3["merge_ops"] == 2
        assert len(set(y3)) == 2

        # Anonymizer Note forwarding
        audit_store = AnonymizationAuditStore()
        p_builder = make_frag_anonymized_prompt_builder(anon_mode="pseudonym", audit_store=audit_store, max_medoids=1)
        backend_anon = _MockKevBackend(precision_tag="bf16", temperature=2.19)
        cli_anon = KevDecisionClient(
            scorer=KevScorer(backend=backend_anon),
            pair_cache=None,
            question_mode="score",
            prompt_style="event",
            state_style="clean",
            match_threshold=0.70,
        )
        run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli_anon,
            total_budget=None, max_medoids=1, max_keywords=0, prompt_builder=p_builder,
        )
        assert len(backend_anon.calls) > 0
        rec_seen, _ = backend_anon.calls[0][0]
        assert "Note:" in rec_seen["questions"][0]["instr"]

    # 4. scripts/run_kev_laya_config.py end-to-end synthetic check
    script_path = ROOT / "scripts" / "run_kev_laya_config.py"
    spec = importlib.util.spec_from_file_location("run_kev_laya_config_test", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    specs = mod.build_kev_laya_specs()
    assert [s.exp_id for s in specs] == [
        "K0_step0_2dse",
        "K1_laya_opt_wo_split",
        "K2_laya_opt_unified",
        "K3_laya_opt_hysteresis",
    ]
    for s in specs[1:]:
        assert (s.question_mode, s.prompt_style, s.state_style, s.use_rotation) == ("score", "event", "clean", False)
        assert (s.max_medoids, s.max_keywords, s.match_threshold, s.tau_lo, s.k) == (1, 0, 0.70, 0.70, 2)

    ctx = {
        "embed_model": "mock-emb",
        "ds": {1: ds, 6: ds},
        "emb": {1: emb, 6: emb},
        "init_2dse": {1: labels_init, 6: labels_init},
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        runs_dir = tmp / "runs"
        out_dir = tmp / "out"
        scorer = KevScorer(backend=_MockKevBackend(precision_tag="bf16", temperature=2.19))
        caches = {"Event2012": PairScoreCache(tmp / "kev_2012.jsonl")}
        md_p, csv_p, meta = mod.run_kev_laya_pipeline(
            {"Event2012": ctx},
            ["Event2012"],
            scorer,
            caches,
            runs_dir,
            out_dir,
            blocks_by_ds={"Event2012": [1, 6]},
        )
        assert md_p.exists() and csv_p.exists()
        assert (out_dir / "kev_9b_laya_config_meta.json").exists()
        assert (out_dir / "K_optimal_cross_day_results.json").exists()
        assert meta["best_kev_id"] in {"K1_laya_opt_wo_split", "K2_laya_opt_unified", "K3_laya_opt_hysteresis"}
        # Resume check on identical blocks
        r_resumed = mod.run_single_kev_experiment(
            specs[1], "Event2012", ctx, [1, 6], scorer, caches["Event2012"], runs_dir, quiet=True
        )
        assert r_resumed["precision_tag"] == "bf16" and abs(r_resumed["effective_temperature"] - 2.19) < 1e-6


class _MockClefBackend:
    """Deterministic offline Clef-Flash backend scoring lowered SystemOne records."""

    def __init__(self, precision_tag: str = "bf16") -> None:
        self.precision_tag = precision_tag
        self.calls: list[list[dict[str, Any]]] = []

    def score_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        from frag_sed.clef_client import clef_question_options

        self.calls.append(list(records))
        outs: list[dict[str, Any]] = []
        for rec in records:
            st = rec["state"]
            if isinstance(st, dict) and "anchor_fragment" in st:
                blob_a = str(st["anchor_fragment"])
                blob_c = str(st["candidate_fragment"])
            elif isinstance(st, dict) and "text" in st:
                blob_a, blob_c = str(st["text"]).split("Fragment B:", 1)
            else:
                blob_a, blob_c = str(st), ""

            if ("Alpha" in blob_a and "Alpha" in blob_c) or ("[ENT_1]" in blob_a and "[ENT_1]" in blob_c):
                p = 0.90
            elif ("Beta" in blob_a and "Gamma" in blob_c) or ("Gamma" in blob_a and "Beta" in blob_c):
                p = 0.35
            else:
                p = 0.15

            q = rec["questions"]["same_event"]
            opt_ids = [oid for oid, _ in clef_question_options(q)]
            qt = q["type"]
            if qt == "score":
                probs = [max(0.0, 1.0 - p), 0.0, p]
            elif qt == "noul":
                # Clef option order is ("true", "false") -> index 0 is "true"
                probs = [p if oid == "true" else (1.0 - p) for oid in opt_ids]
            else:  # choice / choice3 keyed alphabetically by option_ids
                rem = max(1, len(opt_ids) - 1)
                probs = [p if oid == "same_event" else (1.0 - p) / float(rem) for oid in opt_ids]

            toks = max(24, (len(blob_a) + len(blob_c)) // 4 + 16)
            outs.append({"probs": probs, "input_tokens": toks, "truncated": False})
        return outs


def test_clef_client_and_laya_config_runner() -> None:
    import importlib.util
    import tempfile
    from frag_sed.clef_client import (
        DEFAULT_CLEF_MAX_LENGTH,
        DEFAULT_CLEF_MODEL,
        ClefDecisionClient,
        ClefScorer,
        _load_joint_schema_module,
        build_clef_state,
        clef_question_options,
        extract_clef_prob,
        make_clef_questions,
    )
    from frag_sed.laya_client import build_laya_state, make_laya_questions

    # 1. Question specs for all 5 modes: no Laya-only keys, Laya score/event/clean parity, Note: forwarding
    for mode in ("score", "noul", "noul_plain", "choice", "choice3"):
        for pstyle in ("event", "concise"):
            qmap = make_clef_questions(
                mode=mode,
                prompt_style=pstyle,
                state_style="clean",
                instruction_note="Note: anon",
            )
            assert list(qmap.keys()) == ["same_event"]
            qspec = qmap["same_event"]
            assert "option_order" not in qspec and "labels" not in qspec
            assert "Note: anon" in qspec["instructions"]

    c_opt_q = make_clef_questions("score", prompt_style="event", state_style="clean")
    l_opt_q = make_laya_questions("score", prompt_style="event", state_style="clean", use_rotation=False)
    assert c_opt_q["same_event"]["instructions"] == l_opt_q["same_event"]["instructions"]
    assert c_opt_q["same_event"]["criteria"] == l_opt_q["same_event"]["criteria"]
    sample_a = "Anchor Fragment (size=2, keywords: ): - Alpha one"
    sample_c = "Candidate [1] (size=2, keywords: ): - Alpha two"
    assert build_clef_state(sample_a, sample_c, "clean") == build_laya_state(sample_a, sample_c, "clean")

    # 2. Verify Clef option order (`noul` true-first, `choice` sorted, `score` indexed)
    q_n = make_clef_questions("noul")["same_event"]
    opts_n = [oid for oid, _ in clef_question_options(q_n)]
    assert opts_n == ["true", "false"]
    assert abs(extract_clef_prob(opts_n, [0.85, 0.15], "noul") - 0.85) < 1e-6

    q_c = make_clef_questions("choice")["same_event"]
    opts_c = [oid for oid, _ in clef_question_options(q_c)]
    assert opts_c == ["different_event", "same_event"]
    assert abs(extract_clef_prob(opts_c, [0.22, 0.78], "choice") - 0.78) < 1e-6

    q_c3 = make_clef_questions("choice3")["same_event"]
    opts_c3 = [oid for oid, _ in clef_question_options(q_c3)]
    assert opts_c3 == ["same_event", "same_topic_different_event", "unrelated"]
    assert abs(extract_clef_prob(opts_c3, [0.64, 0.26, 0.10], "choice3") - 0.64) < 1e-6

    q_s = make_clef_questions("score")["same_event"]
    opts_s = [oid for oid, _ in clef_question_options(q_s)]
    assert opts_s == ["0", "1", "2"]
    assert abs(extract_clef_prob(opts_s, [0.0, 0.5, 0.5], "score") - 0.75) < 1e-6

    # 2b. Python 3.13 `dataclasses` + HF Hub symlink/extensionless-blob safety for `_load_joint_schema_module`
    import importlib.machinery
    import os

    with tempfile.TemporaryDirectory() as jsm_tmp:
        tmp_root = Path(jsm_tmp)
        snap_dir = tmp_root / "valid_snap"
        snap_dir.mkdir(parents=True, exist_ok=True)
        src_text = "\n".join(
            [
                "from __future__ import annotations",
                "from dataclasses import dataclass",
                "",
                "@dataclass(frozen=True)",
                "class EncodedQuestion:",
                "    question_id: str",
                "    option_ids: tuple[str, ...]",
                "",
            ]
        )
        (snap_dir / "joint_schema_model.py").write_text(src_text, encoding="utf-8")
        mod = _load_joint_schema_module(snap_dir)
        assert sys.modules.get(mod.__name__) is mod
        eq = mod.EncodedQuestion("same_event", ("0", "1"))
        assert eq.question_id == "same_event" and eq.option_ids == ("0", "1")
        mod2 = _load_joint_schema_module(snap_dir)
        assert mod2 is mod
        sys.modules.pop(mod.__name__, None)

        # Extensionless blob file (simulating resolved HF Hub blob) via explicit SourceFileLoader
        blob_path = tmp_root / "blobs" / "abc123noext"
        blob_path.parent.mkdir(parents=True, exist_ok=True)
        blob_path.write_text(src_text, encoding="utf-8")
        extless_name = "test_extless_clef_jsm"
        extless_loader = importlib.machinery.SourceFileLoader(extless_name, str(blob_path))
        extless_spec = importlib.util.spec_from_file_location(extless_name, str(blob_path), loader=extless_loader)
        assert extless_spec is not None and extless_spec.loader is not None
        extless_mod = importlib.util.module_from_spec(extless_spec)
        sys.modules[extless_name] = extless_mod
        extless_spec.loader.exec_module(extless_mod)
        assert extless_mod.EncodedQuestion("same_event", ("0", "1")).question_id == "same_event"
        sys.modules.pop(extless_name, None)

        # Symlink `joint_schema_model.py -> ../blobs/abc123noext` (Linux/Colab HF Hub layout; skip if OS forbids symlinks)
        sym_snap = tmp_root / "sym_snap"
        sym_snap.mkdir(parents=True, exist_ok=True)
        link_path = sym_snap / "joint_schema_model.py"
        try:
            os.symlink(blob_path, link_path)
        except OSError:
            pass
        else:
            sym_mod = _load_joint_schema_module(sym_snap)
            assert sys.modules.get(sym_mod.__name__) is sym_mod
            assert sym_mod.EncodedQuestion("same_event", ("0", "1")).option_ids == ("0", "1")
            sys.modules.pop(sym_mod.__name__, None)

        bad_dir = tmp_root / "broken_snap"
        bad_dir.mkdir(parents=True, exist_ok=True)
        (bad_dir / "joint_schema_model.py").write_text(
            'raise RuntimeError("boom")\n',
            encoding="utf-8",
        )
        bad_mod_name = f"clef_joint_schema_{abs(hash(os.path.abspath(str(bad_dir / 'joint_schema_model.py'))))}"
        raised = False
        try:
            _load_joint_schema_module(bad_dir)
        except RuntimeError as exc:
            raised = "boom" in str(exc)
        assert raised and bad_mod_name not in sys.modules

    # 3. PairScoreCache threshold independence + precision/max_length key isolation + hysteresis + anonymizer Note
    assert ClefDecisionClient.make_pair_key(
        DEFAULT_CLEF_MODEL, "bf16", DEFAULT_CLEF_MAX_LENGTH, "score", "event", "clean", "", "a", "c"
    ) != ClefDecisionClient.make_pair_key(
        DEFAULT_CLEF_MODEL, "nf4_fp16", DEFAULT_CLEF_MAX_LENGTH, "score", "event", "clean", "", "a", "c"
    )

    ds, emb, labels_init = _make_synthetic_dataset()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cache_path = tmp / "clef_pairs.jsonl"
        cache1 = PairScoreCache(cache_path)
        backend_bf16 = _MockClefBackend(precision_tag="bf16")
        scorer_bf16 = ClefScorer(backend=backend_bf16)

        cli1 = ClefDecisionClient(
            scorer=scorer_bf16,
            pair_cache=cache1,
            question_mode="score",
            prompt_style="event",
            state_style="clean",
            match_threshold=0.50,
        )
        y1, _, st1 = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli1, total_budget=None, max_medoids=1, max_keywords=0
        )
        assert len(set(y1)) == 3
        assert st1["split_accepted"] == 1 and st1["merge_ops"] == 2
        assert st1["completion_tokens"] == 0 and st1["prompt_tokens"] > 0
        assert cli1.pair_cache_misses > 0

        # Higher threshold with same precision -> 100% cache hit & identical prompt_tokens
        cache2 = PairScoreCache(cache_path)
        backend_bf16_idle = _MockClefBackend(precision_tag="bf16")
        cli2 = ClefDecisionClient(
            scorer=ClefScorer(backend=backend_bf16_idle),
            pair_cache=cache2,
            question_mode="score",
            prompt_style="event",
            state_style="clean",
            match_threshold=0.80,
        )
        y2, _, st2 = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli2, total_budget=None, max_medoids=1, max_keywords=0
        )
        assert len(set(y2)) == 3
        assert len(backend_bf16_idle.calls) == 0 and cli2.pair_cache_misses == 0 and cli2.pair_cache_hits > 0
        assert st2["prompt_tokens"] == st1["prompt_tokens"]

        # Different precision_tag -> cache miss
        backend_4bit = _MockClefBackend(precision_tag="nf4_fp16")
        cli_4bit = ClefDecisionClient(
            scorer=ClefScorer(backend=backend_4bit),
            pair_cache=cache2,
            question_mode="score",
            prompt_style="event",
            state_style="clean",
            match_threshold=0.80,
        )
        run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli_4bit, total_budget=None, max_medoids=1, max_keywords=0
        )
        assert len(backend_4bit.calls) > 0 and cli_4bit.pair_cache_misses > 0

        # Hysteresis split_threshold=0.20 suppresses split while keeping merge=0.80
        cli_hyst = ClefDecisionClient(
            scorer=ClefScorer(backend=backend_bf16_idle),
            pair_cache=cache2,
            question_mode="score",
            prompt_style="event",
            state_style="clean",
            match_threshold=0.80,
            split_threshold=0.20,
        )
        y3, _, st3 = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli_hyst, total_budget=None, max_medoids=1, max_keywords=0
        )
        assert len(backend_bf16_idle.calls) == 0 and st3["split_accepted"] == 0 and st3["merge_ops"] == 2
        assert len(set(y3)) == 2

        # Anonymizer Note forwarding
        audit_store = AnonymizationAuditStore()
        p_builder = make_frag_anonymized_prompt_builder(anon_mode="pseudonym", audit_store=audit_store, max_medoids=1)
        backend_anon = _MockClefBackend(precision_tag="bf16")
        cli_anon = ClefDecisionClient(
            scorer=ClefScorer(backend=backend_anon),
            pair_cache=None,
            question_mode="score",
            prompt_style="event",
            state_style="clean",
            match_threshold=0.70,
        )
        run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli_anon,
            total_budget=None, max_medoids=1, max_keywords=0, prompt_builder=p_builder,
        )
        assert len(backend_anon.calls) > 0
        rec_seen = backend_anon.calls[0][0]
        assert "Note:" in rec_seen["questions"]["same_event"]["instructions"]

    # 4. scripts/run_clef_laya_config.py end-to-end synthetic check
    script_path = ROOT / "scripts" / "run_clef_laya_config.py"
    spec = importlib.util.spec_from_file_location("run_clef_laya_config_test", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    specs = mod.build_clef_laya_specs()
    assert [s.exp_id for s in specs] == [
        "C0_step0_2dse",
        "C1_laya_opt_wo_split",
        "C2_laya_opt_unified",
        "C3_laya_opt_hysteresis",
    ]
    for s in specs[1:]:
        assert (s.question_mode, s.prompt_style, s.state_style, s.use_rotation) == ("score", "event", "clean", False)
        assert (s.max_medoids, s.max_keywords, s.match_threshold, s.tau_lo, s.k) == (1, 0, 0.70, 0.70, 2)

    ctx = {
        "embed_model": "mock-emb",
        "ds": {1: ds, 6: ds},
        "emb": {1: emb, 6: emb},
        "init_2dse": {1: labels_init, 6: labels_init},
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        runs_dir = tmp / "runs"
        out_dir = tmp / "out"
        scorer = ClefScorer(backend=_MockClefBackend(precision_tag="bf16"))
        caches = {"Event2012": PairScoreCache(tmp / "clef_2012.jsonl")}
        md_p, csv_p, meta = mod.run_clef_laya_pipeline(
            {"Event2012": ctx},
            ["Event2012"],
            scorer,
            caches,
            runs_dir,
            out_dir,
            blocks_by_ds={"Event2012": [1, 6]},
        )
        assert md_p.exists() and csv_p.exists()
        assert (out_dir / "clef_flash_9b_laya_config_meta.json").exists()
        assert (out_dir / "C_optimal_cross_day_results.json").exists()
        assert meta["best_clef_id"] in {"C1_laya_opt_wo_split", "C2_laya_opt_unified", "C3_laya_opt_hysteresis"}
        r_resumed = mod.run_single_clef_experiment(
            specs[1], "Event2012", ctx, [1, 6], scorer, caches["Event2012"], runs_dir, quiet=True
        )
        assert r_resumed["precision_tag"] == "bf16" and r_resumed["max_length"] == DEFAULT_CLEF_MAX_LENGTH


class _MockRerankProbScorer:
    def score_pairs_detailed(self, pairs, instruction="", max_length=2048, batch_size=16):
        _ = (instruction, max_length, batch_size)
        outs = []
        for a, c in pairs:
            if ("Alpha" in a and "Alpha" in c) or ("Beta" in a and "Beta" in c) or ("Gamma" in a and "Gamma" in c):
                p = 0.85
            elif ("Beta" in a and "Gamma" in c) or ("Gamma" in a and "Beta" in c):
                p = 0.35
            else:
                p = 0.05
            outs.append((p, max(12, (len(a) + len(c)) // 4), False))
        return outs


def test_reranker_split_threshold_hysteresis() -> None:
    import tempfile
    from frag_sed.ledger import TokenLedger
    from frag_sed.reranker import PairScoreCache, Qwen3RerankerClient

    ds, emb, labels_init = _make_synthetic_dataset()
    scorer = _MockRerankProbScorer()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cache = PairScoreCache(tmp / "rerank_hyst.jsonl")
        ledger_plain = TokenLedger(tmp / "ledger_plain")
        cli_plain = Qwen3RerankerClient(
            scorer=scorer, ledger=ledger_plain, pair_cache=cache, match_threshold=0.80, split_threshold=None
        )
        y1, _, st1 = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli_plain, total_budget=None, max_keywords=0
        )
        assert st1["split_accepted"] == 1 and st1["merge_ops"] == 2 and len(set(y1)) == 3

        ledger_hyst = TokenLedger(tmp / "ledger_hyst")
        cli_hyst = Qwen3RerankerClient(
            scorer=scorer, ledger=ledger_hyst, pair_cache=cache, match_threshold=0.80, split_threshold=0.20
        )
        y2, _, st2 = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli_hyst, total_budget=None, max_keywords=0
        )
        # Beta/Gamma prob=0.35 >= split_threshold=0.20 -> split rejected, Alpha fragments still merge
        assert st2["split_accepted"] == 0 and st2["merge_ops"] == 2 and len(set(y2)) == 2
        assert cli_hyst.pair_cache_misses == 0 and cli_hyst.pair_cache_hits > 0


def test_internal_cosine_and_oracle_baselines() -> None:
    from sklearn.metrics import adjusted_rand_score
    from frag_sed.baselines import (
        CosineThresholdClient,
        OracleDecisionClient,
        calibrate_prob_thresholds_on_dev,
        make_cosine_prompt_builder,
        make_oracle_prompt_builder,
    )

    ds, emb, labels_init = _make_synthetic_dataset()
    cos_cli = CosineThresholdClient(match_threshold=0.70, split_threshold=0.30)
    y_cos, _, st_cos = run_frag_sed(
        block_id=2,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=cos_cli,
        total_budget=None,
        max_keywords=0,
        prompt_builder=make_cosine_prompt_builder(emb),
    )
    assert st_cos["total_tokens"] == 0 and st_cos["merge_ops"] == 2
    assert len(set(y_cos)) <= 3

    oracle_cli = OracleDecisionClient()
    assert oracle_cli.is_deployable is False
    y_ora, _, st_ora = run_frag_sed(
        block_id=2,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=oracle_cli,
        total_budget=None,
        max_keywords=0,
        prompt_builder=make_oracle_prompt_builder(),
    )
    assert st_ora["total_tokens"] == 0 and st_ora["split_accepted"] == 1 and st_ora["merge_ops"] == 2
    assert adjusted_rand_score(ds.labels, y_ora) == 1.0

    # Calibration objective selection + deterministic smallest-threshold tie breaking
    table = {
        0.10: {"ami": 82.0, "nmi": 83.0, "ari": 75.0, "micro_b3": 70.0, "macro_b3": 70.0},
        0.30: {"ami": 85.0, "nmi": 86.0, "ari": 78.0, "micro_b3": 60.0, "macro_b3": 60.0},
        0.50: {"ami": 81.0, "nmi": 82.0, "ari": 74.0, "micro_b3": 95.0, "macro_b3": 95.0},
    }
    res_3m = calibrate_prob_thresholds_on_dev(lambda t: table[t], [0.10, 0.30, 0.50], dev_objective="ami_nmi_ari")
    assert res_3m["best_threshold"] == 0.30
    res_5m = calibrate_prob_thresholds_on_dev(lambda t: table[t], [0.10, 0.30, 0.50], dev_objective="legacy_5metric")
    assert res_5m["best_threshold"] == 0.50
    res_tie = calibrate_prob_thresholds_on_dev(
        lambda t: {"ami": 80.0, "nmi": 80.0, "ari": 80.0}, [0.40, 0.20, 0.30], dev_objective="ami_nmi_ari"
    )
    assert res_tie["best_threshold"] == 0.20


def test_pluggable_step0_base_partitioners() -> None:
    from frag_sed.base_partitioners import build_base_partition

    ds, emb, _ = _make_synthetic_dataset()
    y_2d = build_base_partition("2d_se", ds, emb)
    assert len(y_2d) == len(ds) and min(y_2d) == 0 and max(y_2d) == len(set(y_2d)) - 1

    y_km = build_base_partition("spherical_kmeans", ds, emb, n_clusters=4, seed=42)
    assert len(y_km) == len(ds) and len(set(y_km)) == 4

    try:
        y_hdb = build_base_partition("hdbscan", ds, emb, min_cluster_size=3)
        assert len(y_hdb) == len(ds) and min(y_hdb) == 0 and max(y_hdb) == len(set(y_hdb)) - 1
    except RuntimeError as exc:
        assert "scikit-learn>=1.3" in str(exc)


def test_statistical_significance_weighted_avg_and_cost() -> None:
    from frag_sed.metrics import (
        paired_bootstrap_ci,
        paired_wilcoxon_test,
        summarize_backend_cost,
        weighted_block_average,
    )

    a = [81.0, 84.0, 86.0, 88.0, 90.0, 92.0]
    b = [78.0, 80.0, 81.0, 84.0, 85.0, 86.0]
    w = paired_wilcoxon_test(a, b)
    assert w["n_pairs"] == 6 and w["n_pos"] == 6 and w["p_value"] < 0.05
    w_eq = paired_wilcoxon_test(a, a)
    assert w_eq["p_value"] == 1.0 and w_eq["n_nonzero"] == 0

    ci1 = paired_bootstrap_ci(a, b, n_boot=2000, ci=0.95, seed=42)
    ci2 = paired_bootstrap_ci(a, b, n_boot=2000, ci=0.95, seed=42)
    assert ci1 == ci2 and ci1["excludes_zero"] is True
    ci_eq = paired_bootstrap_ci(a, a, n_boot=500, ci=0.95, seed=42)
    assert ci_eq["ci_low"] == 0.0 and ci_eq["ci_high"] == 0.0 and ci_eq["excludes_zero"] is False

    per_blk = {
        "M_01": {"n_posts": 100, "ami": 80.0, "nmi": 80.0, "ari": 60.0},
        "M_02": {"n_posts": 300, "ami": 92.0, "nmi": 92.0, "ari": 84.0},
    }
    avg = weighted_block_average(per_blk)
    assert avg["total_posts"] == 400
    assert avg["macro"]["ami"] == 86.0 and avg["micro_weighted"]["ami"] == 89.0

    cost_live = summarize_backend_cost(
        600_000,
        28_306,
        cold_wall_sec=529.7,
        call_latencies_sec=[0.2, 0.4, 0.6, 0.8, 1.0],
        input_usd_per_1m=0.14,
        output_usd_per_1m=0.42,
        tokenizer_name="qwen3_bpe",
        is_cached_replay=False,
    )
    assert cost_live["tokens_cross_tokenizer_comparable"] is False
    assert cost_live["cold_wall_sec"] == 529.7 and cost_live["latency_p50_sec"] == 0.6
    cost_cached = summarize_backend_cost(
        600_000, 0, cold_wall_sec=12.0, tokenizer_name="mmbert_wp", is_cached_replay=True
    )
    assert cost_cached["cold_wall_sec"] is None and cost_cached["latency_p50_sec"] is None


def test_llm_prompt_builder_anon_and_french() -> None:
    from frag_sed.anonymizer import AnonymizationAuditStore
    from frag_sed.llm_client import build_frag_select_prompt, make_llm_prompt_builder
    from frag_sed.summary import build_cluster_summaries

    ds, emb, labels_init = _make_synthetic_dataset()
    summs = build_cluster_summaries(ds, emb, labels_init, max_medoids=2, max_keywords=5)
    pb_compat = make_llm_prompt_builder(prompt_style="strict", max_medoids=2, max_keywords=5)
    s_old, u_old = build_frag_select_prompt(summs[0], [summs[1]], ds, max_medoids=2, max_keywords=5)
    s_new, u_new = pb_compat("req_0", "frag_merge", summs[0], [summs[1]], ds)
    assert (s_old, u_old) == (s_new, u_new)

    store = AnonymizationAuditStore()
    pb_anon = make_llm_prompt_builder(
        prompt_style="inclusive_story",
        max_medoids=2,
        max_keywords=0,
        anon_mode="pseudonym",
        audit_store=store,
        prompt_lang="en",
    )
    sys_a, usr_a = pb_anon("req_anon_1", "frag_merge", summs[0], [summs[1]], ds)
    assert "developing real-world event" in sys_a and "\nNote:" in sys_a
    assert "[ENT_" in usr_a and "keywords:" not in usr_a
    rep = store.summarize_for_dataset(ds.name)
    assert rep["n_queries"] == 1

    pb_fr = make_llm_prompt_builder(
        prompt_style="inclusive_story", max_medoids=2, max_keywords=0, prompt_lang="fr"
    )
    sys_fr, usr_fr = pb_fr("req_fr_1", "frag_merge", summs[0], [summs[1]], ds)
    assert "Vous jugez" in sys_fr and "Fragments Candidats" in usr_fr


def test_cross_day_deployable_flags_step0_manifest_and_dev_objective() -> None:
    import importlib.util
    from frag_sed.cross_day import evaluate_cross_day_stream
    from frag_sed.partition_cache import canonical_partition_hash, verify_step0_manifest

    script_cal = ROOT / "scripts" / "run_calibration_opt_reranker.py"
    spec_c = importlib.util.spec_from_file_location("run_cal_rerank_test", str(script_cal))
    assert spec_c is not None and spec_c.loader is not None
    mod_c = importlib.util.module_from_spec(spec_c)
    sys.modules[spec_c.name] = mod_c
    spec_c.loader.exec_module(mod_c)

    script_ib = ROOT / "scripts" / "run_internal_baselines.py"
    spec_ib = importlib.util.spec_from_file_location("run_internal_base_test", str(script_ib))
    assert spec_ib is not None and spec_ib.loader is not None
    mod_ib = importlib.util.module_from_spec(spec_ib)
    sys.modules[spec_ib.name] = mod_ib
    spec_ib.loader.exec_module(mod_ib)

    ds, emb, labels_init = _make_synthetic_dataset()
    stream = [(1, ds, emb, labels_init), (6, ds, emb, labels_init)]
    res_dep = evaluate_cross_day_stream(stream, eval_start_block=6, mode="proto_only")
    res_ora = evaluate_cross_day_stream(stream, eval_start_block=6, mode="oracle_band")
    assert res_dep["is_deployable"] is True and res_dep["upper_bound_oracle"] is False
    assert res_ora["is_deployable"] is False and res_ora["upper_bound_oracle"] is True

    h1 = canonical_partition_hash(np.array([0, 0, 1, 2]))
    h2 = canonical_partition_hash(np.array([9, 9, 4, 1]))
    assert h1 == h2
    man = verify_step0_manifest({1: labels_init}, expected_counts={1: 999})
    assert man["all_match"] is False and len(man["mismatches"]) == 1

    fake_sum = {
        "per_block": {
            "M_01": {
                "audit": {
                    "ari": 0.70,
                    "nmi": 0.80,
                    "ami": 0.85,
                    "bcubed_full": {"micro_b3_f1": 0.50, "macro_b3_f1": 0.50},
                }
            }
        }
    }
    d3 = mod_c.pool_dev_blocks(fake_sum, None, dev_objective="ami_nmi_ari")
    d5 = mod_c.pool_dev_blocks(fake_sum, None, dev_objective="legacy_5metric")
    assert abs(d3["dev_score"] - 78.333) < 1e-3
    assert abs(d5["dev_score"] - 67.0) < 1e-3

    ib_specs = mod_ib.build_internal_baseline_specs(suite="all", tau_cos_grid=[0.60, 0.70])
    assert any(s.kind == "oracle" for s in ib_specs) and len(ib_specs) == 8


def test_post_pair_active_baseline() -> None:
    import tempfile
    from frag_sed.pairwise_baseline import run_post_pair_active_baseline
    from frag_sed.reranker import PairScoreCache, Qwen3RerankerClient

    ds, emb, labels_init = _make_synthetic_dataset()
    scorer = _MockRerankProbScorer()
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = PairScoreCache(Path(tmpdir) / "post_pair_cache.jsonl")
        cli = Qwen3RerankerClient(scorer=scorer, pair_cache=cache, match_threshold=0.50)
        y0, m0, st0 = run_post_pair_active_baseline(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli, total_budget=0
        )
        assert st0["total_calls"] == 0 and int(m0.sum()) == 0 and len(y0) == len(ds)

        y1, m1, st1 = run_post_pair_active_baseline(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli, total_budget=100, tau_lo=0.0
        )
        assert st1["total_calls"] >= 1 and st1["stopped_by_budget"] is True
        assert int(m1.sum()) >= 2 and len(y1) == len(ds)


def test_r2_hardening_extensions() -> None:
    import tempfile
    from frag_sed.ledger import canonical_request_hash
    from frag_sed.llm_client import make_llm_prompt_builder
    from frag_sed.metrics import holm_bonferroni_correction, paired_wilcoxon_test
    from frag_sed.pairwise_baseline import run_post_pair_cluster_dsu_baseline
    from frag_sed.reranker import PairScoreCache, Qwen3RerankerClient
    from frag_sed.summary import build_cluster_summaries

    ds, emb, labels_init = _make_synthetic_dataset()

    # 1. Post-pair + Cluster DSU baseline (CL=True vs CL=False)
    scorer = _MockRerankProbScorer()
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = PairScoreCache(Path(tmpdir) / "dsu_pairs.jsonl")
        cli = Qwen3RerankerClient(scorer=scorer, pair_cache=cache, match_threshold=0.50)
        y0, m0, st0 = run_post_pair_cluster_dsu_baseline(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli, total_budget=0
        )
        assert st0["total_calls"] == 0 and st0["merge_ops"] == 0 and len(y0) == len(ds) and int(m0.sum()) == 0

        y_cl, m_cl, st_cl = run_post_pair_cluster_dsu_baseline(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli,
            total_budget=None, tau_lo=0.0, knn_sim_threshold=-1.0, cluster_cannot_link=True,
        )
        y_nocl, _, st_nocl = run_post_pair_cluster_dsu_baseline(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init, client=cli,
            total_budget=None, tau_lo=0.0, knn_sim_threshold=-1.0, cluster_cannot_link=False,
        )
        assert st_cl["must_links"] >= 1 and st_cl["merge_ops"] >= 1 and int(m_cl.sum()) >= 2
        assert st_nocl["total_calls"] >= st_cl["total_calls"]
        assert st_cl["cluster_cannot_link"] is True and st_nocl["cluster_cannot_link"] is False
        assert len(set(y_cl)) <= len(set(labels_init)) and len(set(y_nocl)) <= len(set(labels_init))

    # 2. merge_order="size_only", rollover_unused_split=False, candidate_order="sim_asc"/"shuffle"
    y_sz, _, st_sz = run_frag_sed(
        block_id=2, ds=ds, embeddings=emb, labels_init=labels_init,
        client=_MockClient(), total_budget=None, merge_order="size_only",
    )
    assert st_sz["merge_order"] == "size_only" and len(set(y_sz)) == 3

    _, _, st_ro = run_frag_sed(
        block_id=2, ds=ds, embeddings=emb, labels_init=labels_init,
        client=_MockClient(fixed_pt=40, fixed_ct=10), total_budget=200, split_ratio=0.50,
        k=1, tau_lo=0.0, rollover_unused_split=True,
    )
    _, _, st_no_ro = run_frag_sed(
        block_id=2, ds=ds, embeddings=emb, labels_init=labels_init,
        client=_MockClient(fixed_pt=40, fixed_ct=10), total_budget=200, split_ratio=0.50,
        k=1, tau_lo=0.0, rollover_unused_split=False,
    )
    assert st_ro["rollover_unused_split"] is True and st_no_ro["rollover_unused_split"] is False
    assert st_ro["split_tokens"] == 50 and st_no_ro["split_tokens"] == 50
    assert st_ro["merge_tokens"] == 150 and st_no_ro["merge_tokens"] == 100

    for c_ord in ("sim_asc", "shuffle"):
        y_co, _, st_co = run_frag_sed(
            block_id=2, ds=ds, embeddings=emb, labels_init=labels_init,
            client=_MockClient(), total_budget=None, k=2, candidate_order=c_ord,
        )
        assert st_co["candidate_order"] == c_ord and len(set(y_co)) == 3

    # 3. Paraphrase IDs & backward-compatible request hash when paraphrase_id=None
    summs = build_cluster_summaries(ds, emb, labels_init, max_medoids=2, max_keywords=0)
    pb_base = make_llm_prompt_builder(prompt_style="inclusive_story", max_medoids=2, max_keywords=0, clean_empty_keywords=True)
    pb_none = make_llm_prompt_builder(prompt_style="inclusive_story", max_medoids=2, max_keywords=0, clean_empty_keywords=True, paraphrase_id=None)
    pb_p1 = make_llm_prompt_builder(prompt_style="inclusive_story", max_medoids=2, max_keywords=0, clean_empty_keywords=True, paraphrase_id="para1")
    pb_p2 = make_llm_prompt_builder(prompt_style="inclusive_story", max_medoids=2, max_keywords=0, clean_empty_keywords=True, paraphrase_id="para2")
    s_b, u_b = pb_base("r", "frag_merge", summs[0], [summs[1]], ds)
    s_n, u_n = pb_none("r", "frag_merge", summs[0], [summs[1]], ds)
    s_1, u_1 = pb_p1("r", "frag_merge", summs[0], [summs[1]], ds)
    s_2, u_2 = pb_p2("r", "frag_merge", summs[0], [summs[1]], ds)
    assert canonical_request_hash({"sys": s_b, "user": u_b}) == canonical_request_hash({"sys": s_n, "user": u_n})
    assert s_1 != s_b and s_2 != s_b and s_1 != s_2 and u_1 != u_2

    # 4. Holm-Bonferroni correction & Wilcoxon effect sizes
    adj = holm_bonferroni_correction([0.04, 0.01, 0.03, 0.20])
    # sorted: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08->0.09, 0.20*1=0.20
    assert [round(x, 4) for x in adj] == [0.09, 0.04, 0.09, 0.20]

    wres = paired_wilcoxon_test([90.0, 88.0, 87.0, 85.0, 80.0], [80.0, 81.0, 87.0, 80.0, 75.0])
    assert wres["n_ties"] == 1 and wres["n_nonzero"] == 4
    assert wres["rank_biserial_r"] == 1.0 and wres["cohen_dz"] > 0.0


def test_r3_strict_budget_evidence_modes_and_stats() -> None:
    from frag_sed.algorithm import estimate_strict_call_upper_bound
    from frag_sed.data import SocialDataset
    from frag_sed.graph import build_message_graph
    from frag_sed.metrics import (
        leave_contiguous_window_out_sensitivity,
        moving_block_bootstrap_ci,
    )
    from frag_sed.structural_entropy import solve_2d_se

    ds, emb, labels_init = _make_synthetic_dataset()

    # 1. Pre-call budget-estimation gate prevents per-block overshoot under bounded completion reserves
    # (verifies pre-call gating behavior using bounded mock completion tokens, not server max_tokens clamping)
    assert estimate_strict_call_upper_bound("sys", "usr", reserve_completion_tokens=32) > 80
    for cap in (400, 650, 900, 1400):
        y_s, m_s, st_s = run_frag_sed(
            block_id=2,
            ds=ds,
            embeddings=emb,
            labels_init=labels_init,
            client=_MockClient(fixed_pt=120, fixed_ct=10),
            total_budget=cap,
            split_ratio=0.20,
            k=1,
            tau_lo=0.0,
            strict_budget_cap=True,
            reserve_completion_tokens=32,
        )
        assert st_s["budget_cap_mode"] == "strict_precall"
        assert st_s["total_tokens"] <= cap
        assert st_s["budget_overshoot"] == 0
        assert len(y_s) == len(ds) and len(m_s) == len(ds)

    # 2. Single-factor controlled evidence modes under fixed scheduler & DSU
    mock_b = _MockClient(fixed_pt=50, fixed_ct=5)
    y_bp, m_bp, st_bp = run_frag_sed(
        block_id=3,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=mock_b,
        total_budget=None,
        enable_split=False,
        k=1,
        tau_lo=0.0,
        evidence_mode="boundary_post",
    )
    assert st_bp["evidence_mode"] == "boundary_post"
    assert st_bp["merge_calls"] >= 1 and int(m_bp.sum()) <= len(ds)
    assert len(set(y_bp)) == 2  # all 3 Alpha fragments merge into 1; unsplit Beta+Gamma remains 1

    # Explicit boundary_post vs medoid disambiguation check
    bd_emb = np.array(
        [
            [1.0, 0.0, 0.0],    # C0 medoid (closest to C0 mean)
            [1.0, 0.0, 0.0],    # C0 copy
            [0.6, 0.8, 0.0],    # C0 boundary post closest to C1[0]
            [0.6, 0.8, 0.0],    # C1 boundary post
            [0.0, 0.0, 1.0],    # C1 medoid (closest to C1 mean)
            [0.0, 0.0, 1.0],    # C1 copy
        ],
        dtype=np.float32,
    )
    bd_ds = SocialDataset(
        name="bd",
        tweet_ids=np.array([str(i) for i in range(6)], dtype=object),
        texts=[f"BPOST_{i}" for i in range(6)],
        labels=np.array([0] * 6, dtype=np.int64),
        tokens_lemma=[["bpost"] for _ in range(6)],
        entities=[[] for _ in range(6)],
        hashtags=[[] for _ in range(6)],
        user_ids=[f"u{i}" for i in range(6)],
        mentioned_users=[[] for _ in range(6)],
        timestamps=np.arange(6, dtype=np.float64),
        dates=["2012-10-10"] * 6,
    )
    bd_init = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    cli_med = _MockClient(fixed_pt=40, fixed_ct=5)
    run_frag_sed(1, bd_ds, bd_emb, bd_init, cli_med, total_budget=None, enable_split=False, k=1, tau_lo=0.0, max_medoids=1, evidence_mode="medoid")
    cli_bnd = _MockClient(fixed_pt=40, fixed_ct=5)
    _, m_bnd, _ = run_frag_sed(1, bd_ds, bd_emb, bd_init, cli_bnd, total_budget=None, enable_split=False, k=1, tau_lo=0.0, max_medoids=1, evidence_mode="boundary_post")
    assert "BPOST_2" in cli_bnd.requests[0][1] and "BPOST_3" in cli_bnd.requests[0][1]
    assert "BPOST_2" not in cli_med.requests[0][1] and "BPOST_3" not in cli_med.requests[0][1]
    assert bool(m_bnd[2]) and bool(m_bnd[3]) and not bool(m_bnd[0]) and not bool(m_bnd[4])

    # random_post determinism under order_seed
    y_r1, m_r1, st_r1 = run_frag_sed(
        block_id=3,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=_MockClient(fixed_pt=50, fixed_ct=5),
        total_budget=None,
        enable_split=False,
        k=1,
        tau_lo=0.0,
        evidence_mode="random_post",
        order_seed=42,
    )
    y_r2, m_r2, st_r2 = run_frag_sed(
        block_id=3,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=_MockClient(fixed_pt=50, fixed_ct=5),
        total_budget=None,
        enable_split=False,
        k=1,
        tau_lo=0.0,
        evidence_mode="random_post",
        order_seed=42,
    )
    assert np.array_equal(y_r1, y_r2) and np.array_equal(m_r1, m_r2) and st_r1["merge_calls"] == st_r2["merge_calls"]

    # 3. Moving-block bootstrap and leave-contiguous-window-out sensitivity
    va = [88.0, 90.0, 91.0, 89.0, 92.0, 93.0, 84.0, 85.0, 86.0, 87.0]
    vb = [82.0, 83.0, 85.0, 84.0, 85.0, 87.0, 72.0, 74.0, 75.0, 76.0]
    mbb = moving_block_bootstrap_ci(va, vb, stream_lengths=(6, 4), block_len=2, n_boot=500, seed=42)
    lwo = leave_contiguous_window_out_sensitivity(va, vb, stream_lengths=(6, 4), window_len=2)
    assert mbb["excludes_zero"] is True and mbb["ci_low"] < mbb["mean_diff"] < mbb["ci_high"]
    assert lwo["n_windows_tested"] == (6 - 2 + 1) + (4 - 2 + 1)
    assert lwo["all_diff_positive"] is True and lwo["all_p_lt_0p05"] is True

    # 4. Worked 6-node toy graph verification for Appendix A1 reproducibility
    # Nodes 0,1,2 form Event A; Nodes 3,4,5 form Event B, with directed top-k=1 asymmetry & multi-attribute overlap
    toy_emb = np.array(
        [
            [1.00, 0.00, 0.00],  # n0: ent=E1, tag=T1, usr=U0
            [0.80, 0.60, 0.00],  # n1: ent=E1, tag=T1, usr=U1 (nearest to n2=0.8485; n0 nearest is n1=0.80 -> unilateral (0,1))
            [0.40, 0.916515, 0.00],  # n2: closest to n1
            [0.00, 0.00, 1.00],  # n3: ent=E2, tag=T2, usr=U0 (shares U0 with n0, sim=0.0 < min_sem_sim=0.05!)
            [0.00, 0.15, 0.988686],  # n4: closest to n5 (0.9799); shares E2 with n3 (sim=0.9887)
            [0.00, 0.34, 0.940425],  # n5: closest to n4 (0.9799)
        ],
        dtype=np.float32,
    )
    toy_ds = SocialDataset(
        name="toy6",
        tweet_ids=np.array([str(i) for i in range(6)], dtype=object),
        texts=[f"msg {i}" for i in range(6)],
        labels=np.array([0, 0, 0, 1, 1, 1], dtype=np.int64),
        tokens_lemma=[["msg"] for _ in range(6)],
        entities=[["E1"], ["E1"], [], ["E2"], ["E2"], []],
        hashtags=[["T1"], ["T1"], ["T1"], [], ["T2"], ["T2"]],
        user_ids=["U0", "U1", "U2", "U0", "U4", "U5"],
        mentioned_users=[[] for _ in range(6)],
        timestamps=np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0], dtype=np.float64),
        dates=["2012-10-10"] * 6,
    )
    tg = build_message_graph(toy_ds, toy_emb, knn_k=1, knn_sim_threshold=0.50, attr_alpha=0.50, compute_non_entity_tfidf=False)
    # Semantic edge (0,1) exists via directed top-k union max(A, A^T) despite n1 picking n2!
    assert abs(float(tg.sem_adj[0, 1]) - 0.80) < 1e-4
    # Cross-event shared user U0 between (0,3) is gated out because cos(0,3)=0.0 < min_sem_sim=0.05!
    assert float(tg.attr_adj[0, 3]) == 0.0
    # Attribute boost (0,1): E1(m=2 => 1.0/log2(4)=0.5)*0.80 + T1(m=3 => 1.2/log2(5))*0.80
    exp_attr_01 = (1.0 / np.log2(4.0)) * 0.80 + (1.2 / np.log2(5.0)) * 0.80
    assert abs(float(tg.attr_adj[0, 1]) - exp_attr_01) < 1e-4
    assert abs(float(tg.adj[0, 1]) - (0.80 + 0.50 * exp_attr_01)) < 1e-4
    toy_lbl, _ = solve_2d_se(tg.adj, refine_moves=True)
    assert len(set(toy_lbl.tolist())) == 2 and toy_lbl[0] == toy_lbl[1] == toy_lbl[2] and toy_lbl[3] == toy_lbl[4] == toy_lbl[5]


def test_ch5_peer_verifiers_and_runner() -> None:
    import importlib.util
    import json
    import tempfile
    from frag_sed.llm_client import _extract_json
    from frag_sed.local_verifiers import (
        DEFAULT_LLAMA31_MIRROR_MODEL,
        DEFAULT_LLAMA31_OFFICIAL_MODEL,
        BgeRerankerScorer,
        LocalHFLLMClient,
        MxbaiRerankV2Scorer,
        OllamaLocalLLMClient,
        resolve_llama31_model_id,
    )

    # 1. Reasoning-trace stripping in _extract_json
    assert _extract_json('<think>{"bad": 99} wait...</think>\n{"matches": [1]}') == {"matches": [1]}
    assert _extract_json('reasoning without opening tag...\n</think>\n```json\n{"matches": []}\n```') == {"matches": []}
    assert _extract_json('{"matches": [2]}') == {"matches": [2]}

    # 2. Llama-3.1 official vs ungated mirror resolution
    m0, src0 = resolve_llama31_model_id(hf_token="")
    assert m0 == DEFAULT_LLAMA31_MIRROR_MODEL and src0 == "ungated_mirror_fallback"
    m1, src1 = resolve_llama31_model_id(hf_token="hf_ok", probe_fn=lambda _m, _t: True)
    assert m1 == DEFAULT_LLAMA31_OFFICIAL_MODEL and src1 == "official_with_token"
    m2, src2 = resolve_llama31_model_id(hf_token="hf_denied", probe_fn=lambda _m, _t: False)
    assert m2 == DEFAULT_LLAMA31_MIRROR_MODEL and src2 == "ungated_mirror_fallback"

    ds, emb, labels_init = _make_synthetic_dataset()

    # 3. Mock LocalHFLLMClient + run_frag_sed integration
    class _MockHFBackend:
        gpu_name = "Mock-L4"
        vram_gb = 24.0
        precision_tag = "bf16"

        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def generate(self, messages, max_new_tokens=64, temperature=0.0, assistant_prefill=""):
            self.calls.append({"messages": messages, "max_new_tokens": max_new_tokens, "temperature": temperature, "prefill": assistant_prefill})
            user_msg = messages[-1]["content"]
            anchor_part, cand_part = user_msg.split("Candidate Fragments", 1) if "Candidate Fragments" in user_msg else (user_msg, "")
            same_alpha = ("Alpha" in anchor_part) and ("Alpha" in cand_part)
            return ('{"matches": [1]}' if same_alpha else '{"matches": []}'), 88, 7

    hf_backend = _MockHFBackend()
    hf_client = LocalHFLLMClient(model_id=DEFAULT_LLAMA31_MIRROR_MODEL, backend=hf_backend)
    y_hf, _m_hf, st_hf = run_frag_sed(
        block_id=1,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=hf_client,
        k=1,
        tau_lo=0.50,
        m_split=8,
        delta=0.12,
        total_budget=None,
    )
    assert hf_client.pair_cache_hits == 0 and hf_client.live_calls == st_hf["total_calls"] > 0
    assert st_hf["parse_errors"] == 0 and st_hf["prompt_tokens"] == 88 * st_hf["total_calls"]
    assert st_hf["completion_tokens"] == 7 * st_hf["total_calls"]
    assert len(set(y_hf.tolist())) == 3

    # 4. Mock OllamaLocalLLMClient verifying plain no-think default + all request modes
    ollama_requests: list[tuple[str, dict[str, Any]]] = []

    def _mock_ollama_http(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        _ = timeout
        ollama_requests.append((url, payload))
        if url.endswith("/api/generate"):
            txt_in = payload["prompt"]
            anchor_part, cand_part = txt_in.split("Candidate Fragments", 1) if "Candidate Fragments" in txt_in else (txt_in, "")
        else:
            user_msg = payload["messages"][-1]["content"]
            anchor_part, cand_part = user_msg.split("Candidate Fragments", 1) if "Candidate Fragments" in user_msg else (user_msg, "")
        same_pair = (
            ("Alpha" in anchor_part and "Alpha" in cand_part)
            or ("Chelsea" in anchor_part and "Arsenal" in cand_part)
            or ("Nice" in anchor_part and "Nice" in cand_part)
        )
        ans = '{"matches": [1]}' if same_pair else '{"matches": []}'
        if url.endswith("/api/generate"):
            return {"response": ans, "thinking": "", "done": True, "done_reason": "stop", "prompt_eval_count": 72, "eval_count": 8}
        return {"message": {"role": "assistant", "content": ans, "thinking": ""}, "done": True, "done_reason": "stop", "prompt_eval_count": 72, "eval_count": 8}

    ol_client = OllamaLocalLLMClient(model="deepseek-r1:8b", enable_thinking=False, http_fn=_mock_ollama_http)
    y_ol, _m_ol, st_ol = run_frag_sed(
        block_id=2,
        ds=ds,
        embeddings=emb,
        labels_init=labels_init,
        client=ol_client,
        k=1,
        tau_lo=0.50,
        m_split=8,
        delta=0.12,
        total_budget=None,
    )
    assert len(ollama_requests) == st_ol["total_calls"] > 0
    for url, req_payload in ollama_requests:
        assert url.endswith("/api/chat")
        assert req_payload["think"] is False
        assert "format" not in req_payload
        assert req_payload["options"]["temperature"] == 0.0
    assert ol_client.total_thinking_chars == 0 and st_ol["parse_errors"] == 0
    assert np.array_equal(y_ol, y_hf)

    # Verify generate_raw_prefill, chat_assistant_prefill, and chat_nothink_schema payloads
    for mode_name in ("generate_raw_prefill", "chat_assistant_prefill", "chat_nothink_schema"):
        mode_reqs: list[tuple[str, dict[str, Any]]] = []

        def _cap_http(url: str, payload: dict[str, Any], timeout: float, _store=mode_reqs) -> dict[str, Any]:
            _store.append((url, payload))
            return _mock_ollama_http(url, payload, timeout)

        mc = OllamaLocalLLMClient(model="deepseek-r1:8b", request_mode=mode_name, http_fn=_cap_http)
        res_m = mc.call_json("r1", 0, "test", "frag_merge", "Sys", "Anchor Alpha Candidate Fragments [1] Alpha")
        assert res_m is not None and res_m[4] == "OK"
        u0, p0 = mode_reqs[0]
        if mode_name == "generate_raw_prefill":
            assert u0.endswith("/api/generate") and p0["raw"] is True
            assert "<\uff5cUser\uff5c>" in p0["prompt"] and "<\uff5cAssistant\uff5c><think>\n\n</think>\n\n" in p0["prompt"]
        elif mode_name == "chat_assistant_prefill":
            assert u0.endswith("/api/chat") and "format" not in p0
            assert p0["messages"][-1] == {"role": "assistant", "content": "<think>\n\n</think>\n\n"}
        else:
            assert u0.endswith("/api/chat") and isinstance(p0["format"], dict) and "matches" in p0["format"]["properties"]

    # 5. Mock BgeRerankerScorer & MxbaiRerankV2Scorer wrapped in Qwen3RerankerClient + PairScoreCache
    class _MockBgeBackend:
        precision_tag = "fp16"

        def score_pairs(self, pairs, max_length=1024):
            _ = max_length
            out = []
            for a, c in pairs:
                assert "Anchor Fragment" not in a and "Candidate [" not in c
                if ("Alpha" in a and "Alpha" in c) or ("Chelsea" in a and "Chelsea" in c) or ("Nice" in a and "Nice" in c):
                    out.append((0.92, 48, False))
                else:
                    out.append((0.18, 46, False))
            return out

    class _MockMxbaiBackend:
        precision_tag = "fp16"

        def score_texts(self, texts, max_length=2048):
            _ = max_length
            out = []
            for txt in texts:
                assert "instruction:" in txt and "\nquery:" in txt and "\ndocument:" in txt
                q_part, d_part = txt.split("\ndocument:", 1)
                if ("Alpha" in q_part and "Alpha" in d_part) or ("Chelsea" in q_part and "Chelsea" in d_part) or ("Nice" in q_part and "Nice" in d_part):
                    out.append((0.88, 64, False))
                else:
                    out.append((0.12, 62, False))
            return out

    bge_scorer = BgeRerankerScorer(backend=_MockBgeBackend())
    mxbai_scorer = MxbaiRerankV2Scorer(backend=_MockMxbaiBackend())
    fmt = MxbaiRerankV2Scorer.format_pair(
        "Anchor Fragment (size=2):\n  - Chelsea beat Arsenal",
        "Candidate [1] (size=3, keywords: ):\n  - Stamford Bridge victory",
        instruction="Same event?",
    )
    assert fmt == "instruction: Same event?\nquery: Chelsea beat Arsenal\ndocument: Stamford Bridge victory"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for scorer_obj, instr_s, cname in ((bge_scorer, "", "bge.jsonl"), (mxbai_scorer, EVENT_INSTRUCT, "mxbai.jsonl")):
            pc = PairScoreCache(tmp / cname)
            cli = Qwen3RerankerClient(scorer=scorer_obj, pair_cache=pc, model_id=scorer_obj.model_id, instruction=instr_s, match_threshold=0.50)
            lbl_r, _, st_r = run_frag_sed(block_id=1, ds=ds, embeddings=emb, labels_init=labels_init, client=cli, k=4, tau_lo=0.50)
            assert st_r["parse_errors"] == 0 and len(set(lbl_r.tolist())) == 3
            # Verify cache replay works at second threshold
            cli2 = Qwen3RerankerClient(scorer=scorer_obj, pair_cache=pc, model_id=scorer_obj.model_id, instruction=instr_s, match_threshold=0.70)
            _, _, _ = run_frag_sed(block_id=1, ds=ds, embeddings=emb, labels_init=labels_init, client=cli2, k=4, tau_lo=0.50)
            assert cli2.pair_cache_hits > 0 and cli2.pair_cache_misses == 0

        # 6. End-to-end runner test (`run_sanity_check`, `run_llm_peer_cold` + ckpt resume, `run_reranker_peer_suite`)
        r_spec = importlib.util.spec_from_file_location(
            "run_ch5_peer_models_colab_testmod",
            str(ROOT / "scripts" / "run_ch5_peer_models_colab.py"),
        )
        assert r_spec is not None and r_spec.loader is not None
        peer_mod = importlib.util.module_from_spec(r_spec)
        r_spec.loader.exec_module(peer_mod)

        peer_mod.DATASET_BLOCKS = {"Event2012": [1, 6]}
        mock_ctx = {
            "Event2012": {
                "embed_model": "mock-emb",
                "ds": {1: ds, 6: ds},
                "emb": {1: emb, 6: emb},
                "init_2dse": {1: labels_init, 6: labels_init},
            }
        }

        sanity_llm = peer_mod.run_sanity_check("deepseek_r1_8b", client_override=OllamaLocalLLMClient(model="deepseek-r1:8b", enable_thinking=False, http_fn=_mock_ollama_http))
        assert len(sanity_llm["cases"]) == 4 and all(c["ok_json"] for c in sanity_llm["cases"])
        assert sanity_llm["cases"][0]["matches"] == [1] and sanity_llm["cases"][1]["matches"] == []
        assert sanity_llm["cases"][2]["matches"] == [1] and sanity_llm["cases"][3]["matches"] == []

        # Test auto-probing fallback when chat_nothink_plain breaks with empty content / leaked thinking
        def _fallback_http(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
            if url.endswith("/api/chat") and payload.get("messages", [{}])[-1].get("role") != "assistant":
                return {
                    "message": {"role": "assistant", "content": "", "thinking": "long internal loop..."},
                    "done": True,
                    "done_reason": "length",
                    "prompt_eval_count": 200,
                    "eval_count": 128,
                }
            return _mock_ollama_http(url, payload, timeout)

        auto_probe = peer_mod.run_sanity_check("deepseek_r1_8b", ollama_mode="auto", http_fn=_fallback_http)
        assert auto_probe["selected_mode"] == "generate_raw_prefill"
        assert auto_probe["probed_modes"] == ["chat_nothink_plain", "generate_raw_prefill"]
        assert auto_probe["total_thinking_chars"] == 0

        sanity_rer = peer_mod.run_sanity_check("bge_reranker_v2_m3", scorer_override=bge_scorer)
        assert len(sanity_rer["cases"]) == 4 and sanity_rer["cases"][0]["prob"] > sanity_rer["cases"][1]["prob"]

        # Test LLM cold run + atomic per-block checkpoint resume
        out_llm = tmp / "peer_llm"
        hf_fresh = LocalHFLLMClient(model_id=DEFAULT_LLAMA31_MIRROR_MODEL, backend=_MockHFBackend())
        rep_llm = peer_mod.run_llm_peer_cold("llama31_8b", out_llm, ["Event2012"], ctx_map=mock_ctx, client_override=hf_fresh)
        assert rep_llm["pooled"]["pair_cache_hits"] == 0
        assert (out_llm / "Ch5_peer_llama31_8b_event2012.json").exists()
        assert (out_llm / "Ch5_peer_llama31_8b_summary.md").exists()

        # Simulate preemption after block 1 and verify resume skips block 1 cleanly
        out_res = tmp / "peer_resume"
        ckpt_file = out_res / "ckpt_llama31_8b_event2012.json"
        npz_file = out_res / "labels_llama31_8b_event2012.npz"
        full_ds_json = json.loads((out_llm / "Ch5_peer_llama31_8b_event2012.json").read_text(encoding="utf-8"))
        peer_mod._write_json_atomic(ckpt_file, {"model_key": "llama31_8b", "dataset": "Event2012", "per_block": {"M_01": full_ds_json["per_block"]["M_01"]}})
        peer_mod._save_npz_atomic(npz_file, {"M_01": labels_init.astype(np.int32)})
        hf_resume = LocalHFLLMClient(model_id=DEFAULT_LLAMA31_MIRROR_MODEL, backend=_MockHFBackend())
        peer_mod.run_llm_peer_cold("llama31_8b", out_res, ["Event2012"], ctx_map=mock_ctx, client_override=hf_resume)
        assert hf_resume.live_calls == full_ds_json["per_block"]["M_06"]["calls"]

        # Test Reranker 4-stage suite (thr=0.50, thr=0.05, Dev-10 sweep, optional cold devopt)
        out_rer = tmp / "peer_reranker"
        rep_rer = peer_mod.run_reranker_peer_suite(
            "bge_reranker_v2_m3",
            out_rer,
            ["Event2012"],
            ctx_map=mock_ctx,
            scorer_override=bge_scorer,
        )
        assert set(rep_rer["variants"].keys()) == {"thr_0p50", "thr_0p05", "dev_optimal"}
        assert len(rep_rer["dev10_sweep"]["curve"]) == len(peer_mod.RERANKER_DEV_THRESHOLDS)
        assert (out_rer / "Ch5_peer_bge_reranker_v2_m3_summary.md").exists()
        assert rep_rer["variants"]["thr_0p50"]["pooled"]["pair_cache_hits"] == 0

        # Test Qwen3RerankerScorer mock + write_only_cache cold populate + warm reuse + qwen3_reranker_8b suite
        from frag_sed.reranker import DEFAULT_RERANKER_8B_MODEL, Qwen3RerankerScorer

        class _MockQwen8BBackend:
            precision_tag = "nf4_bf16"
            default_batch_size = 4

            def __init__(self) -> None:
                self.calls = 0

            def score_pairs(self, pairs, instruction="", max_length=2048):
                _ = (instruction, max_length)
                self.calls += len(pairs)
                out = []
                for a, c in pairs:
                    if ("Alpha" in a and "Alpha" in c) or ("Chelsea" in a and "Arsenal" in c) or ("Nice" in a and "Nice" in c):
                        out.append((0.91, 72, False))
                    else:
                        out.append((0.14, 68, False))
                return out

        q8r_backend = _MockQwen8BBackend()
        q8r_scorer = Qwen3RerankerScorer(model_id=DEFAULT_RERANKER_8B_MODEL, quantization="auto", backend=q8r_backend)
        woc_pc = PairScoreCache(tmp / "write_only_q8r.jsonl")
        cli_woc = Qwen3RerankerClient(
            scorer=q8r_scorer,
            pair_cache=None,
            write_only_cache=woc_pc,
            model_id=DEFAULT_RERANKER_8B_MODEL,
            instruction=EVENT_INSTRUCT,
            match_threshold=0.05,
        )
        run_frag_sed(block_id=1, ds=ds, embeddings=emb, labels_init=labels_init, client=cli_woc, k=4, tau_lo=0.50)
        assert cli_woc.pair_cache_hits == 0 and len(woc_pc) > 0
        calls_before_warm = q8r_backend.calls
        cli_warm = Qwen3RerankerClient(
            scorer=q8r_scorer,
            pair_cache=woc_pc,
            model_id=DEFAULT_RERANKER_8B_MODEL,
            instruction=EVENT_INSTRUCT,
            match_threshold=0.05,
        )
        run_frag_sed(block_id=1, ds=ds, embeddings=emb, labels_init=labels_init, client=cli_warm, k=4, tau_lo=0.50)
        assert cli_warm.pair_cache_hits > 0 and cli_warm.pair_cache_misses == 0 and q8r_backend.calls == calls_before_warm

        sanity_q8r = peer_mod.run_sanity_check("qwen3_reranker_8b", scorer_override=q8r_scorer)
        assert len(sanity_q8r["cases"]) == 4 and sanity_q8r["cases"][0]["prob"] > sanity_q8r["cases"][1]["prob"]

        out_q8r = tmp / "peer_q8r"
        rep_q8r = peer_mod.run_reranker_peer_suite(
            "qwen3_reranker_8b",
            out_q8r,
            ["Event2012"],
            ctx_map=mock_ctx,
            scorer_override=q8r_scorer,
        )
        assert rep_q8r["variants"]["thr_0p05"]["source"] == "cold_thr0p05"
        assert rep_q8r["variants"]["thr_0p05"]["pooled"]["pair_cache_hits"] == 0
        assert rep_q8r["variants"]["thr_0p50"]["source"] == "warm_thr0p50"
        assert rep_q8r["variants"]["thr_0p50"]["pooled"]["pair_cache_hits"] > 0
        assert (out_q8r / "pair_cache_qwen3_reranker_8b_nf4_bf16_event2012.jsonl").exists()
        assert (out_q8r / "Ch5_peer_qwen3_reranker_8b_summary.md").exists()


if __name__ == "__main__":
    test_clean_dsu_remapping_and_cl_priority()
    test_spherical_2means_deterministic()
    test_unbounded_full_fragment_traversal_and_error_isolation()
    test_total_budget_2_to_8_ratio_and_boundaries()
    test_medoid_dedup_tfidf_text_override_and_cannot_pairs()
    test_ablation_switches_and_summary_shapes()
    test_reranker_client_pair_cache_and_anonymization()
    test_laya_client_modes_clean_cache_and_hysteresis()
    test_laya_calibration_specs_and_pipeline_helpers()
    test_llm_prompt_styles_and_qwen8b_calibration_helpers()
    test_kev_client_and_laya_config_runner()
    test_clef_client_and_laya_config_runner()
    test_reranker_split_threshold_hysteresis()
    test_internal_cosine_and_oracle_baselines()
    test_pluggable_step0_base_partitioners()
    test_statistical_significance_weighted_avg_and_cost()
    test_llm_prompt_builder_anon_and_french()
    test_cross_day_deployable_flags_step0_manifest_and_dev_objective()
    test_post_pair_active_baseline()
    test_r2_hardening_extensions()
    test_r3_strict_budget_evidence_modes_and_stats()
    test_ch5_peer_verifiers_and_runner()
    print("ALL test_frag_sed.py CHECKS PASSED!")
