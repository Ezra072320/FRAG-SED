"""Generate a self-contained Google Colab notebook for P0/P1 GPU experiments.

Covers the three GPU-efficient follow-up suites:
  1. Suite P0-2b: Pluggable Step-0 partitions (`2d_se`, `spherical_kmeans`, `hdbscan`)
     followed by `FRAG-SED x Qwen/Qwen3-Reranker-0.6B (E5)` across Full-37.
  2. Suite P0-4b: Matched-budget post-pair active baseline (`B=20k -> 10k -> 5k`)
     with `Qwen/Qwen3-Reranker-0.6B (E5)` across Full-37.
  3. Suite P1-2 : Stronger multilingual embeddings (`BAAI/bge-m3`,
     `intfloat/multilingual-e5-large`) on `Event2018` (`M_01..M_16`) under both
     matched-default (`tau_knn=0.50`) and Dev-5-calibrated (`tau_knn*`) protocols.
"""

from __future__ import annotations

import base64
import hashlib
import json
import zlib
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
OUT_NB = ROOT / "notebooks" / "FRAG_SED_P0_P1_GPU_Experiments_Colab.ipynb"

EMBED_FILES = [
    "frag_sed/data.py",
    "frag_sed/embeddings.py",
    "frag_sed/graph.py",
    "frag_sed/structural_entropy.py",
    "frag_sed/summary.py",
    "frag_sed/ledger.py",
    "frag_sed/credentials.py",
    "frag_sed/llm_client.py",
    "frag_sed/reranker.py",
    "frag_sed/laya_client.py",
    "frag_sed/kev_client.py",
    "frag_sed/clef_client.py",
    "frag_sed/algorithm.py",
    "frag_sed/anonymizer.py",
    "frag_sed/baselines.py",
    "frag_sed/base_partitioners.py",
    "frag_sed/cross_day.py",
    "frag_sed/metrics.py",
    "frag_sed/pairwise_baseline.py",
    "frag_sed/partition_cache.py",
    "frag_sed/__init__.py",
    "scripts/run_ablation_reranker.py",
    "scripts/run_internal_baselines.py",
]


def _encode_file(rel_path: str) -> Dict[str, str]:
    raw = (ROOT / rel_path).read_bytes()
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "b64": base64.b64encode(zlib.compress(raw, level=9)).decode("ascii"),
    }


def _md_cell(text: str) -> Dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _code_cell(code: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    }


def build_notebook() -> Dict[str, Any]:
    embedded_bundle = {rel: _encode_file(rel) for rel in EMBED_FILES}
    bundle_json_str = json.dumps(embedded_bundle, indent=2)

    cells: List[Dict[str, Any]] = []

    # Cell 0: Overview
    cells.append(
        _md_cell(
            """# FRAG-SED P0 & P1 GPU Experiments (T4 / L4 / A100 Colab)

Self-contained GPU notebook executing all GPU-intensive P0 & P1 verification suites using **`Qwen/Qwen3-Reranker-0.6B` (`E5`: `med=2, kw=0, thr=0.05, k=4, tau_lo=0.50, m_split=8, delta=0.12`)**:

1. **Suite 1 (`P0-2b`) — Pluggable Step-0 Architecture Independence (`Full-37`: `Event2018` + `Event2012`)**
   - Base partitioners: `2d_se`, `spherical_kmeans` (k ≈ 2.5√N), `hdbscan` (noise isolated as singletons).
   - Evaluates both `Step-0 Only (B=0)` and `FRAG-SED × E5` atop each Step-0 partitioner.
2. **Suite 2 (`P0-4b`) — Matched-Budget Post-Pair Active Baseline (`Full-37`)**
   - Runs `run_post_pair_active_baseline(..., total_budget=B, tau_lo=0.50)` at `B=20,000 → 10,000 → 5,000` (`B=20k` warms `PairScoreCache` so `10k`/`5k` replay with 0 misses).
3. **Suite 3 (`P1-2`) — Stronger Multilingual Embeddings (`Event2018`, `M_01..M_16`)**
   - Encoders: `BAAI/bge-m3` (CLS pooling) and `intfloat/multilingual-e5-large` (`"passage: "` prefix, mean pooling).
   - Logs cosine similarity quantiles (`p10..p95`), then runs **both**:
     - **Matched-Default** (`tau_knn = 0.50, tau_lo = 0.50`) and
     - **Leak-Free Dev-5 Calibrated `tau_knn*`** (selected strictly on `M_01..M_05` via `(AMI+NMI+ARI)/3`), evaluating `Step-0 2D-SE`, Dev-5-best `CosineThresholdClient`, and `FRAG-SED × E5`.

### Drive Paths & Safety
- **Inputs (Read-Only)**:
  - Datasets: `/content/drive/MyDrive/dataset/Others/{Event2012,Event2018}.npy`
  - Step-0 cache: `/content/drive/MyDrive/FRAG_SED_Laya/frag_sed_cache.tar.gz`
  - Original Reranker pair caches (never overwritten): `/content/drive/MyDrive/FRAG_SED_Qwen3Reranker/ablations/pair_cache_{event2012,event2018}.jsonl`
- **Outputs & Checkpoints**:
  - Saved under `/content/drive/MyDrive/FRAG_SED_P0_P1_GPU/` (`runs/`, `pair_caches/`, `step0_plug_cache/`, `embeddings_cache/`, `step0_enc_cache/`, `P0_P1_GPU_REPORT.md`, `p0_p1_gpu_summary.json`).
"""
        )
    )

    # Cell 1: GPU Check, Drive Mount & Configuration
    cells.append(
        _code_cell(
            """import os
import subprocess
from pathlib import Path

try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    print("GPU:", out)
except Exception as e:
    print("nvidia-smi unavailable (running on CPU?):", e)

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"PyTorch={torch.__version__}, CUDA={torch.cuda.is_available()}, DEVICE={DEVICE}")

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

DRIVE_DATASET_DIR = Path("/content/drive/MyDrive/dataset/Others")
DRIVE_CACHE_TAR = Path("/content/drive/MyDrive/FRAG_SED_Laya/frag_sed_cache.tar.gz")
DRIVE_ORIG_PAIR_CACHE_DIR = Path("/content/drive/MyDrive/FRAG_SED_Qwen3Reranker/ablations")

DRIVE_OUT_DIR = Path("/content/drive/MyDrive/FRAG_SED_P0_P1_GPU")
DRIVE_RUNS_DIR = DRIVE_OUT_DIR / "runs"
DRIVE_PAIR_CACHE_DIR = DRIVE_OUT_DIR / "pair_caches"
DRIVE_STEP0_PLUG_DIR = DRIVE_OUT_DIR / "step0_plug_cache"
DRIVE_ENC_CACHE_DIR = DRIVE_OUT_DIR / "embeddings_cache"
DRIVE_ENC_STEP0_DIR = DRIVE_OUT_DIR / "step0_enc_cache"

for d in (
    DRIVE_OUT_DIR,
    DRIVE_RUNS_DIR,
    DRIVE_PAIR_CACHE_DIR,
    DRIVE_STEP0_PLUG_DIR,
    DRIVE_ENC_CACHE_DIR,
    DRIVE_ENC_STEP0_DIR,
):
    d.mkdir(parents=True, exist_ok=True)

for fname in ("Event2012.npy", "Event2018.npy"):
    fpath = DRIVE_DATASET_DIR / fname
    assert fpath.exists(), f"Missing dataset file on Drive: {fpath}"
assert DRIVE_CACHE_TAR.exists(), f"Missing Step-0 cache archive on Drive: {DRIVE_CACHE_TAR}"

os.environ["FRAG_SED_DATASET_DIR"] = str(DRIVE_DATASET_DIR)
os.environ["USE_TF"] = "0"

DATASETS = ["Event2018", "Event2012"]
MODEL_ID = "Qwen/Qwen3-Reranker-0.6B"
BATCH_SIZE = 16
MAX_LENGTH = 2048

FORCE_RERUN = False
RUN_SUITE_1 = True
RUN_SUITE_2 = True
RUN_SUITE_3 = True

print(f"DRIVE_OUT_DIR = {DRIVE_OUT_DIR} | Existing checkpoints: {len(list(DRIVE_RUNS_DIR.glob('*.json')))}")
"""
        )
    )

    # Cell 2: Repo Sync, Cache Extract, Dependencies & SHA-256 Module Sync
    cells.append(
        _code_cell(
            f"""import base64
import hashlib
import os
import subprocess
import sys
import tarfile
import zlib
from pathlib import Path

os.environ["USE_TF"] = "0"
REPO_DIR = Path("/content/FRAG-SED")
REPO_URL = "https://github.com/Ezra072320/FRAG-SED.git"

if not (REPO_DIR / ".git").exists():
    subprocess.run(["git", "clone", REPO_URL, str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=False)

CACHE_DIR = REPO_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
if not (CACHE_DIR / "embeddings").exists() or len(list((CACHE_DIR / "embeddings").glob("*.npy"))) < 37:
    with tarfile.open(DRIVE_CACHE_TAR, "r:gz") as tf:
        try:
            tf.extractall(CACHE_DIR, filter="data")
        except TypeError:
            tf.extractall(CACHE_DIR)

pkgs = [
    "transformers>=4.51.0",
    "accelerate",
    "sentence-transformers",
    "scipy",
    "scikit-learn",
    "pandas",
    "numpy",
]
print("Installing/updating dependencies (keeping Colab PyTorch intact):", pkgs)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)

_EMBEDDED_MODULES = {bundle_json_str}

updated_files = []
for rel_path, meta in _EMBEDDED_MODULES.items():
    dst = REPO_DIR / rel_path
    cur_sha = hashlib.sha256(dst.read_bytes()).hexdigest() if dst.exists() else None
    if cur_sha != meta["sha256"]:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(zlib.decompress(base64.b64decode(meta["b64"])))
        updated_files.append(rel_path)

if updated_files:
    print(f"[SHA-256 Self-Contained Sync] Materialized/updated {{len(updated_files)}} files:", updated_files)
    for mod_name in list(sys.modules):
        if mod_name == "frag_sed" or mod_name.startswith("frag_sed."):
            del sys.modules[mod_name]
else:
    print("[Repo Up-To-Date] All embedded P0/P1 modules match local SHA-256.")

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import transformers
import sklearn
print(f"Versions: torch={{torch.__version__}}, transformers={{transformers.__version__}}, sklearn={{sklearn.__version__}}")
print("Step-0 embeddings count:", len(list((CACHE_DIR / "embeddings").glob("*.npy"))))
"""
        )
    )

    # Cell 3: Load Reranker, Preload Blocks, Safely Restore Pair Caches & Helpers
    cells.append(
        _code_cell(
            """import gc
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from frag_sed.algorithm import run_frag_sed
from frag_sed.base_partitioners import build_base_partition
from frag_sed.baselines import CosineThresholdClient, make_cosine_prompt_builder, score_dev_metrics
from frag_sed.graph import build_message_graph
from frag_sed.metrics import full_partition_audit, paired_bootstrap_ci, paired_wilcoxon_test, weighted_block_average
from frag_sed.pairwise_baseline import run_post_pair_active_baseline
from frag_sed.reranker import PairScoreCache, Qwen3RerankerClient, Qwen3RerankerScorer
from frag_sed.structural_entropy import solve_2d_se

_abl_spec = importlib.util.spec_from_file_location(
    "run_ablation_reranker_colab_mod", str(REPO_DIR / "scripts" / "run_ablation_reranker.py")
)
_abl = importlib.util.module_from_spec(_abl_spec)
sys.modules[_abl_spec.name] = _abl
_abl_spec.loader.exec_module(_abl)

DATASET_BLOCKS = _abl.DATASET_BLOCKS
aggregate_per_block = _abl.aggregate_per_block
prepare_dataset_context = _abl.prepare_dataset_context

E5_CFG = dict(
    split_ratio=0.20,
    k=4,
    tau_lo=0.50,
    m_split=8,
    delta=0.12,
    max_medoids=2,
    max_keywords=0,
    match_threshold=0.05,
)

print(f"Loading {MODEL_ID} on device={DEVICE}...")
t0 = time.perf_counter()
SCORER = Qwen3RerankerScorer(model_id=MODEL_ID, device=DEVICE)
print(f"Loaded {MODEL_ID} in {time.perf_counter() - t0:.2f}s | dtype={SCORER.dtype}")

print("Preloading all 37 blocks + cached Step-0 2D-SE partitions...")
t_ctx = time.perf_counter()
PRELOADED_CTX = {
    dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname])
    for dname in DATASETS
}
print(f"Preloaded 37 blocks in {time.perf_counter() - t_ctx:.2f}s")

LOCAL_PAIR_CACHE_DIR = Path("/content/p0_p1_pair_caches")
LOCAL_PAIR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
PAIR_CACHES: Dict[str, PairScoreCache] = {}

for dname in DATASETS:
    fname = f"pair_cache_{dname.lower()}.jsonl"
    orig_cf = DRIVE_ORIG_PAIR_CACHE_DIR / fname
    drive_new_cf = DRIVE_PAIR_CACHE_DIR / fname
    local_cf = LOCAL_PAIR_CACHE_DIR / fname

    if orig_cf.exists():
        shutil.copy2(orig_cf, local_cf)
    cache = PairScoreCache(local_cf)
    n_orig = len(cache)

    if drive_new_cf.exists():
        prev_cache = PairScoreCache(drive_new_cf)
        extras = []
        with drive_new_cf.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    k = rec.get("k")
                    if k and cache.get(k) is None:
                        extras.append((k, float(rec["p"]), int(rec["t"]), bool(rec.get("tr", False))))
                except Exception:
                    continue
        if extras:
            cache.put_many(extras)
    PAIR_CACHES[dname] = cache
    print(f"PairScoreCache [{dname}]: orig={n_orig:,}, restored total={len(cache):,}")


def sync_pair_cache_to_drive(dname: str) -> None:
    fname = f"pair_cache_{dname.lower()}.jsonl"
    local_cf = LOCAL_PAIR_CACHE_DIR / fname
    drive_new_cf = DRIVE_PAIR_CACHE_DIR / fname
    if local_cf.exists():
        tmp_dst = drive_new_cf.with_suffix(".jsonl.tmp")
        shutil.copy2(local_cf, tmp_dst)
        os.replace(tmp_dst, drive_new_cf)


def build_and_save_run(
    *,
    exp_id: str,
    group: str,
    label: str,
    dataset_name: str,
    blocks: Sequence[int],
    per_block: Dict[str, Any],
    elapsed_wall_sec: float,
    out_path: Path,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    target_blocks = [int(b) for b in blocks]
    all_keys = [f"M_{b:02d}" for b in target_blocks]
    dev_keys = [f"M_{b:02d}" for b in target_blocks if b <= 5]
    ho_keys = [f"M_{b:02d}" for b in target_blocks if b >= 6]

    summary: Dict[str, Any] = {
        "exp_id": exp_id,
        "group": group,
        "label": label,
        "dataset": dataset_name,
        "blocks": target_blocks,
        "mean_dev": aggregate_per_block(per_block, dev_keys) if dev_keys else {},
        "mean_full": aggregate_per_block(per_block, all_keys),
        "mean_held_out": aggregate_per_block(per_block, ho_keys) if ho_keys else {},
        "weighted_full": weighted_block_average(per_block, all_keys),
        "weighted_held_out": weighted_block_average(per_block, ho_keys) if ho_keys else {},
        "total_calls": sum(int(per_block[k]["calls"]) for k in all_keys),
        "total_tokens": sum(int(per_block[k]["tokens"]) for k in all_keys),
        "prompt_tokens": sum(int(per_block[k].get("prompt_tokens", per_block[k]["tokens"])) for k in all_keys),
        "completion_tokens": sum(int(per_block[k].get("completion_tokens", 0)) for k in all_keys),
        "elapsed_wall_sec": round(float(elapsed_wall_sec), 2),
        "per_block": per_block,
    }
    if extra_meta:
        summary["extra_meta"] = extra_meta

    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, out_path)
    mf = summary["mean_full"]
    mho = summary["mean_held_out"]
    print(
        f"[DONE] {exp_id:34s} ({dataset_name}) | Full AMI/NMI/ARI={mf['ami']:.2f}/{mf['nmi']:.2f}/{mf['ari']:.2f} "
        f"| HO AMI={mho.get('ami', 0.0):.2f} | calls={summary['total_calls']} tok={summary['total_tokens']:,} ({summary['elapsed_wall_sec']:.1f}s)"
    )
    return summary
"""
        )
    )

    # Cell 4: Suite 1 (P0-2b) Pluggable Step-0 + FRAG-SED x E5
    cells.append(
        _code_cell(
            """PLUG_METHODS = ("2d_se", "spherical_kmeans", "hdbscan")
SUITE1_RESULTS: Dict[Tuple[str, str], Dict[str, Any]] = {}


def _load_or_build_plug_step0(method: str, dname: str) -> Dict[int, np.ndarray]:
    ctx = PRELOADED_CTX[dname]
    if method == "2d_se":
        return dict(ctx["init_2dse"])

    out_map: Dict[int, np.ndarray] = {}
    t_m = time.perf_counter()
    computed = 0
    for bid in DATASET_BLOCKS[dname]:
        cpath = DRIVE_STEP0_PLUG_DIR / f"{dname.lower()}_M{bid:02d}_{method}.npz"
        sd = ctx["ds"][bid]
        emb = ctx["emb"][bid]
        if cpath.exists():
            try:
                with np.load(cpath, allow_pickle=False) as d:
                    lbl = np.asarray(d["labels"], dtype=np.int64)
                if len(lbl) == len(sd):
                    out_map[bid] = lbl
                    continue
            except Exception:
                pass
        lbl = build_base_partition(method, sd, emb)
        tmp_c = cpath.with_suffix(".npz.tmp")
        with open(tmp_c, "wb") as fh:
            np.savez_compressed(fh, labels=np.asarray(lbl, dtype=np.int64))
        os.replace(tmp_c, cpath)
        out_map[bid] = lbl
        computed += 1
    print(f"[Step-0 {method} | {dname}] ready ({computed} newly computed in {time.perf_counter() - t_m:.1f}s)")
    return out_map


if RUN_SUITE_1:
    print("=== Running Suite 1 (P0-2b): Pluggable Step-0 + FRAG-SED x E5 ===")
    for method in PLUG_METHODS:
        for dname in DATASETS:
            ctx = PRELOADED_CTX[dname]
            blocks = DATASET_BLOCKS[dname]
            init_map = _load_or_build_plug_step0(method, dname)

            # 1a. Step-0 Only (B=0)
            s0_id = f"P0_2b_step0_{method}"
            s0_json = DRIVE_RUNS_DIR / f"{s0_id}_{dname.lower()}.json"
            if s0_json.exists() and not FORCE_RERUN:
                SUITE1_RESULTS[(s0_id, dname)] = json.loads(s0_json.read_text(encoding="utf-8"))
                mf = SUITE1_RESULTS[(s0_id, dname)]["mean_full"]
                print(f"[SKIP] {s0_id:34s} ({dname}) | AMI/NMI/ARI={mf['ami']:.2f}/{mf['nmi']:.2f}/{mf['ari']:.2f}")
            else:
                t0 = time.perf_counter()
                per_block = {}
                zero_client = CosineThresholdClient(match_threshold=0.70)
                for bid in blocks:
                    sd, emb, lbl0 = ctx["ds"][bid], ctx["emb"][bid], init_map[bid]
                    lbl, shown_mask, st = run_frag_sed(
                        block_id=bid, ds=sd, embeddings=emb, labels_init=lbl0,
                        client=zero_client, total_budget=0, strategy_tag=s0_id,
                    )
                    au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=shown_mask)
                    per_block[f"M_{bid:02d}"] = {
                        "n_posts": int(len(sd)),
                        "ari": round(au["ari"] * 100.0, 2),
                        "nmi": round(au["nmi"] * 100.0, 2),
                        "ami": round(au["ami"] * 100.0, 2),
                        "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"] * 100.0, 2),
                        "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"] * 100.0, 2),
                        "calls": 0, "tokens": 0, "prompt_tokens": 0, "completion_tokens": 0,
                        "audit": au, **st,
                    }
                SUITE1_RESULTS[(s0_id, dname)] = build_and_save_run(
                    exp_id=s0_id, group="P0_2b_step0_plug", label=f"Step-0 Only ({method}, B=0)",
                    dataset_name=dname, blocks=blocks, per_block=per_block,
                    elapsed_wall_sec=time.perf_counter() - t0, out_path=s0_json,
                    extra_meta={"step0_method": method, "embed_model": ctx["embed_model"]},
                )

            # 1b. FRAG-SED x E5 atop Step-0
            e5_id = f"P0_2b_fragsed_e5_{method}"
            e5_json = DRIVE_RUNS_DIR / f"{e5_id}_{dname.lower()}.json"
            if e5_json.exists() and not FORCE_RERUN:
                SUITE1_RESULTS[(e5_id, dname)] = json.loads(e5_json.read_text(encoding="utf-8"))
                mf = SUITE1_RESULTS[(e5_id, dname)]["mean_full"]
                print(f"[SKIP] {e5_id:34s} ({dname}) | AMI/NMI/ARI={mf['ami']:.2f}/{mf['nmi']:.2f}/{mf['ari']:.2f}")
            else:
                t0 = time.perf_counter()
                client = Qwen3RerankerClient(
                    SCORER, pair_cache=PAIR_CACHES[dname], model_id=MODEL_ID,
                    match_threshold=E5_CFG["match_threshold"], max_length=MAX_LENGTH, batch_size=BATCH_SIZE,
                )
                per_block = {}
                for bid in blocks:
                    sd, emb, lbl0 = ctx["ds"][bid], ctx["emb"][bid], init_map[bid]
                    lbl, shown_mask, st = run_frag_sed(
                        block_id=bid, ds=sd, embeddings=emb, labels_init=lbl0,
                        client=client, total_budget=None,
                        split_ratio=E5_CFG["split_ratio"], k=E5_CFG["k"], tau_lo=E5_CFG["tau_lo"],
                        m_split=E5_CFG["m_split"], delta=E5_CFG["delta"],
                        max_medoids=E5_CFG["max_medoids"], max_keywords=E5_CFG["max_keywords"],
                        strategy_tag=e5_id,
                    )
                    au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=shown_mask)
                    per_block[f"M_{bid:02d}"] = {
                        "n_posts": int(len(sd)),
                        "ari": round(au["ari"] * 100.0, 2),
                        "nmi": round(au["nmi"] * 100.0, 2),
                        "ami": round(au["ami"] * 100.0, 2),
                        "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"] * 100.0, 2),
                        "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"] * 100.0, 2),
                        "calls": int(st["total_calls"]), "tokens": int(st["total_tokens"]),
                        "prompt_tokens": int(st["total_tokens"]), "completion_tokens": 0,
                        "audit": au, **st,
                    }
                sync_pair_cache_to_drive(dname)
                SUITE1_RESULTS[(e5_id, dname)] = build_and_save_run(
                    exp_id=e5_id, group="P0_2b_step0_plug", label=f"FRAG-SED x E5 ({method})",
                    dataset_name=dname, blocks=blocks, per_block=per_block,
                    elapsed_wall_sec=time.perf_counter() - t0, out_path=e5_json,
                    extra_meta={
                        "step0_method": method, "embed_model": ctx["embed_model"],
                        "pair_cache_hits": int(client.pair_cache_hits),
                        "pair_cache_misses": int(client.pair_cache_misses),
                    },
                )
"""
        )
    )

    # Cell 5: Suite 2 (P0-4b) Post-Pair Active Baseline x E5
    cells.append(
        _code_cell(
            """POST_PAIR_BUDGETS = (20000, 10000, 5000)
SUITE2_RESULTS: Dict[Tuple[str, str], Dict[str, Any]] = {}

if RUN_SUITE_2:
    print("=== Running Suite 2 (P0-4b): Matched-Budget Post-Pair Active Baseline x E5 ===")
    for budget in POST_PAIR_BUDGETS:
        exp_id = f"P0_4b_post_pair_e5_B{budget}"
        for dname in DATASETS:
            ctx = PRELOADED_CTX[dname]
            blocks = DATASET_BLOCKS[dname]
            out_json = DRIVE_RUNS_DIR / f"{exp_id}_{dname.lower()}.json"
            if out_json.exists() and not FORCE_RERUN:
                SUITE2_RESULTS[(exp_id, dname)] = json.loads(out_json.read_text(encoding="utf-8"))
                mf = SUITE2_RESULTS[(exp_id, dname)]["mean_full"]
                print(f"[SKIP] {exp_id:34s} ({dname}) | AMI/NMI/ARI={mf['ami']:.2f}/{mf['nmi']:.2f}/{mf['ari']:.2f}")
                continue

            t0 = time.perf_counter()
            client = Qwen3RerankerClient(
                SCORER, pair_cache=PAIR_CACHES[dname], model_id=MODEL_ID,
                match_threshold=E5_CFG["match_threshold"], max_length=MAX_LENGTH, batch_size=BATCH_SIZE,
            )
            per_block = {}
            for bid in blocks:
                sd, emb, lbl0 = ctx["ds"][bid], ctx["emb"][bid], ctx["init_2dse"][bid]
                lbl, shown_mask, st = run_post_pair_active_baseline(
                    block_id=bid, ds=sd, embeddings=emb, labels_init=lbl0,
                    client=client, total_budget=int(budget), tau_lo=0.50,
                    knn_k=15, knn_sim_threshold=0.50, attr_alpha=0.50,
                    strategy_tag=exp_id, prompt_builder=None,
                )
                au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=shown_mask)
                per_block[f"M_{bid:02d}"] = {
                    "n_posts": int(len(sd)),
                    "ari": round(au["ari"] * 100.0, 2),
                    "nmi": round(au["nmi"] * 100.0, 2),
                    "ami": round(au["ami"] * 100.0, 2),
                    "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"] * 100.0, 2),
                    "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"] * 100.0, 2),
                    "calls": int(st["total_calls"]), "tokens": int(st["total_tokens"]),
                    "prompt_tokens": int(st["prompt_tokens"]), "completion_tokens": int(st["completion_tokens"]),
                    "audit": au, **st,
                }
            sync_pair_cache_to_drive(dname)
            SUITE2_RESULTS[(exp_id, dname)] = build_and_save_run(
                exp_id=exp_id, group="P0_4b_post_pair_e5",
                label=f"Post-Pair Active Baseline (Qwen3-Reranker-0.6B, B={budget})",
                dataset_name=dname, blocks=blocks, per_block=per_block,
                elapsed_wall_sec=time.perf_counter() - t0, out_path=out_json,
                extra_meta={
                    "total_budget": int(budget), "embed_model": ctx["embed_model"],
                    "pair_cache_hits": int(client.pair_cache_hits),
                    "pair_cache_misses": int(client.pair_cache_misses),
                },
            )
"""
        )
    )

    # Cell 6: Suite 3 (P1-2) Stronger Multilingual Embeddings on Event2018
    cells.append(
        _code_cell(
            """ENCODER_SPECS = [
    ("BAAI/bge-m3", "bge_m3", ""),
    ("intfloat/multilingual-e5-large", "me5_large", "passage: "),
]
COS_THR_GRID = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90)
TAU_KNN_GRID = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85)
SUITE3_RESULTS: Dict[str, Dict[str, Any]] = {}


def _load_or_extract_st_embeddings(
    model_name: str,
    enc_tag: str,
    ds_map: Dict[int, Any],
    blocks: Sequence[int],
    text_prefix: str = "",
) -> Dict[int, np.ndarray]:
    emb_map: Dict[int, np.ndarray] = {}
    missing_bids = []
    for bid in blocks:
        ep = DRIVE_ENC_CACHE_DIR / f"event2018_M{bid:02d}_{enc_tag}.npy"
        if ep.exists():
            arr = np.load(ep).astype(np.float32)
            if len(arr) == len(ds_map[bid]):
                emb_map[bid] = arr
                continue
        missing_bids.append(bid)

    if missing_bids:
        from sentence_transformers import SentenceTransformer

        print(f"[Embed] Loading {model_name} on {DEVICE} for blocks={missing_bids} (prefix={text_prefix!r})...")
        t0 = time.perf_counter()
        st_model = SentenceTransformer(model_name, device=DEVICE)
        st_model.max_seq_length = 256
        for bid in missing_bids:
            texts = [text_prefix + t for t in ds_map[bid].texts] if text_prefix else list(ds_map[bid].texts)
            vecs = st_model.encode(
                texts,
                batch_size=64,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32)
            ep = DRIVE_ENC_CACHE_DIR / f"event2018_M{bid:02d}_{enc_tag}.npy"
            tmp_ep = ep.with_suffix(".tmp.npy")
            with open(tmp_ep, "wb") as fh:
                np.save(fh, vecs)
            os.replace(tmp_ep, ep)
            emb_map[bid] = vecs
        del st_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[Embed] Finished {model_name} extraction in {time.perf_counter() - t0:.1f}s")
    else:
        print(f"[Embed Cache] Reusing all 16 cached Event2018 embeddings for {model_name}")
    return emb_map


def _log_cosine_quantiles(enc_tag: str, ds_map: Dict[int, Any], emb_map: Dict[int, np.ndarray]) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    q_report: Dict[str, Any] = {"enc_tag": enc_tag, "blocks": {}}
    qs = [10, 25, 50, 75, 90, 95]
    for bid in (1, 6, 13):
        emb = emb_map[bid]
        n = len(emb)
        m_pairs = min(5000, n * (n - 1) // 2)
        i_idx = rng.integers(0, n, size=m_pairs)
        j_idx = (i_idx + rng.integers(1, max(2, n - 1), size=m_pairs)) % n
        rand_sims = np.sum(emb[i_idx] * emb[j_idx], axis=1)
        g = build_message_graph(ds_map[bid], emb, knn_k=15, knn_sim_threshold=-1.0, attr_alpha=0.50, compute_non_entity_tfidf=False)
        knn_sims = g.sem_adj.data if g.sem_adj.nnz > 0 else np.array([0.0])
        q_report["blocks"][f"M_{bid:02d}"] = {
            "rand_pair_cos": {f"p{q}": round(float(v), 4) for q, v in zip(qs, np.percentile(rand_sims, qs))},
            "knn15_cos": {f"p{q}": round(float(v), 4) for q, v in zip(qs, np.percentile(knn_sims, qs))},
        }
    q_path = DRIVE_OUT_DIR / f"p1_2_{enc_tag}_cosine_quantiles.json"
    q_path.write_text(json.dumps(q_report, indent=2), encoding="utf-8")
    print(f"[Cosine Quantiles | {enc_tag}] M_06 knn15={q_report['blocks']['M_06']['knn15_cos']} | rand={q_report['blocks']['M_06']['rand_pair_cos']}")
    return q_report


def _load_or_solve_2dse_enc(enc_tag: str, bid: int, sd: Any, emb: np.ndarray, tau_knn: float) -> np.ndarray:
    cpath = DRIVE_ENC_STEP0_DIR / f"event2018_M{bid:02d}_{enc_tag}_tau{tau_knn:.2f}.npz"
    if cpath.exists():
        try:
            with np.load(cpath, allow_pickle=False) as d:
                lbl = np.asarray(d["labels"], dtype=np.int64)
            if len(lbl) == len(sd):
                return lbl
        except Exception:
            pass
    g = build_message_graph(sd, emb, knn_k=15, knn_sim_threshold=float(tau_knn), attr_alpha=0.50, compute_non_entity_tfidf=False)
    lbl, _ = solve_2d_se(g.adj, refine_moves=True)
    lbl = np.asarray(lbl, dtype=np.int64)
    tmp_c = cpath.with_suffix(".npz.tmp")
    with open(tmp_c, "wb") as fh:
        np.savez_compressed(fh, labels=lbl)
    os.replace(tmp_c, cpath)
    return lbl


def _run_enc_variant(
    *,
    enc_tag: str,
    model_name: str,
    variant_tag: str,
    tau_knn: float,
    ds_map: Dict[int, Any],
    emb_map: Dict[int, np.ndarray],
    blocks: Sequence[int],
    extra_base_meta: Optional[Dict[str, Any]] = None,
) -> None:
    dname = "Event2018"
    dev_bids = [b for b in blocks if b <= 5]
    init_map = {bid: _load_or_solve_2dse_enc(enc_tag, bid, ds_map[bid], emb_map[bid], tau_knn) for bid in blocks}

    # 3a. Step-0 2D-SE
    s0_id = f"P1_2_{enc_tag}_{variant_tag}_step0"
    s0_json = DRIVE_RUNS_DIR / f"{s0_id}_event2018.json"
    if s0_json.exists() and not FORCE_RERUN:
        SUITE3_RESULTS[s0_id] = json.loads(s0_json.read_text(encoding="utf-8"))
        mf = SUITE3_RESULTS[s0_id]["mean_full"]
        print(f"[SKIP] {s0_id:34s} | Full AMI={mf['ami']:.2f}")
    else:
        t0 = time.perf_counter()
        per_block = {}
        zclient = CosineThresholdClient(match_threshold=0.70)
        for bid in blocks:
            sd, emb, lbl0 = ds_map[bid], emb_map[bid], init_map[bid]
            lbl, mask, st = run_frag_sed(block_id=bid, ds=sd, embeddings=emb, labels_init=lbl0, client=zclient, total_budget=0, strategy_tag=s0_id)
            au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=mask)
            per_block[f"M_{bid:02d}"] = {
                "n_posts": int(len(sd)), "ari": round(au["ari"]*100, 2), "nmi": round(au["nmi"]*100, 2),
                "ami": round(au["ami"]*100, 2), "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"]*100, 2),
                "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"]*100, 2),
                "calls": 0, "tokens": 0, "prompt_tokens": 0, "completion_tokens": 0, "audit": au, **st,
            }
        SUITE3_RESULTS[s0_id] = build_and_save_run(
            exp_id=s0_id, group="P1_2_multilingual_emb",
            label=f"{enc_tag} ({variant_tag}, tau_knn={tau_knn:.2f}) Step-0 2D-SE",
            dataset_name=dname, blocks=blocks, per_block=per_block,
            elapsed_wall_sec=time.perf_counter() - t0, out_path=s0_json,
            extra_meta={"embed_model": model_name, "tau_knn": tau_knn, **(extra_base_meta or {})},
        )

    # 3b. Dev-5 Best CosineThresholdClient -> evaluate Full-16
    cos_id = f"P1_2_{enc_tag}_{variant_tag}_cosine_best"
    cos_json = DRIVE_RUNS_DIR / f"{cos_id}_event2018.json"
    if cos_json.exists() and not FORCE_RERUN:
        SUITE3_RESULTS[cos_id] = json.loads(cos_json.read_text(encoding="utf-8"))
        mf = SUITE3_RESULTS[cos_id]["mean_full"]
        print(f"[SKIP] {cos_id:34s} | Full AMI={mf['ami']:.2f}")
    else:
        t0 = time.perf_counter()
        dev_cands = []
        for thr in COS_THR_GRID:
            for es in (True, False):
                cclient = CosineThresholdClient(match_threshold=float(thr))
                dev_scores = []
                for bid in dev_bids:
                    sd, emb, lbl0 = ds_map[bid], emb_map[bid], init_map[bid]
                    lbl, _, _ = run_frag_sed(
                        block_id=bid, ds=sd, embeddings=emb, labels_init=lbl0,
                        client=cclient, total_budget=None, k=4, tau_lo=float(tau_knn),
                        m_split=8, delta=0.12, enable_split=es,
                        prompt_builder=make_cosine_prompt_builder(emb), strategy_tag="dev5_cos_sweep",
                    )
                    au = full_partition_audit(sd.labels, lbl)
                    sc = score_dev_metrics({"ami": au["ami"]*100, "nmi": au["nmi"]*100, "ari": au["ari"]*100}, "ami_nmi_ari")
                    dev_scores.append(sc)
                dev_cands.append((round(float(np.mean(dev_scores)), 4), float(thr), bool(es)))
        dev_cands.sort(key=lambda x: (-x[0], x[1], not x[2]))
        best_sc, best_thr, best_es = dev_cands[0]

        bclient = CosineThresholdClient(match_threshold=best_thr)
        per_block = {}
        for bid in blocks:
            sd, emb, lbl0 = ds_map[bid], emb_map[bid], init_map[bid]
            lbl, mask, st = run_frag_sed(
                block_id=bid, ds=sd, embeddings=emb, labels_init=lbl0,
                client=bclient, total_budget=None, k=4, tau_lo=float(tau_knn),
                m_split=8, delta=0.12, enable_split=best_es,
                prompt_builder=make_cosine_prompt_builder(emb), strategy_tag=cos_id,
            )
            au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=mask)
            per_block[f"M_{bid:02d}"] = {
                "n_posts": int(len(sd)), "ari": round(au["ari"]*100, 2), "nmi": round(au["nmi"]*100, 2),
                "ami": round(au["ami"]*100, 2), "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"]*100, 2),
                "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"]*100, 2),
                "calls": int(st["total_calls"]), "tokens": 0, "prompt_tokens": 0, "completion_tokens": 0, "audit": au, **st,
            }
        SUITE3_RESULTS[cos_id] = build_and_save_run(
            exp_id=cos_id, group="P1_2_multilingual_emb",
            label=f"{enc_tag} ({variant_tag}, tau_knn={tau_knn:.2f}) Cosine Dev5-Best (thr={best_thr:.2f}, split={best_es})",
            dataset_name=dname, blocks=blocks, per_block=per_block,
            elapsed_wall_sec=time.perf_counter() - t0, out_path=cos_json,
            extra_meta={
                "embed_model": model_name, "tau_knn": tau_knn,
                "dev5_selected": {"thr": best_thr, "enable_split": best_es, "dev5_ami_nmi_ari": best_sc},
                "dev5_candidates": dev_cands,
            },
        )

    # 3c. FRAG-SED x E5
    fs_id = f"P1_2_{enc_tag}_{variant_tag}_fragsed_e5"
    fs_json = DRIVE_RUNS_DIR / f"{fs_id}_event2018.json"
    if fs_json.exists() and not FORCE_RERUN:
        SUITE3_RESULTS[fs_id] = json.loads(fs_json.read_text(encoding="utf-8"))
        mf = SUITE3_RESULTS[fs_id]["mean_full"]
        print(f"[SKIP] {fs_id:34s} | Full AMI={mf['ami']:.2f}")
    else:
        t0 = time.perf_counter()
        rclient = Qwen3RerankerClient(
            SCORER, pair_cache=PAIR_CACHES[dname], model_id=MODEL_ID,
            match_threshold=E5_CFG["match_threshold"], max_length=MAX_LENGTH, batch_size=BATCH_SIZE,
        )
        per_block = {}
        for bid in blocks:
            sd, emb, lbl0 = ds_map[bid], emb_map[bid], init_map[bid]
            lbl, mask, st = run_frag_sed(
                block_id=bid, ds=sd, embeddings=emb, labels_init=lbl0,
                client=rclient, total_budget=None,
                split_ratio=E5_CFG["split_ratio"], k=E5_CFG["k"], tau_lo=float(tau_knn),
                m_split=E5_CFG["m_split"], delta=E5_CFG["delta"],
                max_medoids=E5_CFG["max_medoids"], max_keywords=E5_CFG["max_keywords"],
                strategy_tag=fs_id,
            )
            au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=mask)
            per_block[f"M_{bid:02d}"] = {
                "n_posts": int(len(sd)), "ari": round(au["ari"]*100, 2), "nmi": round(au["nmi"]*100, 2),
                "ami": round(au["ami"]*100, 2), "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"]*100, 2),
                "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"]*100, 2),
                "calls": int(st["total_calls"]), "tokens": int(st["total_tokens"]),
                "prompt_tokens": int(st["total_tokens"]), "completion_tokens": 0, "audit": au, **st,
            }
        sync_pair_cache_to_drive(dname)
        SUITE3_RESULTS[fs_id] = build_and_save_run(
            exp_id=fs_id, group="P1_2_multilingual_emb",
            label=f"{enc_tag} ({variant_tag}, tau_knn={tau_knn:.2f}) FRAG-SED x E5",
            dataset_name=dname, blocks=blocks, per_block=per_block,
            elapsed_wall_sec=time.perf_counter() - t0, out_path=fs_json,
            extra_meta={
                "embed_model": model_name, "tau_knn": tau_knn, "tau_lo": tau_knn,
                "pair_cache_hits": int(rclient.pair_cache_hits),
                "pair_cache_misses": int(rclient.pair_cache_misses),
            },
        )


if RUN_SUITE_3:
    print("=== Running Suite 3 (P1-2): Stronger Multilingual Embeddings on Event2018 ===")
    fr_blocks = DATASET_BLOCKS["Event2018"]
    fr_ds_map = PRELOADED_CTX["Event2018"]["ds"]
    dev_bids = [b for b in fr_blocks if b <= 5]

    for model_name, enc_tag, prefix in ENCODER_SPECS:
        emb_map = _load_or_extract_st_embeddings(model_name, enc_tag, fr_ds_map, fr_blocks, text_prefix=prefix)
        _log_cosine_quantiles(enc_tag, fr_ds_map, emb_map)

        # Protocol A: Matched-Default (tau_knn=0.50, tau_lo=0.50)
        _run_enc_variant(
            enc_tag=enc_tag, model_name=model_name, variant_tag="def", tau_knn=0.50,
            ds_map=fr_ds_map, emb_map=emb_map, blocks=fr_blocks,
        )

        # Protocol B: Leak-Free Dev-5 Calibrated tau_knn*
        tau_sweep = []
        for tk in TAU_KNN_GRID:
            dev_sc = []
            for bid in dev_bids:
                lbl0 = _load_or_solve_2dse_enc(enc_tag, bid, fr_ds_map[bid], emb_map[bid], float(tk))
                au = full_partition_audit(fr_ds_map[bid].labels, lbl0)
                dev_sc.append(score_dev_metrics({"ami": au["ami"]*100, "nmi": au["nmi"]*100, "ari": au["ari"]*100}, "ami_nmi_ari"))
            tau_sweep.append((round(float(np.mean(dev_sc)), 4), float(tk)))
        tau_sweep.sort(key=lambda x: (-x[0], x[1]))
        tau_star = tau_sweep[0][1]
        print(f"[Dev-5 Calibrated tau_knn* | {enc_tag}] best={tau_star:.2f} (score={tau_sweep[0][0]:.2f}) | sweep={tau_sweep}")

        _run_enc_variant(
            enc_tag=enc_tag, model_name=model_name, variant_tag="cal", tau_knn=tau_star,
            ds_map=fr_ds_map, emb_map=emb_map, blocks=fr_blocks,
            extra_base_meta={"dev5_tau_knn_sweep": tau_sweep, "tau_knn_star": tau_star},
        )
"""
        )
    )

    # Cell 7: Consolidate Reports & Print Tables
    cells.append(
        _code_cell(
            """all_runs: List[Dict[str, Any]] = []
for p in sorted(DRIVE_RUNS_DIR.glob("*.json")):
    try:
        all_runs.append(json.loads(p.read_text(encoding="utf-8")))
    except Exception as exc:
        print(f"[WARN] Failed reading {p.name}: {exc}")

md_lines = [
    "# FRAG-SED P0 / P1 GPU Experiments Summary Report",
    "",
    "| Group | Experiment (`exp_id`) | Dataset | Dev-5 AMI/ARI | Full AMI/NMI/ARI | Held-Out AMI/NMI/ARI | Weighted Full AMI | Calls | Tokens | Wall(s) |",
    "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
]

summary_records = []
for r in all_runs:
    md_dev = r.get("mean_dev", {})
    mf = r.get("mean_full", {})
    mho = r.get("mean_held_out", {})
    wf = r.get("weighted_full", {}).get("micro_weighted", {})
    md_lines.append(
        f"| {r.get('group', '')} | `{r['exp_id']}` | {r['dataset']} | "
        f"{md_dev.get('ami', 0.0):.2f}/{md_dev.get('ari', 0.0):.2f} | "
        f"{mf.get('ami', 0.0):.2f}/{mf.get('nmi', 0.0):.2f}/{mf.get('ari', 0.0):.2f} | "
        f"{mho.get('ami', 0.0):.2f}/{mho.get('nmi', 0.0):.2f}/{mho.get('ari', 0.0):.2f} | "
        f"{wf.get('ami', 0.0):.2f} | {r.get('total_calls', 0):,} | {r.get('total_tokens', 0):,} | {r.get('elapsed_wall_sec', 0.0):.1f} |"
    )
    summary_records.append({k: v for k, v in r.items() if k != "per_block"})

report_md = "\\n".join(md_lines) + "\\n"
(DRIVE_OUT_DIR / "P0_P1_GPU_REPORT.md").write_text(report_md, encoding="utf-8")
(DRIVE_OUT_DIR / "p0_p1_gpu_summary.json").write_text(
    json.dumps({"runs": summary_records}, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(f"Saved consolidated summary & report under {DRIVE_OUT_DIR} ({len(all_runs)} runs)\\n")
print(report_md)
"""
        )
    )

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Generated Colab notebook: {OUT_NB} ({OUT_NB.stat().st_size / 1024:.1f} KB, {len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
