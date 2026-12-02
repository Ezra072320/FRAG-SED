"""Generate a self-contained Google Colab notebook for FRAG-SED x Laya calibration & optimal search.

Reuses precomputed Step-0 caches (`/content/drive/MyDrive/FRAG_SED_Laya/frag_sed_cache.tar.gz`)
and saves incremental checkpoints, pair caches, and reports under
`/content/drive/MyDrive/FRAG_SED_Laya/calibration_opt/`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import zlib
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
OUT_NB = ROOT / "notebooks" / "FRAG_SED_Laya_Multilingual_Calibration_Opt_Colab.ipynb"

EMBED_FILES = [
    "frag_sed/summary.py",
    "frag_sed/llm_client.py",
    "frag_sed/algorithm.py",
    "frag_sed/reranker.py",
    "frag_sed/laya_client.py",
    "frag_sed/__init__.py",
    "scripts/run_ablation_reranker.py",
    "scripts/run_calibration_opt_reranker.py",
    "scripts/run_calibration_opt_laya.py",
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

    # Cell 0: Title, Diagnosis & 4-Stage Leak-Free Protocol Overview
    cells.append(
        _md_cell(
            """# FRAG-SED × `convaiinnovations/laya-multilingual` Hyperparameter Calibration & Optimal Search

Self-contained Google Colab suite (estimated T4 runtime: **~10–18 minutes**) designed to diagnose and systematically optimize **`convaiinnovations/laya-multilingual`** (mmBERT-base, 322M) for `FRAG-SED` across **`Event2018`** (16 blocks) and **`Event2012`** (21 blocks).

### Why the Default Baseline (`choice`, `thr=0.50`) Underperformed
1. **Upward Probability Shift**: Unlike `Qwen3-Reranker-0.6B` (whose negative pairs sit at `1e-4..4e-3`), Laya's `choice` / `noul` probabilities are shifted upward (`p50=0.55..0.59`, `p75=0.68..0.75`), causing massive Step-2 over-merging at `thr=0.50` (e.g., `372` merge ops on `Event2018`, collapsing AMI/ARI to `49.72 / 23.57`).
2. **Split/Merge Threshold Asymmetry**: Simply raising a single unified `match_threshold` to `0.85..0.90` suppresses Step-2 false merges but simultaneously causes Step-1 over-splitting (`p < thr`) and hard `cannot_link` errors.
3. **Formulation, State & Head-Token Noise**: Prior runs only tried `2M+5KW` raw prompt headers (`Anchor Fragment (size=..., keywords: ...): ...`) and never tested `max_keywords=0`, cleaned fragment states, `noul_plain` (without custom A/B labels), `choice3` (3-way with broad-topic sink), `score` (3-level ordinal rubric), `concise` instructions (fitting `head_max_len=256`), higher `tau_lo`, or `split_threshold` hysteresis.

### 4-Stage Leak-Free Protocol (`M_01..M_05` Dev-10 Selection -> `M_06+` Held-Out Evaluation)
- **Stage 0 (`runs/dev_stage0/`)**: Screens **10 diverse formulations** (`{noul, noul_plain, choice, choice3, score}` × `{event, concise}` × `{raw, clean, plain_text}` × `{0KW, 5KW}`) across their threshold grids strictly on **Dev-10** (`M_01..M_05`).
- **Stage 1 (Full-37)**: Runs anchors (`L0_step0_2dse`, `L1_base_choice_t0p50`, `L1_base_noul_t0p50`) + full threshold curves for the **Top-2 diverse Dev-10 formulations**.
- **Stage 2 (Full-37)**: One-factor synergy refinement around the Dev-10 Stage-1 anchor across `max_medoids`, `max_keywords`, `tau_lo`, `m_split`, `delta`, `k`, `use_rotation`, and split/merge hysteresis (`split_threshold` + `w/o Split`).
- **Stage 3 (Full-37 + Cross-Day)**: Evaluates `L5_optimal_unified` and `L5_optimal_hysteresis`, picks the Dev-10 winner, runs component ablations & bounded budgets (`B=5k, 10k, 20k`), executes zero-token Cross-Day Linking (`M_06+`), and compiles a **Global Top-10 Full-37 Leaderboard**.

### Google Drive Outputs (`/content/drive/MyDrive/FRAG_SED_Laya/calibration_opt/`)
- `laya_calibration_optimal_summary.md`
- `laya_calibration_optimal_summary.csv`
- `laya_calibration_optimal_meta.json`
- `L5_optimal_cross_day_results.json`
- `pair_cache_laya_{event2018,event2012}.jsonl` & `runs/`
"""
        )
    )

    # Cell 1: GPU, Drive Mount & Configuration
    cells.append(
        _code_cell(
            """import os
import subprocess
from pathlib import Path

print("=== Checking GPU ===")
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
DRIVE_OUT_DIR = Path("/content/drive/MyDrive/FRAG_SED_Laya/calibration_opt")
DRIVE_RUNS_DIR = DRIVE_OUT_DIR / "runs"
DRIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_RUNS_DIR.mkdir(parents=True, exist_ok=True)
(DRIVE_RUNS_DIR / "dev_stage0").mkdir(parents=True, exist_ok=True)

for fname in ("Event2012.npy", "Event2018.npy"):
    fpath = DRIVE_DATASET_DIR / fname
    assert fpath.exists(), f"Missing dataset file on Drive: {fpath}"
    print(f"Verified dataset: {fpath} ({fpath.stat().st_size / 1e6:.2f} MB)")

assert DRIVE_CACHE_TAR.exists(), f"Missing Step-0 cache archive on Drive: {DRIVE_CACHE_TAR}"
print(f"Verified Step-0 cache tar: {DRIVE_CACHE_TAR} ({DRIVE_CACHE_TAR.stat().st_size / 1e6:.2f} MB)")

os.environ["FRAG_SED_DATASET_DIR"] = str(DRIVE_DATASET_DIR)
os.environ["USE_TF"] = "0"

DATASETS = ["Event2018", "Event2012"]
MODEL_ID = "convaiinnovations/laya-multilingual"
VEGAML = False
BATCH_SIZE = 32
FORCE_RERUN = False

n_dev = len(list((DRIVE_RUNS_DIR / "dev_stage0").glob("*.json")))
n_full = len(list(DRIVE_RUNS_DIR.glob("*.json")))
print(f"DRIVE_OUT_DIR = {DRIVE_OUT_DIR} | Existing checkpoints: dev_stage0={n_dev}, full={n_full}")
"""
        )
    )

    # Cell 2: Repo Sync, Step-0 Cache & SHA-256 Verified Self-Contained Sync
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

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-U", "laya", "scipy", "scikit-learn", "pandas", "numpy"],
    check=True,
)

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
    print("[SHA-256 Self-Contained Sync] Materialized/updated:", updated_files)
    for mod_name in list(sys.modules):
        if mod_name == "frag_sed" or mod_name.startswith("frag_sed."):
            del sys.modules[mod_name]
else:
    print("[Repo Up-To-Date] All embedded Laya calibration modules match SHA-256.")

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import laya
print("Installed laya version:", getattr(laya, "__version__", "unknown"))
print("Ready: Step-0 embeddings =", len(list((CACHE_DIR / "embeddings").glob("*.npy"))))
"""
        )
    )

    # Cell 3: Load Laya, Run EN/FR Sanity Matrix, Preload 37 Blocks & Restore Pair Cache
    cells.append(
        _code_cell(
            """import importlib.util
import shutil
import sys
import time
from pathlib import Path

from frag_sed.laya_client import LayaScorer
from frag_sed.reranker import PairScoreCache

_lcal_spec = importlib.util.spec_from_file_location(
    "run_calibration_opt_laya_mod", str(REPO_DIR / "scripts" / "run_calibration_opt_laya.py")
)
_lcal = importlib.util.module_from_spec(_lcal_spec)
sys.modules[_lcal_spec.name] = _lcal
_lcal_spec.loader.exec_module(_lcal)

DATASET_BLOCKS = _lcal.DATASET_BLOCKS
prepare_dataset_context = _lcal.prepare_dataset_context
run_laya_calibration_pipeline = _lcal.run_laya_calibration_pipeline

print(f"Loading {MODEL_ID} on device={DEVICE} (vegaml={VEGAML})...")
t0 = time.perf_counter()
SCORER = LayaScorer(model_id=MODEL_ID, device=DEVICE, vegaml=VEGAML)
print(f"Loaded {MODEL_ID} in {time.perf_counter() - t0:.2f}s | cfg={getattr(SCORER.agent, 'cfg', {})}")

SANITY_PAIRS = [
    (
        "Anchor Fragment (size=12, keywords: chelsea, arsenal, premier, league, derby): "
        "- Chelsea beat Arsenal 2-1 in Premier League London derby at Stamford Bridge",
        "Candidate [1] (size=8, keywords: chelsea, arsenal, win, stamford, bridge): "
        "- Stamford Bridge erupts as Chelsea clinch 2-1 victory over Arsenal with late winner",
    ),
    (
        "Anchor Fragment (size=12, keywords: chelsea, arsenal, premier, league, derby): "
        "- Chelsea beat Arsenal 2-1 in Premier League London derby at Stamford Bridge",
        "Candidate [1] (size=8, keywords: manchester, united, champions, league, manager): "
        "- Manchester United sack manager after Champions League exit",
    ),
    (
        "Anchor Fragment (size=10, keywords: seisme, nice, matin, victimes, magnitude): "
        "- Seisme de magnitude 5.2 ressenti pres de Nice ce matin sans faire de victimes",
        "Candidate [1] (size=6, keywords: nice, seisme, secousse, alpes, terre): "
        "- Tremblement de terre a Nice : secousse de 5,2 enregistree dans les Alpes-Maritimes",
    ),
    (
        "Anchor Fragment (size=10, keywords: seisme, nice, matin, victimes, magnitude): "
        "- Seisme de magnitude 5.2 ressenti pres de Nice ce matin sans faire de victimes",
        "Candidate [1] (size=9, keywords: psg, lyon, ligue, match, parc): "
        "- Le PSG s'impose 3-0 face a Lyon en Ligue 1 au Parc des Princes",
    ),
]

print("\\n=== EN/FR Sanity Check Matrix (mode x prompt/state style) ===")
print(f"{'Mode':11s} | {'Prompt':7s} | {'State':10s} | {'EN same/diff (margin)':22s} | {'FR same/diff (margin)':22s} | {'Trunc':5s} | {'ms':6s}")
print("-" * 100)
for qmode in ("noul", "noul_plain", "choice", "choice3", "score"):
    for pstyle, sstyle in (("event", "raw"), ("event", "clean"), ("concise", "clean"), ("concise", "plain_text")):
        ts = time.perf_counter()
        det = SCORER.score_pairs_detailed(
            SANITY_PAIRS,
            question_mode=qmode,
            prompt_style=pstyle,
            state_style=sstyle,
            use_rotation=(qmode != "score"),
            batch_size=BATCH_SIZE,
        )
        dt_ms = (time.perf_counter() - ts) * 1000.0
        en_s, en_d = det[0][0], det[1][0]
        fr_s, fr_d = det[2][0], det[3][0]
        trunc_any = any(x[2] for x in det)
        print(
            f"{qmode:11s} | {pstyle:7s} | {sstyle:10s} | "
            f"{en_s:.3f}/{en_d:.3f} ({en_s - en_d:+.3f})   | "
            f"{fr_s:.3f}/{fr_d:.3f} ({fr_s - fr_d:+.3f})   | "
            f"{str(trunc_any):5s} | {dt_ms:6.1f}"
        )

print("\\nPreloading 37 streaming blocks & cached Step-0 2D-SE partitions...")
t_ctx = time.perf_counter()
PRELOADED_CTX = {
    dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname])
    for dname in DATASETS
}
print(f"Preloaded all 37 blocks in {time.perf_counter() - t_ctx:.2f}s")

LOCAL_CACHE_DIR = Path("/content/laya_pair_cache")
LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
PAIR_CACHES = {}
for dname in DATASETS:
    fname = f"pair_cache_laya_{dname.lower()}.jsonl"
    drive_cf = DRIVE_OUT_DIR / fname
    local_cf = LOCAL_CACHE_DIR / fname
    if drive_cf.exists():
        shutil.copy2(drive_cf, local_cf)
    PAIR_CACHES[dname] = PairScoreCache(local_cf)
    print(f"Restored PairScoreCache [{dname}]: {len(PAIR_CACHES[dname]):,} entries from Drive")


def sync_pair_cache_to_drive(dataset_name: str) -> None:
    fname = f"pair_cache_laya_{dataset_name.lower()}.jsonl"
    local_cf = LOCAL_CACHE_DIR / fname
    drive_cf = DRIVE_OUT_DIR / fname
    if local_cf.exists():
        shutil.copy2(local_cf, drive_cf)
"""
        )
    )

    # Cell 4: Run Full 4-Stage Laya Calibration & Optimal Search Pipeline
    cells.append(
        _code_cell(
            """import json

t_all = time.perf_counter()
md_path, csv_path, META_OUT = run_laya_calibration_pipeline(
    preloaded_ctx=PRELOADED_CTX,
    datasets=DATASETS,
    scorer=SCORER,
    pair_caches=PAIR_CACHES,
    runs_dir=DRIVE_RUNS_DIR,
    out_dir=DRIVE_OUT_DIR,
    model_id=MODEL_ID,
    batch_size=BATCH_SIZE,
    force_rerun=FORCE_RERUN,
    sync_cb=sync_pair_cache_to_drive,
)
for dname in DATASETS:
    sync_pair_cache_to_drive(dname)
    print(f"Synced final pair cache [{dname}]: {len(PAIR_CACHES[dname]):,} unique pairs")

print(f"\\nCompleted Stages 0-3 in {time.perf_counter() - t_all:.1f}s")

print("\\n=== Baseline Anchor Verification (L1_base_choice_t0p50 vs Archived Laya Choice Baseline) ===")
archived_ref = {
    "Event2018": {"ami": 49.72, "nmi": 50.90, "ari": 23.57},
    "Event2012": {"ami": 82.99, "nmi": 84.38, "ari": 66.69},
}
for dname in DATASETS:
    base_p = DRIVE_RUNS_DIR / f"L1_base_choice_t0p50_{dname.lower()}.json"
    if base_p.exists():
        mf = json.loads(base_p.read_text(encoding="utf-8"))["mean_full"]
        ref = archived_ref.get(dname, {})
        print(
            f"  {dname:9s} | Repro AMI/NMI/ARI={mf['ami']:.2f}/{mf['nmi']:.2f}/{mf['ari']:.2f} "
            f"| Archived={ref.get('ami')}/{ref.get('nmi')}/{ref.get('ari')}"
        )

print("\\nDev-10 Selected Meta:")
print(json.dumps(META_OUT, indent=2, ensure_ascii=False))
print(f"Saved Markdown report: {md_path}")
print(f"Saved CSV report     : {csv_path}")
"""
        )
    )

    # Cell 5: Display Full Report
    cells.append(
        _code_cell(
            """print(md_path.read_text(encoding="utf-8"))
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
