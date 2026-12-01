"""Generate a self-contained Google Colab notebook for threshold calibration & optimal hyperparameter search.

Reuses existing Drive checkpoints (`runs/`) and pair caches (`pair_cache_*.jsonl`) under
`/content/drive/MyDrive/FRAG_SED_Qwen3Reranker/ablations/`.
"""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
OUT_NB = ROOT / "notebooks" / "FRAG_SED_Qwen3_Reranker_0p6B_Calibration_Opt_Colab.ipynb"

EMBED_FILES = [
    "frag_sed/summary.py",
    "frag_sed/llm_client.py",
    "frag_sed/algorithm.py",
    "frag_sed/reranker.py",
    "frag_sed/__init__.py",
    "scripts/run_ablation_reranker.py",
    "scripts/run_calibration_opt_reranker.py",
]


def _encode_file(rel_path: str) -> str:
    raw = (ROOT / rel_path).read_bytes()
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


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

    # Cell 0: Title & Protocol Overview
    cells.append(
        _md_cell(
            """# FRAG-SED × `Qwen/Qwen3-Reranker-0.6B` Threshold Calibration & Optimal Hyperparameter Search

Follow-up experiment reusing the cached pair probabilities (`pair_cache_*.jsonl`) and Round-1 JSON checkpoints in `/content/drive/MyDrive/FRAG_SED_Qwen3Reranker/ablations/` (estimated runtime on T4: **~8–12 minutes**).

### Experiment Stages (Leak-Free Dev-10 Selection Protocol)
1. **Stage 1 (`E1` & `E2`) — Full Threshold Inflection Curves (`0.01..0.80`)**:
   - `E1`: Default summary (`2 Medoids + 5 IDF KW`) low-threshold sweep `thr ∈ {0.01, 0.03, 0.05, 0.10, 0.15}` (merged with Round-1 `{0.20..0.80}`).
   - `E2`: Medoids-Only summary (`2 Medoids, w/o KW`) full sweep `thr ∈ {0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.70}` (merged with `A8_wo_keywords` at `0.50`).
   - **Leak-Free Selection**: Picks the best `(summary, match_threshold)` **strictly on Dev blocks `M_01..M_05` (Pooled-10 Dev)** — zero peeking at Held-Out `M_06+` (Pooled-27).
2. **Stage 2 (`E2b` & `E3`) — Pure Medoids-Only Medoid-Count Check + One-Factor Synergy Refinement**:
   - Dedicated Pure Medoids-Only (`max_keywords=0`) sweep across `max_medoids ∈ {1, 2*, 3, 4}` at its Dev-10 optimal threshold.
   - Sweeps `m_split ∈ {4, 8, 16, 32}`, `delta ∈ {0.06, 0.12, 0.18, 0.24}`, `tau_lo ∈ {0.40, 0.45, 0.50, 0.55}`, `k ∈ {2, 4, 6}`, and `max_medoids ∈ {1, 2, 3, 4}` around the Dev-10 overall winner and picks each factor's Dev-10 optimum.
3. **Stage 3 (`E4` & `E5`) — Optimal Combined Config Verification**:
   - Evaluates `E5_optimal_combined` on Held-Out-27 & Full-37, re-verifies component ablations (`w/o Split`, `w/o Merge`, `w/o Cannot-Link`) under calibrated probabilities, checks bounded budgets (`B=5k, 10k, 20k`), and runs zero-token Cross-Day Longitudinal Linking (`M_06+`).

### Outputs on Google Drive
- `/content/drive/MyDrive/FRAG_SED_Qwen3Reranker/ablations/calibration_optimal_summary.md`
- `/content/drive/MyDrive/FRAG_SED_Qwen3Reranker/ablations/calibration_optimal_summary.csv`
- `/content/drive/MyDrive/FRAG_SED_Qwen3Reranker/ablations/calibration_optimal_meta.json`
- `/content/drive/MyDrive/FRAG_SED_Qwen3Reranker/ablations/E5_optimal_cross_day_results.json`
"""
        )
    )

    # Cell 1: GPU, Drive Mount & Config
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
DRIVE_OUT_DIR = Path("/content/drive/MyDrive/FRAG_SED_Qwen3Reranker/ablations")
DRIVE_RUNS_DIR = DRIVE_OUT_DIR / "runs"
DRIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_RUNS_DIR.mkdir(parents=True, exist_ok=True)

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

n_existing = len(list(DRIVE_RUNS_DIR.glob("*.json")))
print(f"DRIVE_OUT_DIR = {DRIVE_OUT_DIR} | Existing Round-1 JSON checkpoints: {n_existing}")
"""
        )
    )

    # Cell 2: Repo Sync, Step-0 Cache & Self-Contained Module Fallback
    cells.append(
        _code_cell(
            f"""import base64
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
    [
        sys.executable, "-m", "pip", "install", "-q", "-U",
        "transformers>=4.51.0", "accelerate", "scipy", "scikit-learn", "pandas", "numpy",
    ],
    check=True,
)

_EMBEDDED_MODULES = {bundle_json_str}

if not (REPO_DIR / "scripts" / "run_calibration_opt_reranker.py").exists():
    print("[Colab Self-Contained Sync] Materializing verified calibration & ablation modules...")
    for rel_path, b64_blob in _EMBEDDED_MODULES.items():
        dst = REPO_DIR / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(zlib.decompress(base64.b64decode(b64_blob)))
    for mod_name in list(sys.modules):
        if mod_name == "frag_sed" or mod_name.startswith("frag_sed."):
            del sys.modules[mod_name]
else:
    print("[Repo Up-To-Date] Using calibration modules directly from /content/FRAG-SED.")

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

print("Ready: Step-0 embeddings =", len(list((CACHE_DIR / "embeddings").glob("*.npy"))))
"""
        )
    )

    # Cell 3: Load Reranker, Preload 37 Blocks & Restore Drive Pair Cache
    cells.append(
        _code_cell(
            """import importlib.util
import shutil
import sys
import time
from pathlib import Path

from frag_sed.reranker import PairScoreCache, Qwen3RerankerScorer

_cal_spec = importlib.util.spec_from_file_location(
    "run_calibration_opt_reranker_mod", str(REPO_DIR / "scripts" / "run_calibration_opt_reranker.py")
)
_cal = importlib.util.module_from_spec(_cal_spec)
sys.modules[_cal_spec.name] = _cal
_cal_spec.loader.exec_module(_cal)

DATASET_BLOCKS = _cal.DATASET_BLOCKS
prepare_dataset_context = _cal.prepare_dataset_context
run_calibration_pipeline = _cal.run_calibration_pipeline

print(f"Loading {MODEL_ID} on device={DEVICE}...")
t0 = time.perf_counter()
SCORER = Qwen3RerankerScorer(model_id=MODEL_ID, device=DEVICE)
print(f"Loaded {MODEL_ID} in {time.perf_counter() - t0:.2f}s | dtype={SCORER.dtype}")

print("Preloading 37 streaming blocks & cached Step-0 2D-SE partitions...")
t_ctx = time.perf_counter()
PRELOADED_CTX = {
    dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname])
    for dname in DATASETS
}
print(f"Preloaded all 37 blocks in {time.perf_counter() - t_ctx:.2f}s")

LOCAL_CACHE_DIR = Path("/content/qwen3_reranker_pair_cache")
LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
PAIR_CACHES = {}
for dname in DATASETS:
    fname = f"pair_cache_{dname.lower()}.jsonl"
    drive_cf = DRIVE_OUT_DIR / fname
    local_cf = LOCAL_CACHE_DIR / fname
    if drive_cf.exists():
        shutil.copy2(drive_cf, local_cf)
    PAIR_CACHES[dname] = PairScoreCache(local_cf)
    print(f"Restored PairScoreCache [{dname}]: {len(PAIR_CACHES[dname]):,} entries from Drive")


def sync_pair_cache_to_drive(dataset_name: str) -> None:
    fname = f"pair_cache_{dataset_name.lower()}.jsonl"
    local_cf = LOCAL_CACHE_DIR / fname
    drive_cf = DRIVE_OUT_DIR / fname
    if local_cf.exists():
        shutil.copy2(local_cf, drive_cf)
"""
        )
    )

    # Cell 4: Run Full 3-Stage Calibration & Optimal Synergy Pipeline
    cells.append(
        _code_cell(
            """t_all = time.perf_counter()
md_path, csv_path, OPT_PARAMS = run_calibration_pipeline(
    preloaded_ctx=PRELOADED_CTX,
    datasets=DATASETS,
    scorer=SCORER,
    pair_caches=PAIR_CACHES,
    runs_dir=DRIVE_RUNS_DIR,
    out_dir=DRIVE_OUT_DIR,
    model_id=MODEL_ID,
    batch_size=BATCH_SIZE,
    max_length=MAX_LENGTH,
    force_rerun=FORCE_RERUN,
    sync_cb=sync_pair_cache_to_drive,
)
for dname in DATASETS:
    sync_pair_cache_to_drive(dname)
    print(f"Synced final pair cache [{dname}]: {len(PAIR_CACHES[dname]):,} unique pairs")

print(f"\\nCompleted Stages 1-3 in {time.perf_counter() - t_all:.1f}s")
print(f"Dev-10 Selected Optimal Params: {OPT_PARAMS}")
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
