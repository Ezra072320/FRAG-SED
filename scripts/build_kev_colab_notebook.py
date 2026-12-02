"""Generate a self-contained Google Colab notebook for FRAG-SED x `jaredpalmer/kev-9b`.

Reuses:
  - Precomputed Step-0 caches (`/content/drive/MyDrive/FRAG_SED_Laya/frag_sed_cache.tar.gz`)
  - Laya's calibrated optimal configurations (`score / event / clean`, `med=1, kw=0`,
    `thr=0.70`, `tau_lo=0.70`, `k=2`, and `w/o Split`, `ms=32,d=0.18`, `st=0.35`)
Saves incremental checkpoints, precision/temperature-scoped pair caches, NPZ labels,
cross-day audit JSON, and reports under `/content/drive/MyDrive/FRAG_SED_Kev/laya_config_runs/`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import zlib
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
OUT_NB = ROOT / "notebooks" / "FRAG_SED_Kev_9B_Colab.ipynb"

EMBED_FILES = [
    "frag_sed/summary.py",
    "frag_sed/llm_client.py",
    "frag_sed/algorithm.py",
    "frag_sed/reranker.py",
    "frag_sed/laya_client.py",
    "frag_sed/kev_client.py",
    "frag_sed/clef_client.py",
    "frag_sed/__init__.py",
    "scripts/run_ablation_reranker.py",
    "scripts/run_calibration_opt_reranker.py",
    "scripts/run_kev_laya_config.py",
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

    # Cell 0: Title, Inherited Laya Config & Auto VRAM Rule
    cells.append(
        _md_cell(
            """# FRAG-SED × `jaredpalmer/kev-9b` (Reusing Laya Optimal Configuration)

Self-contained Google Colab experiment replacing the System-1 decision model with **`jaredpalmer/kev-9b`** (`Qwen/Qwen3.5-9B-Base` + rank-16 LoRA + `PointerHead`, built-in calibrated temperature `T = 2.19`, prefill-only single forward pass, `completion_tokens = 0`) across **`Event2018`** (16 blocks) and **`Event2012`** (21 blocks).

### Shared Parameters Inherited Directly from Laya Optimal Results (Zero Re-Ablation)
- **Formulation & Summary**: `question_mode = "score"` (`event` instructions, `clean` state headers, `use_rotation = False`), `max_medoids = 1`, `max_keywords = 0`
- **Threshold & Merge Gates**: `match_threshold = 0.70`, `tau_lo = 0.70`, `k = 2`
- **Evaluated Runs (Full-37 + Cross-Day `M_06+`)**:
  1. `K0_step0_2dse`: Step 0 only (`2D-SE`, `B = 0`)
  2. `K1_laya_opt_wo_split`: Laya Global #1 (`enable_split = False`)
  3. `K2_laya_opt_unified`: Laya Dev-10 Unified (`enable_split = True, m_split = 32, delta = 0.18`)
  4. `K3_laya_opt_hysteresis`: Laya Hysteresis (`enable_split = True, m_split = 32, delta = 0.18, split_threshold = 0.35`)

### Auto-Adaptive GPU Precision (`quantization="auto"`)
- **CUDA VRAM ≥ 22.0 GB (L4 24GB / A100 40GB+)**: Official merged BF16 via `kev.checkpoint.Checkpoint.load(..., dtype=torch.bfloat16, merge=True, attn="sdpa", cuda_graphs=False, fused=False)` (~18.5 GB resident).
- **CUDA VRAM < 22.0 GB (Free T4 15GB)**: Streaming 4-bit NF4 `Qwen/Qwen3.5-9B-Base` (`bitsandbytes` double-quant, `low_cpu_mem_usage=True`) + unmerged `jaredpalmer/kev-9b` LoRA adapter + fp32 `PointerHead` (`T = 2.19`).
- All probabilities cached in precision/temperature-scoped `PairScoreCache` so BF16 and 4-bit runs never mix.

### Google Drive Outputs (`/content/drive/MyDrive/FRAG_SED_Kev/laya_config_runs/`)
- `kev_9b_laya_config_summary.md` & `kev_9b_laya_config_summary.csv` & `kev_9b_laya_config_meta.json`
- `K_optimal_cross_day_results.json`
- `pair_cache_kev_{event2018,event2012}.jsonl` & `runs/`
"""
        )
    )

    # Cell 1: GPU Check, Drive Mount & Config (No transformers/peft imports before Cell 2 upgrades!)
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
HAS_CUDA = torch.cuda.is_available()
DEVICE = "cuda" if HAS_CUDA else "cpu"
VRAM_GB = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if HAS_CUDA else 0.0
GPU_NAME = torch.cuda.get_device_name(0) if HAS_CUDA else "cpu"

MODEL_ID = "jaredpalmer/kev-9b"
QUANTIZATION = "auto"   # "auto" | "bf16" | "4bit" | "fp32"
TEMPERATURE = None      # None = use kev-9b head.pt calibrated temperature (~2.19)
BATCH_SIZE = None       # None = auto (4 for 4bit T4, 8 for L4 BF16, 16 for A100 BF16)
FORCE_RERUN = False
DATASETS = ["Event2018", "Event2012"]

NEED_4BIT = (QUANTIZATION == "4bit") or (QUANTIZATION == "auto" and HAS_CUDA and VRAM_GB < 22.0)
print(
    f"PyTorch={torch.__version__}, CUDA={HAS_CUDA}, GPU={GPU_NAME}, "
    f"VRAM={VRAM_GB:.2f} GB, NEED_4BIT={NEED_4BIT}"
)

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

DRIVE_DATASET_DIR = Path("/content/drive/MyDrive/dataset/Others")
DRIVE_CACHE_TAR = Path("/content/drive/MyDrive/FRAG_SED_Laya/frag_sed_cache.tar.gz")
DRIVE_OUT_DIR = Path("/content/drive/MyDrive/FRAG_SED_Kev/laya_config_runs")
DRIVE_RUNS_DIR = DRIVE_OUT_DIR / "runs"
DRIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_RUNS_DIR.mkdir(parents=True, exist_ok=True)

for fname in ("Event2012.npy", "Event2018.npy"):
    fpath = DRIVE_DATASET_DIR / fname
    assert fpath.exists(), f"Missing dataset file on Drive: {fpath}"
    print(f"Verified dataset: {fpath} ({fpath.stat().st_size / 1e6:.2f} MB)")

assert DRIVE_CACHE_TAR.exists(), f"Missing Step-0 cache archive on Drive: {DRIVE_CACHE_TAR}"
print(f"Verified Step-0 cache tar: {DRIVE_CACHE_TAR} ({DRIVE_CACHE_TAR.stat().st_size / 1e6:.2f} MB)")

os.environ["FRAG_SED_DATASET_DIR"] = str(DRIVE_DATASET_DIR)
os.environ["USE_TF"] = "0"

n_done = len(list(DRIVE_RUNS_DIR.glob("*.json")))
print(f"DRIVE_OUT_DIR = {DRIVE_OUT_DIR} | Existing checkpoints: {n_done}")
"""
        )
    )

    # Cell 2: Repo Sync, Step-0 Cache, Safe Dependency Install (--no-deps kev) & SHA-256 Sync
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
    "transformers>=5.17,<6",
    "peft>=0.21",
    "accelerate>=1.15.0",
    "huggingface_hub>=0.30",
    "safetensors",
    "pydantic>=2.9",
    "scipy",
    "scikit-learn",
]
if NEED_4BIT:
    pkgs.append("bitsandbytes>=0.45")

print("Installing HF/PEFT dependencies (keeping Colab PyTorch & NumPy intact):", pkgs)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)
print("Installing jaredpalmer/kev with --no-deps...")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/jaredpalmer/kev.git"],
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
    print("[Repo Up-To-Date] All embedded Kev modules match SHA-256.")

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import transformers
import peft
import kev.api
import kev.checkpoint
import kev.model

print(
    f"Installed versions: torch={{torch.__version__}}, transformers={{transformers.__version__}}, "
    f"peft={{peft.__version__}}, kev imported OK"
)
print("Ready: Step-0 embeddings =", len(list((CACHE_DIR / "embeddings").glob("*.npy"))))
"""
        )
    )

    # Cell 3: Load Kev-9B (Auto BF16/4-bit), Run EN/FR & Batch Parity Sanity Check, Preload 37 Blocks & Cache
    cells.append(
        _code_cell(
            """import importlib.util
import shutil
import sys
import time
from pathlib import Path

import torch
from frag_sed.kev_client import KevScorer
from frag_sed.reranker import PairScoreCache

_kcfg_spec = importlib.util.spec_from_file_location(
    "run_kev_laya_config_mod", str(REPO_DIR / "scripts" / "run_kev_laya_config.py")
)
_kcfg = importlib.util.module_from_spec(_kcfg_spec)
sys.modules[_kcfg_spec.name] = _kcfg
_kcfg_spec.loader.exec_module(_kcfg)

DATASET_BLOCKS = _kcfg.DATASET_BLOCKS
prepare_dataset_context = _kcfg.prepare_dataset_context
run_kev_laya_pipeline = _kcfg.run_kev_laya_pipeline

print(f"Loading {MODEL_ID} (quantization={QUANTIZATION}, temperature={TEMPERATURE})...")
t0 = time.perf_counter()
SCORER = KevScorer(
    model_id=MODEL_ID,
    device=DEVICE,
    quantization=QUANTIZATION,
    temperature=TEMPERATURE,
)
alloc_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
res_gb = torch.cuda.memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
print(
    f"Loaded {MODEL_ID} in {time.perf_counter() - t0:.2f}s | gpu={SCORER.gpu_name} ({SCORER.vram_gb:.2f} GB) | "
    f"precision={SCORER.precision_tag} | T={SCORER.effective_temperature:.4f} | "
    f"default_batch={SCORER.default_batch_size} | alloc={alloc_gb:.2f} GB, reserved={res_gb:.2f} GB"
)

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

print("\\n=== EN/FR Sanity Check (Laya Optimal Formulation: score / event / clean) ===")
t_s1 = time.perf_counter()
det_single = SCORER.score_pairs_detailed(
    SANITY_PAIRS,
    question_mode="score",
    prompt_style="event",
    state_style="clean",
    use_rotation=False,
    batch_size=1,
)
dt_s1 = (time.perf_counter() - t_s1) * 1000.0

t_sb = time.perf_counter()
det_batch = SCORER.score_pairs_detailed(
    SANITY_PAIRS,
    question_mode="score",
    prompt_style="event",
    state_style="clean",
    use_rotation=False,
    batch_size=4,
)
dt_sb = (time.perf_counter() - t_sb) * 1000.0

max_dp = max(abs(a[0] - b[0]) for a, b in zip(det_single, det_batch))
en_s, en_d = det_batch[0][0], det_batch[1][0]
fr_s, fr_d = det_batch[2][0], det_batch[3][0]
print(
    f"EN same/diff = {en_s:.4f} / {en_d:.4f} (margin={en_s - en_d:+.4f}, >=0.70? {en_s >= 0.70} / {en_d < 0.70})\\n"
    f"FR same/diff = {fr_s:.4f} / {fr_d:.4f} (margin={fr_s - fr_d:+.4f}, >=0.70? {fr_s >= 0.70} / {fr_d < 0.70})\\n"
    f"Tokens={[x[1] for x in det_batch]} | Trunc={[x[2] for x in det_batch]} | "
    f"bs=1 ({dt_s1:.1f} ms) vs bs=4 ({dt_sb:.1f} ms) max|dp|={max_dp:.6f}"
)

print("\\nPreloading 37 streaming blocks & cached Step-0 2D-SE partitions...")
t_ctx = time.perf_counter()
PRELOADED_CTX = {
    dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname])
    for dname in DATASETS
}
print(f"Preloaded all 37 blocks in {time.perf_counter() - t_ctx:.2f}s")

LOCAL_CACHE_DIR = Path("/content/kev_pair_cache")
LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
PAIR_CACHES = {}
for dname in DATASETS:
    fname = f"pair_cache_kev_{dname.lower()}.jsonl"
    drive_cf = DRIVE_OUT_DIR / fname
    local_cf = LOCAL_CACHE_DIR / fname
    if drive_cf.exists():
        shutil.copy2(drive_cf, local_cf)
    PAIR_CACHES[dname] = PairScoreCache(local_cf)
    print(f"Restored PairScoreCache [{dname}]: {len(PAIR_CACHES[dname]):,} entries from Drive")


def sync_pair_cache_to_drive(dataset_name: str) -> None:
    fname = f"pair_cache_kev_{dataset_name.lower()}.jsonl"
    local_cf = LOCAL_CACHE_DIR / fname
    drive_cf = DRIVE_OUT_DIR / fname
    if local_cf.exists():
        shutil.copy2(local_cf, drive_cf)
"""
        )
    )

    # Cell 4: Execute Full-37 Kev-9B Laya-Config Pipeline + Cross-Day Linking
    cells.append(
        _code_cell(
            """import json
import time

t_all = time.perf_counter()
md_path, csv_path, META_OUT = run_kev_laya_pipeline(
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

print(f"\\nCompleted Full-37 Kev-9B (Laya configs) + Cross-Day in {time.perf_counter() - t_all:.1f}s")
print("\\nKev-9B Metadata & Best Result:")
print(json.dumps(META_OUT, indent=2, ensure_ascii=False))
print(f"Saved Markdown report : {md_path}")
print(f"Saved CSV report      : {csv_path}")
print(f"Saved Cross-Day JSON  : {DRIVE_OUT_DIR / 'K_optimal_cross_day_results.json'}")
"""
        )
    )

    # Cell 5: Display Full Markdown Report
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
            "colab": {"provenance": []},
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
