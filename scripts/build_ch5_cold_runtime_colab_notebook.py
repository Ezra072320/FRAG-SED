"""Generate a self-contained Google Colab notebook for Chapter 5 GPU cold-cache runtime benchmarking.

Reuses `/content/drive/MyDrive/FRAG_SED_Laya/frag_sed_cache.tar.gz` (for canonical
Step-0 partitions on verifier runs) and benchmarks genuine zero-cache-hit runtime across
all 37 blocks for:
  1. Step-0 (`embed + graph + 2D-SE`, T4 GPU + CPU)
  2. `convaiinnovations/laya-multilingual` (`L5_optimal_hysteresis`, 322M)
  3. `Qwen/Qwen3-Reranker-0.6B` (`E5_optimal_combined`, 0.6B)
  4. `jaredpalmer/kev-9b` (`K3_laya_opt_hysteresis`, 9B)
  5. `Cloudflare/clef-flash` (`C3_laya_opt_hysteresis`, 9B)

Each model executes inside an isolated Python subprocess so dependencies (`laya` vs
`transformers>=5.17,<6`) never clash and GPU VRAM is completely released between models.
"""

from __future__ import annotations

import base64
import hashlib
import json
import zlib
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
OUT_NB = ROOT / "notebooks" / "FRAG_SED_Ch5_Cold_Runtime_Colab.ipynb"

EMBED_FILES = [
    "frag_sed/__init__.py",
    "frag_sed/algorithm.py",
    "frag_sed/anonymizer.py",
    "frag_sed/base_partitioners.py",
    "frag_sed/baselines.py",
    "frag_sed/clef_client.py",
    "frag_sed/credentials.py",
    "frag_sed/cross_day.py",
    "frag_sed/data.py",
    "frag_sed/embeddings.py",
    "frag_sed/graph.py",
    "frag_sed/kev_client.py",
    "frag_sed/laya_client.py",
    "frag_sed/ledger.py",
    "frag_sed/llm_client.py",
    "frag_sed/metrics.py",
    "frag_sed/pairwise_baseline.py",
    "frag_sed/partition_cache.py",
    "frag_sed/reranker.py",
    "frag_sed/structural_entropy.py",
    "frag_sed/summary.py",
    "scripts/run_ablation_reranker.py",
    "scripts/run_ch5_cold_runtime_gpu.py",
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

    cells.append(
        _md_cell(
            """# FRAG-SED Chapter 5 GPU Cold-Cache Full-37 Runtime Benchmark (Colab T4 / L4 / A100)

Self-contained benchmark measuring **genuine zero-cache-hit (`pair_cache=None`, `pair_cache_hits=0`) Full-37 inference runtime** across `Event2018` (`M_01..M_16`) and `Event2012` (`M_01..M_21`) under each model's optimal configuration:

1. **Step-0 (`--model step0`)**: Fresh HuggingFace embeddings (`max_length=256, batch_size=64`) + kNN/Attr Graph + 2D-SE (`load`, `embed`, `graph+2D-SE`, `total`).
2. **`convaiinnovations/laya-multilingual` (`L5_optimal_hysteresis`)**: 322M FP32 System-1 (`score/event/clean, med=1, kw=0, thr=0.70, st=0.35, ms=32, d=0.18, tau=0.70, k=2`).
3. **`Qwen/Qwen3-Reranker-0.6B` (`E5_optimal_combined`)**: 0.6B FP16 Cross-Encoder (`med=2, kw=0, thr=0.05, k=4, ms=8, d=0.12, tau=0.50`).
4. **`jaredpalmer/kev-9b` (`K3_laya_opt_hysteresis`)**: 9B System-1 (`auto` BF16 / T4 4-bit NF4).
5. **`Cloudflare/clef-flash` (`C3_laya_opt_hysteresis`)**: 9B System-1 (`auto` BF16 / T4 4-bit NF4).

All checkpoints and the final `ch5_gpu_cold_runtime_summary.json` / `ch5_gpu_cold_runtime_bundle.tar.gz` are saved under `/content/drive/MyDrive/FRAG_SED_Ch5_Supplements/`.
"""
        )
    )

    # Cell 1: GPU Check, Drive Mount & Config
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
VRAM_GB = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if HAS_CUDA else 0.0
GPU_NAME = torch.cuda.get_device_name(0) if HAS_CUDA else "cpu"
NEED_4BIT = bool(HAS_CUDA and VRAM_GB < 22.0)
print(f"PyTorch={torch.__version__}, CUDA={HAS_CUDA}, GPU={GPU_NAME}, VRAM={VRAM_GB:.2f} GB, NEED_4BIT={NEED_4BIT}")

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

DRIVE_DATASET_DIR = Path("/content/drive/MyDrive/dataset/Others")
DRIVE_CACHE_TAR = Path("/content/drive/MyDrive/FRAG_SED_Laya/frag_sed_cache.tar.gz")
DRIVE_OUT_DIR = Path("/content/drive/MyDrive/FRAG_SED_Ch5_Supplements")
DRIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)

for fname in ("Event2012.npy", "Event2018.npy"):
    fpath = DRIVE_DATASET_DIR / fname
    assert fpath.exists(), f"Missing dataset file on Drive: {fpath}"
    print(f"Verified dataset: {fpath} ({fpath.stat().st_size / 1e6:.2f} MB)")

assert DRIVE_CACHE_TAR.exists(), f"Missing Step-0 cache archive on Drive: {DRIVE_CACHE_TAR}"
print(f"Verified Step-0 cache tar: {DRIVE_CACHE_TAR} ({DRIVE_CACHE_TAR.stat().st_size / 1e6:.2f} MB)")

os.environ["FRAG_SED_DATASET_DIR"] = str(DRIVE_DATASET_DIR)
os.environ["USE_TF"] = "0"
FORCE_RERUN = False

existing = sorted(p.name for p in DRIVE_OUT_DIR.glob("Ch5_cold_*.json"))
print(f"DRIVE_OUT_DIR = {DRIVE_OUT_DIR} | Existing checkpoints ({len(existing)}): {existing}")
"""
        )
    )

    # Cell 2: Repo Sync, Cache Extraction & SHA-256 Self-Contained Bundle Sync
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

_EMBEDDED_MODULES = {bundle_json_str}

updated_files = []
for rel_path, meta in _EMBEDDED_MODULES.items():
    dst = REPO_DIR / rel_path
    cur_sha = hashlib.sha256(dst.read_bytes()).hexdigest() if dst.exists() else None
    if cur_sha != meta["sha256"]:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(zlib.decompress(base64.b64decode(meta["b64"])))
        updated_files.append(rel_path)

print(f"Repo ready at {{REPO_DIR}} | updated={{len(updated_files)}} | cached embeddings={{len(list((CACHE_DIR / 'embeddings').glob('*.npy')))}}")


def run_cold_step(model_key: str) -> None:
    cmd = [
        sys.executable,
        "-u",
        str(REPO_DIR / "scripts" / "run_ch5_cold_runtime_gpu.py"),
        "--model",
        model_key,
        "--out-dir",
        str(DRIVE_OUT_DIR),
    ]
    if FORCE_RERUN and model_key != "summarize":
        cmd.append("--force-rerun")
    env = dict(os.environ)
    env["FRAG_SED_DATASET_DIR"] = str(DRIVE_DATASET_DIR)
    env["USE_TF"] = "0"
    print(">>> Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(REPO_DIR), env=env, check=True)
"""
        )
    )

    # Cell 3: Phase 1 (Laya env) -> Step-0 Cold GPU & Laya L5_optimal_hysteresis Cold
    cells.append(
        _code_cell(
            """print("=== Phase 1: Installing Laya + running Step-0 Cold and Laya Cold ===")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-U", "laya", "scipy", "scikit-learn", "pandas", "numpy"],
    check=True,
)
run_cold_step("step0")
run_cold_step("laya")
"""
        )
    )

    # Cell 4: Phase 2 Upgrade HF Stack for Qwen3 / Qwen3.5 + Kev-9B
    cells.append(
        _code_cell(
            """print("=== Phase 2: Upgrading HuggingFace + PEFT + Kev dependencies ===")
pkgs = [
    "transformers>=5.17,<6",
    "peft>=0.21",
    "accelerate>=1.15.0",
    "huggingface_hub>=0.30",
    "safetensors",
    "pillow",
    "pydantic>=2.9",
    "scipy",
    "scikit-learn",
]
if NEED_4BIT:
    pkgs.append("bitsandbytes>=0.45")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/jaredpalmer/kev.git"],
    check=True,
)
print("Phase 2 dependencies installed cleanly.")
"""
        )
    )

    # Cell 5: Qwen3-Reranker-0.6B (E5) Cold
    cells.append(
        _code_cell(
            """print("=== Running Qwen3-Reranker-0.6B (E5_optimal_combined) Cold Full-37 ===")
run_cold_step("reranker")
"""
        )
    )

    # Cell 6: jaredpalmer/kev-9b (K3) Cold
    cells.append(
        _code_cell(
            """print("=== Running jaredpalmer/kev-9b (K3_laya_opt_hysteresis) Cold Full-37 ===")
run_cold_step("kev")
"""
        )
    )

    # Cell 7: Cloudflare/clef-flash (C3) Cold
    cells.append(
        _code_cell(
            """print("=== Running Cloudflare/clef-flash (C3_laya_opt_hysteresis) Cold Full-37 ===")
run_cold_step("clef")
"""
        )
    )

    # Cell 8: Summarize & Bundle Archive
    cells.append(
        _code_cell(
            """import tarfile

run_cold_step("summarize")

md_path = DRIVE_OUT_DIR / "ch5_gpu_cold_runtime_summary.md"
print("\\n" + md_path.read_text(encoding="utf-8"))

bundle_path = DRIVE_OUT_DIR / "ch5_gpu_cold_runtime_bundle.tar.gz"
with tarfile.open(bundle_path, "w:gz") as tf:
    for p in sorted(DRIVE_OUT_DIR.glob("*")):
        if p.is_file() and p.suffix in (".json", ".md"):
            tf.add(p, arcname=p.name)

print(f"Saved Drive bundle -> {bundle_path} ({bundle_path.stat().st_size / 1e3:.1f} KB)")
print("Next step: Download `ch5_gpu_cold_runtime_bundle.tar.gz` (or the JSON files) into `docs/results/ch5_supplements/gpu_cold/` locally.")
"""
        )
    )

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    nb = build_notebook()
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated Colab notebook -> {OUT_NB} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
