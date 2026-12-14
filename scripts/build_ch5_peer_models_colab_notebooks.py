"""Generate 4 self-contained Google Colab notebooks for Chapter 5 peer-scale verifier baselines.

Outputs 5 separate notebooks under `notebooks/`:
  1. `FRAG_SED_Llama3_1_8B_Colab.ipynb`          -> `/content/drive/MyDrive/FRAG_SED_Ch5_PeerModels/llama31_8b/`
  2. `FRAG_SED_DeepSeek_R1_8B_Colab.ipynb`      -> `/content/drive/MyDrive/FRAG_SED_Ch5_PeerModels/deepseek_r1_8b/`
  3. `FRAG_SED_BGE_Reranker_v2_M3_Colab.ipynb`  -> `/content/drive/MyDrive/FRAG_SED_Ch5_PeerModels/bge_reranker_v2_m3/`
  4. `FRAG_SED_Mxbai_Rerank_Base_v2_Colab.ipynb` -> `/content/drive/MyDrive/FRAG_SED_Ch5_PeerModels/mxbai_rerank_base_v2/`
  5. `FRAG_SED_Qwen3_Reranker_8B_Colab.ipynb`    -> `/content/drive/MyDrive/FRAG_SED_Ch5_PeerModels/qwen3_reranker_8b/`
"""

from __future__ import annotations

import base64
import hashlib
import json
import zlib
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = ROOT / "notebooks"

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
    "frag_sed/local_verifiers.py",
    "frag_sed/metrics.py",
    "frag_sed/pairwise_baseline.py",
    "frag_sed/partition_cache.py",
    "frag_sed/reranker.py",
    "frag_sed/structural_entropy.py",
    "frag_sed/summary.py",
    "scripts/run_ablation_reranker.py",
    "scripts/run_ch5_peer_models_colab.py",
]

NOTEBOOK_SPECS: List[Dict[str, str]] = [
    {
        "model_key": "llama31_8b",
        "filename": "FRAG_SED_Llama3_1_8B_Colab.ipynb",
        "title": "FRAG-SED × Llama-3.1-8B-Instruct (Zero-Cache Peer LLM Benchmark)",
        "kind": "llm",
        "summary_md": (
            "Local HuggingFace `Llama-3.1-8B-Instruct` evaluated under exact `Q5_optimal` settings "
            "(`inclusive_story, med=2, kw=0, k=1, tau_lo=0.50, m_split=8, delta=0.12`, zero cache hits).\n\n"
            "- **Model Resolution**: Uses official `meta-llama/Llama-3.1-8B-Instruct` automatically when `HF_TOKEN` is "
            "set in Colab Secrets and authorized; otherwise falls back seamlessly to the ungated exact-weight mirror "
            "`NousResearch/Meta-Llama-3.1-8B-Instruct`.\n"
            "- **Auto Precision**: Uses `BF16` when GPU VRAM `>= 22.0 GB` (L4/A100), and 4-bit `NF4` double-quantization on T4 (`< 22 GB`).\n"
            "- **Checkpointing**: Per-block atomic JSON + NPZ checkpoints saved continuously to Google Drive."
        ),
    },
    {
        "model_key": "deepseek_r1_8b",
        "filename": "FRAG_SED_DeepSeek_R1_8B_Colab.ipynb",
        "title": "FRAG-SED × Ollama DeepSeek-R1-8B (`think=False`, Zero-Cache Peer LLM Benchmark)",
        "kind": "llm",
        "summary_md": (
            "Local Colab **Ollama** deployment of `deepseek-r1:8b` (`DeepSeek-R1-0528-Qwen3-8B`, GGUF `Q4_K_M`) "
            "evaluated under exact `Q5_optimal` settings (`inclusive_story, med=2, kw=0, k=1, tau_lo=0.50, m_split=8, delta=0.12`, zero cache hits).\n\n"
            "- **Note on Ollama `deepseek-r1:8b`**: Ollama's default `deepseek-r1:8b` tag is `DeepSeek-R1-0528-Qwen3-8B` "
            "(May 2025 update distilled onto Qwen3-8B), whereas the earlier Jan 2025 `DeepSeek-R1-Distill-Llama-8B` is tagged `deepseek-r1:8b-llama-distill-q4_K_M`.\n"
            "- **Thinking Suppression**: Queries native Ollama `POST /api/chat` (`\"think\": false`, without `\"format\": \"json\"` collision) or auto-probes `generate_raw_prefill` (`<｜Assistant｜><think>\\n\\n</think>`) with `temperature=0.0`, `num_predict=128`.\n"
            "- **Checkpointing**: Per-block atomic JSON + NPZ checkpoints saved continuously to Google Drive."
        ),
    },
    {
        "model_key": "bge_reranker_v2_m3",
        "filename": "FRAG_SED_BGE_Reranker_v2_M3_Colab.ipynb",
        "title": "FRAG-SED × BAAI/bge-reranker-v2-m3 (Zero-Cache Cold + Dev-10 Calibration)",
        "kind": "reranker",
        "summary_md": (
            "Local HuggingFace `BAAI/bge-reranker-v2-m3` (`568M` XLM-RoBERTa-Large FP16 cross-encoder with `torch.sigmoid`) "
            "under locked `E5_optimal_combined` structural settings (`med=2, kw=0, k=4, tau_lo=0.50, m_split=8, delta=0.12`).\n\n"
            "- **Stages Executed**:\n"
            "  1. Zero-cache cold Full-37 at standard `match_threshold=0.50` (`pair_cache_hits == 0`)\n"
            "  2. Zero-cache cold Full-37 at inherited E5 `match_threshold=0.05` (`pair_cache_hits == 0`)\n"
            "  3. Leak-free `Dev-10` sweep over `{0.05, 0.15, 0.30, 0.50, 0.70, 0.85}` via `PairScoreCache` (balanced `AMI/NMI/ARI`)\n"
            "  4. Zero-cache cold Full-37 at `Dev-10` optimal threshold (when distinct from `{0.05, 0.50}`)"
        ),
    },
    {
        "model_key": "mxbai_rerank_base_v2",
        "filename": "FRAG_SED_Mxbai_Rerank_Base_v2_Colab.ipynb",
        "title": "FRAG-SED × mixedbread-ai/mxbai-rerank-base-v2 (Zero-Cache Cold + Dev-10 Calibration)",
        "kind": "reranker",
        "summary_md": (
            "Local HuggingFace `mixedbread-ai/mxbai-rerank-base-v2` (`0.5B` Qwen2 FP16 cross-encoder using official binary `\"0\"`/`\"1\"` logit softmax) "
            "under locked `E5_optimal_combined` structural settings (`med=2, kw=0, k=4, tau_lo=0.50, m_split=8, delta=0.12`).\n\n"
            "- **Stages Executed**:\n"
            "  1. Zero-cache cold Full-37 at standard `match_threshold=0.50` (`pair_cache_hits == 0`)\n"
            "  2. Zero-cache cold Full-37 at inherited E5 `match_threshold=0.05` (`pair_cache_hits == 0`)\n"
            "  3. Leak-free `Dev-10` sweep over `{0.05, 0.15, 0.30, 0.50, 0.70, 0.85}` via `PairScoreCache` (balanced `AMI/NMI/ARI`)\n"
            "  4. Zero-cache cold Full-37 at `Dev-10` optimal threshold (when distinct from `{0.05, 0.50}`)"
        ),
    },
    {
        "model_key": "qwen3_reranker_8b",
        "filename": "FRAG_SED_Qwen3_Reranker_8B_Colab.ipynb",
        "title": "FRAG-SED × Qwen/Qwen3-Reranker-8B (Auto BF16/4-bit NF4, Zero-Cache E5 Cold + Dev-10 Calibration)",
        "kind": "reranker",
        "summary_md": (
            "Local HuggingFace `Qwen/Qwen3-Reranker-8B` (`8B` Qwen3 causal cross-encoder, `yes`/`no` 2-way log-softmax) "
            "under locked `E5_optimal_combined` structural settings (`med=2, kw=0, k=4, tau_lo=0.50, m_split=8, delta=0.12`).\n\n"
            "- **Auto Precision**: Uses `BF16` (`batch=8/16`) when GPU VRAM `>= 22.0 GB` (L4/A100), and 4-bit `NF4` double-quantization (`batch=4`) on T4 (`< 22 GB`).\n"
            "- **Stages Executed**:\n"
            "  1. Zero-cache cold Full-37 at inherited `E5` `match_threshold=0.05` (`pair_cache_hits == 0`, populating precision-scoped `PairScoreCache`)\n"
            "  2. Full-37 at standard `match_threshold=0.50` (warm cache reuse)\n"
            "  3. Leak-free `Dev-10` sweep over `{0.05, 0.15, 0.30, 0.50, 0.70, 0.85}` via `PairScoreCache` (balanced `AMI/NMI/ARI`)\n"
            "  4. Full-37 at `Dev-10` optimal threshold (warm cache reuse when distinct from `{0.05, 0.50}`)"
        ),
    },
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


def _cell1_setup(spec: Dict[str, str]) -> str:
    mk = spec["model_key"]
    extra_secret = ""
    if mk == "llama31_8b":
        extra_secret = """
try:
    from google.colab import userdata
    _tok = (userdata.get("HF_TOKEN") or "").strip()
    if _tok:
        os.environ["HF_TOKEN"] = _tok
        print("Loaded HF_TOKEN from Colab Secrets.")
    else:
        print("HF_TOKEN empty in Colab Secrets; will fall back to ungated mirror if needed.")
except Exception:
    print("No HF_TOKEN in Colab Secrets; will use ungated NousResearch mirror if needed.")
"""
    return f"""import os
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
print(f"PyTorch={{torch.__version__}}, CUDA={{HAS_CUDA}}, GPU={{GPU_NAME}}, VRAM={{VRAM_GB:.2f}} GB, NEED_4BIT={{NEED_4BIT}}")

from google.colab import drive
drive.mount("/content/drive", force_remount=False)
{extra_secret}
MODEL_KEY = "{mk}"
RESOLVED_MODEL_ID = None
OLLAMA_HOST = "http://127.0.0.1:11434"
OLLAMA_MODE = "auto"
FORCE_RERUN = False

DRIVE_DATASET_DIR = Path("/content/drive/MyDrive/dataset/Others")
DRIVE_CACHE_TAR = Path("/content/drive/MyDrive/FRAG_SED_Laya/frag_sed_cache.tar.gz")
DRIVE_OUT_DIR = Path(f"/content/drive/MyDrive/FRAG_SED_Ch5_PeerModels/{{MODEL_KEY}}")
DRIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)

for fname in ("Event2012.npy", "Event2018.npy"):
    fpath = DRIVE_DATASET_DIR / fname
    assert fpath.exists(), f"Missing dataset file on Drive: {{fpath}}"
    print(f"Verified dataset: {{fpath}} ({{fpath.stat().st_size / 1e6:.2f}} MB)")

assert DRIVE_CACHE_TAR.exists(), f"Missing Step-0 cache archive on Drive: {{DRIVE_CACHE_TAR}}"
print(f"Verified Step-0 cache tar: {{DRIVE_CACHE_TAR}} ({{DRIVE_CACHE_TAR.stat().st_size / 1e6:.2f}} MB)")

os.environ["FRAG_SED_DATASET_DIR"] = str(DRIVE_DATASET_DIR)
os.environ["USE_TF"] = "0"

existing = sorted(p.name for p in DRIVE_OUT_DIR.glob("Ch5_peer_*.json"))
ckpts = sorted(p.name for p in DRIVE_OUT_DIR.glob("ckpt_*.json"))
print(f"DRIVE_OUT_DIR = {{DRIVE_OUT_DIR}} | Final JSONs={{len(existing)}} | Active ckpts={{len(ckpts)}}")
"""


def _cell2_sync_and_deps(spec: Dict[str, str], bundle_json_str: str) -> str:
    mk = spec["model_key"]
    common_sync = f"""import base64
import hashlib
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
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

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

print(f"Repo ready at {{REPO_DIR}} | updated={{len(updated_files)}} | cached embeddings={{len(list((CACHE_DIR / 'embeddings').glob('*.npy')))}}")
"""

    if mk == "llama31_8b":
        deps = """
pkgs = [
    "transformers>=4.46",
    "accelerate>=0.34",
    "huggingface_hub>=0.25",
    "safetensors",
    "scipy",
    "scikit-learn",
]
if NEED_4BIT:
    pkgs.append("bitsandbytes>=0.45")
print("Installing HuggingFace dependencies:", pkgs)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)

from frag_sed.local_verifiers import resolve_llama31_model_id
RESOLVED_MODEL_ID, _source = resolve_llama31_model_id()
print(f"Resolved Llama-3.1 model: {RESOLVED_MODEL_ID} (source={_source})")
"""
    elif mk == "deepseek_r1_8b":
        deps = """
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "scipy", "scikit-learn"], check=True)
print("Installing zstd + pciutils + Ollama...")
subprocess.run(["apt-get", "update", "-qq"], check=True)
subprocess.run(["apt-get", "install", "-y", "-qq", "zstd", "pciutils"], check=True)
subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)


def ensure_ollama_running() -> None:
    try:
        urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=2).read()
        return
    except Exception:
        pass
    env = dict(os.environ)
    env["OLLAMA_HOST"] = "127.0.0.1:11434"
    log_f = open("/content/ollama.log", "a", encoding="utf-8")
    subprocess.Popen(["ollama", "serve"], stdout=log_f, stderr=log_f, env=env)
    for _ in range(30):
        try:
            urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=2).read()
            print("Ollama server is listening at", OLLAMA_HOST)
            return
        except Exception:
            time.sleep(2)
    raise RuntimeError("Ollama server failed to start; inspect /content/ollama.log")


ensure_ollama_running()
subprocess.run(["ollama", "--version"], check=False)
RESOLVED_MODEL_ID = "deepseek-r1:8b"
print(f"Pulling Ollama model {RESOLVED_MODEL_ID}...")
subprocess.run(["ollama", "pull", RESOLVED_MODEL_ID], check=True)
subprocess.run(["ollama", "show", RESOLVED_MODEL_ID], check=False)
"""
    elif mk == "qwen3_reranker_8b":
        deps = """
pkgs = [
    "transformers>=4.51.0",
    "accelerate>=0.34",
    "huggingface_hub>=0.25",
    "safetensors",
    "scipy",
    "scikit-learn",
]
if NEED_4BIT:
    pkgs.append("bitsandbytes>=0.45")
print("Installing Qwen3-Reranker-8B dependencies:", pkgs)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)
"""
    else:
        deps = """
pkgs = [
    "transformers>=4.46",
    "accelerate>=0.34",
    "huggingface_hub>=0.25",
    "safetensors",
    "sentencepiece",
    "scipy",
    "scikit-learn",
]
print("Installing Cross-Encoder dependencies:", pkgs)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)
"""
    return common_sync + deps


def _cell3_sanity(spec: Dict[str, str]) -> str:
    mk = spec["model_key"]
    pre_check = "ensure_ollama_running()\n" if mk == "deepseek_r1_8b" else ""
    mode_save = (
        '\nOLLAMA_MODE = sanity_out.get("selected_mode", OLLAMA_MODE)\nprint("Selected OLLAMA_MODE =", OLLAMA_MODE)\n'
        if mk == "deepseek_r1_8b"
        else ""
    )
    post_check = 'subprocess.run(["ollama", "ps"], check=False)\n' if mk == "deepseek_r1_8b" else ""
    return f"""import gc
import subprocess
import torch
from scripts.run_ch5_peer_models_colab import run_sanity_check

{pre_check}print(f"=== Running 4-pair EN/FR Sanity Check ({mk}) ===")
sanity_out = run_sanity_check(
    MODEL_KEY,
    model_id=RESOLVED_MODEL_ID,
    quantization="auto",
    ollama_host=OLLAMA_HOST,
    ollama_mode=OLLAMA_MODE,
)
{mode_save}print("Sanity summary:", sanity_out)
{post_check}gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
"""


def _cell4_run_experiment(spec: Dict[str, str]) -> str:
    mk = spec["model_key"]
    ollama_guard = "ensure_ollama_running()\n" if mk == "deepseek_r1_8b" else ""
    return f"""import os
import subprocess
import sys

{ollama_guard}cmd = [
    sys.executable,
    "-u",
    str(REPO_DIR / "scripts" / "run_ch5_peer_models_colab.py"),
    "--model",
    MODEL_KEY,
    "--out-dir",
    str(DRIVE_OUT_DIR),
]
if RESOLVED_MODEL_ID:
    cmd.extend(["--model-id", str(RESOLVED_MODEL_ID)])
if MODEL_KEY == "deepseek_r1_8b":
    cmd.extend(["--ollama-host", OLLAMA_HOST, "--ollama-mode", str(OLLAMA_MODE)])
elif MODEL_KEY == "qwen3_reranker_8b":
    cmd.extend(["--quantization", "auto"])
if FORCE_RERUN:
    cmd.append("--force-rerun")

env = dict(os.environ)
env["FRAG_SED_DATASET_DIR"] = str(DRIVE_DATASET_DIR)
env["USE_TF"] = "0"

print(">>> Executing Full-37 experiment:", " ".join(cmd), flush=True)
subprocess.run(cmd, cwd=str(REPO_DIR), env=env, check=True)
"""


def _cell5_summary_and_bundle(spec: Dict[str, str]) -> str:
    return """import tarfile

summary_md = DRIVE_OUT_DIR / f"Ch5_peer_{MODEL_KEY}_summary.md"
assert summary_md.exists(), f"Missing summary report: {summary_md}"
print("\\n" + summary_md.read_text(encoding="utf-8"))

bundle_path = DRIVE_OUT_DIR / f"Ch5_peer_{MODEL_KEY}_bundle.tar.gz"
with tarfile.open(bundle_path, "w:gz") as tf:
    for p in sorted(DRIVE_OUT_DIR.glob("*")):
        if p.is_file() and p.suffix in (".json", ".md") and not p.name.startswith("ckpt_"):
            tf.add(p, arcname=p.name)

print(f"Saved Drive bundle -> {bundle_path} ({bundle_path.stat().st_size / 1e3:.1f} KB)")
print("All artifacts preserved under Google Drive directory:", DRIVE_OUT_DIR)
"""


def build_single_notebook(spec: Dict[str, str], bundle_json_str: str) -> Dict[str, Any]:
    """Build one complete Colab notebook dictionary for the requested peer model."""
    cells: List[Dict[str, Any]] = [
        _md_cell(
            f"# {spec['title']}\n\n{spec['summary_md']}\n\n"
            f"- **Drive Output Folder**: `/content/drive/MyDrive/FRAG_SED_Ch5_PeerModels/{spec['model_key']}/`\n"
        ),
        _code_cell(_cell1_setup(spec)),
        _code_cell(_cell2_sync_and_deps(spec, bundle_json_str)),
        _code_cell(_cell3_sanity(spec)),
        _code_cell(_cell4_run_experiment(spec)),
        _code_cell(_cell5_summary_and_bundle(spec)),
    ]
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
    embedded_bundle = {rel: _encode_file(rel) for rel in EMBED_FILES}
    bundle_json_str = json.dumps(embedded_bundle, indent=2)
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    for spec in NOTEBOOK_SPECS:
        nb = build_single_notebook(spec, bundle_json_str)
        out_path = NOTEBOOKS_DIR / spec["filename"]
        out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Generated Colab notebook -> {out_path} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
