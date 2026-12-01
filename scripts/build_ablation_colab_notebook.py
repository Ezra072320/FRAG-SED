"""Generate a self-contained, resumable Google Colab notebook for FRAG-SED x Qwen3-Reranker-0.6B ablations.

Embeds exact copies of the updated local ablation modules as a fallback patch inside
Cell 2 so the notebook executes identically on Colab whether or not local repository
commits have already been pushed to GitHub.
"""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
OUT_NB = ROOT / "notebooks" / "FRAG_SED_Qwen3_Reranker_0p6B_Ablation_Colab.ipynb"

EMBED_FILES = [
    "frag_sed/summary.py",
    "frag_sed/llm_client.py",
    "frag_sed/algorithm.py",
    "frag_sed/reranker.py",
    "frag_sed/__init__.py",
    "scripts/run_ablation_reranker.py",
]


def _encode_file(rel_path: str) -> str:
    raw = (ROOT / rel_path).read_bytes()
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def _md_cell(text: str) -> Dict[str, Any]:
    lines = text.splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def _code_cell(code: str) -> Dict[str, Any]:
    lines = code.splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_notebook() -> Dict[str, Any]:
    embedded_bundle = {rel: _encode_file(rel) for rel in EMBED_FILES}
    bundle_json_str = json.dumps(embedded_bundle, indent=2)

    cells: List[Dict[str, Any]] = []

    # Cell 0: Title & Overview
    cells.append(
        _md_cell(
            """# FRAG-SED × `Qwen/Qwen3-Reranker-0.6B` Full-Dataset Ablation Suite (Google Colab)

Runs the complete, publication-ready ablation study for **FRAG-SED** backed by **`Qwen/Qwen3-Reranker-0.6B`** (`yes/no` logit probabilities, `output_tokens = 0`) across **all 37 streaming blocks** (`Event2018` `M_01..M_16` + `Event2012` `M_01..M_21`).

### Ablation Matrix Overview
- **Anchor Runs**: `A0_step0_2dse` (Step 0 2D-SE, $B=0$) and `A1_full_default` (Full FRAG-SED: `unbounded, k=4, tau_lo=0.50, m_split=8, delta=0.12, thr=0.50`) — warms the pair cache and verifies consistency with the baseline.
- **Group A (`A_component`) — Core Architecture, Scheduling, Summary & Prompt Ablations**:
  `w/o Step 1 Split`, `w/o Step 2 Merge`, `w/o Cannot-Link`, `Order: Cosine-Only / Sum-Cosine (w/o Size Leverage) / Random`, `Summary: w/o Keywords / w/o Medoids / 1-Medoid / 3-Medoids / Raw-TF (w/o Cluster-IDF)`, `Prompt: Minimal Generic Instruction`.
- **Group B (`B_hyperparams`) — Gating, Packing & Threshold Sweeps**:
  `m_split ∈ {2, 4, 8*, 16, 32}`, `delta ∈ {0.00, 0.06, 0.12*, 0.18, 0.24}`, `tau_lo ∈ {0.35, 0.40, 0.45, 0.50*, 0.55, 0.60}`, `k ∈ {1, 2, 4*, 6}`, `match_threshold ∈ {0.20, 0.30, 0.40, 0.50*, 0.60, 0.70, 0.80}`.
- **Group C (`C_budget`) — Budget Scaling, Split:Merge Ratio & Bounded Ordering**:
  `total_budget ∈ {0*, 2k, 5k, 10k, 20k, 50k, None*}`; `split_ratio ∈ {0.0, 0.1, 0.2*, 0.3, 0.5, 0.8}` at `B=10k` and `B=20k`; `Utility vs Cosine vs Sum-Cosine vs Random` under `B=10k` and `B=20k`.
- **Group D (`D_audit`) — Memorization-Free & Longitudinal Audits**:
  Query-scoped anonymization (`pseudonym` & `blind` with full masking coverage stats) + zero-token Cross-Day Longitudinal Linking (`frag_sed/cross_day.py`: `Step0_2DSE` vs `FRAG-SED`).

### Key Engineering Features
- **Threshold-Independent Pair-Level Cache**: Caches `(model_id, instruction, max_length, anchor_txt, cand_txt) -> (prob, tokens, truncated)` on local SSD + synced to Google Drive after every experiment, preserving **100% exact additive input-token accounting** while accelerating sweeps dramatically.
- **Incremental Checkpoint & Resume**: Every `(exp_id, dataset)` JSON saves immediately to `/content/drive/MyDrive/FRAG_SED_Qwen3Reranker/ablations/runs/`. If Colab disconnects, simply re-run — finished experiments are automatically skipped.
- **Self-Contained Compatibility**: Automatically works even if local ablation updates have not yet been pushed to GitHub.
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

# === Verified Google Drive Paths (identical to baseline notebook) ===
DRIVE_DATASET_DIR = Path("/content/drive/MyDrive/dataset/Others")
DRIVE_CACHE_TAR = Path("/content/drive/MyDrive/FRAG_SED_Laya/frag_sed_cache.tar.gz")
DRIVE_OUT_DIR = Path("/content/drive/MyDrive/FRAG_SED_Qwen3Reranker/ablations")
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

# === Experiment Suite Toggles ===
DATASETS = ["Event2018", "Event2012"]
MODEL_ID = "Qwen/Qwen3-Reranker-0.6B"
BATCH_SIZE = 16
MAX_LENGTH = 2048
FORCE_RERUN = False  # Set True only if you want to overwrite existing JSON checkpoints on Drive

RUN_GROUP_A = True   # Core Architecture, Ordering, Summary & Prompt Ablations
RUN_GROUP_B = True   # m_split, delta, tau_lo, k, match_threshold Sweeps
RUN_GROUP_C = True   # Budget Curve, split_ratio & Bounded Priority Ordering
RUN_GROUP_D = True   # Anonymization Audit (pseudonym/blind) + Cross-Day Linking

print("DRIVE_OUT_DIR =", DRIVE_OUT_DIR)
print(f"Enabled groups: A={RUN_GROUP_A}, B={RUN_GROUP_B}, C={RUN_GROUP_C}, D={RUN_GROUP_D} | FORCE_RERUN={FORCE_RERUN}")
"""
        )
    )

    # Cell 2: Clone/Sync Repo, Extract Step-0 Cache, Ensure Ablation Modules
    cells.append(
        _code_cell(
            f"""import base64
import inspect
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

n_emb = len(list((CACHE_DIR / "embeddings").glob("*.npy")))
n_part = len(list((CACHE_DIR / "partitions").glob("*.npz")))
print(f"Step-0 cache ready: {{n_emb}} embeddings, {{n_part}} 2D-SE partitions")

subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q", "-U",
        "transformers>=4.51.0", "accelerate", "scipy", "scikit-learn", "pandas", "numpy",
    ],
    check=True,
)

# Self-contained fallback: if remote GitHub repo has not pushed the latest ablation modules yet,
# materialize the exact verified module files into /content/FRAG-SED automatically.
_EMBEDDED_MODULES = {bundle_json_str}

_need_patch = not (REPO_DIR / "frag_sed" / "reranker.py").exists() or not (REPO_DIR / "scripts" / "run_ablation_reranker.py").exists()
if not _need_patch:
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))
    from frag_sed.algorithm import run_frag_sed as _probe_fn
    _need_patch = "use_cannot_link" not in inspect.signature(_probe_fn).parameters

if _need_patch:
    print("[Colab Self-Contained Sync] Applying embedded ablation modules to /content/FRAG-SED...")
    for rel_path, b64_blob in _EMBEDDED_MODULES.items():
        dst = REPO_DIR / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(zlib.decompress(base64.b64decode(b64_blob)))
    # Clear any stale cached modules before re-importing
    for mod_name in list(sys.modules):
        if mod_name == "frag_sed" or mod_name.startswith("frag_sed.") or mod_name.startswith("scripts.run_ablation"):
            del sys.modules[mod_name]
else:
    print("[Repo Up-To-Date] Using ablation modules directly from cloned FRAG-SED repository.")

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import transformers
commit_sha = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "--short", "HEAD"], text=True).strip()
print("transformers version:", transformers.__version__, "| FRAG-SED base commit:", commit_sha)

from frag_sed.algorithm import run_frag_sed
assert "use_cannot_link" in inspect.signature(run_frag_sed).parameters
assert "merge_order" in inspect.signature(run_frag_sed).parameters
print("Verified ablation-enabled FRAG-SED imports successfully!")
"""
        )
    )

    # Cell 3: Load Qwen3-Reranker-0.6B, Preload 37 Blocks & Restore Pair Cache
    cells.append(
        _code_cell(
            """import importlib.util
import shutil
import sys
import time
from pathlib import Path

from frag_sed.reranker import EVENT_INSTRUCT, PairScoreCache, Qwen3RerankerScorer

_abl_spec = importlib.util.spec_from_file_location(
    "run_ablation_reranker_mod", str(REPO_DIR / "scripts" / "run_ablation_reranker.py")
)
_abl = importlib.util.module_from_spec(_abl_spec)
sys.modules[_abl_spec.name] = _abl
_abl_spec.loader.exec_module(_abl)

ALL_GROUPS = _abl.ALL_GROUPS
DATASET_BLOCKS = _abl.DATASET_BLOCKS
build_ablation_specs = _abl.build_ablation_specs
generate_ablation_reports = _abl.generate_ablation_reports
load_all_completed_runs = _abl.load_all_completed_runs
pool_two_datasets = _abl.pool_two_datasets
prepare_dataset_context = _abl.prepare_dataset_context
run_cross_day_audit = _abl.run_cross_day_audit
run_single_ablation = _abl.run_single_ablation

print(f"Loading {MODEL_ID} on device={DEVICE}...")
t0 = time.perf_counter()
SCORER = Qwen3RerankerScorer(model_id=MODEL_ID, device=DEVICE)
n_params_m = sum(p.numel() for p in SCORER.model.parameters()) / 1e6
print(f"Loaded {MODEL_ID} in {time.perf_counter() - t0:.2f}s | params={n_params_m:.1f}M | dtype={SCORER.dtype}")

# Quick EN/FR sanity check
SANITY_CASES = [
    (
        "EN same",
        "Chelsea beat Arsenal 2-1 in Premier League London derby at Stamford Bridge; keywords: chelsea, arsenal, premier, league, derby",
        "Stamford Bridge erupts as Chelsea clinch 2-1 victory over Arsenal with late winner; keywords: chelsea, arsenal, win, stamford, bridge",
    ),
    (
        "EN diff",
        "Chelsea beat Arsenal 2-1 in Premier League London derby at Stamford Bridge; keywords: chelsea, arsenal, premier, league, derby",
        "Manchester United sack manager after Champions League exit; keywords: manchester, united, champions, league, manager",
    ),
    (
        "FR same",
        "Séisme de magnitude 5.2 ressenti près de Nice ce matin sans faire de victimes; keywords: séisme, nice, matin, victimes, magnitude",
        "Tremblement de terre à Nice : secousse de 5,2 enregistrée dans les Alpes-Maritimes; keywords: nice, séisme, secousse, alpes, terre",
    ),
    (
        "FR diff",
        "Séisme de magnitude 5.2 ressenti près de Nice ce matin sans faire de victimes; keywords: séisme, nice, matin, victimes, magnitude",
        "Le PSG s'impose 3-0 face à Lyon en Ligue 1 au Parc des Princes; keywords: psg, lyon, ligue, match, parc",
    ),
]
ts = time.perf_counter()
s_det = SCORER.score_pairs_detailed([(a, c) for _, a, c in SANITY_CASES], instruction=EVENT_INSTRUCT)
s_map = {lbl: round(p, 4) for (lbl, _, _), (p, _, _) in zip(SANITY_CASES, s_det)}
print(f"Sanity Check: probs={s_map} | tokens={sum(t for _, t, _ in s_det)} | {(time.perf_counter() - ts) * 1000:.1f}ms")

# Preload all dataset blocks & cached Step-0 2D-SE partitions once in RAM
print("\\nPreloading datasets & Step-0 2D-SE partitions...")
t_ctx = time.perf_counter()
PRELOADED_CTX = {
    dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname])
    for dname in DATASETS
}
print(f"Preloaded {sum(len(DATASET_BLOCKS[d]) for d in DATASETS)} blocks in {time.perf_counter() - t_ctx:.2f}s")

# Fast local SSD pair cache mirrored to/from Google Drive after each experiment
LOCAL_CACHE_DIR = Path("/content/qwen3_reranker_pair_cache")
LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
PAIR_CACHES = {}
for dname in DATASETS:
    fname = f"pair_cache_{dname.lower()}.jsonl"
    drive_cf = DRIVE_OUT_DIR / fname
    local_cf = LOCAL_CACHE_DIR / fname
    if drive_cf.exists() and not local_cf.exists():
        shutil.copy2(drive_cf, local_cf)
    PAIR_CACHES[dname] = PairScoreCache(local_cf)
    print(f"Pair cache [{dname}]: {len(PAIR_CACHES[dname]):,} entries loaded")


def sync_pair_cache_to_drive(dataset_name: str) -> None:
    fname = f"pair_cache_{dataset_name.lower()}.jsonl"
    local_cf = LOCAL_CACHE_DIR / fname
    drive_cf = DRIVE_OUT_DIR / fname
    if local_cf.exists():
        shutil.copy2(local_cf, drive_cf)


def execute_specs(spec_list):
    out = {}
    for idx, sp in enumerate(spec_list, start=1):
        print(f"\\n--- ({idx}/{len(spec_list)}) {sp.exp_id}: {sp.label} ---")
        out[sp.exp_id] = {}
        for dname in DATASETS:
            res = run_single_ablation(
                sp,
                dname,
                PRELOADED_CTX[dname],
                DATASET_BLOCKS[dname],
                SCORER,
                PAIR_CACHES[dname],
                DRIVE_RUNS_DIR,
                model_id=MODEL_ID,
                batch_size=BATCH_SIZE,
                max_length=MAX_LENGTH,
                save_labels_npz=(sp.exp_id == "A1_full_default"),
                force_rerun=FORCE_RERUN,
            )
            out[sp.exp_id][dname] = res
            if res.get("pair_cache_misses", 0) > 0:
                sync_pair_cache_to_drive(dname)
    return out


ALL_SPECS = build_ablation_specs(ALL_GROUPS)
print(f"\\nTotal planned experiments: {len(ALL_SPECS)} (+ D2 Cross-Day Linking)")
"""
        )
    )

    # Cell 4: Anchor Runs (A0 + A1) & Baseline Verification
    cells.append(
        _code_cell(
            """anchor_specs = [s for s in ALL_SPECS if s.exp_id in ("A0_step0_2dse", "A1_full_default")]
anchor_res = execute_specs(anchor_specs)

print("\\n=== Baseline Consistency Verification (A1_full_default vs Prior Baseline) ===")
ref_expected = {
    "Event2018": {"ari": 69.86, "nmi": 80.18, "ami": 79.33},
    "Event2012": {"ari": 76.35, "nmi": 88.64, "ami": 87.49},
}
for dname in DATASETS:
    s0 = anchor_res["A0_step0_2dse"][dname]["mean_full"]
    s1 = anchor_res["A1_full_default"][dname]["mean_full"]
    exp = ref_expected.get(dname, {})
    print(
        f"  {dname:9s} | Step0={s0['ari']:.2f}/{s0['nmi']:.2f}/{s0['ami']:.2f} "
        f"-> Full={s1['ari']:.2f}/{s1['nmi']:.2f}/{s1['ami']:.2f} "
        f"(Prior Ref={exp.get('ari')}/{exp.get('nmi')}/{exp.get('ami')})"
    )
"""
        )
    )

    # Cell 5: Group A — Core Architecture, Ordering, Summary & Prompt Ablations
    cells.append(
        _code_cell(
            """if RUN_GROUP_A:
    group_a_specs = [
        s for s in ALL_SPECS
        if s.group == "A_component" and s.exp_id not in ("A0_step0_2dse", "A1_full_default")
    ]
    print(f"=== Running Group A: {len(group_a_specs)} component/summary ablations ===")
    execute_specs(group_a_specs)
    merged_now = load_all_completed_runs(DRIVE_RUNS_DIR)
    generate_ablation_reports(merged_now, DRIVE_OUT_DIR)
    print("Group A completed & intermediate summary updated on Drive.")
else:
    print("RUN_GROUP_A=False; skipped.")
"""
        )
    )

    # Cell 6: Group B — Hyperparameter & Threshold Sweeps
    cells.append(
        _code_cell(
            """if RUN_GROUP_B:
    group_b_specs = [s for s in ALL_SPECS if s.group == "B_hyperparams"]
    print(f"=== Running Group B: {len(group_b_specs)} gating/packing/threshold sweeps ===")
    execute_specs(group_b_specs)
    merged_now = load_all_completed_runs(DRIVE_RUNS_DIR)
    generate_ablation_reports(merged_now, DRIVE_OUT_DIR)
    print("Group B completed & intermediate summary updated on Drive.")
else:
    print("RUN_GROUP_B=False; skipped.")
"""
        )
    )

    # Cell 7: Group C — Budget Scaling, Split:Merge Ratio & Bounded Priority Ordering
    cells.append(
        _code_cell(
            """if RUN_GROUP_C:
    group_c_specs = [s for s in ALL_SPECS if s.group == "C_budget"]
    print(f"=== Running Group C: {len(group_c_specs)} budget/split_ratio/ordering ablations ===")
    execute_specs(group_c_specs)
    merged_now = load_all_completed_runs(DRIVE_RUNS_DIR)
    generate_ablation_reports(merged_now, DRIVE_OUT_DIR)
    print("Group C completed & intermediate summary updated on Drive.")
else:
    print("RUN_GROUP_C=False; skipped.")
"""
        )
    )

    # Cell 8: Group D — Anti-Memorization Anonymization & Zero-Token Cross-Day Linking
    cells.append(
        _code_cell(
            """CROSS_DAY_REPORT = None
if RUN_GROUP_D:
    group_d_specs = [s for s in ALL_SPECS if s.group == "D_audit"]
    print(f"=== Running Group D: {len(group_d_specs)} anonymization audits + Cross-Day linking ===")
    execute_specs(group_d_specs)

    print("\\n--- Running D2 Zero-Token Cross-Day Longitudinal Linking ---")
    CROSS_DAY_REPORT = run_cross_day_audit(PRELOADED_CTX, DRIVE_RUNS_DIR, DRIVE_OUT_DIR)
    for dname, rows in CROSS_DAY_REPORT.items():
        print(f"  Cross-Day [{dname}]:")
        for r in rows:
            print(
                f"    {r['source']:22s} | {r['mode']:15s} (tau={r['tau_proto']:.2f}) | "
                f"G-ARI={r['g_ari']:5.2f} G-AMI={r['g_ami']:5.2f} G-MicB3={r['g_mic_b3']:5.2f} G-MacB3={r['g_mac_b3']:5.2f}"
            )
else:
    cd_path = DRIVE_OUT_DIR / "D2_cross_day_results.json"
    if cd_path.exists():
        import json
        CROSS_DAY_REPORT = json.loads(cd_path.read_text(encoding="utf-8"))
    print("RUN_GROUP_D=False; skipped.")
"""
        )
    )

    # Cell 9: Final Report Generation & Pretty Display
    cells.append(
        _code_cell(
            """import json

cd_path = DRIVE_OUT_DIR / "D2_cross_day_results.json"
cd_rep = CROSS_DAY_REPORT
if cd_rep is None and cd_path.exists():
    cd_rep = json.loads(cd_path.read_text(encoding="utf-8"))

all_done = load_all_completed_runs(DRIVE_RUNS_DIR)
md_path, csv_path = generate_ablation_reports(all_done, DRIVE_OUT_DIR, cross_day_report=cd_rep)

for dname in DATASETS:
    sync_pair_cache_to_drive(dname)
    print(f"Final synced pair cache [{dname}]: {len(PAIR_CACHES[dname]):,} unique pairs")

print(f"\\nCompleted experiments loaded: {len(all_done)}")
print(f"Saved Markdown report : {md_path}")
print(f"Saved CSV table       : {csv_path}")
print("\\n" + "=" * 90 + "\\n")
print(md_path.read_text(encoding="utf-8"))
"""
        )
    )

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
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
