"""Generate a self-contained Google Colab notebook for R2 P0/P1 GPU hardening experiments.

Covers all GPU-efficient P0/P1 completion suites on `Qwen/Qwen3-Reranker-0.6B` & `BAAI/bge-m3`:
  1. GPU Suite 1 (`R2_GPU_PairDSU_E5`): Matched-budget Post-Pair + Cluster DSU
     (`cluster_cannot_link=True` and `False`) at `B=20k -> 10k -> 5k` across Full-37.
  2. GPU Suite 2 (`R2_GPU_CoarseStress_E5`): Contaminated/Coarse Step-0 Stress Test
     (`coarse_kmeans` `k~0.5*sqrt(N)`, `noisy_2dse` `k=25, tau=0.38, alpha=1.50`) comparing
     `step0`, `e5_full`, `e5_wo_split`, `e5_wo_cl`, `e5_hyst (split=0.25)`, `a1_full`, `a1_wo_split`.
  3. GPU Suite 3 (`R2_GPU_Step0Grid_E5`): Full-37 11-point Step-0 graph hyperparameter grid
     (`k_knn in {10,15,25} x tau_knn in {0.40,0.50,0.60}` + `attr_alpha in {0.00, 1.00}`)
     evaluating both `Step-0 Only` and `FRAG-SED x E5`.
  4. GPU Suite 4 (`R2_GPU_BGEM3_Full37_and_Q5Export`):
     - Reuses `Event2018` `BAAI/bge-m3` embeddings from `/content/drive/MyDrive/FRAG_SED_P0_P1_GPU/`
       and extracts `Event2012` `BAAI/bge-m3` across `M_01..M_21`.
     - Completes `Event2012` `bge-m3` `def` (`0.50`) & Dev-5 `cal` (`tau_knn*`) across `Step-0`,
       `Cosine-Best`, and `FRAG-SED x E5` (plus `Event2018` `bge-m3` verification if missing).
     - Exports compact `float16` `bge_m3_ctx_{event2018,event2012}.npz` for local/Colab `Q5` runs
       and optionally runs `R2_bge_m3_{def,cal}_fragsed_q5` if `SILICONFLOW_API_KEY` is configured.
"""

from __future__ import annotations

import base64
import hashlib
import json
import zlib
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
OUT_NB = ROOT / "notebooks" / "FRAG_SED_R2_GPU_Hardening_Colab.ipynb"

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
    "scripts/run_calibration_opt_reranker.py",
    "scripts/run_calibration_opt_qwen3_8b.py",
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

    # Cell 0: Markdown Overview
    cells.append(
        _md_cell(
            """# FRAG-SED R2 GPU Hardening Experiments (Colab T4 / L4 / A100)

Self-contained GPU notebook completing all paper-readiness hardening suites with full checkpoint/resume support under `/content/drive/MyDrive/FRAG_SED_R2_GPU/`:

1. **Suite 1 (`R2_GPU_PairDSU_E5`)**: Matched-budget Post-Pair Evidence + Cluster-Level DSU Merging (`cluster_cannot_link=True` and `False`) across `B=20,000 -> 10,000 -> 5,000` on Full-37 (`Event2018` + `Event2012`). Reuses `P0_4b` pair caches automatically.
2. **Suite 2 (`R2_GPU_CoarseStress_E5`)**: Contaminated / Coarse Step-0 Stress Test (`coarse_kmeans` `k~0.5*sqrt(N)`, `noisy_2dse` `k=25, tau=0.38, alpha=1.50`) comparing `step0`, `e5_full (0.05/0.05)`, `e5_wo_split`, `e5_wo_cl`, `e5_hyst (match=0.05, split=0.25)`, `a1_full (0.50)`, and `a1_wo_split (0.50)` on Full-37.
3. **Suite 3 (`R2_GPU_Step0Grid_E5`)**: 11-point Step-0 Graph Sensitivity Grid (`k_knn in {10,15,25} x tau_knn in {0.40,0.50,0.60}` at `alpha=0.50` + `alpha in {0.00, 1.00}` at `k=15, tau=0.50`), running `Step-0 Only` and `FRAG-SED x E5` on Full-37.
4. **Suite 4 (`R2_GPU_BGEM3_Full37_and_Q5Export`)**:
   - Reuses `Event2018` `BAAI/bge-m3` embeddings from `/content/drive/MyDrive/FRAG_SED_P0_P1_GPU/embeddings_cache/`, extracts `Event2012` `BAAI/bge-m3` (`M_01..M_21`), and completes `Step-0` / `Dev-5 Cosine-Best` / `FRAG-SED x E5` (`def=0.50` & Dev-5 `cal`).
   - Exports `exports/bge_m3_ctx_{event2018,event2012}.npz` (compact `float16` unit embeddings + `def`/`cal` Step-0 partitions) and bundles everything into `/content/drive/MyDrive/FRAG_SED_R2_GPU/r2_gpu_sync_bundle.tar.gz`.
   - If `SILICONFLOW_API_KEY` is present in Colab `userdata` or `os.environ`, also runs `R2_bge_m3_{def,cal}_fragsed_q5` on Full-37 directly inside Colab.
"""
        )
    )

    # Cell 1: GPU Check, Drive Mount & Directory Setup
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
DRIVE_P0P1_DIR = Path("/content/drive/MyDrive/FRAG_SED_P0_P1_GPU")
DRIVE_P0P1_PAIR_CACHE_DIR = DRIVE_P0P1_DIR / "pair_caches"
DRIVE_P0P1_ENC_CACHE_DIR = DRIVE_P0P1_DIR / "embeddings_cache"

DRIVE_OUT_DIR = Path("/content/drive/MyDrive/FRAG_SED_R2_GPU")
DRIVE_RUNS_DIR = DRIVE_OUT_DIR / "runs"
DRIVE_PAIR_CACHE_DIR = DRIVE_OUT_DIR / "pair_caches"
DRIVE_STEP0_DIR = DRIVE_OUT_DIR / "step0_cache"
DRIVE_ENC_CACHE_DIR = DRIVE_OUT_DIR / "embeddings_cache"
DRIVE_EXPORTS_DIR = DRIVE_OUT_DIR / "exports"

for d in (
    DRIVE_OUT_DIR,
    DRIVE_RUNS_DIR,
    DRIVE_PAIR_CACHE_DIR,
    DRIVE_STEP0_DIR,
    DRIVE_ENC_CACHE_DIR,
    DRIVE_EXPORTS_DIR,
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
RUN_SUITE_4 = True

print(f"DRIVE_OUT_DIR = {DRIVE_OUT_DIR} | Existing checkpoints: {len(list(DRIVE_RUNS_DIR.glob('*.json')))}")
"""
        )
    )

    # Cell 2: Repo Clone, Dependencies & Self-Contained SHA-256 Module Sync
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
print("Installing/updating dependencies:", pkgs)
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
    print("[Repo Up-To-Date] All embedded R2 modules match local SHA-256.")

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import transformers
import sklearn
print(f"Versions: torch={{torch.__version__}}, transformers={{transformers.__version__}}, sklearn={{sklearn.__version__}}")
print("Step-0 embeddings count:", len(list((CACHE_DIR / "embeddings").glob("*.npy"))))
"""
        )
    )

    # Cell 3: Load Scorer, Preload Context & Restore All Existing PairScoreCaches
    cells.append(
        _code_cell(
            """import gc
import importlib.util
import json
import math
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
from frag_sed.metrics import full_partition_audit, weighted_block_average
from frag_sed.pairwise_baseline import run_post_pair_cluster_dsu_baseline
from frag_sed.reranker import PairScoreCache, Qwen3RerankerClient, Qwen3RerankerScorer
from frag_sed.structural_entropy import solve_2d_se

_abl_spec = importlib.util.spec_from_file_location(
    "run_ablation_reranker_r2_mod", str(REPO_DIR / "scripts" / "run_ablation_reranker.py")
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

print("Preloading all 37 blocks + cached default Step-0 2D-SE partitions...")
t_ctx = time.perf_counter()
PRELOADED_CTX = {
    dname: prepare_dataset_context(dname, DATASET_BLOCKS[dname])
    for dname in DATASETS
}
print(f"Preloaded 37 blocks in {time.perf_counter() - t_ctx:.2f}s")

LOCAL_PAIR_CACHE_DIR = Path("/content/r2_pair_caches")
LOCAL_PAIR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
PAIR_CACHES: Dict[str, PairScoreCache] = {}


def _merge_cache_file_into(cache: PairScoreCache, src_path: Path) -> int:
    if not src_path.exists():
        return 0
    extras = []
    with src_path.open("r", encoding="utf-8") as fh:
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
    return len(extras)


for dname in DATASETS:
    fname = f"pair_cache_{dname.lower()}.jsonl"
    local_cf = LOCAL_PAIR_CACHE_DIR / fname
    orig_cf = DRIVE_ORIG_PAIR_CACHE_DIR / fname
    p0p1_cf = DRIVE_P0P1_PAIR_CACHE_DIR / fname
    r2_cf = DRIVE_PAIR_CACHE_DIR / fname

    if not local_cf.exists() and orig_cf.exists():
        shutil.copy2(orig_cf, local_cf)
    cache = PairScoreCache(local_cf)
    n_orig = len(cache)
    n_p0p1 = _merge_cache_file_into(cache, p0p1_cf)
    n_r2 = _merge_cache_file_into(cache, r2_cf)
    PAIR_CACHES[dname] = cache
    print(f"PairScoreCache [{dname}]: orig={n_orig:,}, +p0p1={n_p0p1:,}, +r2={n_r2:,}, total={len(cache):,}")


def sync_pair_cache_to_drive(dname: str) -> None:
    fname = f"pair_cache_{dname.lower()}.jsonl"
    local_cf = LOCAL_PAIR_CACHE_DIR / fname
    drive_cf = DRIVE_PAIR_CACHE_DIR / fname
    if local_cf.exists():
        tmp_dst = drive_cf.with_suffix(".jsonl.tmp")
        shutil.copy2(local_cf, tmp_dst)
        os.replace(tmp_dst, drive_cf)


def compact_block_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(rec)
    cp = out.get("cannot_pairs")
    if isinstance(cp, list):
        out["cannot_pairs_count"] = len(cp)
        if len(cp) > 300:
            out["cannot_pairs"] = []
    return out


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

    compact_pb = {k: compact_block_record(v) for k, v in per_block.items()}
    summary: Dict[str, Any] = {
        "exp_id": exp_id,
        "group": group,
        "label": label,
        "dataset": dataset_name,
        "blocks": target_blocks,
        "mean_dev": aggregate_per_block(compact_pb, dev_keys) if dev_keys else {},
        "mean_full": aggregate_per_block(compact_pb, all_keys),
        "mean_held_out": aggregate_per_block(compact_pb, ho_keys) if ho_keys else {},
        "weighted_full": weighted_block_average(compact_pb, all_keys),
        "weighted_held_out": weighted_block_average(compact_pb, ho_keys) if ho_keys else {},
        "total_calls": sum(int(compact_pb[k]["calls"]) for k in all_keys),
        "split_accepted": sum(int(compact_pb[k].get("split_accepted", 0)) for k in all_keys),
        "merge_ops": sum(int(compact_pb[k].get("merge_ops", 0)) for k in all_keys),
        "blocked_by_cl": sum(int(compact_pb[k].get("blocked_by_cl", 0)) for k in all_keys),
        "total_tokens": sum(int(compact_pb[k]["tokens"]) for k in all_keys),
        "prompt_tokens": sum(int(compact_pb[k].get("prompt_tokens", compact_pb[k]["tokens"])) for k in all_keys),
        "completion_tokens": sum(int(compact_pb[k].get("completion_tokens", 0)) for k in all_keys),
        "elapsed_wall_sec": round(float(elapsed_wall_sec), 2),
        "per_block": compact_pb,
    }
    if extra_meta:
        summary["extra_meta"] = extra_meta

    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, out_path)
    mf = summary["mean_full"]
    mho = summary["mean_held_out"]
    print(
        f"[DONE] {exp_id:38s} ({dataset_name}) | Full AMI/NMI/ARI={mf['ami']:5.2f}/{mf['nmi']:5.2f}/{mf['ari']:5.2f} "
        f"| HO AMI/ARI={mho.get('ami', 0.0):5.2f}/{mho.get('ari', 0.0):5.2f} | calls={summary['total_calls']:4d} tok={summary['total_tokens']:,} ({summary['elapsed_wall_sec']:.1f}s)"
    )
    return summary
"""
        )
    )

    # Cell 4: GPU Suite 1 — Post-Pair Evidence + Cluster DSU Merging (E5)
    cells.append(
        _code_cell(
            """SUITE1_RESULTS: Dict[Tuple[str, str], Dict[str, Any]] = {}

if RUN_SUITE_1:
    print("=== Running GPU Suite 1 (R2_GPU_PairDSU_E5): Post-Pair Evidence + Cluster DSU (CL & noCL) ===")
    for cl_mode in (True, False):
        mode_tag = "pair_dsu_e5" if cl_mode else "pair_dsu_nocl_e5"
        for budget in (20000, 10000, 5000):
            exp_id = f"R2_{mode_tag}_B{budget}"
            for dname in DATASETS:
                ctx = PRELOADED_CTX[dname]
                blocks = DATASET_BLOCKS[dname]
                out_json = DRIVE_RUNS_DIR / f"{exp_id}_{dname.lower()}.json"
                if out_json.exists() and not FORCE_RERUN:
                    SUITE1_RESULTS[(exp_id, dname)] = json.loads(out_json.read_text(encoding="utf-8"))
                    mf = SUITE1_RESULTS[(exp_id, dname)]["mean_full"]
                    print(f"[SKIP] {exp_id:38s} ({dname}) | AMI/ARI={mf['ami']:.2f}/{mf['ari']:.2f}")
                    continue

                t0 = time.perf_counter()
                client = Qwen3RerankerClient(
                    SCORER,
                    pair_cache=PAIR_CACHES[dname],
                    model_id=MODEL_ID,
                    match_threshold=E5_CFG["match_threshold"],
                    max_length=MAX_LENGTH,
                    batch_size=BATCH_SIZE,
                )
                per_block = {}
                for bid in blocks:
                    sd, emb, lbl0 = ctx["ds"][bid], ctx["emb"][bid], ctx["init_2dse"][bid]
                    lbl, shown_mask, st = run_post_pair_cluster_dsu_baseline(
                        block_id=bid,
                        ds=sd,
                        embeddings=emb,
                        labels_init=lbl0,
                        client=client,
                        total_budget=int(budget),
                        tau_lo=0.50,
                        knn_k=15,
                        knn_sim_threshold=0.50,
                        attr_alpha=0.50,
                        cluster_cannot_link=cl_mode,
                        strategy_tag=exp_id,
                        prompt_builder=None,
                    )
                    au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=shown_mask)
                    per_block[f"M_{bid:02d}"] = {
                        "n_posts": int(len(sd)),
                        "ari": round(au["ari"] * 100.0, 2),
                        "nmi": round(au["nmi"] * 100.0, 2),
                        "ami": round(au["ami"] * 100.0, 2),
                        "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"] * 100.0, 2),
                        "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"] * 100.0, 2),
                        "calls": int(st["total_calls"]),
                        "tokens": int(st["total_tokens"]),
                        "prompt_tokens": int(st["prompt_tokens"]),
                        "completion_tokens": int(st["completion_tokens"]),
                        "audit": au,
                        **st,
                    }
                sync_pair_cache_to_drive(dname)
                SUITE1_RESULTS[(exp_id, dname)] = build_and_save_run(
                    exp_id=exp_id,
                    group="R2_GPU_PairDSU_E5",
                    label=f"Post-Pair + Cluster DSU (E5, cluster_cl={cl_mode}, B={budget})",
                    dataset_name=dname,
                    blocks=blocks,
                    per_block=per_block,
                    elapsed_wall_sec=time.perf_counter() - t0,
                    out_path=out_json,
                    extra_meta={
                        "total_budget": int(budget),
                        "cluster_cannot_link": bool(cl_mode),
                        "pair_cache_hits": int(client.pair_cache_hits),
                        "pair_cache_misses": int(client.pair_cache_misses),
                    },
                )
"""
        )
    )

    # Cell 5: GPU Suite 2 — Contaminated / Coarse Step-0 Stress Test for Split & Cannot-Link (E5 & A1)
    cells.append(
        _code_cell(
            """SUITE2_RESULTS: Dict[Tuple[str, str], Dict[str, Any]] = {}


def _load_or_build_stress_step0(base_tag: str, dname: str) -> Dict[int, np.ndarray]:
    ctx = PRELOADED_CTX[dname]
    out_map: Dict[int, np.ndarray] = {}
    t_m = time.perf_counter()
    computed = 0
    for bid in DATASET_BLOCKS[dname]:
        cpath = DRIVE_STEP0_DIR / f"{dname.lower()}_M{bid:02d}_{base_tag}.npz"
        sd, emb = ctx["ds"][bid], ctx["emb"][bid]
        if cpath.exists():
            try:
                with np.load(cpath, allow_pickle=False) as d:
                    lbl = np.asarray(d["labels"], dtype=np.int64)
                if len(lbl) == len(sd):
                    out_map[bid] = lbl
                    continue
            except Exception:
                pass
        if base_tag == "coarse_kmeans":
            k_eff = max(2, int(round(0.5 * math.sqrt(len(sd)))))
            lbl = build_base_partition("spherical_kmeans", sd, emb, n_clusters=k_eff, seed=42)
        elif base_tag == "noisy_2dse":
            lbl = build_base_partition("2d_se", sd, emb, knn_k=25, knn_sim_threshold=0.38, attr_alpha=1.50, refine_moves=True)
        else:
            raise ValueError(base_tag)
        tmp_c = cpath.with_suffix(".npz.tmp")
        with open(tmp_c, "wb") as fh:
            np.savez_compressed(fh, labels=np.asarray(lbl, dtype=np.int64))
        os.replace(tmp_c, cpath)
        out_map[bid] = lbl
        computed += 1
    print(f"[Stress Step-0 {base_tag} | {dname}] ready ({computed} newly built in {time.perf_counter() - t_m:.1f}s)")
    return out_map


if RUN_SUITE_2:
    print("=== Running GPU Suite 2 (R2_GPU_CoarseStress_E5): Split & Cannot-Link Under Contaminated Step-0 ===")
    STRESS_VARIANTS = [
        ("step0", dict(budget=0, thr=0.05, st=None, es=True, cl=True, med=2, kw=0, k=4)),
        ("e5_full", dict(budget=None, thr=0.05, st=None, es=True, cl=True, med=2, kw=0, k=4)),
        ("e5_wo_split", dict(budget=None, thr=0.05, st=None, es=False, cl=True, med=2, kw=0, k=4)),
        ("e5_wo_cl", dict(budget=None, thr=0.05, st=None, es=True, cl=False, med=2, kw=0, k=4)),
        ("e5_hyst", dict(budget=None, thr=0.05, st=0.25, es=True, cl=True, med=2, kw=0, k=4)),
        ("a1_full", dict(budget=None, thr=0.50, st=None, es=True, cl=True, med=2, kw=5, k=4)),
        ("a1_wo_split", dict(budget=None, thr=0.50, st=None, es=False, cl=True, med=2, kw=5, k=4)),
    ]
    for base_tag in ("coarse_kmeans", "noisy_2dse"):
        for dname in DATASETS:
            ctx = PRELOADED_CTX[dname]
            blocks = DATASET_BLOCKS[dname]
            init_map = _load_or_build_stress_step0(base_tag, dname)
            for vtag, cfg in STRESS_VARIANTS:
                exp_id = f"R2_stress_{base_tag}_{vtag}"
                out_json = DRIVE_RUNS_DIR / f"{exp_id}_{dname.lower()}.json"
                if out_json.exists() and not FORCE_RERUN:
                    SUITE2_RESULTS[(exp_id, dname)] = json.loads(out_json.read_text(encoding="utf-8"))
                    mf = SUITE2_RESULTS[(exp_id, dname)]["mean_full"]
                    print(f"[SKIP] {exp_id:38s} ({dname}) | AMI/ARI={mf['ami']:.2f}/{mf['ari']:.2f}")
                    continue

                t0 = time.perf_counter()
                if cfg["budget"] == 0:
                    client = CosineThresholdClient(match_threshold=0.70)
                else:
                    client = Qwen3RerankerClient(
                        SCORER,
                        pair_cache=PAIR_CACHES[dname],
                        model_id=MODEL_ID,
                        match_threshold=float(cfg["thr"]),
                        split_threshold=cfg["st"],
                        max_length=MAX_LENGTH,
                        batch_size=BATCH_SIZE,
                    )
                per_block = {}
                for bid in blocks:
                    sd, emb, lbl0 = ctx["ds"][bid], ctx["emb"][bid], init_map[bid]
                    lbl, shown_mask, st = run_frag_sed(
                        block_id=bid,
                        ds=sd,
                        embeddings=emb,
                        labels_init=lbl0,
                        client=client,
                        total_budget=cfg["budget"],
                        split_ratio=0.20,
                        k=cfg["k"],
                        tau_lo=0.50,
                        m_split=8,
                        delta=0.12,
                        enable_split=cfg["es"],
                        use_cannot_link=cfg["cl"],
                        max_medoids=cfg["med"],
                        max_keywords=cfg["kw"],
                        strategy_tag=exp_id,
                    )
                    au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=shown_mask)
                    per_block[f"M_{bid:02d}"] = {
                        "n_posts": int(len(sd)),
                        "ari": round(au["ari"] * 100.0, 2),
                        "nmi": round(au["nmi"] * 100.0, 2),
                        "ami": round(au["ami"] * 100.0, 2),
                        "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"] * 100.0, 2),
                        "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"] * 100.0, 2),
                        "calls": int(st["total_calls"]),
                        "tokens": int(st["total_tokens"]),
                        "prompt_tokens": int(st["prompt_tokens"]),
                        "completion_tokens": int(st["completion_tokens"]),
                        "audit": au,
                        **st,
                    }
                if cfg["budget"] != 0:
                    sync_pair_cache_to_drive(dname)
                SUITE2_RESULTS[(exp_id, dname)] = build_and_save_run(
                    exp_id=exp_id,
                    group="R2_GPU_CoarseStress_E5",
                    label=f"Stress {base_tag} + {vtag}",
                    dataset_name=dname,
                    blocks=blocks,
                    per_block=per_block,
                    elapsed_wall_sec=time.perf_counter() - t0,
                    out_path=out_json,
                    extra_meta={
                        "step0_base": base_tag,
                        "variant": vtag,
                        "cfg": cfg,
                        "pair_cache_hits": int(getattr(client, "pair_cache_hits", 0)),
                        "pair_cache_misses": int(getattr(client, "pair_cache_misses", 0)),
                    },
                )
"""
        )
    )

    # Cell 6: GPU Suite 3 — Step-0 Hyperparameter Sensitivity Grid (11 points, Full-37)
    cells.append(
        _code_cell(
            """SUITE3_RESULTS: Dict[Tuple[str, str], Dict[str, Any]] = {}


def _load_or_build_2dse_grid(dname: str, knn_k: int, tau_knn: float, attr_alpha: float) -> Dict[int, np.ndarray]:
    ctx = PRELOADED_CTX[dname]
    if knn_k == 15 and abs(tau_knn - 0.50) < 1e-9 and abs(attr_alpha - 0.50) < 1e-9:
        return dict(ctx["init_2dse"])
    tag = f"k{knn_k}_t{tau_knn:.2f}_a{attr_alpha:.2f}".replace(".", "p")
    out_map: Dict[int, np.ndarray] = {}
    computed = 0
    for bid in DATASET_BLOCKS[dname]:
        cpath = DRIVE_STEP0_DIR / f"{dname.lower()}_M{bid:02d}_{tag}.npz"
        sd, emb = ctx["ds"][bid], ctx["emb"][bid]
        if cpath.exists():
            try:
                with np.load(cpath, allow_pickle=False) as d:
                    lbl = np.asarray(d["labels"], dtype=np.int64)
                if len(lbl) == len(sd):
                    out_map[bid] = lbl
                    continue
            except Exception:
                pass
        lbl = build_base_partition(
            "2d_se", sd, emb, knn_k=int(knn_k), knn_sim_threshold=float(tau_knn), attr_alpha=float(attr_alpha), refine_moves=True
        )
        tmp_c = cpath.with_suffix(".npz.tmp")
        with open(tmp_c, "wb") as fh:
            np.savez_compressed(fh, labels=np.asarray(lbl, dtype=np.int64))
        os.replace(tmp_c, cpath)
        out_map[bid] = lbl
        computed += 1
    if computed:
        print(f"[Step-0 Grid {tag} | {dname}] computed {computed} blocks")
    return out_map


if RUN_SUITE_3:
    print("=== Running GPU Suite 3 (R2_GPU_Step0Grid_E5): 11-Point Step-0 Hyperparameter Grid on Full-37 ===")
    STEP0_GRID = [
        (kk, tk, 0.50)
        for kk in (10, 15, 25)
        for tk in (0.40, 0.50, 0.60)
    ] + [(15, 0.50, 0.00), (15, 0.50, 1.00)]

    for kk, tk, aa in STEP0_GRID:
        tag = f"k{kk}_t{f'{tk:.2f}'.replace('.', 'p')}_a{f'{aa:.2f}'.replace('.', 'p')}"
        for dname in DATASETS:
            ctx = PRELOADED_CTX[dname]
            blocks = DATASET_BLOCKS[dname]
            init_map = _load_or_build_2dse_grid(dname, kk, tk, aa)

            # Step-0 Only
            s0_id = f"R2_s0grid_{tag}_step0"
            s0_json = DRIVE_RUNS_DIR / f"{s0_id}_{dname.lower()}.json"
            if s0_json.exists() and not FORCE_RERUN:
                SUITE3_RESULTS[(s0_id, dname)] = json.loads(s0_json.read_text(encoding="utf-8"))
                mf = SUITE3_RESULTS[(s0_id, dname)]["mean_full"]
                print(f"[SKIP] {s0_id:38s} ({dname}) | AMI/ARI={mf['ami']:.2f}/{mf['ari']:.2f}")
            else:
                t0 = time.perf_counter()
                per_block = {}
                zclient = CosineThresholdClient(match_threshold=0.70)
                for bid in blocks:
                    sd, emb, lbl0 = ctx["ds"][bid], ctx["emb"][bid], init_map[bid]
                    lbl, mask, st = run_frag_sed(
                        block_id=bid, ds=sd, embeddings=emb, labels_init=lbl0,
                        client=zclient, total_budget=0, strategy_tag=s0_id,
                    )
                    au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=mask)
                    per_block[f"M_{bid:02d}"] = {
                        "n_posts": int(len(sd)),
                        "ari": round(au["ari"] * 100.0, 2), "nmi": round(au["nmi"] * 100.0, 2), "ami": round(au["ami"] * 100.0, 2),
                        "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"] * 100.0, 2),
                        "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"] * 100.0, 2),
                        "calls": 0, "tokens": 0, "prompt_tokens": 0, "completion_tokens": 0, "audit": au, **st,
                    }
                SUITE3_RESULTS[(s0_id, dname)] = build_and_save_run(
                    exp_id=s0_id, group="R2_GPU_Step0Grid_E5",
                    label=f"Step-0 Grid (knn_k={kk}, tau_knn={tk:.2f}, alpha={aa:.2f})",
                    dataset_name=dname, blocks=blocks, per_block=per_block,
                    elapsed_wall_sec=time.perf_counter() - t0, out_path=s0_json,
                    extra_meta={"knn_k": kk, "tau_knn": tk, "attr_alpha": aa},
                )

            # FRAG-SED x E5
            e5_id = f"R2_s0grid_{tag}_e5"
            e5_json = DRIVE_RUNS_DIR / f"{e5_id}_{dname.lower()}.json"
            if e5_json.exists() and not FORCE_RERUN:
                SUITE3_RESULTS[(e5_id, dname)] = json.loads(e5_json.read_text(encoding="utf-8"))
                mf = SUITE3_RESULTS[(e5_id, dname)]["mean_full"]
                print(f"[SKIP] {e5_id:38s} ({dname}) | AMI/ARI={mf['ami']:.2f}/{mf['ari']:.2f}")
            else:
                t0 = time.perf_counter()
                rclient = Qwen3RerankerClient(
                    SCORER, pair_cache=PAIR_CACHES[dname], model_id=MODEL_ID,
                    match_threshold=E5_CFG["match_threshold"], max_length=MAX_LENGTH, batch_size=BATCH_SIZE,
                )
                per_block = {}
                for bid in blocks:
                    sd, emb, lbl0 = ctx["ds"][bid], ctx["emb"][bid], init_map[bid]
                    lbl, mask, st = run_frag_sed(
                        block_id=bid, ds=sd, embeddings=emb, labels_init=lbl0,
                        client=rclient, total_budget=None,
                        split_ratio=E5_CFG["split_ratio"], k=E5_CFG["k"], tau_lo=E5_CFG["tau_lo"],
                        m_split=E5_CFG["m_split"], delta=E5_CFG["delta"],
                        max_medoids=E5_CFG["max_medoids"], max_keywords=E5_CFG["max_keywords"],
                        strategy_tag=e5_id,
                    )
                    au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=mask)
                    per_block[f"M_{bid:02d}"] = {
                        "n_posts": int(len(sd)),
                        "ari": round(au["ari"] * 100.0, 2), "nmi": round(au["nmi"] * 100.0, 2), "ami": round(au["ami"] * 100.0, 2),
                        "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"] * 100.0, 2),
                        "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"] * 100.0, 2),
                        "calls": int(st["total_calls"]), "tokens": int(st["total_tokens"]),
                        "prompt_tokens": int(st["total_tokens"]), "completion_tokens": 0, "audit": au, **st,
                    }
                sync_pair_cache_to_drive(dname)
                SUITE3_RESULTS[(e5_id, dname)] = build_and_save_run(
                    exp_id=e5_id, group="R2_GPU_Step0Grid_E5",
                    label=f"Step-0 Grid (knn_k={kk}, tau_knn={tk:.2f}, alpha={aa:.2f}) + E5",
                    dataset_name=dname, blocks=blocks, per_block=per_block,
                    elapsed_wall_sec=time.perf_counter() - t0, out_path=e5_json,
                    extra_meta={
                        "knn_k": kk, "tau_knn": tk, "attr_alpha": aa,
                        "pair_cache_hits": int(rclient.pair_cache_hits),
                        "pair_cache_misses": int(rclient.pair_cache_misses),
                    },
                )
"""
        )
    )

    # Cell 7: GPU Suite 4 — BAAI/bge-m3 Full-37 (Event2012 + Event2018) & Compact Q5 Context Export (+ Optional Q5 API Run)
    cells.append(
        _code_cell(
            """SUITE4_RESULTS: Dict[Tuple[str, str], Dict[str, Any]] = {}
COS_THR_GRID = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90)
TAU_KNN_GRID = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85)


def _load_or_extract_bge_m3(dname: str, ds_map: Dict[int, Any], blocks: Sequence[int]) -> Dict[int, np.ndarray]:
    dlow = dname.lower()
    emb_map: Dict[int, np.ndarray] = {}
    missing: List[int] = []
    for bid in blocks:
        ep_new = DRIVE_ENC_CACHE_DIR / f"{dlow}_M{bid:02d}_bge_m3.npy"
        ep_old = DRIVE_P0P1_ENC_CACHE_DIR / f"{dlow}_M{bid:02d}_bge_m3.npy"
        src = ep_new if ep_new.exists() else (ep_old if ep_old.exists() else None)
        if src is not None:
            arr = np.load(src).astype(np.float32)
            if len(arr) == len(ds_map[bid]):
                emb_map[bid] = arr
                continue
        missing.append(bid)

    if missing:
        from sentence_transformers import SentenceTransformer

        print(f"[Embed bge-m3] Extracting {dname} blocks={missing} on {DEVICE}...")
        t0 = time.perf_counter()
        st_model = SentenceTransformer("BAAI/bge-m3", device=DEVICE)
        st_model.max_seq_length = 256
        for bid in missing:
            vecs = st_model.encode(
                list(ds_map[bid].texts),
                batch_size=64,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32)
            ep = DRIVE_ENC_CACHE_DIR / f"{dlow}_M{bid:02d}_bge_m3.npy"
            tmp_ep = ep.with_suffix(".tmp.npy")
            with open(tmp_ep, "wb") as fh:
                np.save(fh, vecs)
            os.replace(tmp_ep, ep)
            emb_map[bid] = vecs
        del st_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[Embed bge-m3] Finished {dname} in {time.perf_counter() - t0:.1f}s")
    else:
        print(f"[Embed bge-m3] Reused all {len(blocks)} cached {dname} embeddings")
    return emb_map


def _load_or_solve_bge_m3_step0(dname: str, bid: int, sd: Any, emb: np.ndarray, tau_knn: float) -> np.ndarray:
    dlow = dname.lower()
    p0p1_dir = DRIVE_P0P1_DIR / "step0_enc_cache"
    cpath = DRIVE_STEP0_DIR / f"{dlow}_M{bid:02d}_bge_m3_tau{tau_knn:.2f}.npz"
    old_cpath = p0p1_dir / f"{dlow}_M{bid:02d}_bge_m3_tau{tau_knn:.2f}.npz"
    for src in (cpath, old_cpath):
        if src.exists():
            try:
                with np.load(src, allow_pickle=False) as d:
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


def _run_bge_m3_dataset_suite(dname: str, variant_tag: str, tau_knn: float, ds_map: Dict[int, Any], emb_map: Dict[int, np.ndarray], blocks: Sequence[int], extra_base_meta: Optional[Dict[str, Any]] = None) -> Dict[int, np.ndarray]:
    dev_bids = [b for b in blocks if b <= 5]
    init_map = {bid: _load_or_solve_bge_m3_step0(dname, bid, ds_map[bid], emb_map[bid], tau_knn) for bid in blocks}
    dlow = dname.lower()

    # Step-0
    s0_id = f"R2_bge_m3_{variant_tag}_step0"
    s0_json = DRIVE_RUNS_DIR / f"{s0_id}_{dlow}.json"
    if s0_json.exists() and not FORCE_RERUN:
        SUITE4_RESULTS[(s0_id, dname)] = json.loads(s0_json.read_text(encoding="utf-8"))
        print(f"[SKIP] {s0_id:38s} ({dname}) | AMI={SUITE4_RESULTS[(s0_id, dname)]['mean_full']['ami']:.2f}")
    else:
        t0 = time.perf_counter()
        per_block = {}
        zclient = CosineThresholdClient(match_threshold=0.70)
        for bid in blocks:
            sd, emb, lbl0 = ds_map[bid], emb_map[bid], init_map[bid]
            lbl, mask, st = run_frag_sed(block_id=bid, ds=sd, embeddings=emb, labels_init=lbl0, client=zclient, total_budget=0, strategy_tag=s0_id)
            au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=mask)
            per_block[f"M_{bid:02d}"] = {
                "n_posts": int(len(sd)), "ari": round(au["ari"]*100, 2), "nmi": round(au["nmi"]*100, 2), "ami": round(au["ami"]*100, 2),
                "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"]*100, 2), "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"]*100, 2),
                "calls": 0, "tokens": 0, "prompt_tokens": 0, "completion_tokens": 0, "audit": au, **st,
            }
        SUITE4_RESULTS[(s0_id, dname)] = build_and_save_run(
            exp_id=s0_id, group="R2_GPU_BGEM3", label=f"bge-m3 ({variant_tag}, tau_knn={tau_knn:.2f}) Step-0",
            dataset_name=dname, blocks=blocks, per_block=per_block, elapsed_wall_sec=time.perf_counter()-t0, out_path=s0_json,
            extra_meta={"embed_model": "BAAI/bge-m3", "tau_knn": tau_knn, **(extra_base_meta or {})},
        )

    # Cosine Dev-5 Best
    cos_id = f"R2_bge_m3_{variant_tag}_cosine_best"
    cos_json = DRIVE_RUNS_DIR / f"{cos_id}_{dlow}.json"
    if cos_json.exists() and not FORCE_RERUN:
        SUITE4_RESULTS[(cos_id, dname)] = json.loads(cos_json.read_text(encoding="utf-8"))
        print(f"[SKIP] {cos_id:38s} ({dname}) | AMI={SUITE4_RESULTS[(cos_id, dname)]['mean_full']['ami']:.2f}")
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
                    dev_scores.append(score_dev_metrics({"ami": au["ami"]*100, "nmi": au["nmi"]*100, "ari": au["ari"]*100}, "ami_nmi_ari"))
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
                "n_posts": int(len(sd)), "ari": round(au["ari"]*100, 2), "nmi": round(au["nmi"]*100, 2), "ami": round(au["ami"]*100, 2),
                "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"]*100, 2), "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"]*100, 2),
                "calls": int(st["total_calls"]), "tokens": 0, "prompt_tokens": 0, "completion_tokens": 0, "audit": au, **st,
            }
        SUITE4_RESULTS[(cos_id, dname)] = build_and_save_run(
            exp_id=cos_id, group="R2_GPU_BGEM3", label=f"bge-m3 ({variant_tag}, tau_knn={tau_knn:.2f}) Cosine Dev5-Best (thr={best_thr:.2f})",
            dataset_name=dname, blocks=blocks, per_block=per_block, elapsed_wall_sec=time.perf_counter()-t0, out_path=cos_json,
            extra_meta={"embed_model": "BAAI/bge-m3", "tau_knn": tau_knn, "dev5_selected": {"thr": best_thr, "enable_split": best_es, "score": best_sc}},
        )

    # FRAG-SED x E5
    fs_id = f"R2_bge_m3_{variant_tag}_fragsed_e5"
    fs_json = DRIVE_RUNS_DIR / f"{fs_id}_{dlow}.json"
    if fs_json.exists() and not FORCE_RERUN:
        SUITE4_RESULTS[(fs_id, dname)] = json.loads(fs_json.read_text(encoding="utf-8"))
        print(f"[SKIP] {fs_id:38s} ({dname}) | AMI={SUITE4_RESULTS[(fs_id, dname)]['mean_full']['ami']:.2f}")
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
                "n_posts": int(len(sd)), "ari": round(au["ari"]*100, 2), "nmi": round(au["nmi"]*100, 2), "ami": round(au["ami"]*100, 2),
                "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"]*100, 2), "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"]*100, 2),
                "calls": int(st["total_calls"]), "tokens": int(st["total_tokens"]),
                "prompt_tokens": int(st["total_tokens"]), "completion_tokens": 0, "audit": au, **st,
            }
        sync_pair_cache_to_drive(dname)
        SUITE4_RESULTS[(fs_id, dname)] = build_and_save_run(
            exp_id=fs_id, group="R2_GPU_BGEM3", label=f"bge-m3 ({variant_tag}, tau_knn={tau_knn:.2f}) FRAG-SED x E5",
            dataset_name=dname, blocks=blocks, per_block=per_block, elapsed_wall_sec=time.perf_counter()-t0, out_path=fs_json,
            extra_meta={
                "embed_model": "BAAI/bge-m3", "tau_knn": tau_knn, "tau_lo": tau_knn,
                "pair_cache_hits": int(rclient.pair_cache_hits), "pair_cache_misses": int(rclient.pair_cache_misses),
            },
        )
    return init_map


def _maybe_get_siliconflow_key() -> Optional[str]:
    for env_k in ("SILICONFLOW_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(env_k)
        if val and len(val.strip()) > 10:
            return val.strip()
    try:
        from google.colab import userdata

        val = userdata.get("SILICONFLOW_API_KEY")
        if val and len(val.strip()) > 10:
            os.environ["SILICONFLOW_API_KEY"] = val.strip()
            return val.strip()
    except Exception:
        pass
    return None


if RUN_SUITE_4:
    print("=== Running GPU Suite 4 (R2_GPU_BGEM3): Full-37 bge-m3 x E5 & Compact Q5 Export ===")
    bge_ctx_summary: Dict[str, Any] = {}
    for dname in DATASETS:
        blocks = DATASET_BLOCKS[dname]
        ds_map = PRELOADED_CTX[dname]["ds"]
        dev_bids = [b for b in blocks if b <= 5]
        emb_map = _load_or_extract_bge_m3(dname, ds_map, blocks)

        init_def = _run_bge_m3_dataset_suite(dname, "def", 0.50, ds_map, emb_map, blocks)

        tau_sweep = []
        for tk in TAU_KNN_GRID:
            dev_sc = []
            for bid in dev_bids:
                lbl0 = _load_or_solve_bge_m3_step0(dname, bid, ds_map[bid], emb_map[bid], float(tk))
                au = full_partition_audit(ds_map[bid].labels, lbl0)
                dev_sc.append(score_dev_metrics({"ami": au["ami"]*100, "nmi": au["nmi"]*100, "ari": au["ari"]*100}, "ami_nmi_ari"))
            tau_sweep.append((round(float(np.mean(dev_sc)), 4), float(tk)))
        tau_sweep.sort(key=lambda x: (-x[0], x[1]))
        tau_star = tau_sweep[0][1]
        print(f"[bge-m3 Dev-5 Calibrated tau_knn* | {dname}] best={tau_star:.2f} | sweep={tau_sweep}")

        init_cal = _run_bge_m3_dataset_suite(
            dname, "cal", tau_star, ds_map, emb_map, blocks,
            extra_base_meta={"dev5_tau_knn_sweep": tau_sweep, "tau_knn_star": tau_star},
        )

        # Export compact float16 context (.npz) for fast Q5 API verification without local bge-m3 extraction
        exp_npz = DRIVE_EXPORTS_DIR / f"bge_m3_ctx_{dname.lower()}.npz"
        if not exp_npz.exists() or FORCE_RERUN:
            payload: Dict[str, Any] = {
                "meta_json": np.array(json.dumps({"dataset": dname, "embed_model": "BAAI/bge-m3", "tau_knn_star": tau_star, "dev5_tau_knn_sweep": tau_sweep})),
            }
            for bid in blocks:
                payload[f"emb_M{bid:02d}"] = emb_map[bid].astype(np.float16)
                payload[f"s0_def_M{bid:02d}"] = np.asarray(init_def[bid], dtype=np.int32)
                payload[f"s0_cal_M{bid:02d}"] = np.asarray(init_cal[bid], dtype=np.int32)
            tmp_npz = exp_npz.with_suffix(".npz.tmp")
            with open(tmp_npz, "wb") as fh:
                np.savez(fh, **payload)
            os.replace(tmp_npz, exp_npz)
            print(f"[Exported bge-m3 Q5 Context] {exp_npz} ({exp_npz.stat().st_size / (1024*1024):.1f} MB)")
        bge_ctx_summary[dname] = {"tau_knn_star": tau_star, "emb_map": emb_map, "init_def": init_def, "init_cal": init_cal}

    # Optional in-Colab Q5 on bge-m3 if SiliconFlow API key is available
    sf_key = _maybe_get_siliconflow_key()
    if sf_key:
        from concurrent.futures import ThreadPoolExecutor
        from frag_sed.ledger import TokenLedger
        from frag_sed.llm_client import BudgetedLLMClient, make_llm_prompt_builder

        print("[API Key Found] Running Q5_optimal on bge-m3 (def & cal) across Full-37 directly in Colab...")
        pb_q5 = make_llm_prompt_builder(prompt_style="inclusive_story", max_medoids=2, max_keywords=0, clean_empty_keywords=True)
        for dname in DATASETS:
            dlow = dname.lower()
            blocks = DATASET_BLOCKS[dname]
            ds_map = PRELOADED_CTX[dname]["ds"]
            emb_map = bge_ctx_summary[dname]["emb_map"]
            ledger = TokenLedger(
                DRIVE_OUT_DIR / "ledgers" / f"{dlow}_bge_m3_q5",
                shared_cache_file=DRIVE_OUT_DIR / "ledgers" / f"shared_cache_{dlow}_bge_m3_q5.jsonl",
            )
            client_q5 = BudgetedLLMClient(
                model="Qwen/Qwen3-8B", ledger=ledger, base_url="https://api.siliconflow.cn/v1",
                api_key=sf_key, temperature=0.0, max_tokens=384, timeout_sec=60.0,
                use_json_mode=True, enable_thinking=False, min_pace_sec=0.04,
            )
            for variant_tag, tau_knn, init_key in (
                ("def", 0.50, "init_def"),
                ("cal", bge_ctx_summary[dname]["tau_knn_star"], "init_cal"),
            ):
                q5_id = f"R2_bge_m3_{variant_tag}_fragsed_q5"
                q5_json = DRIVE_RUNS_DIR / f"{q5_id}_{dlow}.json"
                if q5_json.exists() and not FORCE_RERUN:
                    SUITE4_RESULTS[(q5_id, dname)] = json.loads(q5_json.read_text(encoding="utf-8"))
                    print(f"[SKIP] {q5_id:38s} ({dname}) | AMI={SUITE4_RESULTS[(q5_id, dname)]['mean_full']['ami']:.2f}")
                    continue
                t0 = time.perf_counter()
                init_map = bge_ctx_summary[dname][init_key]

                def _run_b(bid: int) -> Tuple[int, Dict[str, Any]]:
                    sd, emb, lbl0 = ds_map[bid], emb_map[bid], init_map[bid]
                    lbl, mask, st = run_frag_sed(
                        block_id=bid, ds=sd, embeddings=emb, labels_init=lbl0,
                        client=client_q5, total_budget=None, split_ratio=0.20, k=1,
                        tau_lo=float(tau_knn), m_split=8, delta=0.12,
                        max_medoids=2, max_keywords=0, prompt_builder=pb_q5, strategy_tag=q5_id,
                    )
                    au = full_partition_audit(sd.labels, lbl, y_before=lbl0, queried_mask=mask)
                    return bid, {
                        "n_posts": int(len(sd)), "ari": round(au["ari"]*100, 2), "nmi": round(au["nmi"]*100, 2), "ami": round(au["ami"]*100, 2),
                        "micro_b3_f1": round(au["bcubed_full"]["micro_b3_f1"]*100, 2), "macro_b3_f1": round(au["bcubed_full"]["macro_b3_f1"]*100, 2),
                        "calls": int(st["total_calls"]), "tokens": int(st["total_tokens"]),
                        "prompt_tokens": int(st["prompt_tokens"]), "completion_tokens": int(st["completion_tokens"]),
                        "audit": au, **st,
                    }

                with ThreadPoolExecutor(max_workers=8) as ex:
                    res = [f.result() for f in [ex.submit(_run_b, b) for b in blocks]]
                per_block = {f"M_{b:02d}": rec for b, rec in sorted(res, key=lambda x: x[0])}
                SUITE4_RESULTS[(q5_id, dname)] = build_and_save_run(
                    exp_id=q5_id, group="R2_GPU_BGEM3", label=f"bge-m3 ({variant_tag}, tau={tau_knn:.2f}) FRAG-SED x Q5",
                    dataset_name=dname, blocks=blocks, per_block=per_block,
                    elapsed_wall_sec=time.perf_counter()-t0, out_path=q5_json,
                    extra_meta={"embed_model": "BAAI/bge-m3", "tau_knn": tau_knn, "decision_model": "Qwen/Qwen3-8B"},
                )
    else:
        print("[Info] No SILICONFLOW_API_KEY in Colab; download exports/bge_m3_ctx_*.npz via bundle and run `python scripts/run_r2_paper_hardening.py --suite bge_m3_q5` locally.")
"""
        )
    )

    # Cell 8: Consolidate Report & Pack Downloadable Sync Bundle
    cells.append(
        _code_cell(
            """import tarfile

all_runs: List[Dict[str, Any]] = []
for p in sorted(DRIVE_RUNS_DIR.glob("*.json")):
    try:
        all_runs.append(json.loads(p.read_text(encoding="utf-8")))
    except Exception as exc:
        print(f"[WARN] Failed reading {p.name}: {exc}")

md_lines = [
    "# FRAG-SED R2 GPU Hardening Summary Report",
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
(DRIVE_OUT_DIR / "R2_GPU_REPORT.md").write_text(report_md, encoding="utf-8")
(DRIVE_OUT_DIR / "r2_gpu_summary.json").write_text(
    json.dumps({"runs": summary_records}, indent=2, ensure_ascii=False), encoding="utf-8"
)

bundle_path = DRIVE_OUT_DIR / "r2_gpu_sync_bundle.tar.gz"
tmp_bundle = bundle_path.with_suffix(".tar.gz.tmp")
with tarfile.open(tmp_bundle, "w:gz") as tf:
    for item_name in ("runs", "R2_GPU_REPORT.md", "r2_gpu_summary.json", "exports"):
        p = DRIVE_OUT_DIR / item_name
        if p.exists():
            tf.add(p, arcname=item_name)
os.replace(tmp_bundle, bundle_path)
print(f"Saved consolidated summary ({len(all_runs)} runs) & bundle: {bundle_path} ({bundle_path.stat().st_size / (1024*1024):.1f} MB)")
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
