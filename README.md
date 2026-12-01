# FRAG-SED: Fragment-Level Selective Verification for Budget-Constrained Streaming Social Event Detection

Standalone reference implementation of **FRAG-SED**, combining plug-and-play **2D Structural Entropy (2D-SE)** initial fragmentation with a unified $k$-way selective verification operator $\mathcal{Q}$ under block-level total token budgets or unbounded full verification.

## Method Highlights

1. **Unsupervised Base Partition (Step 0)**: Builds a sparse semantic + attribute message graph (`frag_sed/graph.py`) and solves 2D Structural Entropy (`frag_sed/structural_entropy.py`) to form compact initial fragments with zero verification tokens.
2. **Total-Budget & Unbounded Dual Modes (`frag_sed/algorithm.py`)**:
   - **Total-Budget Mode (`total_budget >= 0`)**: Deducts actual billed tokens (`prompt_tokens + completion_tokens`) directly from the block-level budget and cleanly returns the current `CleanConstraintDSU` partition once exhausted.
   - **Verified Structural Priors (`split_ratio=0.20, m_split=8, delta=0.12, tau_lo=0.50, k=4`)**: Allocates 20% of bounded budgets to Step 1 split verification over fragments with $|C| \ge m_{\text{split}}$ and $\mathrm{sep} \ge \delta$ (unused split budget flows to Step 2), followed by utility-guided $k$-way merge verification over neighbors with prototype cosine $s_{ac} \ge \tau_{\text{lo}}$.
3. **Pluggable Reranker Backend & Medoids-Only Calibration (`frag_sed/reranker.py`, `frag_sed/summary.py`)**:
   - Supports both OpenAI-compatible JSON chat LLMs (`BudgetedLLMClient`) and single-forward-pass `Qwen/Qwen3-Reranker-0.6B` (`yes/no` logit probabilities, `completion_tokens=0`, threshold-independent `PairScoreCache`).
   - Across 96 full-dataset configurations (`Event2012` 21 blocks + `Event2018` 16 blocks), **Medoids-Only summary (`max_medoids=3, max_keywords=0`) + calibrated threshold (`match_threshold=0.05`)** achieves the best overall AMI/NMI/ARI while cutting tokens by `18.2%` vs default `A1` and running 18× faster than `Qwen/Qwen3-8B`.

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── docs/
│   ├── FRAG_SED_Design.md                 # Method specification, pseudocode & verified results overview
│   ├── EXPERIMENT_RESULTS.md              # Multi-model summary & per-block AMI/NMI/ARI report
│   ├── ABLATION_RESULTS_QWEN3_RERANKER.md # Full 96-config x 37-block ablation & calibration report
│   └── results/                           # Verified JSON/CSV/MD archives for tracked benchmark runs
│       ├── ablation_qwen3_reranker_0p6b/  # Ablation/calibration CSVs, optimal per-block JSONs & cross-day JSONs
│       ├── event2012_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json
│       ├── event2018_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json
│       ├── event2012_frag_sed_unbounded_t0p5_ms8_d0p12_results.json
│       ├── event2018_frag_sed_unbounded_t0p5_ms8_d0p12_results.json
│       ├── event2012_frag_sed_laya_multilingual_choice_unbounded_t0p5_ms8_d0p12_results.json
│       ├── event2018_frag_sed_laya_multilingual_choice_unbounded_t0p5_ms8_d0p12_results.json
│       └── event2018_frag_sed_laya_multilingual_noul_unbounded_t0p5_ms8_d0p12_results.json
├── frag_sed/
│   ├── __init__.py                    # Package exports
│   ├── algorithm.py                   # Core FRAG-SED 3-step algorithm, ablation switches & CleanConstraintDSU
│   ├── reranker.py                    # Qwen3-Reranker-0.6B yes/no logit adapter & PairScoreCache
│   ├── summary.py                     # Configurable ClusterSummary (medoids-only / IDF keywords)
│   ├── llm_client.py                  # Ledger-backed LLM client & unified selector prompt Q
│   ├── data.py                        # SocialED (.npy) loader & chronological block splitter
│   ├── embeddings.py                  # Per-block frozen sentence embedding cache
│   ├── graph.py                       # Sparse k-NN semantic + attribute graph builder
│   ├── structural_entropy.py          # Agglomerative 2D Structural Entropy solver
│   ├── partition_cache.py             # Disk cache for Step-0 2D-SE partitions
│   ├── ledger.py                      # Real-token accounting & replayable TokenLedger
│   ├── credentials.py                 # OpenAI-compatible provider credential reader
│   ├── metrics.py                     # Exact O(N) AMI/NMI/ARI & partition evaluation audit
│   ├── cross_day.py                   # Zero-token sliding-window cross-day prototype linker
│   └── anonymizer.py                  # Anti-memorization anonymization & audit utilities
├── notebooks/
│   ├── FRAG_SED_Qwen3_Reranker_0p6B_Ablation_Colab.ipynb        # Self-contained Colab ablation suite (Groups A–D)
│   └── FRAG_SED_Qwen3_Reranker_0p6B_Calibration_Opt_Colab.ipynb # Threshold calibration & optimal search suite (Group E)
├── scripts/
│   ├── run_frag_sed.py                    # Standalone API CLI runner (total-budget & --unbounded)
│   ├── run_ablation_reranker.py           # Full-dataset Qwen3-Reranker-0.6B ablation runner (Groups A–D)
│   ├── run_calibration_opt_reranker.py    # Threshold calibration, pure-medoids & optimal search runner (Group E)
│   ├── build_ablation_colab_notebook.py   # Generator for the Colab ablation notebook
│   └── build_calibration_colab_notebook.py # Generator for the Colab calibration & optimal notebook
└── tests/
    └── test_frag_sed.py               # Offline unit tests for FRAG-SED, ablations & reranker cache
```

## Quick Start

1. **Install dependencies & run offline unit tests**:
   ```powershell
   pip install -r requirements.txt
   python tests/test_frag_sed.py
   ```
2. **Dry-run dataset blocks & Step-0 2D-SE fragments**:
   ```powershell
   python scripts/run_frag_sed.py --dataset Event2012 --blocks 2,3,4,5 --dry-run
   ```
3. **Run API LLM mode (unbounded or total-budget `2:8`)**:
   ```powershell
   python scripts/run_frag_sed.py --dataset Event2012 --blocks 2,3,4,5 --unbounded --k 4 --tau-lo 0.50 --m-split 8 --delta 0.12
   python scripts/run_frag_sed.py --dataset Event2012 --blocks 2,3,4,5 --total-budget 20000 --split-ratio 0.20 --k 4 --tau-lo 0.50 --m-split 8 --delta 0.12
   ```
4. **Run `Qwen/Qwen3-Reranker-0.6B` full-dataset ablation & calibration suites (CLI or Google Colab `T4`)**:
   ```powershell
   python scripts/run_ablation_reranker.py --datasets Event2018,Event2012 --groups A_component,B_hyperparams,C_budget,D_audit
   python scripts/run_calibration_opt_reranker.py --datasets Event2018,Event2012
   ```
   Or open [FRAG_SED_Qwen3_Reranker_0p6B_Ablation_Colab.ipynb](notebooks/FRAG_SED_Qwen3_Reranker_0p6B_Ablation_Colab.ipynb) / [FRAG_SED_Qwen3_Reranker_0p6B_Calibration_Opt_Colab.ipynb](notebooks/FRAG_SED_Qwen3_Reranker_0p6B_Calibration_Opt_Colab.ipynb) in Google Colab.

## Verified Experiment Results

All runs below use the Step-0 2D-SE pipeline on `Event2012` (21 blocks, `all-MiniLM-L6-v2`) and `Event2018` (16 blocks, `paraphrase-multilingual-MiniLM-L12-v2`), reporting **AMI / NMI / ARI** (in %, macro-averaged across blocks).

### 1. Recommended Optimal Hyperparameter Configuration (Best Across Both Full Datasets)

Across all **96 completed configurations**, **`E3_nokw_t0p05_med3`** ranks **#1 overall** on Pooled-37 Full AMI/NMI/ARI mean (`85.50`: `86.94 / 87.69 / 81.87`) and Pooled-27 Held-Out (`88.08 / 88.87 / 83.13`):

```text
decision_model  = "Qwen/Qwen3-Reranker-0.6B"
max_medoids     = 3          # 3 representative medoid posts per fragment
max_keywords    = 0          # Medoids-only summary (no IDF keyword list)
match_threshold = 0.05       # Calibrated yes/no logit probability threshold
m_split         = 8          # Step 1 minimum fragment size (verified default)
delta           = 0.12       # Step 1 semantic separation gate (verified default)
tau_lo          = 0.50       # Step 2 merge cosine lower bound (verified default)
k               = 4          # Step 2 pack size (verified default; use k=2 for low-token/FR-best)
total_budget    = None       # Unbounded full mode (use split_ratio=0.20 under bounded budget)
```

| Rank / Config | Key Hyperparams (`m_split=8, delta=0.12, tau_lo=0.50`) | `Event2012` Full (AMI/NMI/ARI) | `Event2018` Full (AMI/NMI/ARI) | Pooled-37 Full (AMI/NMI/ARI) | 3-Metric Mean | Pooled-27 HO (AMI/NMI/ARI) | Tokens (vs `A1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1 `E3_nokw_t0p05_med3` (Recommended)** | **`med=3, kw=0, thr=0.05, k=4`** | **90.89 / 91.71 / 86.78** | 81.74 / 82.43 / 75.42 | **86.94 / 87.69 / 81.87** | **85.50** | 88.08 / 88.87 / **83.13** | 832,907 (-18.2%) |
| **#2 `E3_nokw_t0p05_k2` (Low-Token / FR Best)** | `med=2, kw=0, thr=0.05, k=2` | 90.14 / 90.97 / 83.46 | **82.38 / 83.02 / 77.54** | 86.79 / 87.53 / 80.90 | 85.07 | **88.19 / 88.97** / 82.70 | **665,724 (-34.7%)** |
| `E2_nokw_thr_0p10` (Balanced 2-Medoid) | `med=2, kw=0, thr=0.10, k=4` | 90.31 / 91.16 / 84.66 | 81.30 / 82.00 / 74.14 | 86.42 / 87.20 / 80.11 | 84.58 | 87.94 / 88.76 / 81.91 | 705,976 (-30.7%) |
| `E5_optimal_combined` (Leak-Free Dev-10 #1) | `med=2, kw=0, thr=0.05, k=4` | 90.41 / 91.24 / 83.79 | 81.42 / 82.11 / 74.48 | 86.52 / 87.29 / 79.76 | 84.52 | 87.51 / 88.33 / 79.97 | 671,756 (-34.1%) |
| `E1_def_thr_0p03` (Keep IDF KW) | `med=2, kw=5, thr=0.03, k=4` | 89.49 / 90.39 / 82.64 | 81.77 / 82.47 / 76.81 | 86.15 / 86.96 / 80.12 | 84.41 | 87.97 / 88.78 / 83.11 | 782,461 (-23.2%) |
| *Baseline `A1_full_default`* | `med=2, kw=5, thr=0.50, k=4` | 87.49 / 88.64 / 76.35 | 79.33 / 80.18 / 69.86 | 83.96 / 84.98 / 73.54 | 80.83 | 86.18 / 87.22 / 77.36 | 1,018,829 (ref) |

### 2. Decision Model Comparison (Unbounded: `m_split=8, delta=0.12, tau_lo=0.50, k=4`)

| Decision Model & Setting | `Event2012` Full (AMI/NMI/ARI) | `Event2018` Full (AMI/NMI/ARI) | Pooled-27 HO (AMI/NMI/ARI) | Pooled-37 Full (AMI/NMI/ARI) | Calls (Sp/Mg) | Tokens | Wall(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-Reranker-0.6B` Optimal (`E3_nokw_t0p05_med3`)** | **90.89 / 91.71 / 86.78** | **81.74 / 82.43 / 75.42** | **88.08 / 88.87 / 83.13** | **86.94 / 87.69 / 81.87** | 1,459 (880/579) | 832,907 | 140.8 |
| `Qwen/Qwen3-Reranker-0.6B` Default (`A1`, `thr=0.50`, T4) | 87.49 / 88.64 / 76.35 | 79.33 / 80.18 / 69.86 | 86.18 / 87.22 / 77.36 | 83.96 / 84.98 / 73.54 | 1,673 (880/793) | 1,018,829 | 165.4 |
| `Qwen/Qwen3-8B` (JSON API, `siliconflow`, 8B) | 86.36 / 87.63 / 72.49 | 78.38 / 79.29 / 66.67 | 84.68 / 85.84 / 71.63 | 82.91 / 84.02 / 69.97 | 1,714 (881/833) | 731,895 | 2,544.5 |
| `convaiinnovations/laya-multilingual` (`choice`, 322M, T4) | 82.99 / 84.38 / 66.69 | 49.72 / 50.90 / 23.57 | 70.09 / 71.48 / 49.13 | 68.60 / 69.90 / 48.04 | 1,333 (880/453) | 999,166 | 67.5 |
| Step 0 Only (`2D-SE`, $B=0$) | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 78.62 / 79.96 / 53.08 | 0 (0/0) | 0 | — |

### 3. Key Ablation & Calibration Highlights (`Qwen/Qwen3-Reranker-0.6B`)

| Exp ID | Setting (`m_split=8, delta=0.12, tau_lo=0.50, k=4`) | Pooled-27 HO (AMI/NMI/ARI) | Pooled-37 Full (AMI/NMI/ARI) | Calls (Sp/Mg) | Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `A0_step0_2dse` | Step 0 only (2D-SE, $B=0$) | 80.76 / 82.16 / 55.35 | 78.62 / 79.96 / 53.08 | 0 (0/0) | 0 |
| `C1_B5000` | Default + Budget $B=5\text{k}$ (`sr=0.20`, 18.6% `A1` tok) | 86.04 / 87.00 / 76.11 | 83.76 / 84.71 / 72.54 | 304 (143/161) | 189,124 |
| `C1_B20000` | Default + Budget $B=20\text{k}$ (`sr=0.20`, -44.9% tok) | 86.49 / 87.47 / 78.16 | 84.23 / 85.20 / 74.26 | 955 (529/426) | 561,714 |
| `C3_B10k_random` | Budget $B=10\text{k}$ Random order (vs Utility ARI `76.79`) | 84.37 / 85.43 / 68.88 | 81.87 / 82.92 / 65.35 | 628 (271/357) | 336,100 |
| `A13_minimal_instruct` | Minimal Generic Instruction (HO ARI `-7.36` vs `A1`) | 84.07 / 85.31 / 70.00 | 82.08 / 83.27 / 67.65 | 1,803 (880/923) | 927,159 |
| `D1_anon_pseudonym` | Anti-Memorization `Pseudonym` (100% mask) | 83.04 / 84.35 / 66.48 | 80.75 / 82.02 / 63.20 | 1,886 (880/1006) | 1,559,825 |
| `A8_wo_keywords` | Medoids-Only (`med=2, kw=0, thr=0.50`, -22.4% tok) | 87.18 / 88.10 / 80.86 | 85.26 / 86.16 / 77.40 | 1,555 (880/675) | 790,650 |
| `E4_opt_B5000` | `E5` + Tight Budget $B=5\text{k}$ (`sr=0.20`, 18.7% `A1` tok) | 87.22 / 88.04 / 79.47 | 85.45 / 86.26 / 77.63 | 345 (160/185) | 190,627 |
| `E4_opt_B20000` | `E5` + Default Budget $B=20\text{k}$ (`sr=0.20`, -50.8% `A1` tok) | 87.47 / 88.28 / 79.88 | 86.38 / 87.15 / 79.51 | 1,021 (589/432) | 501,387 |

- **Zero-Token Cross-Day Linking (`M_06+`, `proto_attr_only`)**: Raises `Event2018` (`A1`) `G-AMI / G-ARI` from `79.24 / 46.90` to **`83.92 / 69.91`** and `Event2012` (`E5`) from `86.15 / 39.17` to **`91.33 / 74.32`**.
- **Full Documentation**:
  - Method specification & pseudocode: [docs/FRAG_SED_Design.md](docs/FRAG_SED_Design.md)
  - Multi-model & optimal per-block report: [docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md)
  - All 96 ablation & calibration tables: [docs/ABLATION_RESULTS_QWEN3_RERANKER.md](docs/ABLATION_RESULTS_QWEN3_RERANKER.md)
