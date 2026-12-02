# FRAG-SED: Fragment-Level Selective Verification for Budget-Constrained Streaming Social Event Detection

Standalone reference implementation of **FRAG-SED**, combining plug-and-play **2D Structural Entropy (2D-SE)** initial fragmentation with a unified $k$-way selective verification operator $\mathcal{Q}$ under block-level total token budgets or unbounded full verification.

## Method Highlights

1. **Unsupervised Base Partition (Step 0)**: Builds a sparse semantic + attribute message graph (`frag_sed/graph.py`) and solves 2D Structural Entropy (`frag_sed/structural_entropy.py`) to form compact initial fragments with zero verification tokens.
2. **Total-Budget & Unbounded Dual Modes (`frag_sed/algorithm.py`)**:
   - **Total-Budget Mode (`total_budget >= 0`)**: Deducts actual billed tokens (`prompt_tokens + completion_tokens`) directly from the block-level budget and cleanly returns the current `CleanConstraintDSU` partition once exhausted.
   - **Verified Structural Priors (`split_ratio=0.20, m_split=8, delta=0.12, tau_lo=0.50, k=4`)**: Allocates 20% of bounded budgets to Step 1 split verification over fragments with $|C| \ge m_{\text{split}}$ and $\mathrm{sep} \ge \delta$ (unused split budget flows to Step 2), followed by utility-guided $k$-way merge verification over neighbors with prototype cosine $s_{ac} \ge \tau_{\text{lo}}$.
3. **Pluggable Verification Backends & Cross-Backend Calibration (`frag_sed/llm_client.py`, `frag_sed/reranker.py`, `frag_sed/laya_client.py`, `frag_sed/kev_client.py`, `frag_sed/clef_client.py`, `frag_sed/summary.py`)**:
   - Supports OpenAI-compatible JSON chat LLMs (`BudgetedLLMClient` with `make_llm_prompt_builder` rubrics), single-forward `Qwen/Qwen3-Reranker-0.6B` (`yes/no` logits), and non-autoregressive System-1 models (`convaiinnovations/laya-multilingual`, `jaredpalmer/kev-9b`, and `Cloudflare/clef-flash`), all with Medoids-Only summaries (`max_keywords=0`) and deterministic request/pair caching.
   - Across `Event2012` (21 blocks) + `Event2018` (16 blocks), **`Qwen/Qwen3-8B`** (`inclusive_story`, `kw=0`, `k=1`) sets the overall SOTA (**`88.27 / 88.91 / 84.38`** Pooled-37 AMI/NMI/ARI, **`89.08 / 89.76 / 85.86`** Pooled-27 HO, `-14.1%` tokens vs default), **`Qwen/Qwen3-Reranker-0.6B`** (`med=3, kw=0, thr=0.05`) achieves the best local single-GPU performance (**`86.94 / 87.69 / 81.87`** in `140.8s` on T4), **`jaredpalmer/kev-9b`** (T4 4-bit `nf4_bf16` with Laya optimal config `score/clean`, `w/o Split`) achieves **`83.07 / 84.04 / 68.87`** with the lowest token cost (**`56,919`** input tokens, `292` calls), **`Cloudflare/clef-flash`** (T4 4-bit `nf4_bf16`, Laya hysteresis `C3`) reaches **`82.12 / 83.17 / 65.56`** (`82.08 / 83.09 / 65.47` with `142,666` tokens under `C1 w/o Split`), and **`laya-multilingual`** reaches **`81.36 / 82.44 / 62.94`** with **`79,831`** encoder tokens.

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
│   ├── CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md # Laya 114 Dev-10 + 56 Full-37 calibration & optimization report
│   ├── CALIBRATION_RESULTS_QWEN3_8B.md      # Qwen3-8B API 21 Dev-10 + 7 Full-37 calibration & SOTA report
│   ├── RESULTS_KEV_9B.md                  # Kev-9B (T4 4-bit, Laya optimal config) Full-37 & cross-day report
│   ├── RESULTS_CLEF_FLASH_9B.md           # Clef-Flash 9B (T4 4-bit, Laya optimal config) Full-37 & cross-day report
│   └── results/                           # Verified JSON/CSV/MD archives for tracked benchmark runs
│       ├── ablation_qwen3_reranker_0p6b/  # Reranker ablation/calibration CSVs, optimal per-block & cross-day JSONs
│       ├── calibration_laya_multilingual/ # Laya calibration CSV/MD/meta, optimal per-block & cross-day JSONs
│       ├── calibration_qwen3_8b/          # Qwen3-8B API calibration CSV/MD/meta, optimal/budget & cross-day JSONs
│       ├── kev_9b_laya_config/            # Kev-9B CSV/MD/meta, per-block K1-K3 & cross-day JSONs
│       ├── clef_flash_9b_laya_config/     # Clef-Flash 9B CSV/MD/meta, per-block C1-C3 & cross-day JSONs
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
│   ├── laya_client.py                 # laya-multilingual System-1 decision adapter & PairScoreCache
│   ├── kev_client.py                  # jaredpalmer/kev-9b BF16/4-bit System-1 adapter & PairScoreCache
│   ├── clef_client.py                 # Cloudflare/clef-flash 9B BF16/4-bit System-1 adapter & PairScoreCache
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
│   ├── FRAG_SED_Qwen3_Reranker_0p6B_Calibration_Opt_Colab.ipynb # Threshold calibration & optimal search suite (Group E)
│   ├── FRAG_SED_Laya_Multilingual_Calibration_Opt_Colab.ipynb   # Laya 4-stage Dev-10 -> Full-37 calibration Colab suite
│   ├── FRAG_SED_Kev_9B_Colab.ipynb                              # Kev-9B (BF16 / 4-bit) Laya-config Colab runner
│   └── FRAG_SED_Clef_Flash_9B_Colab.ipynb                       # Clef-Flash 9B (BF16 / 4-bit) Laya-config Colab runner
├── scripts/
│   ├── run_frag_sed.py                    # Standalone API CLI runner (total-budget & --unbounded)
│   ├── run_ablation_reranker.py           # Full-dataset Qwen3-Reranker-0.6B ablation runner (Groups A–D)
│   ├── run_calibration_opt_reranker.py    # Threshold calibration, pure-medoids & optimal search runner (Group E)
│   ├── run_calibration_opt_laya.py        # Laya 4-stage leak-free hyperparameter search & calibration runner
│   ├── run_calibration_opt_qwen3_8b.py    # Qwen3-8B API leak-free prompt/k calibration & budget frontier runner
│   ├── run_kev_laya_config.py             # Kev-9B Full-37 runner reusing Laya optimal configuration
│   ├── run_clef_laya_config.py            # Clef-Flash 9B Full-37 runner reusing Laya optimal configuration
│   ├── build_ablation_colab_notebook.py   # Generator for the Colab ablation notebook
│   ├── build_calibration_colab_notebook.py # Generator for the Reranker Colab calibration & optimal notebook
│   ├── build_laya_calibration_colab_notebook.py # Generator for the Laya Colab calibration notebook
│   ├── build_kev_colab_notebook.py        # Generator for the Kev-9B Colab notebook
│   └── build_clef_colab_notebook.py       # Generator for the Clef-Flash 9B Colab notebook
└── tests/
    └── test_frag_sed.py               # Offline unit tests for FRAG-SED, ablations & reranker/Laya/Kev/Clef caches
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
5. **Run `Qwen/Qwen3-8B` local API calibration & budget frontier (`--mode compact`)**:
   ```powershell
   python scripts/run_calibration_opt_qwen3_8b.py --smoke-test --provider siliconflow
   python -u scripts/run_calibration_opt_qwen3_8b.py --mode compact --provider siliconflow --max-workers 6 --pace-sec 0.08
   ```
6. **Run System-1 decision models (`Laya` / `Kev-9B` / `Clef-Flash 9B`, CLI or Google Colab GPU)**:
   ```powershell
   python scripts/run_calibration_opt_laya.py --dry-run
   python scripts/run_kev_laya_config.py --quantization auto
   python scripts/run_clef_laya_config.py --quantization auto
   ```
   Or open [FRAG_SED_Laya_Multilingual_Calibration_Opt_Colab.ipynb](notebooks/FRAG_SED_Laya_Multilingual_Calibration_Opt_Colab.ipynb), [FRAG_SED_Kev_9B_Colab.ipynb](notebooks/FRAG_SED_Kev_9B_Colab.ipynb), or [FRAG_SED_Clef_Flash_9B_Colab.ipynb](notebooks/FRAG_SED_Clef_Flash_9B_Colab.ipynb) in Google Colab.

## Verified Experiment Results

All runs below use the Step-0 2D-SE pipeline on `Event2012` (21 blocks, `all-MiniLM-L6-v2`) and `Event2018` (16 blocks, `paraphrase-multilingual-MiniLM-L12-v2`), reporting **AMI / NMI / ARI** (in %, macro-averaged across blocks).

### 1. Recommended Optimal Hyperparameter Configurations (API SOTA & Local GPU SOTA)

- **Overall #1 Across All Backends (`Qwen/Qwen3-8B` API, `Q5_optimal_full37`)**: Using `prompt_style="inclusive_story"`, `max_medoids=2`, `max_keywords=0`, and `k=1` (keeping prior structural gates `m_split=8, delta=0.12, tau_lo=0.50`) achieves **Pooled-37 Full `88.27 / 88.91 / 84.38`** (`+5.36 AMI / +14.39 ARI` and `-14.1%` tokens vs default `Qwen3-8B`) and **Pooled-27 HO `89.08 / 89.76 / 85.86`**:

| Rank / Config (`Qwen/Qwen3-8B` API) | Key Hyperparams (`m_split=8, delta=0.12, tau_lo=0.50`) | `Event2012` Full (AMI/NMI/ARI) | `Event2018` Full (AMI/NMI/ARI) | Pooled-37 Full (AMI/NMI/ARI) | 3-Metric Mean | Pooled-27 HO (AMI/NMI/ARI) | Tokens (vs Base) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1 `Q5_optimal_full37` (Overall SOTA)** | **`inclusive_story, med=2, kw=0, k=1`** | **91.96 / 92.69 / 88.60** | **83.42 / 83.96 / 78.84** | **88.27 / 88.91 / 84.38** | **87.19** | **89.08 / 89.76 / 85.86** | 628,306 (-14.1%) |
| `Q5_opt_B20000_sr10` (Best Cost-Perf) | `inclusive_story, med=2, kw=0, k=1, B=20k, sr=0.10` | 91.90 / 92.60 / 88.39 | 83.13 / 83.66 / 78.41 | 88.11 / 88.74 / 84.07 | 86.97 | 89.05 / 89.71 / 85.83 | 414,593 (-43.3%) |
| `Q5_opt_B10000` (Low-Token SOTA) | `inclusive_story, med=2, kw=0, k=1, B=10k, sr=0.20` | 91.38 / 92.11 / 87.60 | 82.72 / 83.30 / 77.95 | 87.63 / 88.30 / 83.43 | 86.45 | 88.96 / 89.65 / 85.71 | 313,303 (-57.2%) |
| `Q5_opt_B5000` (Ultra-Tight Budget) | `inclusive_story, med=2, kw=0, k=1, B=5k, sr=0.20` | 89.79 / 90.60 / 83.59 | 82.00 / 82.65 / 77.98 | 86.42 / 87.16 / 81.17 | 84.92 | 88.57 / 89.30 / 85.11 | **182,871 (-75.0%)** |
| *Baseline `Q5_base_default_full37`* | `strict, med=2, kw=5, k=4` | 86.36 / 87.63 / 72.49 | 78.39 / 79.30 / 66.71 | 82.91 / 84.03 / 69.99 | 78.98 | 84.68 / 85.85 / 71.65 | 731,452 (ref) |

- **Local Single-GPU #1 Across 96 Reranker Runs (`Qwen/Qwen3-Reranker-0.6B`, `E3_nokw_t0p05_med3`)**:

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

| Rank / Config (`Qwen3-Reranker-0.6B`) | Key Hyperparams (`m_split=8, delta=0.12, tau_lo=0.50`) | `Event2012` Full (AMI/NMI/ARI) | `Event2018` Full (AMI/NMI/ARI) | Pooled-37 Full (AMI/NMI/ARI) | 3-Metric Mean | Pooled-27 HO (AMI/NMI/ARI) | Tokens (vs `A1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1 `E3_nokw_t0p05_med3` (Local T4 Best)** | **`med=3, kw=0, thr=0.05, k=4`** | **90.89 / 91.71 / 86.78** | 81.74 / 82.43 / 75.42 | **86.94 / 87.69 / 81.87** | **85.50** | 88.08 / 88.87 / **83.13** | 832,907 (-18.2%) |
| **#2 `E3_nokw_t0p05_k2` (Low-Token / FR Best)** | `med=2, kw=0, thr=0.05, k=2` | 90.14 / 90.97 / 83.46 | **82.38 / 83.02 / 77.54** | 86.79 / 87.53 / 80.90 | 85.07 | **88.19 / 88.97** / 82.70 | **665,724 (-34.7%)** |
| `E2_nokw_thr_0p10` (Balanced 2-Medoid) | `med=2, kw=0, thr=0.10, k=4` | 90.31 / 91.16 / 84.66 | 81.30 / 82.00 / 74.14 | 86.42 / 87.20 / 80.11 | 84.58 | 87.94 / 88.76 / 81.91 | 705,976 (-30.7%) |
| `E5_optimal_combined` (Leak-Free Dev-10 #1) | `med=2, kw=0, thr=0.05, k=4` | 90.41 / 91.24 / 83.79 | 81.42 / 82.11 / 74.48 | 86.52 / 87.29 / 79.76 | 84.52 | 87.51 / 88.33 / 79.97 | 671,756 (-34.1%) |
| `E1_def_thr_0p03` (Keep IDF KW) | `med=2, kw=5, thr=0.03, k=4` | 89.49 / 90.39 / 82.64 | 81.77 / 82.47 / 76.81 | 86.15 / 86.96 / 80.12 | 84.41 | 87.97 / 88.78 / 83.11 | 782,461 (-23.2%) |
| *Baseline `A1_full_default`* | `med=2, kw=5, thr=0.50, k=4` | 87.49 / 88.64 / 76.35 | 79.33 / 80.18 / 69.86 | 83.96 / 84.98 / 73.54 | 80.83 | 86.18 / 87.22 / 77.36 | 1,018,829 (ref) |

### 2. Decision Model Comparison (`m_split=8, delta=0.12, tau_lo=0.50` unless noted)

| Decision Model & Setting | `Event2012` Full (AMI/NMI/ARI) | `Event2018` Full (AMI/NMI/ARI) | Pooled-27 HO (AMI/NMI/ARI) | Pooled-37 Full (AMI/NMI/ARI) | Calls (Sp/Mg) | Tokens | Wall(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-8B` Optimal (`Q5_optimal_full37`: `inclusive_story`, `med=2`, `kw=0`, `k=1`)** | **91.96 / 92.69 / 88.60** | **83.42 / 83.96 / 78.84** | **89.08 / 89.76 / 85.86** | **88.27 / 88.91 / 84.38** | 2,041 (881/1,160) | 628,306 | — |
| `Qwen/Qwen3-8B` Budget (`Q5_opt_B20000_sr10`, -43.3% tok) | 91.90 / 92.60 / 88.39 | 83.13 / 83.66 / 78.41 | 89.05 / 89.71 / 85.83 | 88.11 / 88.74 / 84.07 | 1,320 (277/1,043) | 414,593 | — |
| `Qwen/Qwen3-8B` Low-Token (`Q5_opt_B10000`, -57.2% tok) | 91.38 / 92.11 / 87.60 | 82.72 / 83.30 / 77.95 | 88.96 / 89.65 / 85.71 | 87.63 / 88.30 / 83.43 | 1,026 (277/749) | 313,303 | — |
| `Qwen/Qwen3-Reranker-0.6B` Optimal (`E3_nokw_t0p05_med3`) | 90.89 / 91.71 / 86.78 | 81.74 / 82.43 / 75.42 | 88.08 / 88.87 / 83.13 | 86.94 / 87.69 / 81.87 | 1,459 (880/579) | 832,907 | 140.8 |
| `Qwen/Qwen3-Reranker-0.6B` Default (`A1`, `thr=0.50`, T4) | 87.49 / 88.64 / 76.35 | 79.33 / 80.18 / 69.86 | 86.18 / 87.22 / 77.36 | 83.96 / 84.98 / 73.54 | 1,673 (880/793) | 1,018,829 | 165.4 |
| `jaredpalmer/kev-9b` (`K1_laya_opt_wo_split`: `score`, `med=1`, `kw=0`, `thr=0.70`, `k=2`, T4 4-bit) | 87.00 / 88.08 / 71.74 | 77.92 / 78.73 / 65.10 | 84.98 / 85.99 / 71.24 | 83.07 / 84.04 / 68.87 | **292 (0/292)** | **56,919** | 499.0 |
| `jaredpalmer/kev-9b` (`K3_laya_opt_hysteresis`: `st=0.35`, `ms=32`, `d=0.18`, T4 4-bit) | 86.96 / 88.08 / 71.73 | 77.93 / 78.78 / 65.03 | 84.95 / 85.99 / 71.18 | 83.06 / 84.06 / 68.83 | 740 (447/293) | 106,422 | — |
| `Qwen/Qwen3-8B` Default (JSON API, `siliconflow`, 8B) | 86.36 / 87.63 / 72.49 | 78.38 / 79.29 / 66.67 | 84.68 / 85.84 / 71.63 | 82.91 / 84.02 / 69.97 | 1,714 (881/833) | 731,895 | 2,544.5 |
| `Cloudflare/clef-flash` (`C3_laya_opt_hysteresis`: `st=0.35`, `ms=32`, `d=0.18`, T4 4-bit) | 86.86 / 87.99 / 71.65 | 75.89 / 76.85 / 57.57 | 84.33 / 85.42 / 68.95 | 82.12 / 83.17 / 65.56 | 779 (447/332) | 246,924 | 146.5 |
| `Cloudflare/clef-flash` (`C1_laya_opt_wo_split`: `score`, `med=1`, `kw=0`, `thr=0.70`, `k=2`, T4 4-bit) | 86.85 / 87.95 / 71.61 | 75.81 / 76.72 / 57.41 | 84.32 / 85.37 / 68.92 | 82.08 / 83.09 / 65.47 | 337 (0/337) | 142,666 | 1,090.1 |
| `convaiinnovations/laya-multilingual` Optimal (`L4_opt_wo_split`: `score`, `med=1`, `kw=0`, `thr=0.70`, `tau=0.70`, `k=2`, w/o Split) | 86.01 / 87.20 / 69.48 | 75.27 / 76.20 / 54.35 | 83.38 / 84.50 / 64.80 | 81.36 / 82.44 / 62.94 | 335 (0/335) | 79,831 | — |
| `convaiinnovations/laya-multilingual` Leak-Free Dev-10 #1 (`L5_optimal_unified`: `ms=32`, `d=0.18`, `tau=0.70`, `k=2`) | 85.55 / 86.86 / 69.02 | 75.12 / 76.14 / 53.96 | 83.04 / 84.27 / 64.41 | 81.04 / 82.22 / 62.51 | 788 (447/341) | 139,514 | — |
| `convaiinnovations/laya-multilingual` (`choice`, `thr=0.50`, 322M, T4) | 82.99 / 84.38 / 66.69 | 49.72 / 50.90 / 23.57 | 70.09 / 71.48 / 49.13 | 68.60 / 69.90 / 48.04 | 1,333 (880/453) | 999,166 | 67.5 |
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

- **Zero-Token Cross-Day Linking (`M_06+`)**: Raises `Event2018` (`proto_attr_only`, `0.85`) `G-AMI / G-ARI` from Step-0 `79.24 / 46.90` to `82.05 / 59.93` (`Clef-Flash C3_laya_opt_hysteresis`), `83.31 / 67.03` (`Kev-9B K1_laya_opt_wo_split`), `83.92 / 69.91` (`Reranker A1`), and **`84.78 / 68.83`** (`Qwen3-8B Q5_optimal_full37`); on `Event2012`, raises `G-AMI / G-ARI` from `86.15 / 39.17` to `88.85 / 51.19` (`Clef-Flash C1`, `proto_only`, `0.90`; `C3`: `88.79 / 51.21`), `89.05 / 50.84` (`Kev-9B`, `proto_only`, `0.90`), `91.33 / 74.32` (`Reranker E5`, `proto_attr_only`), and **`92.34 / 84.36`** (`Qwen3-8B Q5_optimal_full37`, `proto_only`, `0.90`).
- **Full Documentation**:
  - Method specification & pseudocode: [docs/FRAG_SED_Design.md](docs/FRAG_SED_Design.md)
  - Multi-model & optimal per-block report: [docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md)
  - Qwen3-8B API calibration & SOTA report: [docs/CALIBRATION_RESULTS_QWEN3_8B.md](docs/CALIBRATION_RESULTS_QWEN3_8B.md)
  - All 96 Reranker ablation & calibration tables: [docs/ABLATION_RESULTS_QWEN3_RERANKER.md](docs/ABLATION_RESULTS_QWEN3_RERANKER.md)
  - Kev-9B (Laya optimal config) Full-37 & cross-day report: [docs/RESULTS_KEV_9B.md](docs/RESULTS_KEV_9B.md)
  - Clef-Flash 9B (Laya optimal config) Full-37 & cross-day report: [docs/RESULTS_CLEF_FLASH_9B.md](docs/RESULTS_CLEF_FLASH_9B.md)
  - Laya-multilingual calibration & hyperparameter search report: [docs/CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md](docs/CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md)
