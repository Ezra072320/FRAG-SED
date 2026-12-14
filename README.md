# FRAG-SED: Fragment-Level Selective Verification for Budget-Constrained Streaming Social Event Detection

Standalone reference implementation of **FRAG-SED**, combining plug-and-play **2D Structural Entropy (2D-SE)** initial fragmentation with a unified $k$-way selective verification operator $\mathcal{Q}$ under block-level total token budgets or unbounded full verification.

## Method Highlights

1. **Pluggable Unsupervised Base Partition (Step 0, [`frag_sed/base_partitioners.py`](frag_sed/base_partitioners.py))**: Defaults to a sparse semantic + attribute message graph ([`frag_sed/graph.py`](frag_sed/graph.py)) solved via single-pass 2D Structural Entropy ([`frag_sed/structural_entropy.py`](frag_sed/structural_entropy.py)) with zero verification tokens, while supporting `spherical_kmeans` and `hdbscan` drop-in alternatives and permutation-invariant manifest verification (`verify_step0_manifest`).
2. **Hysteresis-Gated Split, Utility-Guided Merge & Rollover Total Budgets ([`frag_sed/algorithm.py`](frag_sed/algorithm.py))**:
   - **Total-Budget Mode (`total_budget >= 0`)**: Sets a bounded `split_ratio=0.20` cap for Step 1 split verification over fragments with $|C| \ge m_{\text{split}}$ and $\mathrm{sep} \ge \delta$ (with unused budget rolling over to Step 2 as an engineering safeguard), deducts real billed tokens (`prompt_tokens + completion_tokens`), and terminates cleanly via `CleanConstraintDSU` cannot-link consistency.
   - **Universal Structural Defaults + Leak-Free Dev-10 Calibration ([`frag_sed/baselines.py`](frag_sed/baselines.py))**: Pairs universal priors (`m_split=8, delta=0.12, tau_lo=0.50, max_keywords=0`) with automatic Dev-10 (`M_01..M_05`) threshold/rubric calibration before blind held-out evaluation on `Pooled-27 HO` (`M_06+`) and Pass-7 Holm-Bonferroni (`p_holm`, `F1–F9`) significance testing.
3. **Pluggable Decision Backends & Internal/External Evaluation Suite**:
   - Verified across **10 backends spanning 3 model families**: OpenAI-compatible & local JSON chat LLMs (`BudgetedLLMClient` with EN/FR/anonymized rubrics for `Qwen/Qwen3-8B`, `DeepSeek-R1-8B` via Ollama `generate_raw_prefill`, and `Meta-Llama-3.1-8B-Instruct`), single-forward cross-encoder rerankers (`Qwen/Qwen3-Reranker-8B`, `Qwen/Qwen3-Reranker-0.6B`, `BAAI/bge-reranker-v2-m3`, `mixedbread-ai/mxbai-rerank-base-v2` with `PairScoreCache` & leak-free `Dev-10` calibration), and non-autoregressive System-1 compact decision models (`convaiinnovations/laya-multilingual`, `jaredpalmer/kev-9b`, `Cloudflare/clef-flash`), plus internal baselines (`CosineThresholdClient`, non-deployable `OracleDecisionClient`) and Pass-7 statistical auditing (`paired_wilcoxon_test`, `paired_bootstrap_ci`, weighted micro averages, USD/GPU-hour cost accounting).
   - Under strict leak-free Dev-10 selection without $M_0$ event supervision or known $K_t^*$, **`Qwen/Qwen3-8B`** (`Q5_optimal_full37`) reaches **`89.08 / 89.76 / 85.86`** Pooled-27 HO (**`88.27 / 88.91 / 84.38`** Pooled-37 Full) at `` `$0.046` `` total USD (`4.08%` raw-post exposure across `98,775` posts), **`Qwen/Qwen3-Reranker-8B`** (Colab T4 `NF4`) reaches **`88.35 / 89.10 / 82.86`** HO (**`87.01 / 87.74 / 81.17`** Full), and **`Qwen/Qwen3-Reranker-0.6B`** (`E5_optimal_combined`) reaches **`87.51 / 88.33 / 79.97`** HO (**`86.52 / 87.29 / 79.76`** Full), significantly outperforming WWW '26 **`RagSEDE`** (**`82.63 / 83.89 / 70.48`** HO, `p_holm=3.02e-04`), **`HISEvent`** (**`82.56 / 83.44 / 64.52`** HO, `p_holm=0.0013`), and $M_0$-supervised **`RPLM_SED^d`** (**`81.00 / 82.44 / 74.44`** HO, `p_holm=6.88e-06`).

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── docs/
│   ├── FRAG_SED_PAPER_DRAFT.md            # Complete journal-grade English manuscript (+ embedded Figs. 1–5 & Appendices A–E)
│   ├── FRAG_SED_PAPER_REVIEW_GUIDE_ZH.md  # Chinese review response ledger (R1–R3), defense Q&A & LaTeX roadmap
│   ├── FRAG_SED_Design.md                 # Method specification, pseudocode & verified results overview
│   ├── EXPERIMENT_RESULTS.md              # Multi-model, R2 & R3 summary report
│   ├── PAPER_TABLES_CANONICAL.md          # Frozen single-precision canonical paper Tables 1–13
│   ├── PAPER_OUTLINE_DRAFT.md             # Publication blueprint, prose outline & figure specs
│   ├── P0_P1_AUDIT_REPORT.md              # Statistical audit (864 sig rows, 170 systems, Families F1–F9)
│   ├── figures/                           # Publication-grade 300 DPI PNG + vector PDF figures (fig1..fig5 + fig_ch5_*)
│   ├── ABLATION_RESULTS_QWEN3_RERANKER.md # Full 96-config x 37-block ablation & calibration report
│   ├── CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md # Laya 114 Dev-10 + 56 Full-37 calibration & optimization report
│   ├── CALIBRATION_RESULTS_QWEN3_8B.md      # Qwen3-8B API 21 Dev-10 + 7 Full-37 calibration & SOTA report
│   ├── RESULTS_KEV_9B.md                  # Kev-9B (T4 4-bit, Laya optimal config) Full-37 & cross-day report
│   ├── RESULTS_CLEF_FLASH_9B.md           # Clef-Flash 9B (T4 4-bit, Laya optimal config) Full-37 & cross-day report
│   └── results/                           # Verified JSON/CSV/MD archives for tracked benchmark runs
│       ├── ablation_qwen3_reranker_0p6b/  # Reranker ablation/calibration CSVs, optimal per-block & cross-day JSONs
│       ├── calibration_laya_multilingual/ # Laya calibration CSV/MD/meta, optimal per-block & cross-day JSONs
│       ├── calibration_qwen3_8b/          # Qwen3-8B API calibration CSV/MD/meta, optimal/budget & cross-day JSONs
│       ├── ch5_supplements/               # Chapter 5 local tau/delta sweeps, GPU cold runtime & 5 peer-model archives
│       ├── internal_baselines/            # Cosine-threshold sweep, Oracle upper bound & pluggable Step-0 archives
│       ├── p0_p1_audit/                   # Pass-7 Wilcoxon + Holm-Bonferroni (`F1–F9`), MBB/LWO, effect sizes & cost CSV/JSONs
│       ├── paper_diagnostics/             # Cold-cache 3-block runtime, Full-37 exposure/propagation/errors & Cases 1–4
│       ├── p0_p1_gpu/                     # Colab GPU P0-2b, P0-4b & P1-2 runs, quantile diagnostics & GPU report
│       ├── p0_p1_qwen3_8b/                # Qwen3-8B P0/P1 API runs (repeats, anon, French prompt, post-pair)
│       ├── r2_gpu/                        # Completed Colab R2 GPU runs (96 files: E5 PairDSU/CoarseStress/Step0Grid & bge-m3 Full-37)
│       ├── r2_paper_hardening/            # R2 paper-hardening API runs (158 runs: causal ladder, coarse stress, 10-pt step0, variance, anon Dev-10 & bge-m3 Q5)
│       ├── r3_journal_revision/           # R3 journal revision runs (strict pre-call 5k/10k/20k + controlled evidence ablation)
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
│   ├── base_partitioners.py           # Pluggable Step-0 partitioners (2d_se, spherical_kmeans, hdbscan)
│   ├── baselines.py                   # CosineThresholdClient, non-deployable OracleDecisionClient & Dev calibrator
│   ├── reranker.py                    # Qwen3-Reranker (0.6B/8B) yes/no logit adapter, hysteresis & PairScoreCache
│   ├── local_verifiers.py             # Peer LLM (Llama-3.1-8B / Ollama DeepSeek-R1-8B) & Cross-Encoder adapters
│   ├── laya_client.py                 # laya-multilingual System-1 decision adapter & PairScoreCache
│   ├── kev_client.py                  # jaredpalmer/kev-9b BF16/4-bit System-1 adapter & PairScoreCache
│   ├── clef_client.py                 # Cloudflare/clef-flash 9B BF16/4-bit System-1 adapter & PairScoreCache
│   ├── summary.py                     # Configurable ClusterSummary (medoids-only / IDF keywords)
│   ├── llm_client.py                  # Ledger-backed LLM client & EN/FR/anonymized selector prompt Q
│   ├── data.py                        # SocialED (.npy) loader & chronological block splitter
│   ├── embeddings.py                  # Per-block frozen sentence embedding cache
│   ├── graph.py                       # Sparse k-NN semantic + attribute graph builder
│   ├── structural_entropy.py          # Agglomerative 2D Structural Entropy solver
│   ├── partition_cache.py             # Disk cache & permutation-invariant Step-0 manifest verifier
│   ├── ledger.py                      # Real-token accounting & replayable TokenLedger
│   ├── credentials.py                 # OpenAI-compatible provider credential reader
│   ├── metrics.py                     # O(N) AMI/NMI/ARI, Wilcoxon, bootstrap CI, weighted avg & cost summary
│   ├── pairwise_baseline.py           # Matched-budget boundary post-pair active clustering baseline
│   ├── cross_day.py                   # Zero-token sliding-window cross-day prototype linker (with oracle flags)
│   └── anonymizer.py                  # Anti-memorization anonymization & audit utilities
├── notebooks/
│   ├── FRAG_SED_P0_P1_GPU_Experiments_Colab.ipynb               # Self-contained GPU suite (P0-2b, P0-4b, P1-2 BGE-M3/E5)
│   ├── FRAG_SED_R2_GPU_Hardening_Colab.ipynb                    # Self-contained R2 GPU hardening suite (E5 & bge-m3 causal ladder, wo_cl, coarse stress)
│   ├── FRAG_SED_Qwen3_Reranker_0p6B_Ablation_Colab.ipynb        # Self-contained Colab ablation suite (Groups A–D)
│   ├── FRAG_SED_Qwen3_Reranker_0p6B_Calibration_Opt_Colab.ipynb # Threshold calibration & optimal search suite (Group E)
│   ├── FRAG_SED_Laya_Multilingual_Calibration_Opt_Colab.ipynb   # Laya 4-stage Dev-10 -> Full-37 calibration Colab suite
│   ├── FRAG_SED_Kev_9B_Colab.ipynb                              # Kev-9B (BF16 / 4-bit) Laya-config Colab runner
│   ├── FRAG_SED_Clef_Flash_9B_Colab.ipynb                       # Clef-Flash 9B (BF16 / 4-bit) Laya-config Colab runner
│   ├── FRAG_SED_Ch5_Cold_Runtime_Colab.ipynb                    # Chapter 5 T4 cold-cache benchmark (Step-0, Laya, 0.6B, Kev, Clef)
│   ├── FRAG_SED_Llama3_1_8B_Colab.ipynb                         # Peer LLM Colab runner (Llama-3.1-8B-Instruct, locked Q5)
│   ├── FRAG_SED_DeepSeek_R1_8B_Colab.ipynb                      # Peer LLM Colab runner (Ollama deepseek-r1:8b, locked Q5)
│   ├── FRAG_SED_BGE_Reranker_v2_M3_Colab.ipynb                  # Peer Reranker Colab runner (bge-reranker-v2-m3 + Dev-10)
│   ├── FRAG_SED_Mxbai_Rerank_Base_v2_Colab.ipynb                # Peer Reranker Colab runner (mxbai-rerank-base-v2 + Dev-10)
│   └── FRAG_SED_Qwen3_Reranker_8B_Colab.ipynb                   # Peer Reranker Colab runner (Qwen3-Reranker-8B NF4/BF16 + Dev-10)
├── scripts/
│   ├── run_frag_sed.py                    # Standalone API CLI runner (total-budget & --unbounded)
│   ├── run_internal_baselines.py          # Cosine-threshold, Oracle upper bound & pluggable Step-0 harness
│   ├── run_p0_p1_qwen3_8b.py              # Qwen3-8B P0/P1 API verification suite (FR prompt, repeats, anon, post-pair)
│   ├── run_r2_paper_hardening.py          # R2 paper-hardening runner (causal ladder, sched, anon Dev-10, variance, sens, coarse stress, step0 grid)
│   ├── run_p0_statistical_audit.py        # Reproducible Pass-7 audit (Holm-Bonferroni F1–F9, MBB/LWO, Dev-10 5-vs-3, Tables 1–13B)
│   ├── run_r3_journal_revision.py         # R3 journal revision suite (strict_budget_cap + single-factor evidence_mode ablations)
│   ├── generate_paper_figures.py          # Publication-grade 300 DPI PNG + vector PDF generator (docs/figures/fig1..fig5)
│   ├── generate_ch5_figures.py            # Chapter 5 sensitivity & 10-model efficiency figure generator (fig_ch5_*)
│   ├── run_ch5_supplements_local.py       # Chapter 5 local tau_lo / delta sweeps, coarse stress & Q5 cold runtime runner
│   ├── run_ch5_cold_runtime_gpu.py        # Chapter 5 Colab T4 cold-cache Step-0 & 4-model GPU runner
│   ├── run_ch5_peer_models_colab.py       # Chapter 5 peer-scale 5-model Colab runner (Llama-3.1, DeepSeek-R1, BGE, mxbai, Qwen3-Reranker-8B)
│   ├── run_efficiency_and_diagnostics.py  # Cold-cache Fig. 5 runtime, Full-37 exposure/error audit & Cases 1–4 replay
│   ├── run_ablation_reranker.py           # Full-dataset Qwen3-Reranker-0.6B ablation runner (Groups A–D)
│   ├── run_calibration_opt_reranker.py    # Threshold calibration, pure-medoids & optimal search runner (Group E)
│   ├── run_calibration_opt_laya.py        # Laya 4-stage leak-free hyperparameter search & calibration runner
│   ├── run_calibration_opt_qwen3_8b.py    # Qwen3-8B API leak-free prompt/k calibration & budget frontier runner
│   ├── run_kev_laya_config.py             # Kev-9B Full-37 runner reusing Laya optimal configuration
│   ├── run_clef_laya_config.py            # Clef-Flash 9B Full-37 runner reusing Laya optimal configuration
│   ├── build_p0_p1_colab_notebook.py      # Generator for the P0/P1 GPU Colab notebook
│   ├── build_r2_colab_notebook.py         # Generator for the R2 GPU hardening Colab notebook
│   ├── build_ch5_cold_runtime_colab_notebook.py # Generator for the Ch5 cold-runtime Colab notebook
│   ├── build_ch5_peer_models_colab_notebooks.py # Generator for the 5 peer-model Colab notebooks
│   ├── build_ablation_colab_notebook.py   # Generator for the Colab ablation notebook
│   ├── build_calibration_colab_notebook.py # Generator for the Reranker Colab calibration & optimal notebook
│   ├── build_laya_calibration_colab_notebook.py # Generator for the Laya Colab calibration notebook
│   ├── build_kev_colab_notebook.py        # Generator for the Kev-9B Colab notebook
│   └── build_clef_colab_notebook.py       # Generator for the Clef-Flash 9B Colab notebook
└── tests/
    └── test_frag_sed.py               # Offline unit tests for FRAG-SED, ablations & verifier/reranker caches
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
   python scripts/run_internal_baselines.py --dry-run
   python scripts/run_kev_laya_config.py --quantization auto
   python scripts/run_clef_laya_config.py --quantization auto
   ```
   Or open [FRAG_SED_Laya_Multilingual_Calibration_Opt_Colab.ipynb](notebooks/FRAG_SED_Laya_Multilingual_Calibration_Opt_Colab.ipynb), [FRAG_SED_Kev_9B_Colab.ipynb](notebooks/FRAG_SED_Kev_9B_Colab.ipynb), or [FRAG_SED_Clef_Flash_9B_Colab.ipynb](notebooks/FRAG_SED_Clef_Flash_9B_Colab.ipynb) in Google Colab.
7. **Run P0/P1 internal baselines, API robustness suite, statistical audit, or Colab GPU suite**:
   ```powershell
   python scripts/run_internal_baselines.py --dry-run
   python scripts/run_p0_p1_qwen3_8b.py --dry-run --suite all
   python scripts/run_p0_statistical_audit.py
   ```
   Or open the self-contained GPU P0/P1 suite ([FRAG_SED_P0_P1_GPU_Experiments_Colab.ipynb](notebooks/FRAG_SED_P0_P1_GPU_Experiments_Colab.ipynb), [Colab Drive Link](https://colab.research.google.com/drive/1CalNNybGqe9sVBD8IzOHK03sFejzchl1)) to execute pluggable Step-0 + `E5` (`P0-2b`), post-pair baseline × `E5` (`P0-4b`), and `BAAI/bge-m3` / `intfloat/multilingual-e5-large` (`P1-2`) on Colab GPUs.
8. **Run R2 paper-hardening suite (local `Qwen3-8B` API + Colab R2 GPU notebook)**:
   ```powershell
   python scripts/run_r2_paper_hardening.py --dry-run --suite all
   python scripts/run_p0_statistical_audit.py
   ```
   The companion R2 GPU hardening experiments (`96` Colab outputs already archived in [docs/results/r2_gpu/](docs/results/r2_gpu/), summary [R2_GPU_REPORT.md](docs/results/r2_gpu/R2_GPU_REPORT.md)) are reproducible via [FRAG_SED_R2_GPU_Hardening_Colab.ipynb](notebooks/FRAG_SED_R2_GPU_Hardening_Colab.ipynb), and their exported `BAAI/bge-m3` contexts power `python scripts/run_r2_paper_hardening.py --suite bge_m3_q5 --gpu-exports-dir results/r2_gpu/exports`.
9. **Run R3 journal-revision suite (`strict_budget_cap` + single-factor evidence ablation + 5 publication figures)**:
   ```powershell
   python scripts/run_r3_journal_revision.py --suite all --provider siliconflow --max-workers 6
   python scripts/run_p0_statistical_audit.py
   python scripts/generate_paper_figures.py
   ```
   Archived Full-37 pre-call gated (`0/37` recorded overshoots: `88.26 / 89.01 / 84.16` at `` `$0.012` `` calculated API cost) and representative-policy `evidence_mode` outputs live in [docs/results/r3_journal_revision/](docs/results/r3_journal_revision/), audited alongside `864` Holm-Bonferroni significance rows across `170` systems (`F1–F9`) in [docs/P0_P1_AUDIT_REPORT.md](docs/P0_P1_AUDIT_REPORT.md) and plotted in [docs/figures/](docs/figures/).

## Verified Experiment Results

All runs below use the Step-0 2D-SE pipeline on `Event2012` (`21` blocks, `48,587` posts, `all-MiniLM-L6-v2`) and `Event2018` (`16` blocks, `50,188` posts, `paraphrase-multilingual-MiniLM-L12-v2`; total `98,775` posts), reporting **AMI / NMI / ARI** (in %, macro-averaged across blocks). Primary evaluation ranks leak-free **Dev-10 selected** configurations strictly by held-out **Pooled-27 HO (`M_06+`)**, while post-hoc Full-37 findings and 4-bit zero-shot transfers are separated cleanly.

### 1. External SED Baselines (Literature Values) vs. Leak-Free FRAG-SED

Published external baseline numbers are cited verbatim from **HISEvent (`arXiv:2312.11891`)**, **RPLM-SED (`arXiv:2404.08263`)**, and **RagSEDE (`WWW '26`, `arXiv:2601.12035`)** on the exact same `Event2012 (M_1..M_21)` and `Event2018 (M_1..M_16)` block splits (`*` indicates known ground-truth $K_t^*$ or labels; see [docs/PAPER_TABLES_CANONICAL.md](docs/PAPER_TABLES_CANONICAL.md) Table 1B for protocol-separated `LHG` / `HyperSED` / `GraphHAM*` benchmarks):

| Method & Source | $M_0$ Labels / Known $K_t^*$? | `Event2012` Full | `Event2018` Full | **Pooled-27 HO (Primary)** | Pooled-37 Full |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `EventX` (`arXiv:2312.11891`, unsup. adapt.) | No / No | 17.33 / 60.24 / 9.33 | 16.38 / 44.94 / 6.31 | 17.33 / 55.37 / 7.67 | 16.92 / 53.62 / 8.03 |
| `PP-GCN` (`arXiv:2404.08263`) | Yes / Yes | 44.19 / 47.71 / 34.71 | 53.56 / 55.12 / 33.94 | 48.70 / 51.74 / 34.96 | 48.24 / 50.92 / 34.38 |
| `BERT*` (`arXiv:2312.11891`) | Pretrained / Yes | 61.00 / 64.52 / 29.86 | 47.06 / 48.69 / 22.31 | 55.52 / 58.48 / 26.26 | 54.97 / 57.68 / 26.59 |
| `KPGNN*` (`arXiv:2312.11891`) | Yes / Yes | 67.10 / 69.76 / 44.76 | 55.94 / 56.69 / 20.56 | 63.11 / 65.30 / 35.70 | 62.27 / 64.11 / 34.30 |
| `QSGNN*` (`arXiv:2312.11891`) | Yes / Yes | 68.52 / 71.05 / 45.05 | 57.50 / 59.12 / 21.75 | 64.30 / 66.63 / 36.26 | 63.76 / 65.89 / 34.97 |
| `CP-Tuning*` (`WSDM '23`, via `RagSEDE`) | Yes / Yes* | 75.81 / 77.81 / 48.62 | 57.44 / 58.75 / 29.50 | 67.67 / 69.56 / 41.48 | 67.86 / 69.57 / 40.35 |
| `PromptSED*` (`NN '25`, via `RagSEDE`) | Yes / Yes* | 78.81 / 80.57 / 52.95 | 61.88 / 63.25 / 33.19 | 71.59 / 73.37 / 45.19 | 71.49 / 73.08 / 44.41 |
| `FinEvent^d` (`arXiv:2404.08263`) | Yes / No | 77.67 / 78.76 / 64.52 | 63.25 / 67.94 / 50.31 | 70.22 / 73.56 / 56.81 | 71.43 / 74.08 / 58.38 |
| `SBERT*` (`arXiv:2312.11891`) | Pretrained / Yes | 77.29 / 79.24 / 44.62 | 67.69 / 68.69 / 35.12 | 74.48 / 76.19 / 40.93 | 73.14 / 74.68 / 40.51 |
| `RPLM_SED^d` (`arXiv:2404.08263`) | Yes / No | 86.33 / 87.86 / 82.19 | 75.38 / 75.94 / 67.31 | 81.00 / 82.44 / 74.44 | 81.59 / 82.70 / 75.76 |
| `HISEvent` (`arXiv:2312.11891`) | No / No | 81.67 / 82.67 / 62.90 | 80.81 / 81.50 / 62.25 | 82.56 / 83.44 / 64.52 | 81.30 / 82.16 / 62.62 |
| `RagSEDE` (`WWW '26`, `deepseek-r1:32b`) | No / No | 88.10 / 89.00 / 77.38 | 73.25 / 74.75 / 59.94 | 82.63 / 83.89 / 70.48 | 81.68 / 82.84 / 69.84 |
| **`FRAG-SED` Step 0 (`2D-SE`)** | No (Dev-0) / No | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 78.62 / 79.96 / 53.08 |
| `FRAG-SED × Qwen3-8B` (`Dev-0 Default`, `strict`) | No (Dev-0) / No | 86.36 / 87.63 / 72.49 | 78.38 / 79.29 / 66.67 | 84.68 / 85.84 / 71.63 | 82.91 / 84.02 / 69.97 |
| `FRAG-SED × Qwen3-Reranker-0.6B` (`A1 Dev-0`, T4 FP16) | No (Dev-0) / No | 87.49 / 88.64 / 76.35 | 79.33 / 80.18 / 69.86 | 86.18 / 87.22 / 77.36 | 83.96 / 84.98 / 73.54 |
| **`FRAG-SED × Qwen3-Reranker-0.6B` (`E5`, T4 FP16)** | No (+Dev-10) / No | 90.41 / 91.24 / 83.79 | 81.42 / 82.11 / 74.48 | 87.51 / 88.33 / 79.97 | 86.52 / 87.29 / 79.76 |
| **`FRAG-SED × Qwen3-8B` (`Pre-Call B=5k`, `0/37` Over)** | No (+Dev-10) / No | 89.47 / 90.30 / 82.43 | 82.12 / 82.75 / 78.25 | 88.26 / 89.01 / 84.16 | 86.29 / 87.03 / 80.62 |
| **`FRAG-SED × Qwen3-8B` (`Q5`, Soft $B=5\text{k}$)** | No (+Dev-10) / No | 89.79 / 90.60 / 83.59 | 82.00 / 82.65 / 77.98 | 88.57 / 89.30 / 85.11 | 86.42 / 87.16 / 81.17 |
| **`FRAG-SED × Qwen3-8B` (`Q5_optimal_full37`)** | No (+Dev-10) / No | **91.96 / 92.69 / 88.60** | **83.42 / 83.96 / 78.84** | **89.08 / 89.76 / 85.86** | **88.27 / 88.91 / 84.38** |

### 2. Decision Model Comparison (Track A: Leak-Free Native Precision vs. Track B: Zero-Shot 4-Bit Transfer)

- **Track A (Dev-10 Selected, Native Precision, Ranked by `Pooled-27 HO`)**:
  - `Qwen/Qwen3-8B` (`Q5_optimal_full37`: `inclusive_story, med=2, kw=0, k=1`): HO **`89.08 / 89.76 / 85.86`**, Full **`88.27 / 88.91 / 84.38`** (`628,306` tokens; `B=20k, sr=0.10` achieves **`89.05 / 89.71 / 85.83`** HO with `-43.3%` tokens vs default; `B=10k` reaches **`88.96 / 89.65 / 85.71`** HO).
  - `Qwen/Qwen3-Reranker-0.6B` (`E5_optimal_combined`: `med=2, kw=0, thr=0.05, k=4`, T4 FP16): HO **`87.51 / 88.33 / 79.97`**, Full **`86.52 / 87.29 / 79.76`** (`671,756` tokens; `B=20k` reaches `87.47 / 88.28 / 79.88` HO). *(Post-hoc Full-37 sensitivity points: `E3_nokw_t0p05_med3` reaches `88.08 / 88.87 / 83.13` HO and `86.94 / 87.69 / 81.87` Full in `140.8s` cold T4 cache; `E3_nokw_t0p05_k2` reaches `88.19 / 88.97 / 82.70` HO.)*
  - `convaiinnovations/laya-multilingual` (`L5_optimal_hysteresis` / `L5_optimal_unified`, 322M T4 FP32): HO **`83.29 / 84.45 / 64.64`** / `83.04 / 84.27 / 64.41`, Full `81.23 / 82.35 / 62.58` / `81.04 / 82.22 / 62.51` (`139,598` / `139,514` encoder tokens; post-hoc `L4_opt_wo_split`: `83.38 / 84.50 / 64.80` HO, `79,831` tokens).
- **Track B (Zero-Shot Laya Recipe Transfer, T4 4-bit `nf4_bf16`)**:
  - `jaredpalmer/kev-9b` (`K3_laya_opt_hysteresis` / `K2_laya_opt_unified`): HO **`84.95 / 85.99 / 71.18`** / `84.71 / 85.79 / 70.82`, Full `83.06 / 84.06 / 68.83` / `82.94 / 83.98 / 68.99` (`106,422` / `105,563` tokens; `K1_laya_opt_wo_split`: `84.98 / 85.99 / 71.24` HO, `56,919` tokens in `499.0s` cold cache).
  - `Cloudflare/clef-flash` (`C3_laya_opt_hysteresis` / `C2_laya_opt_unified`): HO **`84.33 / 85.42 / 68.95`** / `84.03 / 85.18 / 68.77`, Full `82.12 / 83.17 / 65.56` / `81.84 / 82.95 / 65.44` (`246,924` / `245,912` tokens; `C1_laya_opt_wo_split`: `84.32 / 85.37 / 68.92` HO, `142,666` tokens in `1,090.1s` cold cache).

> *Note on Token & Wall-Time Comparability*: Token counts use distinct model tokenizers (`Qwen3`, `mmBERT`, `Qwen3.5`) and wrapper lengths (`Clef` includes schema system framing), so token counts are comparable within a backend but **not** across architectures; `—` denotes cached/mixed replay runs rather than cold-cache runtime.

| Decision Model & Setting | Track | `Event2012` Full (AMI/NMI/ARI) | `Event2018` Full (AMI/NMI/ARI) | **Pooled-27 HO (Primary)** | Pooled-37 Full (AMI/NMI/ARI) | Calls (Sp/Mg) | In-Model Tokens | Cold Wall(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-8B` (`Q5_optimal_full37`: `inclusive_story, k=1`)** | A | **91.96 / 92.69 / 88.60** | **83.42 / 83.96 / 78.84** | **89.08 / 89.76 / 85.86** | **88.27 / 88.91 / 84.38** | 2,041 (881/1,160) | 628,306 | — |
| `Qwen/Qwen3-8B` (`Q5_opt_B20000_sr10`) | A | 91.90 / 92.60 / 88.39 | 83.13 / 83.66 / 78.41 | 89.05 / 89.71 / 85.83 | 88.11 / 88.74 / 84.07 | 1,320 (277/1,043) | 414,593 | — |
| `Qwen/Qwen3-8B` (`Q5_opt_B10000`) | A | 91.38 / 92.11 / 87.60 | 82.72 / 83.30 / 77.95 | 88.96 / 89.65 / 85.71 | 87.63 / 88.30 / 83.43 | 1,026 (277/749) | 313,303 | — |
| **`Qwen/Qwen3-Reranker-0.6B` (`E5_optimal_combined`)** | A | 90.41 / 91.24 / 83.79 | 81.42 / 82.11 / 74.48 | 87.51 / 88.33 / 79.97 | 86.52 / 87.29 / 79.76 | 1,437 (880/557) | 671,756 | — |
| `Qwen/Qwen3-Reranker-0.6B` Default (`A1`, T4 FP16) | A | 87.49 / 88.64 / 76.35 | 79.33 / 80.18 / 69.86 | 86.18 / 87.22 / 77.36 | 83.96 / 84.98 / 73.54 | 1,673 (880/793) | 1,018,829 | 165.4 |
| `Qwen/Qwen3-8B` Default (`strict`, JSON API) | A | 86.36 / 87.63 / 72.49 | 78.38 / 79.29 / 66.67 | 84.68 / 85.84 / 71.63 | 82.91 / 84.02 / 69.97 | 1,714 (881/833) | 731,895 | 2,544.5 |
| `laya-multilingual` (`L5_optimal_hysteresis`, T4 FP32) | A | 85.89 / 87.12 / 69.28 | 75.12 / 76.10 / 53.79 | 83.29 / 84.45 / 64.64 | 81.23 / 82.35 / 62.58 | 785 (447/338) | 139,598 | — |
| `laya-multilingual` (`choice`, `thr=0.50`, 322M) | A | 82.99 / 84.38 / 66.69 | 49.72 / 50.90 / 23.57 | 70.09 / 71.48 / 49.13 | 68.60 / 69.90 / 48.04 | 1,333 (880/453) | 999,166 | 67.5 |
| `jaredpalmer/kev-9b` (`K3_laya_opt_hysteresis`, T4 4-bit) | B | 86.96 / 88.08 / 71.73 | 77.93 / 78.78 / 65.03 | 84.95 / 85.99 / 71.18 | 83.06 / 84.06 / 68.83 | 740 (447/293) | 106,422 | — |
| `Cloudflare/clef-flash` (`C3_laya_opt_hysteresis`, T4 4-bit) | B | 86.86 / 87.99 / 71.65 | 75.89 / 76.85 / 57.57 | 84.33 / 85.42 / 68.95 | 82.12 / 83.17 / 65.56 | 779 (447/332) | 246,924 | — |
| *Sensitivity:* `Qwen3-Reranker` (`E3_nokw_t0p05_med3`) | *Post-hoc* | 90.89 / 91.71 / 86.78 | 81.74 / 82.43 / 75.42 | 88.08 / 88.87 / 83.13 | 86.94 / 87.69 / 81.87 | 1,459 (880/579) | 832,907 | 140.8 |
| *Sensitivity:* `kev-9b` (`K1_laya_opt_wo_split`, 4-bit) | *Post-hoc* | 87.00 / 88.08 / 71.74 | 77.92 / 78.73 / 65.10 | 84.98 / 85.99 / 71.24 | 83.07 / 84.04 / 68.87 | 292 (0/292) | 56,919 | 499.0 |
| *Sensitivity:* `clef-flash` (`C1_laya_opt_wo_split`, 4-bit) | *Post-hoc* | 86.85 / 87.95 / 71.61 | 75.81 / 76.72 / 57.41 | 84.32 / 85.37 / 68.92 | 82.08 / 83.09 / 65.47 | 337 (0/337) | 142,666 | 1,090.1 |
| Step 0 Only (`2D-SE`, $B=0$) | Ref | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 78.62 / 79.96 / 53.08 | 0 (0/0) | 0 | — |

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
### 4. P0 / P1 & R2 Paper-Hardening Audit, Statistical Significance & Diagnostics

All local (`158` R2 + R3 journal-revision runs + P0/P1 suites + Part A/B/C diagnostics) and Colab GPU (`P0/P1` + `96` R2 GPU files) verification tables are compiled under Pass-7 Holm-Bonferroni correction (`864` sig rows across `170` systems, Families `F1–F9`) in [docs/PAPER_TABLES_CANONICAL.md](docs/PAPER_TABLES_CANONICAL.md) (`Tables 1–13B`), [docs/P0_P1_AUDIT_REPORT.md](docs/P0_P1_AUDIT_REPORT.md), [docs/results/r2_gpu/R2_GPU_REPORT.md](docs/results/r2_gpu/R2_GPU_REPORT.md), [docs/results/r3_journal_revision/](docs/results/r3_journal_revision/), and [docs/results/paper_diagnostics/](docs/results/paper_diagnostics/):

- **Statistical Significance (`Pooled-27 HO`, Wilcoxon + 10,000-bootstrap 95% CI + Holm-Bonferroni `p_holm`)**: Zero-Dev defaults `Q_default` (`84.68 / 85.84 / 71.63`) and `A1` (`86.18 / 87.22 / 77.36`) already significantly beat `HISEvent` and `RPLM_SED^d` on **NMI** (`NMI p_holm <= 0.0415`), while `A1` beats `RagSEDE` across all metrics (`p_holm <= 0.0328`). Calibrated `Q5_optimal` (`89.08 / 89.76 / 85.86`, `` `$0.046` ``) decisively beats `Step0_2DSE` (`+8.32 AMI / +30.50 ARI, p_holm <= 6.88e-06`), `RagSEDE` (`+6.45 AMI / +15.38 ARI, AMI p_holm=3.02e-04 / ARI p_holm=0.0017`, `16/0/0` French sweep), `HISEvent` (`+6.52 AMI / +21.34 ARI, AMI p_holm=0.0013 / ARI p_holm=4.50e-04`), and `RPLM_SED^d` (`+8.08 AMI / +11.41 ARI, AMI p_holm=6.88e-06 / ARI p_holm=6.33e-04`), and improves over `IB_cosine_nosplit_t0p70` (`86.56 / 87.37 / 76.28`; `+2.52 AMI` raw `p=0.0174 / AMI p_holm=0.0522`, NMI `p_holm=0.0452`, Micro HO ARI **`84.12` vs `70.25`**) and `E5_reranker` (`+1.57 AMI, p=0.0176 / AMI p_holm=0.0522`). Under post-weighted micro-averaging, `E5` also outperforms `IB_cosine_best` on ARI (`77.87` vs `70.25`) while macro AMI is statistically tied (`+0.95, AMI p_holm=0.5460`). Furthermore, over all `98,775` posts (`Table 12`), `Q5_optimal` exposes only **`4.08%`** micro (`2.13%` without split; `1.70%` at $B=5\text{k}$) while net-improving **`+45,479`** unqueried posts (`+16.71` $\Delta\text{Micro-B}^3$, `0.049%` parse errors). On the 3-largest-block cold-cache benchmark (`RagSEDE` Fig. 5 protocol, `Table 11`), local GTX 1650 Step-0 + API execution finishes in **`470.74s`** (`Q5_optimal`) and **`163.49s`** (`Q5_B5k`), **`109.35s`** (`E3` cross-device T4+GTX1650 est.), and **`548.35s`** (`E5` @ local 4GB GTX 1650), compared against literature-reported timing on separate hardware for `RagSEDE 32B` (`25,560s`, dual RTX 6000 Ada) and `gpt-4o-mini` (`3,120s`).
- **3-Rung Matched-Budget Causal Ladder (`Table 3`, `B=20k/10k/5k`, `Q5` & `E5`)**: On `Q5`, Rung 1 (`PostPair Graph`: `79.62 / 80.20 / 80.52` HO AMI) vs Rung 2a (`Cluster DSU noCL`: collapses to `47.62 / 57.56 / 74.38`) vs Rung 2b (`Cluster DSU + CL`: `64.18 / 64.73 / 75.10`, `p_holm=2.97e-04` vs `noCL` at `20k`) vs Rung 3 (`FRAG-SED`: **`89.05 / 88.96 / 88.57` HO AMI**, **`85.83 / 85.71 / 85.11` HO ARI**) yields **`+13.47..+24.88` HO AMI / `+29.68..+39.20` ARI** over Rung 2b (`p_holm <= 3.34e-06`) and **`+8.05..+9.43` HO AMI** over Rung 1 (`p_holm <= 1.27e-06`). On GPU `E5` (`P0-4b` & `R2_GPU_PairDSU_E5`), Rung 2a collapses to `9.71` French AMI (`20k`), Rung 2b `+CL` (`blk_cl <= 15,327`) reaches `68.63–74.53`, and fragment-level `E5_reranker` (`87.51 / 79.97`) outperforms Rung 2b by `+12.98..+18.88` AMI (`p_holm <= 2.13e-05`) and Rung 1 by `+7.13..+8.01` AMI (`p_holm <= 6.90e-07`).
- **Component, Scheduling, Stress Safety & Step-0 Grid (`Tables 2, 7, 8, 9`)**: Under clean `2D-SE`, `Q5_wo_split` maintains `89.03 / 85.90` HO (`-45.6%` tokens, `` `$0.025` ``), while under **`coarse_kmeans` stress (`Table 8`)**, full `Step 1` splitting significantly helps across both `Q5` (`+1.41 AMI, p_holm=3.67e-05`) and `E5` (`+0.82 AMI, p_holm=0.0445`); on `noisy_2dse`, generative `Q5` still gains `+0.61 AMI / +0.94 ARI` (`p_holm=0.0029`) while permissive `E5 (0.05)` ties `wo_split` (`-0.08 / -0.69` NS). Orthogonal schedulers (`utility`, `cosine`, `size_only`) tie at single budgets and all decisively beat **5-seed Random** (`88.57/85.11` vs `83.82±0.35 / 67.44±1.24` at `B=5k`), while disabling budget rollover (`no_rollover`) yields identical `Q5` scores (`p=1.000`). On `Q5 (k=1)`, `kw=0/2/5` are statistically tied (`p_holm=1.000`, making `kw=0` a `-13%..-16%` token saver), and `k=4` exhibits list-order bias (`sim_asc`/`shuffle`: `-0.77/-1.02` AMI). Across the 11-point `Step-0` grid (`Table 9`), `Q5` spans `87.72–89.26` HO AMI while `E5` tightens into an `87.35–88.17` band (`0.82` spread); `Table 9B` diagnoses `Event2018 M_09` (`Q5_rubric_strict_k1` `76.22/61.60`, `net_fm=-42,808`) and calibrated vs uncalibrated budget monotonicity.
- **Pluggable Step-0 & Full-37 Strong Multilingual Embeddings (`Table 4A–4C`, `P0-2b`, `P1-2` & `R2_GPU_BGEM3`)**: On Full-37 (`P0-2b`), `FRAG-SED × E5` rescues `spherical_kmeans` (`61.94/17.22 -> 85.24/79.34` HO, `+62.12 ARI, p_holm=1.00e-07`) and `hdbscan` (`45.23/37.33 -> 79.48/74.34` HO, `p_holm=1.00e-07`), while `2D-SE` preserves top MiniLM accuracy (`87.51`) with `4.2x–24.3x` fewer tokens. Upgrading embeddings across all `37` blocks to `BAAI/bge-m3` (`tau_knn*=0.60`, `Table 4C`, `F8_BGEM3_Full37`) pushes local `0.6B E5` (`T4` `` `$0.014` ``) to the **new repository peak of `91.93 / 92.51 / 86.60` `Pooled-27 HO` (`91.42 / 85.18` Micro, `90.68 / 85.11` `P37`, `Event2018` HO-11 `93.67 / 93.93 / 90.98`, `p_holm=0.0297` vs `bge-m3 Cosine-Best`)**, while zero-recalibration transfer of `MiniLM`-tuned `Q5` reaches `90.69 / 91.24 / 84.78` HO (trailing `bge-m3 × E5` due to `-5.23M` French FM under `inclusive_story`). Under `multilingual-e5-large` anisotropy (`rand p50=0.8232`), `CosineThresholdClient` collapses (`2.79` Full AMI) yet `FRAG-SED × E5` maintains **`89.06 / 89.38 / 83.88` Full** (`90.25` HO-11, `p=9.77e-04`).
- **Multi-Source Variance & Leak-Free Dev-10 100% Anonymization (`Tables 5C–5D`)**: Across `HO-27`, independent `temp=0.0` repeats yield **`89.08 ± 0.000`**, `temp=0.3` 3-seed yields `89.07 ± 0.012 / 85.86 ± 0.023`, and 3 paraphrase prompts yield `89.06 ± 0.097 / 85.50 ± 0.529`; native French prompting matches English (`83.68` Full, `+0.26, p=0.3225`). Under 100.00% entity/hashtag/year/URL masking, leak-free `Dev-10` selects `balanced_subevent` for `pseudonym` (**`84.87 / 85.79 / 75.28` HO**, `p_holm=0.0055 / 1.02e-04` vs Step-0) and `strict` for `blind` (`81.51 / 82.97 / 62.67` HO, `p_holm=0.0013`), proving gains do not rely on entity memorization.

### 5. Peer-Scale Cross-Model Stability & Cold Runtime (10 Verifiers Across 3 Families)

All 10 `FRAG-SED` verifiers are evaluated under verified zero-cache cold execution (`pair_cache_hits = 0`) across Compact Decision (`322M`/`9B`), Cross-Encoder Rerankers (`0.5B`–`8B`), and Generative 8B LLMs (see [docs/results/ch5_supplements/peer_models/CH5_PEER_MODELS_SUMMARY.md](docs/results/ch5_supplements/peer_models/CH5_PEER_MODELS_SUMMARY.md) and [docs/PAPER_TABLES_CANONICAL.md](docs/PAPER_TABLES_CANONICAL.md) Table 14):

| Family | Verifier Model | Hardware & Prec. | `Event2012` Full-21 | `Event2018` Full-16 | **`Pooled-27 HO`** | `Pooled-37` Avg | Calls / Tokens | Verif Cold (`37`) | E2E (`37` / `3L`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Compact | `laya-multilingual` (`322M`) | Colab T4 (`FP32`) | 85.89 / 87.12 / 69.28 | 75.12 / 76.10 / 53.79 | 83.29 / 84.45 / 64.64 | 81.23 / 82.35 / 62.58 | 785 / 139,598 | **29.75s** | **223.57s / 43.81s** |
| Compact | `clef-flash` (`9B`) | Colab T4 (`NF4`) | 86.86 / 87.99 / 71.65 | 75.89 / 76.85 / 57.57 | 84.33 / 85.42 / 68.95 | 82.12 / 83.17 / 65.56 | 779 / 246,924 | 1,842.03s | 2,035.85s / 332.39s |
| Compact | `kev-9b` (`9B`) | Colab T4 (`NF4`) | 86.96 / 88.08 / 71.73 | 77.93 / 78.78 / 65.03 | 84.95 / 85.99 / 71.18 | 83.06 / 84.06 / 68.83 | **740 / 106,422** | 1,300.35s | 1,494.17s / 392.71s |
| Reranker | `mxbai-rerank-base-v2` (`0.5B`) | Colab T4 (`FP16`) | 86.91 / 87.93 / 77.15 | 74.52 / 75.27 / 65.02 | 82.63 / 83.60 / 72.40 | 81.55 / 82.46 / 71.91 | 1,339 / 616,007 | 67.10s | 260.92s / 46.74s |
| Reranker | `bge-reranker-v2-m3` (`0.56B`) | Colab T4 (`FP16`) | 88.17 / 89.18 / 77.88 | 79.36 / 80.14 / 70.28 | 86.31 / 87.23 / 77.68 | 84.36 / 85.27 / 74.60 | 1,518 / 355,937 | 39.61s | 233.43s / 44.30s |
| Reranker | `Qwen3-Reranker-0.6B` (`0.6B`) | Colab T4 (`FP16`) | 90.41 / 91.24 / 83.79 | 81.42 / 82.11 / 74.48 | 87.51 / 88.33 / 79.97 | 86.52 / 87.29 / 79.76 | 1,436 / 671,218 | 341.30s | 535.12s / 77.84s |
| Reranker | `Qwen3-Reranker-8B` (`8B`) | Colab T4 (`NF4`) | 90.37 / 91.20 / 84.14 | 82.59 / 83.20 / 77.27 | 88.35 / 89.10 / 82.86 | 87.01 / 87.74 / 81.17 | 1,434 / 667,579 | 6,133.20s | 6,327.02s / 830.02s |
| LLM | `Llama-3.1-8B-Instruct` (`8B`) | Colab T4 (`NF4`) | 90.14 / 90.98 / 83.80 | 75.60 / 76.29 / 60.10 | 85.18 / 85.98 / 76.02 | 83.86 / 84.63 / 73.55 | 1,820 / 550,318 | 4,925.66s | 5,119.48s / 715.15s |
| LLM | `DeepSeek-R1-8B` (`8B`) | Colab T4 (`GGUF`) | 87.37 / 88.51 / 75.02 | 80.36 / 81.14 / 71.45 | 85.73 / 86.77 / 74.79 | 84.34 / 85.32 / 73.47 | 2,759 / 831,556 | 966.12s | 1,159.94s / 174.66s |
| LLM | **`Qwen3-8B` (`8B`)** | API + GTX1650 | **91.96 / 92.69 / 88.60** | **83.42 / 83.96 / 78.84** | **89.08 / 89.76 / 85.86** | **88.27 / 88.91 / 84.38** | 2,037 / 626,512 | 332.46s conc. | 924.02s conc. / 291.76s |

- **Full Documentation**:
  - **Complete journal-grade English manuscript (+ embedded Figs. 1–5 & Appendices A–E)**: [docs/FRAG_SED_PAPER_DRAFT.md](docs/FRAG_SED_PAPER_DRAFT.md)
  - **Peer-scale 5-model Colab T4 supplement report (`Llama-3.1-8B`, `DeepSeek-R1-8B`, `bge-reranker-v2-m3`, `mxbai-rerank-base-v2`, `Qwen3-Reranker-8B`)**: [docs/results/ch5_supplements/peer_models/CH5_PEER_MODELS_SUMMARY.md](docs/results/ch5_supplements/peer_models/CH5_PEER_MODELS_SUMMARY.md)
  - **Chinese review response ledger (`R1–R3`), defense Q&A & LaTeX guide**: [docs/FRAG_SED_PAPER_REVIEW_GUIDE_ZH.md](docs/FRAG_SED_PAPER_REVIEW_GUIDE_ZH.md)
  - Method specification & pseudocode: [docs/FRAG_SED_Design.md](docs/FRAG_SED_Design.md)
  - Frozen single-precision canonical paper Tables 1–13: [docs/PAPER_TABLES_CANONICAL.md](docs/PAPER_TABLES_CANONICAL.md)
  - Publication-grade figures (300 DPI PNG + vector PDF): [docs/figures/](docs/figures/)
  - Publication blueprint & prose outline: [docs/PAPER_OUTLINE_DRAFT.md](docs/PAPER_OUTLINE_DRAFT.md)
  - Statistical significance (`864 sig rows, 170 systems, F1–F9`), MBB/LWO & budget audit: [docs/P0_P1_AUDIT_REPORT.md](docs/P0_P1_AUDIT_REPORT.md)
  - Cold-cache runtime, Full-37 exposure/error audit & qualitative cases: [docs/results/paper_diagnostics/](docs/results/paper_diagnostics/)
  - Colab R2 GPU hardening concise report: [docs/results/r2_gpu/R2_GPU_REPORT.md](docs/results/r2_gpu/R2_GPU_REPORT.md)
  - Colab GPU P0/P1 concise report: [docs/results/p0_p1_gpu/P0_P1_GPU_REPORT.md](docs/results/p0_p1_gpu/P0_P1_GPU_REPORT.md)
  - Multi-model & R2 hardening summary report: [docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md)
  - Qwen3-8B API calibration & SOTA report: [docs/CALIBRATION_RESULTS_QWEN3_8B.md](docs/CALIBRATION_RESULTS_QWEN3_8B.md)
  - All 96 Reranker ablation & calibration tables: [docs/ABLATION_RESULTS_QWEN3_RERANKER.md](docs/ABLATION_RESULTS_QWEN3_RERANKER.md)
  - Kev-9B (Laya optimal config) Full-37 & cross-day report: [docs/RESULTS_KEV_9B.md](docs/RESULTS_KEV_9B.md)
  - Clef-Flash 9B (Laya optimal config) Full-37 & cross-day report: [docs/RESULTS_CLEF_FLASH_9B.md](docs/RESULTS_CLEF_FLASH_9B.md)
  - Laya-multilingual calibration & hyperparameter search report: [docs/CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md](docs/CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md)
