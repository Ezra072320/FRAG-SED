# FRAG-SED: Fragment-Level Selective LLM Verification for Budget-Constrained Streaming Social Event Detection

Standalone reference implementation of **FRAG-SED**, combining plug-and-play **2D Structural Entropy (2D-SE)** initial fragmentation with a unified $k$-way selective LLM verification operator under block-level total token budgets or unbounded full verification.

## Method Highlights

1. **Plug-and-Play Unsupervised Base Partition (Step 0)**: Builds a sparse semantic + attribute message graph (`frag_sed/graph.py`) and solves 2D Structural Entropy (`frag_sed/structural_entropy.py`) to form compact initial fragments with zero LLM tokens.
2. **Total-Budget & Unbounded Dual Modes (`frag_sed/algorithm.py`)**:
   - **Total-Budget Mode (`total_budget >= 0`)**: Specifies only a block-level total token budget $B_{\text{total}}$ with zero per-call preflight estimation blockage. Remaining tokens are deducted directly from actual billed usage (`prompt_tokens + completion_tokens`), cleanly returning the current partition once exhausted.
   - **A-Priori `2:8` Split:Merge Ratio & Selective Filtering (`split_ratio=0.20, tau_lo=0.50, m_split=8, delta=0.12`)**: Because real-world social events span macro sub-events and diverse viewpoints, unsupervised fragments are predominantly over-split; hence Step 1 (Split Verification across fragments with $|C| \ge m_{\text{split}}$ and $\mathrm{sep} \ge \delta$, sweeping $m_{\text{split}} \in \{2, 4, 8, 16, 32\}$) is allocated 20% of $B_{\text{total}}$ by default (`2:8`), with unused split tokens retained for Step 2 (Utility-Guided $k$-Way Merge Verification over candidate neighbors satisfying cosine $s_{ac} \ge \tau_{\text{lo}}$).
   - **Unbounded Mode (`total_budget=None` / `--unbounded`)**: Evaluates all split proposals passing `(m_split, delta)` and all merge candidate packs with $s_{ac} \ge \tau_{\text{lo}}$ without budget truncation.

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── docs/
│   ├── FRAG_SED_Design.md             # Full FRAG-SED specification, results summary & plan
│   ├── EXPERIMENT_RESULTS.md          # Per-block & aggregate report for default unbounded run
│   └── results/                       # Verified JSON outputs for tracked benchmark runs
│       ├── event2012_frag_sed_unbounded_t0p5_ms8_d0p12_results.json
│       └── event2018_frag_sed_unbounded_t0p5_ms8_d0p12_results.json
├── frag_sed/
│   ├── __init__.py                    # Package exports
│   ├── algorithm.py                   # Core FRAG-SED 3-step algorithm & CleanConstraintDSU
│   ├── summary.py                     # Compact ClusterSummary & IDF keyword extraction
│   ├── llm_client.py                  # Ledger-backed LLM client & unified selector prompt Q
│   ├── data.py                        # SocialED (.npy) loader & chronological block splitter
│   ├── embeddings.py                  # Per-block frozen sentence embedding cache
│   ├── graph.py                       # Sparse k-NN semantic + attribute graph builder
│   ├── structural_entropy.py          # Agglomerative 2D Structural Entropy solver
│   ├── partition_cache.py             # Disk cache for Step-0 2D-SE partitions
│   ├── ledger.py                      # Real-token accounting & replayable TokenLedger
│   ├── credentials.py                 # OpenAI-compatible provider credential reader
│   ├── metrics.py                     # Exact O(N) NMI/AMI/ARI, Micro/Macro-B3 & error audit
│   ├── cross_day.py                   # Zero-token sliding-window cross-day prototype linker
│   └── anonymizer.py                  # Query/E2E anonymization & memorization audit utilities
├── scripts/
│   └── run_frag_sed.py                # Standalone CLI runner (total-budget & --unbounded)
└── tests/
    └── test_frag_sed.py               # Offline unit tests for unbounded & 2:8 total-budget modes
```

## Quick Start

1. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
2. **Run offline unit tests**:
   ```powershell
   python tests/test_frag_sed.py
   ```
3. **Dry-run dataset blocks & Step-0 2D-SE fragments**:
   ```powershell
   python scripts/run_frag_sed.py --dataset Event2012 --blocks 2,3,4,5 --dry-run
   ```
4. **Run in unbounded full-verification mode (default `k=4, tau_lo=0.50, m_split=8, delta=0.12`)**:
   ```powershell
   python scripts/run_frag_sed.py --dataset Event2012 --blocks 2,3,4,5 --unbounded --k 4 --tau-lo 0.50 --m-split 8 --delta 0.12
   ```
5. **Run with a block-level total budget (default `2:8` split:merge ratio)**:
   ```powershell
   python scripts/run_frag_sed.py --dataset Event2012 --blocks 2,3,4,5 --total-budget 20000 --split-ratio 0.20 --k 4 --tau-lo 0.50 --m-split 8 --delta 0.12
   ```

## Verified Experiment Results

Completed unbounded baseline round (`--unbounded`, `k=4`, `tau_lo=0.50`, `m_split=8`, `delta=0.12`, `Qwen/Qwen3-8B` via `siliconflow`):

| Split | Blocks | ARI | NMI | AMI | Micro-B3 F1 | Macro-B3 F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Event2018` Full (`M_01..M_16`) | 16 | 66.67 | 79.29 | 78.38 | 76.38 | 75.89 |
| `Event2018` Held-Out (`M_06..M_16`) | 11 | 68.15 | 81.18 | 80.23 | 77.37 | 77.03 |
| `Event2012` Full (`M_01..M_21`) | 21 | 72.49 | 87.63 | 86.36 | 82.30 | 78.28 |
| `Event2012` Held-Out (`M_06..M_21`) | 16 | 74.02 | 89.05 | 87.73 | 83.49 | 77.34 |
| **Pooled 27 Held-Out** (`EN 16 + FR 11`) | 27 | 71.63 | 85.84 | 84.68 | 80.99 | 77.21 |
| **Pooled 37 Full** (`EN 21 + FR 16`) | 37 | 69.97 | 84.02 | 82.91 | 79.74 | 77.24 |

- **LLM Usage**: `Event2018` used `796` calls (`322` split / `474` merge) and `420,966` tokens (`1` parse error); `Event2012` used `918` calls (`559` split / `359` merge) and `310,929` tokens (`0` parse errors).
- See [docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md) for per-block breakdowns and [docs/FRAG_SED_Design.md](docs/FRAG_SED_Design.md) for full algorithmic details, pseudocode, and experimental protocols.
