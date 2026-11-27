# FRAG-SED: Fragment-Level Selective LLM Verification for Budget-Constrained Streaming Social Event Detection

Standalone reference implementation of **FRAG-SED**, combining plug-and-play **2D Structural Entropy (2D-SE)** initial fragmentation with a unified $k$-way selective LLM verification operator under block-level total token budgets or unbounded full verification.

## Method Highlights

1. **Plug-and-Play Unsupervised Base Partition (Step 0)**: Builds a sparse semantic + attribute message graph (`frag_sed/graph.py`) and solves 2D Structural Entropy (`frag_sed/structural_entropy.py`) to form compact initial fragments with zero LLM tokens.
2. **Total-Budget & Unbounded Dual Modes (`frag_sed/algorithm.py`)**:
   - **Total-Budget Mode (`total_budget >= 0`)**: Specifies only a block-level total token budget $B_{\text{total}}$ with zero per-call preflight estimation blockage and zero hard cosine/size cutoffs. Remaining tokens are deducted directly from actual billed usage (`prompt_tokens + completion_tokens`), cleanly returning the current partition once exhausted.
   - **A-Priori `2:8` Split:Merge Ratio (`split_ratio=0.20`)**: Because real-world social events span macro sub-events and diverse viewpoints, unsupervised fragments are predominantly over-split; hence Step 1 (Split Verification across all fragments with $|C| \ge 2$) is allocated 20% of $B_{\text{total}}$ by default (`2:8`), with unused split tokens seamlessly retained for Step 2 (Utility-Guided $k$-Way Merge Verification).
   - **Unbounded Mode (`total_budget=None` / `--unbounded`)**: Evaluates all splittable initial fragments and all valid candidate merge packs without budget truncation.

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── docs/
│   └── FRAG_SED_Design.md             # Full FRAG-SED specification & experimental plan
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
4. **Run with a block-level total budget (default `2:8` split:merge ratio)**:
   ```powershell
   python scripts/run_frag_sed.py --dataset Event2012 --blocks 2,3,4,5 --total-budget 20000 --split-ratio 0.20 --k 4
   ```
5. **Run in unbounded full-verification mode**:
   ```powershell
   python scripts/run_frag_sed.py --dataset Event2012 --blocks 2,3,4,5 --unbounded
   ```

See [docs/FRAG_SED_Design.md](docs/FRAG_SED_Design.md) for full algorithmic details, pseudocode, and experimental protocols.
