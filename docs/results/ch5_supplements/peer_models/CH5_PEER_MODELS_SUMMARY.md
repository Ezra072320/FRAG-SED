# FRAG-SED Peer-Scale Cross-Model Colab Supplement Summary

> Consolidated automatically from the 5 Colab Tesla T4 cold-cache archives under `docs/results/ch5_supplements/peer_models/`. All selected runs verified `pair_cache_hits = 0` (cold inference), locked structural defaults (`m_split=8, delta=0.12, tau_lo=0.50, max_keywords=0, max_medoids=2`), and leak-free `Dev-10` threshold selection (`{0.05, 0.15, 0.30, 0.50, 0.70, 0.85}`) for peer rerankers.

## 1. Detection Accuracy & Overhead Across the 5 Peer-Scale Verifiers

| Model Key | HuggingFace / Ollama ID | Family & Precision | `Dev-10` `thr` / Mode | `Event2012` Full-21 (`AMI / NMI / ARI`) | `Event2018` Full-16 (`AMI / NMI / ARI`) | `Pooled-27` HO (`AMI / NMI / ARI`) | `Pooled-37` Avg (`AMI / NMI / ARI`) | Calls | Tokens (`EN / FR / Total`) | Exposure | Verif Cold (`37` / `3L`) | E2E T4-Ref (`37` / `3L`) | Parse Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`mxbai_rerank_base_v2`](mxbai_rerank_base_v2/Ch5_peer_mxbai_rerank_base_v2_summary.md) | `mixedbread-ai/mxbai-rerank-base-v2` | Cross-Encoder (0.5B Qwen2) (`fp16`) | `thr=0.85` | 86.91 / 87.93 / 77.15 | 74.52 / 75.27 / 65.02 | 82.63 / 83.60 / 72.40 | 81.55 / 82.46 / 71.91 | 1,339 | 233,489 / 382,518 / 616,007 | 4.05% | 67.10s / 8.23s | 260.92s / 46.74s | 0 |
| [`bge_reranker_v2_m3`](bge_reranker_v2_m3/Ch5_peer_bge_reranker_v2_m3_summary.md) | `BAAI/bge-reranker-v2-m3` | Cross-Encoder (568M XLM-R) (`fp16`) | `thr=0.05` | 88.17 / 89.18 / 77.88 | 79.36 / 80.14 / 70.28 | 86.31 / 87.23 / 77.68 | 84.36 / 85.27 / 74.60 | 1,518 | 114,579 / 241,358 / 355,937 | 3.95% | 39.61s / 5.79s | 233.43s / 44.30s | 0 |
| [`qwen3_reranker_8b`](qwen3_reranker_8b/Ch5_peer_qwen3_reranker_8b_summary.md) | `Qwen/Qwen3-Reranker-8B` | Cross-Encoder (8B Qwen3) (`nf4_bf16`) | `thr=0.05` | 90.37 / 91.20 / 84.14 | 82.59 / 83.20 / 77.27 | 88.35 / 89.10 / 82.86 | 87.01 / 87.74 / 81.17 | 1,434 | 261,954 / 405,625 / 667,579 | 3.97% | 6,133.20s / 791.51s | 6,327.02s / 830.02s | 0 |
| [`llama31_8b`](llama31_8b/Ch5_peer_llama31_8b_summary.md) | `NousResearch/Meta-Llama-3.1-8B-Instruct` | Local Open-Weight LLM (8B HF) (`nf4_bf16`) | `Q5 locked` | 90.14 / 90.98 / 83.80 | 75.60 / 76.29 / 60.10 | 85.18 / 85.98 / 76.02 | 83.86 / 84.63 / 73.55 | 1,820 | 260,805 / 289,513 / 550,318 | 4.13% | 4,925.66s / 676.64s | 5,119.48s / 715.15s | 11 |
| [`deepseek_r1_8b`](deepseek_r1_8b/Ch5_peer_deepseek_r1_8b_summary.md) | `deepseek-r1:8b` | Local Reasoning LLM (Ollama 8B, mode=generate_raw_prefill) (`ollama_gguf`) | `generate_raw_prefill` | 87.37 / 88.51 / 75.02 | 80.36 / 81.14 / 71.45 | 85.73 / 86.77 / 74.79 | 84.34 / 85.32 / 73.47 | 2,759 | 320,488 / 511,068 / 831,556 | 4.00% | 966.12s / 136.15s | 1,159.94s / 174.66s | 0 |

## 2. Leak-Free `Dev-10` (`M_01..M_05`) Threshold Calibration Curves (Peer Rerankers)

| Reranker Model | `thr` | `Dev-10` 3-Met Avg | `Dev-10` (`AMI / NMI / ARI`) | Calls (`Dev-10`) | Tokens (`Dev-10`) | Selected? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bge_reranker_v2_m3` | 0.05 | 75.117 | 79.10 / 79.97 / 66.28 | 434 | 105,707 | **Yes** |
| `bge_reranker_v2_m3` | 0.15 | 74.183 | 78.36 / 79.25 / 64.94 | 475 | 129,883 | No |
| `bge_reranker_v2_m3` | 0.30 | 71.583 | 76.58 / 77.59 / 60.58 | 536 | 156,380 | No |
| `bge_reranker_v2_m3` | 0.50 | 70.077 | 75.70 / 76.79 / 57.74 | 582 | 179,415 | No |
| `bge_reranker_v2_m3` | 0.70 | 68.487 | 74.69 / 75.84 / 54.93 | 621 | 200,122 | No |
| `bge_reranker_v2_m3` | 0.85 | 66.943 | 73.65 / 74.91 / 52.27 | 671 | 221,614 | No |
| `mxbai_rerank_base_v2` | 0.05 | 54.130 | 58.38 / 59.26 / 44.75 | 326 | 133,683 | No |
| `mxbai_rerank_base_v2` | 0.15 | 57.103 | 62.41 / 63.29 / 45.61 | 333 | 136,333 | No |
| `mxbai_rerank_base_v2` | 0.30 | 63.010 | 67.72 / 68.54 / 52.77 | 335 | 140,464 | No |
| `mxbai_rerank_base_v2` | 0.50 | 68.250 | 72.27 / 73.08 / 59.40 | 342 | 144,551 | No |
| `mxbai_rerank_base_v2` | 0.70 | 71.293 | 74.54 / 75.34 / 64.00 | 346 | 151,202 | No |
| `mxbai_rerank_base_v2` | 0.85 | 76.200 | 78.65 / 79.39 / 70.56 | 369 | 173,197 | **Yes** |
| `qwen3_reranker_8b` | 0.05 | 81.357 | 83.39 / 84.07 / 76.61 | 411 | 202,705 | **Yes** |
| `qwen3_reranker_8b` | 0.15 | 77.797 | 81.23 / 81.99 / 70.17 | 435 | 231,014 | No |
| `qwen3_reranker_8b` | 0.30 | 75.557 | 79.78 / 80.62 / 66.27 | 455 | 248,920 | No |
| `qwen3_reranker_8b` | 0.50 | 73.970 | 78.64 / 79.53 / 63.74 | 479 | 274,953 | No |
| `qwen3_reranker_8b` | 0.70 | 72.933 | 77.73 / 78.69 / 62.38 | 517 | 320,139 | No |
| `qwen3_reranker_8b` | 0.85 | 71.577 | 76.67 / 77.71 / 60.35 | 567 | 370,005 | No |

## 3. Individual Report & JSON Archive Links

- `mxbai_rerank_base_v2`: [Summary Report](mxbai_rerank_base_v2/Ch5_peer_mxbai_rerank_base_v2_summary.md) | [Summary JSON](mxbai_rerank_base_v2/Ch5_peer_mxbai_rerank_base_v2_summary.json) | [Bundle Archive](mxbai_rerank_base_v2/Ch5_peer_mxbai_rerank_base_v2_bundle.tar.gz)
- `bge_reranker_v2_m3`: [Summary Report](bge_reranker_v2_m3/Ch5_peer_bge_reranker_v2_m3_summary.md) | [Summary JSON](bge_reranker_v2_m3/Ch5_peer_bge_reranker_v2_m3_summary.json) | [Bundle Archive](bge_reranker_v2_m3/Ch5_peer_bge_reranker_v2_m3_bundle.tar.gz)
- `qwen3_reranker_8b`: [Summary Report](qwen3_reranker_8b/Ch5_peer_qwen3_reranker_8b_summary.md) | [Summary JSON](qwen3_reranker_8b/Ch5_peer_qwen3_reranker_8b_summary.json) | [Bundle Archive](qwen3_reranker_8b/Ch5_peer_qwen3_reranker_8b_bundle.tar.gz)
- `llama31_8b`: [Summary Report](llama31_8b/Ch5_peer_llama31_8b_summary.md) | [Summary JSON](llama31_8b/Ch5_peer_llama31_8b_summary.json) | [Bundle Archive](llama31_8b/Ch5_peer_llama31_8b_bundle.tar.gz)
- `deepseek_r1_8b`: [Summary Report](deepseek_r1_8b/Ch5_peer_deepseek_r1_8b_summary.md) | [Summary JSON](deepseek_r1_8b/Ch5_peer_deepseek_r1_8b_summary.json) | [Bundle Archive](deepseek_r1_8b/Ch5_peer_deepseek_r1_8b_bundle.tar.gz)
- Consolidated JSON: [ch5_peer_models_consolidated.json](ch5_peer_models_consolidated.json)
