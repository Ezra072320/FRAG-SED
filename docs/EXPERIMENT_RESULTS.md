# FRAG-SED 主实验与分区块结果报告（AMI / NMI / ARI）

> **说明**：本文档汇总当前已完成的五类裁决后端全量主实验与横向选型结果，并提供本地单卡最优对照（`Qwen/Qwen3-Reranker-0.6B` `E3_nokw_t0p05_med3`）与对话大模型默认基准（`Qwen/Qwen3-8B`）的逐区块明细；所有聚类质量指标统一仅保留 **AMI / NMI / ARI**（百分制 %，按块宏平均）。五模型各自完整报告见：[CALIBRATION_RESULTS_QWEN3_8B.md](CALIBRATION_RESULTS_QWEN3_8B.md)（`Qwen/Qwen3-8B`，21 Dev-10 + 7 Full-37）、[ABLATION_RESULTS_QWEN3_RERANKER.md](ABLATION_RESULTS_QWEN3_RERANKER.md)（`Qwen3-Reranker-0.6B`，96 组消融）、[RESULTS_KEV_9B.md](RESULTS_KEV_9B.md)（`jaredpalmer/kev-9b`，沿用 Laya 配方 Full-37 + 跨天链接）、[RESULTS_CLEF_FLASH_9B.md](RESULTS_CLEF_FLASH_9B.md)（`Cloudflare/clef-flash` 9B，沿用 Laya 配方 Full-37 + 跨天链接）与 [CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md](CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md)（`laya-multilingual`，114 Dev-10 + 56 Full-37）。

---

## 1. 主实验配置与总体对比

- **公共结构超参数**：默认配置为 `total_budget = None`（`--unbounded`）、`m_split = 8`、`delta = 0.12`、`tau_lo = 0.50`、`k = 4`、`split_ratio = 0.20`；各后端校准/推荐配方分别采用：`Qwen3-8B` (`Q5_optimal_full37`: `inclusive_story, med=2, kw=0, k=1`)、`Qwen3-Reranker-0.6B` (`E3_nokw_t0p05_med3`: `med=3, kw=0, thr=0.05, k=4` 或低耗 `k=2`)、`laya-multilingual` (`L4_opt_wo_split`: `score/clean, med=1, kw=0, thr=0.70, tau_lo=0.70, k=2, w/o Split`)、`kev-9b`（`K1_laya_opt_wo_split`，直接沿用 Laya 最优配方，T4 `nf4_bf16`, `T=2.1936`）与 `clef-flash`（`C3_laya_opt_hysteresis` / `C1_laya_opt_wo_split`，沿用 Laya 最优配方，T4 `nf4_bf16`, `max_length=16384`）。
- **冻结句向量编码器**：
  - `Event2018` (`M_01..M_16`, 16 blocks)：`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  - `Event2012` (`M_01..M_21`, 21 blocks)：`sentence-transformers/all-MiniLM-L6-v2`
- **归档结果文件**：
  - `Qwen/Qwen3-8B` 全局最优（`Q5_optimal_full37`）与预算前沿：[Q5_optimal_full37 (`Event2018`)](results/calibration_qwen3_8b/Q5_optimal_full37_event2018.json)、[Q5_optimal_full37 (`Event2012`)](results/calibration_qwen3_8b/Q5_optimal_full37_event2012.json)、[Q5_opt_B20000_sr10 (`Event2018`)](results/calibration_qwen3_8b/Q5_opt_B20000_sr10_event2018.json)、[Q5_opt_B20000_sr10 (`Event2012`)](results/calibration_qwen3_8b/Q5_opt_B20000_sr10_event2012.json)、[Q5_opt_B10000 (`Event2018`)](results/calibration_qwen3_8b/Q5_opt_B10000_event2018.json)、[Q5_opt_B10000 (`Event2012`)](results/calibration_qwen3_8b/Q5_opt_B10000_event2012.json)、[Q5_opt_B5000 (`Event2018`)](results/calibration_qwen3_8b/Q5_opt_B5000_event2018.json)、[Q5_opt_B5000 (`Event2012`)](results/calibration_qwen3_8b/Q5_opt_B5000_event2012.json)
  - `Qwen/Qwen3-8B` 默认：[event2018_frag_sed_unbounded_t0p5_ms8_d0p12_results.json](results/event2018_frag_sed_unbounded_t0p5_ms8_d0p12_results.json)、[event2012_frag_sed_unbounded_t0p5_ms8_d0p12_results.json](results/event2012_frag_sed_unbounded_t0p5_ms8_d0p12_results.json)
  - `Qwen/Qwen3-Reranker-0.6B` 最优（`E3_nokw_t0p05_med3`）：[E3_nokw_t0p05_med3_event2018.json](results/ablation_qwen3_reranker_0p6b/E3_nokw_t0p05_med3_event2018.json)、[E3_nokw_t0p05_med3_event2012.json](results/ablation_qwen3_reranker_0p6b/E3_nokw_t0p05_med3_event2012.json)
  - `Qwen/Qwen3-Reranker-0.6B` 默认（`A1`）：[event2018_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json](results/event2018_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json)、[event2012_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json](results/event2012_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json)
  - `jaredpalmer/kev-9b`（沿用 Laya 配方，T4 `nf4_bf16`）：[K1_laya_opt_wo_split (`Event2018`)](results/kev_9b_laya_config/K1_laya_opt_wo_split_event2018.json)、[K1_laya_opt_wo_split (`Event2012`)](results/kev_9b_laya_config/K1_laya_opt_wo_split_event2012.json)、[K2_laya_opt_unified (`Event2018`)](results/kev_9b_laya_config/K2_laya_opt_unified_event2018.json)、[K2_laya_opt_unified (`Event2012`)](results/kev_9b_laya_config/K2_laya_opt_unified_event2012.json)、[K3_laya_opt_hysteresis (`Event2018`)](results/kev_9b_laya_config/K3_laya_opt_hysteresis_event2018.json)、[K3_laya_opt_hysteresis (`Event2012`)](results/kev_9b_laya_config/K3_laya_opt_hysteresis_event2012.json)
  - `Cloudflare/clef-flash`（沿用 Laya 配方，T4 `nf4_bf16`）：[C3_laya_opt_hysteresis (`Event2018`)](results/clef_flash_9b_laya_config/C3_laya_opt_hysteresis_event2018.json)、[C3_laya_opt_hysteresis (`Event2012`)](results/clef_flash_9b_laya_config/C3_laya_opt_hysteresis_event2012.json)、[C1_laya_opt_wo_split (`Event2018`)](results/clef_flash_9b_laya_config/C1_laya_opt_wo_split_event2018.json)、[C1_laya_opt_wo_split (`Event2012`)](results/clef_flash_9b_laya_config/C1_laya_opt_wo_split_event2012.json)、[C2_laya_opt_unified (`Event2018`)](results/clef_flash_9b_laya_config/C2_laya_opt_unified_event2018.json)、[C2_laya_opt_unified (`Event2012`)](results/clef_flash_9b_laya_config/C2_laya_opt_unified_event2012.json)
  - `laya-multilingual` 最优与校准归档：[L4_opt_wo_split (`Event2018`)](results/calibration_laya_multilingual/L4_opt_wo_split_event2018.json)、[L4_opt_wo_split (`Event2012`)](results/calibration_laya_multilingual/L4_opt_wo_split_event2012.json)、[L5_optimal_unified (`Event2018`)](results/calibration_laya_multilingual/L5_optimal_unified_event2018.json)、[L5_optimal_unified (`Event2012`)](results/calibration_laya_multilingual/L5_optimal_unified_event2012.json)、[L1_base_noul_t0p50 (`Event2018`)](results/calibration_laya_multilingual/L1_base_noul_t0p50_event2018.json)、[L1_base_noul_t0p50 (`Event2012`)](results/calibration_laya_multilingual/L1_base_noul_t0p50_event2012.json)
  - `laya-multilingual` 默认（`choice`）：[event2018_frag_sed_laya_multilingual_choice_unbounded_t0p5_ms8_d0p12_results.json](results/event2018_frag_sed_laya_multilingual_choice_unbounded_t0p5_ms8_d0p12_results.json)、[event2012_frag_sed_laya_multilingual_choice_unbounded_t0p5_ms8_d0p12_results.json](results/event2012_frag_sed_laya_multilingual_choice_unbounded_t0p5_ms8_d0p12_results.json)

### 1.1 跨模型汇总对比（AMI / NMI / ARI）

| 裁决模型与配置 | 切分范围 | 区块数 | AMI | NMI | ARI | Calls (Sp/Mg) | Tokens | Wall(s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-8B` 最优 (`Q5_optimal_full37: inclusive_story, med=2, kw=0, k=1`)** | `Event2018` 全量 (`M_01..M_16`) | 16 | **83.42** | **83.96** | **78.84** | 1,035 (322/713) | 355,502 | — |
| **`Qwen/Qwen3-8B` 最优 (`Q5_optimal_full37: inclusive_story, med=2, kw=0, k=1`)** | `Event2018` 留出 (`M_06..M_16`) | 11 | **84.55** | **85.11** | **80.40** | — | — | — |
| **`Qwen/Qwen3-8B` 最优 (`Q5_optimal_full37: inclusive_story, med=2, kw=0, k=1`)** | `Event2012` 全量 (`M_01..M_21`) | 21 | **91.96** | **92.69** | **88.60** | 1,006 (559/447) | 272,804 | — |
| **`Qwen/Qwen3-8B` 最优 (`Q5_optimal_full37: inclusive_story, med=2, kw=0, k=1`)** | `Event2012` 留出 (`M_06..M_21`) | 16 | **92.19** | **92.96** | **89.61** | — | — | — |
| **`Qwen/Qwen3-8B` 最优 (`Q5_optimal_full37`，全场 #1)** | **Pooled-27 留出 / Pooled-37 全量** | 27 / 37 | **89.08 / 88.27** | **89.76 / 88.91** | **85.86 / 84.38** | 2,041 (881/1,160) | 628,306 | — |
| `Qwen/Qwen3-8B` 预算优解 (`Q5_opt_B20000_sr10`, 省 43.3% tok) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 89.05 / 88.11 | 89.71 / 88.74 | 85.83 / 84.07 | 1,320 (277/1,043) | 414,593 | — |
| `Qwen/Qwen3-8B` 低耗优解 (`Q5_opt_B10000`, 省 57.2% tok) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 88.96 / 87.63 | 89.65 / 88.30 | 85.71 / 83.43 | 1,026 (277/749) | 313,303 | — |
| `Qwen/Qwen3-Reranker-0.6B` 最优 (`med=3, kw=0, thr=0.05`) | `Event2018` 全量 (`M_01..M_16`) | 16 | 81.74 | 82.43 | 75.42 | 669 (322/347) | 539,176 | 84.1 |
| `Qwen/Qwen3-Reranker-0.6B` 最优 (`med=3, kw=0, thr=0.05`) | `Event2018` 留出 (`M_06..M_16`) | 11 | 83.61 | 84.31 | 78.26 | — | — | — |
| `Qwen/Qwen3-Reranker-0.6B` 最优 (`med=3, kw=0, thr=0.05`) | `Event2012` 全量 (`M_01..M_21`) | 21 | 90.89 | 91.71 | 86.78 | 790 (558/232) | 293,731 | 56.7 |
| `Qwen/Qwen3-Reranker-0.6B` 最优 (`med=3, kw=0, thr=0.05`) | `Event2012` 留出 (`M_06..M_21`) | 16 | 91.15 | 92.01 | 86.48 | — | — | — |
| `Qwen/Qwen3-Reranker-0.6B` 最优 (`E3_nokw_t0p05_med3`) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 88.08 / 86.94 | 88.87 / 87.69 | 83.13 / 81.87 | 1,459 (880/579) | 832,907 | 140.8 |
| `Qwen/Qwen3-Reranker-0.6B` 低耗优解 (`med=2, kw=0, thr=0.05, k=2`) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 88.19 / 86.79 | 88.97 / 87.53 | 82.70 / 80.90 | 1,710 (880/830) | 665,724 | — |
| `Qwen/Qwen3-Reranker-0.6B` 默认 (`A1: med=2, kw=5, thr=0.50`) | `Event2018` 全量 / 留出 | 16 / 11 | 79.33 / 82.17 | 80.18 / 83.01 | 69.86 / 76.00 | 806 (322/484) | 663,948 | 100.2 |
| `Qwen/Qwen3-Reranker-0.6B` 默认 (`A1: med=2, kw=5, thr=0.50`) | `Event2012` 全量 / 留出 | 21 / 16 | 87.49 / 88.95 | 88.64 / 90.12 | 76.35 / 78.29 | 867 (558/309) | 354,881 | 65.1 |
| `Qwen/Qwen3-Reranker-0.6B` 默认 (`A1`) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 86.18 / 83.96 | 87.22 / 84.98 | 77.36 / 73.54 | 1,673 (880/793) | 1,018,829 | 165.4 |
| `kev-9b` (`K1_laya_opt_wo_split`, T4 4-bit, `score, med=1, kw=0, thr=0.70, w/o Split`) | `Event2018` 全量 / 留出 | 16 / 11 | 77.92 / 80.28 | 78.73 / 81.10 | 65.10 / 69.11 | 175 (0/175) | **39,841** | 335.8 |
| `kev-9b` (`K1_laya_opt_wo_split`, T4 4-bit, `score, med=1, kw=0, thr=0.70, w/o Split`) | `Event2012` 全量 / 留出 | 21 / 16 | 87.00 / 88.22 | 88.08 / 89.34 | 71.74 / 72.70 | 117 (0/117) | **17,078** | 163.2 |
| **`kev-9b` (`K1_laya_opt_wo_split`, 最低消耗)** | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 84.98 / 83.07 | 85.99 / 84.04 | 71.24 / 68.87 | **292 (0/292)** | **56,919** | 499.0 |
| `kev-9b` 滞回完整 (`K3_laya_opt_hysteresis: st=0.35, ms=32, d=0.18`) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 84.95 / 83.06 | 85.99 / 84.06 | 71.18 / 68.83 | 740 (447/293) | 106,422 | — |
| `kev-9b` 统一拆分 (`K2_laya_opt_unified: ms=32, d=0.18`) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 84.71 / 82.94 | 85.79 / 83.98 | 70.82 / 68.99 | 737 (447/290) | 105,563 | — |
| `Qwen/Qwen3-8B` 默认 (JSON API, `med=2, kw=5`) | `Event2018` 全量 / 留出 | 16 / 11 | 78.38 / 80.23 | 79.29 / 81.18 | 66.67 / 68.15 | 796 (322/474) | 420,966 | 1,291.1 |
| `Qwen/Qwen3-8B` 默认 (JSON API, `med=2, kw=5`) | `Event2012` 全量 / 留出 | 21 / 16 | 86.36 / 87.73 | 87.63 / 89.05 | 72.49 / 74.02 | 918 (559/359) | 310,929 | 1,253.4 |
| `Qwen/Qwen3-8B` 默认 (JSON API) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 84.68 / 82.91 | 85.84 / 84.02 | 71.63 / 69.97 | 1,714 (881/833) | 731,895 | 2,544.5 |
| `clef-flash` (`C3_laya_opt_hysteresis`, T4 4-bit, `st=0.35, ms=32, d=0.18`) | `Event2018` 全量 / 留出 | 16 / 11 | 75.89 / 78.89 | 76.85 / 79.85 | 57.57 / 63.62 | 385 (170/215) | 144,273 | 83.8 |
| `clef-flash` (`C3_laya_opt_hysteresis`, T4 4-bit, `st=0.35, ms=32, d=0.18`) | `Event2012` 全量 / 留出 | 21 / 16 | 86.86 / 88.08 | 87.99 / 89.24 | 71.65 / 72.61 | 394 (277/117) | 102,651 | 62.8 |
| `clef-flash` 滞回完整 (`C3_laya_opt_hysteresis`, 组内 #1) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 84.33 / 82.12 | 85.42 / 83.17 | 68.95 / 65.56 | 779 (447/332) | 246,924 | 146.5 |
| `clef-flash` 纯合并 (`C1_laya_opt_wo_split`, `w/o Split`) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 84.32 / 82.08 | 85.37 / 83.09 | 68.92 / 65.47 | 337 (0/337) | 142,666 | 1,090.1 |
| `clef-flash` 统一拆分 (`C2_laya_opt_unified`, `ms=32, d=0.18`) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 84.03 / 81.84 | 85.18 / 82.95 | 68.77 / 65.44 | 779 (447/332) | 245,912 | 1,590.5 |
| `laya-multilingual` 全量最优 (`L4_opt_wo_split: score, med=1, kw=0, thr=0.70, tau=0.70, k=2, w/o Split`) | `Event2018` 全量 / 留出 | 16 / 11 | 75.27 / 77.66 | 76.20 / 78.62 | 54.35 / 57.14 | 211 (0/211) | 57,032 | — |
| `laya-multilingual` 全量最优 (`L4_opt_wo_split: score, med=1, kw=0, thr=0.70, tau=0.70, k=2, w/o Split`) | `Event2012` 全量 / 留出 | 21 / 16 | 86.01 / 87.31 | 87.20 / 88.54 | 69.48 / 70.06 | 124 (0/124) | 22,799 | — |
| `laya-multilingual` 全量最优 (`L4_opt_wo_split`) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 83.38 / 81.36 | 84.50 / 82.44 | 64.80 / 62.94 | 335 (0/335) | 79,831 | — |
| `laya-multilingual` 滞回完整架构 (`L5_optimal_hysteresis: st=0.35, ms=32, d=0.18`) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 83.29 / 81.23 | 84.45 / 82.35 | 64.64 / 62.58 | 785 (447/338) | 139,598 | — |
| `laya-multilingual` 防泄漏优解 (`L5_optimal_unified`) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 83.04 / 81.04 | 84.27 / 82.22 | 64.41 / 62.51 | 788 (447/341) | 139,514 | — |
| `laya-multilingual` 默认 `noul` (`L1_base_noul_t0p50`, `thr=0.50`) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 71.89 / 69.97 | 73.06 / 71.08 | 55.23 / 52.61 | 1,266 (880/386) | 965,748 | — |
| `laya-multilingual` (`choice`, `thr=0.50`) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 70.09 / 68.60 | 71.48 / 69.90 | 49.13 / 48.04 | 1,333 (880/453) | 999,166 | 67.5 |
| Step 0 Only (`2D-SE`, $B=0$) | Pooled-27 留出 / Pooled-37 全量 | 27 / 37 | 80.76 / 78.62 | 82.16 / 79.96 | 55.35 / 53.08 | 0 (0/0) | 0 | — |

> 注：`Wall(s)` 标 `—` 表示依托持久化缓存的校准/复现运行（`Q5_optimal_full37` 混合缓存与 1,474 次实时 API 调用实测耗时 `257.3s + 272.4s = 529.7s`；`Kev-9B` 在 T4 `nf4_bf16` 上 `K1` 冷缓存耗时 `499.0s`、`K1..K3` 合计 `1,488.5s`；`Clef-Flash 9B` 在 T4 `nf4_bf16` 上 `C1` 冷缓存耗时 `1,090.1s`、`C1..C3` 合计 `2,827.2s`；Laya Stage 0–3 在 Colab T4 共耗时 `2,303.1s`）。各模型完整筛选/消融表与最优逐块明细请见 [CALIBRATION_RESULTS_QWEN3_8B.md](CALIBRATION_RESULTS_QWEN3_8B.md)、[ABLATION_RESULTS_QWEN3_RERANKER.md](ABLATION_RESULTS_QWEN3_RERANKER.md)、[RESULTS_KEV_9B.md](RESULTS_KEV_9B.md)、[RESULTS_CLEF_FLASH_9B.md](RESULTS_CLEF_FLASH_9B.md) 与 [CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md](CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md)。

### 1.2 五类裁决后端综合排名、跨天链接（`M_06+`）与选型总览

| 排名 / 定位 | 模型与最佳配置 | `Event2012` Full | `Event2018` Full | Pooled-27 HO | Pooled-37 Full (`3-Mean`) | Calls / Tokens | 跨天 `M_06+` (FR `proto_attr@0.85` ; EN `proto@0.90`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1 全局 SOTA（API LLM）** | **`Qwen/Qwen3-8B` (`Q5_optimal_full37`)** | **91.96 / 92.69 / 88.60** | **83.42 / 83.96 / 78.84** | **89.08 / 89.76 / 85.86** | **88.27 / 88.91 / 84.38** (**87.19**) | 2,041 / 628,306 | **84.78 / 68.83** ; **92.34 / 84.36** |
| **#2 本地单卡性价比 SOTA** | **`Qwen/Qwen3-Reranker-0.6B` (`E3_nokw_t0p05_med3`)** | 90.89 / 91.71 / 86.78 | 81.74 / 82.43 / 75.42 | 88.08 / 88.87 / 83.13 | 86.94 / 87.69 / 81.87 (85.50) | 1,459 / 832,907 | `A1`: 83.92 / 69.91 ; `E5`: 91.21 / 73.92 |
| **#3 最低 Token System-1** | **`jaredpalmer/kev-9b` (`K1_laya_opt_wo_split`, T4 4-bit)** | 87.00 / 88.08 / 71.74 | 77.92 / 78.73 / 65.10 | 84.98 / 85.99 / 71.24 | 83.07 / 84.04 / 68.87 (78.66) | **292 / 56,919** | 83.31 / 67.03 ; 89.05 / 50.84 |
| **#4 滞回受益型 System-1** | **`Cloudflare/clef-flash` (`C3_laya_opt_hysteresis`, T4 4-bit)** | 86.86 / 87.99 / 71.65 | 75.89 / 76.85 / 57.57 | 84.33 / 85.42 / 68.95 | 82.12 / 83.17 / 65.56 (76.95) | 779 / 246,924 | 82.05 / 59.93 ; 88.79 / 51.21 (`C1`: 88.85 / 51.19) |
| **#5 超轻量端侧 System-1** | **`convaiinnovations/laya-multilingual` (`L4_opt_wo_split`, 322M)** | 86.01 / 87.20 / 69.48 | 75.27 / 76.20 / 54.35 | 83.38 / 84.50 / 64.80 | 81.36 / 82.44 / 62.94 (75.58) | 335 / 79,831 | `L5`: 80.50 / 49.58 ; 88.12 / 49.36 |
| *零验证基线* | *Step 0 Only (`2D-SE`, `B=0`)* | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 78.62 / 79.96 / 53.08 (70.55) | 0 / 0 | 79.24 / 46.90 ; 86.29 / 39.43 |

- **跨五类模型普适结论**：
  1. **纯代表帖（`max_keywords = 0`）普遍显著提点并省 Token**：在 Reranker、Qwen3-8B API 与 Laya / Kev / Clef System-1 全部五类架构上，去除碎片 IDF 关键词噪声均一致带来正向精度收益与输入缩减。
  2. **校准后模型均超越无验证基线与未经校准的重模型**：专精调优的 `Qwen3-8B`（`88.27` AMI / `84.38` ARI）与 `Qwen3-Reranker-0.6B`（`86.94 / 81.87`）主导精度上限；而在相同 Laya 保守配置（`thr=0.70, tau_lo=0.70, k=2`）及 T4 4-bit 条件下，9B 原生多语言底座的 **`Kev-9B`**（`83.07`，仅 `56,919` tok）与 **`Clef-Flash 9B`**（`82.12`）均显著优于 322M 的 `laya-multilingual`（`81.36`），其中 `Kev-9B` 更以不足默认 `Qwen3-8B`（`731,895` tok）**`8%`** 的 Token 反超其默认 AMI/NMI。
  3. **拆合滞回与受限预算调度稳健有效**：`2:8` 软配比与效用优先调度在极端紧预算（`B=5k`）下仍保留绝大部分合并收益；`split_threshold = 0.35` 滞回则在 Laya、Kev 与 Clef 上普遍把过拆分率从 `72%–85%` 压低至 `42.7%`，并在 `Clef-Flash` 上首次反超纯合并形态成为组内最优。

---

## 2. 本地单卡最优配置分区块明细（`Qwen/Qwen3-Reranker-0.6B`, `E3_nokw_t0p05_med3`）

> 其余 4 个裁决后端的逐区块（37 blocks）完整明细分别位于：[CALIBRATION_RESULTS_QWEN3_8B.md](CALIBRATION_RESULTS_QWEN3_8B.md)（`Q5_optimal_full37`）、[RESULTS_KEV_9B.md](RESULTS_KEV_9B.md)（`K1_laya_opt_wo_split`）、[RESULTS_CLEF_FLASH_9B.md](RESULTS_CLEF_FLASH_9B.md)（`C3_laya_opt_hysteresis`）与 [CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md](CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md)（`L4_opt_wo_split`）。

配置：`max_medoids=3, max_keywords=0, match_threshold=0.05, m_split=8, delta=0.12, tau_lo=0.50, k=4`（Colab T4 冷缓存实测，0 解析错误，`completion_tokens=0`）。

### 2.1 Event2018 (`M_01..M_16`, 16 blocks)

| Block | $N$ | $K^*$ | $K_0$ | $K_f$ | AMI | NMI | ARI | Split (calls/acc) | Merge (calls/ops) | Tokens (split+merge) | Wall(s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M_01` | 5356 | 22 | 45 | 40 | 78.85 | 79.26 | 69.95 | 20 / 13 | 23 / 18 | 34,605 (6,797+27,808) | 5.4 |
| `M_02` | 3186 | 19 | 52 | 51 | 72.44 | 73.32 | 67.28 | 23 / 17 | 29 / 18 | 45,999 (8,022+37,977) | 7.3 |
| `M_03` | 2644 | 15 | 31 | 34 | 74.78 | 75.39 | 58.03 | 16 / 10 | 17 / 7 | 27,275 (5,569+21,706) | 4.1 |
| `M_04` | 3179 | 19 | 38 | 35 | 76.27 | 76.92 | 72.22 | 20 / 12 | 25 / 15 | 38,777 (7,015+31,762) | 5.9 |
| `M_05` | 2662 | 27 | 35 | 43 | 85.84 | 86.54 | 78.45 | 19 / 13 | 16 / 5 | 23,804 (6,601+17,203) | 3.7 |
| `M_06` | 4200 | 26 | 40 | 36 | 85.69 | 86.10 | 86.54 | 20 / 9 | 16 / 13 | 26,447 (6,826+19,621) | 4.1 |
| `M_07` | 3454 | 23 | 41 | 43 | 86.05 | 86.51 | 84.93 | 20 / 12 | 23 / 10 | 38,227 (6,913+31,314) | 5.8 |
| `M_08` | 2257 | 25 | 32 | 41 | 87.65 | 88.33 | 84.33 | 19 / 14 | 22 / 5 | 31,943 (6,616+25,327) | 5.0 |
| `M_09` | 3669 | 31 | 40 | 43 | 79.93 | 80.74 | 75.15 | 22 / 14 | 23 / 11 | 38,550 (7,826+30,724) | 5.9 |
| `M_10` | 2385 | 32 | 39 | 47 | 85.33 | 86.28 | 84.55 | 18 / 12 | 26 / 4 | 40,652 (6,190+34,462) | 6.4 |
| `M_11` | 2802 | 31 | 46 | 42 | 87.94 | 88.55 | 86.31 | 24 / 11 | 14 / 15 | 23,845 (8,016+15,829) | 3.7 |
| `M_12` | 2927 | 29 | 44 | 53 | 87.37 | 87.98 | 84.33 | 26 / 17 | 22 / 8 | 32,939 (8,372+24,567) | 5.2 |
| `M_13` | 4884 | 28 | 51 | 53 | 71.69 | 72.62 | 54.51 | 28 / 21 | 42 / 19 | 60,851 (9,631+51,220) | 9.8 |
| `M_14` | 3065 | 26 | 32 | 34 | 81.11 | 81.82 | 73.68 | 17 / 8 | 24 / 6 | 35,913 (5,939+29,974) | 5.5 |
| `M_15` | 2411 | 25 | 32 | 33 | 88.41 | 88.84 | 91.38 | 16 / 9 | 14 / 8 | 24,168 (5,427+18,741) | 4.0 |
| `M_16` | 1107 | 14 | 26 | 25 | 78.56 | 79.64 | 55.14 | 14 / 6 | 11 / 7 | 15,181 (4,765+10,416) | 2.3 |

### 2.2 Event2012 (`M_01..M_21`, 21 blocks)

| Block | $N$ | $K^*$ | $K_0$ | $K_f$ | AMI | NMI | ARI | Split (calls/acc) | Merge (calls/ops) | Tokens (split+merge) | Wall(s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M_01` | 8722 | 41 | 182 | 168 | 75.14 | 76.19 | 67.58 | 53 / 33 | 31 / 47 | 35,988 (13,469+22,519) | 6.7 |
| `M_02` | 1491 | 30 | 66 | 72 | 94.23 | 94.81 | 92.80 | 18 / 9 | 5 / 3 | 7,524 (5,232+2,292) | 1.7 |
| `M_03` | 1835 | 33 | 57 | 62 | 95.18 | 95.60 | 95.75 | 23 / 11 | 9 / 6 | 11,573 (6,597+4,976) | 2.5 |
| `M_04` | 2010 | 38 | 61 | 64 | 92.71 | 93.43 | 90.13 | 27 / 12 | 12 / 9 | 14,148 (6,897+7,251) | 2.6 |
| `M_05` | 1834 | 30 | 61 | 63 | 93.10 | 93.65 | 92.47 | 20 / 9 | 10 / 7 | 12,274 (5,486+6,788) | 2.2 |
| `M_06` | 1276 | 44 | 48 | 57 | 94.72 | 95.44 | 96.01 | 27 / 13 | 8 / 4 | 12,894 (7,470+5,424) | 2.4 |
| `M_07` | 5278 | 57 | 106 | 103 | 86.00 | 86.90 | 74.75 | 42 / 21 | 17 / 24 | 24,540 (11,535+13,005) | 5.0 |
| `M_08` | 1560 | 53 | 59 | 67 | 94.80 | 95.56 | 86.96 | 27 / 10 | 8 / 2 | 11,399 (7,706+3,693) | 2.4 |
| `M_09` | 1363 | 38 | 52 | 59 | 96.28 | 96.76 | 98.26 | 29 / 13 | 10 / 6 | 13,770 (8,129+5,641) | 2.6 |
| `M_10` | 1096 | 33 | 49 | 53 | 95.46 | 96.01 | 96.30 | 18 / 8 | 4 / 4 | 7,897 (5,368+2,529) | 1.5 |
| `M_11` | 1232 | 30 | 45 | 43 | 92.75 | 93.49 | 95.43 | 26 / 8 | 11 / 10 | 13,416 (6,815+6,601) | 2.5 |
| `M_12` | 3237 | 42 | 85 | 94 | 92.84 | 93.38 | 90.00 | 31 / 19 | 14 / 10 | 17,236 (7,991+9,245) | 3.2 |
| `M_13` | 1972 | 40 | 73 | 74 | 92.81 | 93.47 | 95.68 | 21 / 13 | 11 / 12 | 11,448 (5,782+5,666) | 2.4 |
| `M_14` | 2956 | 43 | 80 | 82 | 90.57 | 91.23 | 87.56 | 31 / 12 | 6 / 10 | 12,346 (8,312+4,034) | 2.4 |
| `M_15` | 2549 | 42 | 77 | 78 | 91.90 | 92.63 | 97.39 | 38 / 17 | 16 / 16 | 18,796 (9,663+9,133) | 3.6 |
| `M_16` | 910 | 27 | 38 | 37 | 95.97 | 96.36 | 96.29 | 16 / 5 | 4 / 6 | 7,562 (4,588+2,974) | 1.3 |
| `M_17` | 2676 | 35 | 72 | 69 | 91.15 | 91.68 | 91.21 | 22 / 11 | 6 / 14 | 9,705 (5,583+4,122) | 1.8 |
| `M_18` | 1887 | 32 | 66 | 72 | 85.24 | 86.46 | 65.38 | 25 / 14 | 12 / 8 | 11,787 (6,053+5,734) | 2.4 |
| `M_19` | 1399 | 28 | 49 | 47 | 91.68 | 92.35 | 90.24 | 19 / 6 | 7 / 8 | 8,513 (4,916+3,597) | 1.9 |
| `M_20` | 893 | 34 | 81 | 87 | 86.80 | 89.41 | 73.98 | 21 / 10 | 11 / 4 | 12,736 (5,693+7,043) | 2.4 |
| `M_21` | 2411 | 33 | 86 | 85 | 79.36 | 81.04 | 48.26 | 24 / 12 | 20 / 13 | 18,179 (6,265+11,914) | 3.2 |

---

## 3. 对话大模型基准分区块明细（`Qwen/Qwen3-8B` 默认配置）

> 注：下表记录校准前的默认 `strict`（`2M+5KW, k=4`）基准逐块表现；经提示词与 `k=1` 校准后的全局最优 **`Q5_optimal_full37`**（Pooled-37 **88.27 / 88.91 / 84.38**）完整 37 块明细及 21 组 Dev-10 / 预算前沿表见 [CALIBRATION_RESULTS_QWEN3_8B.md](CALIBRATION_RESULTS_QWEN3_8B.md)。

配置：`siliconflow / Qwen/Qwen3-8B`（`temperature=0.0, enable_thinking=False, use_json_mode=True, max_medoids=2, max_keywords=5, m_split=8, delta=0.12, tau_lo=0.50, k=4`；共 1 次解析错误出现在 `Event2018 M_10`）。

### 3.1 Event2018 (`M_01..M_16`, 16 blocks)

| Block | $N$ | $K^*$ | $K_0$ | $K_f$ | AMI | NMI | ARI | Split (calls/acc) | Merge (calls/ops) | Tokens (split+merge) | Wall(s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M_01` | 5356 | 22 | 46 | 48 | 76.16 | 76.72 | 71.45 | 20 / 15 | 34 / 13 | 29,673 (7,035+22,638) | 74.4 |
| `M_02` | 3186 | 19 | 52 | 60 | 70.23 | 71.29 | 61.76 | 23 / 22 | 36 / 14 | 32,377 (8,304+24,073) | 71.9 |
| `M_03` | 2644 | 15 | 31 | 40 | 69.19 | 70.03 | 44.96 | 16 / 15 | 28 / 6 | 25,265 (5,852+19,413) | 58.0 |
| `M_04` | 3179 | 19 | 38 | 45 | 71.45 | 72.37 | 64.56 | 20 / 16 | 38 / 9 | 32,552 (7,264+25,288) | 83.8 |
| `M_05` | 2662 | 27 | 35 | 48 | 84.45 | 85.26 | 74.25 | 19 / 16 | 20 / 3 | 18,398 (6,813+11,585) | 52.5 |
| `M_06` | 4200 | 26 | 40 | 50 | 84.02 | 84.58 | 84.57 | 20 / 18 | 25 / 8 | 22,999 (7,172+15,827) | 79.3 |
| `M_07` | 3454 | 23 | 41 | 48 | 79.67 | 80.36 | 60.89 | 20 / 14 | 28 / 7 | 26,744 (7,193+19,551) | 75.4 |
| `M_08` | 2257 | 25 | 32 | 47 | 83.37 | 84.37 | 68.32 | 19 / 16 | 25 / 1 | 22,239 (6,818+15,421) | 57.5 |
| `M_09` | 3669 | 31 | 40 | 55 | 76.24 | 77.35 | 64.75 | 22 / 21 | 35 / 6 | 31,449 (8,089+23,360) | 78.7 |
| `M_10` | 2385 | 32 | 39 | 48 | 84.97 | 85.94 | 83.47 | 18 / 15 | 30 / 6 | 23,997 (6,417+17,580) | 108.7 |
| `M_11` | 2802 | 31 | 46 | 57 | 81.71 | 82.78 | 66.91 | 24 / 18 | 26 / 7 | 25,021 (8,458+16,563) | 85.9 |
| `M_12` | 2927 | 29 | 44 | 61 | 85.23 | 86.02 | 78.33 | 26 / 20 | 28 / 3 | 25,572 (8,944+16,628) | 86.7 |
| `M_13` | 4884 | 28 | 51 | 63 | 73.15 | 74.15 | 66.37 | 28 / 25 | 64 / 13 | 53,050 (9,985+43,065) | 225.3 |
| `M_14` | 3065 | 26 | 32 | 42 | 78.70 | 79.61 | 66.46 | 17 / 15 | 25 / 5 | 21,812 (6,066+15,746) | 73.7 |
| `M_15` | 2411 | 25 | 32 | 36 | 84.72 | 85.32 | 75.50 | 16 / 11 | 17 / 7 | 15,797 (5,671+10,126) | 40.2 |
| `M_16` | 1107 | 14 | 26 | 33 | 70.75 | 72.48 | 34.08 | 14 / 12 | 15 / 5 | 14,021 (5,041+8,980) | 39.0 |

### 3.2 Event2012 (`M_01..M_21`, 21 blocks)

| Block | $N$ | $K^*$ | $K_0$ | $K_f$ | AMI | NMI | ARI | Split (calls/acc) | Merge (calls/ops) | Tokens (split+merge) | Wall(s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M_01` | 8722 | 41 | 182 | 206 | 42.68 | 45.04 | 5.71 | 53 / 46 | 88 / 22 | 54,350 (15,118+39,232) | 284.5 |
| `M_02` | 1491 | 30 | 66 | 76 | 94.05 | 94.65 | 92.77 | 18 / 13 | 5 / 3 | 7,341 (5,536+1,805) | 8.9 |
| `M_03` | 1835 | 33 | 57 | 69 | 94.76 | 95.25 | 95.50 | 23 / 16 | 11 / 4 | 11,378 (7,162+4,216) | 32.4 |
| `M_04` | 2010 | 38 | 61 | 78 | 87.56 | 88.90 | 58.11 | 27 / 22 | 16 / 5 | 13,483 (7,705+5,778) | 52.5 |
| `M_05` | 1834 | 30 | 62 | 71 | 90.83 | 91.61 | 86.01 | 21 / 14 | 13 / 5 | 11,443 (6,296+5,147) | 41.3 |
| `M_06` | 1276 | 44 | 48 | 64 | 94.12 | 94.96 | 95.42 | 27 / 20 | 8 / 4 | 11,522 (8,109+3,413) | 23.7 |
| `M_07` | 5278 | 57 | 106 | 129 | 72.28 | 74.33 | 27.17 | 42 / 30 | 42 / 7 | 31,207 (12,511+18,696) | 139.5 |
| `M_08` | 1560 | 53 | 59 | 80 | 94.35 | 95.24 | 91.04 | 27 / 24 | 8 / 3 | 11,175 (8,290+2,885) | 23.4 |
| `M_09` | 1363 | 38 | 52 | 73 | 89.81 | 91.27 | 67.43 | 29 / 24 | 12 / 3 | 13,318 (8,796+4,522) | 31.2 |
| `M_10` | 1096 | 33 | 49 | 58 | 94.69 | 95.36 | 95.49 | 18 / 12 | 5 / 3 | 7,940 (5,701+2,239) | 11.9 |
| `M_11` | 1232 | 30 | 45 | 56 | 88.09 | 89.46 | 67.20 | 26 / 19 | 15 / 8 | 13,820 (7,602+6,218) | 28.9 |
| `M_12` | 3237 | 42 | 85 | 103 | 93.36 | 93.89 | 92.51 | 31 / 25 | 15 / 7 | 15,083 (8,930+6,153) | 35.6 |
| `M_13` | 1972 | 40 | 73 | 82 | 86.09 | 87.46 | 73.61 | 21 / 16 | 12 / 7 | 10,656 (6,300+4,356) | 31.8 |
| `M_14` | 2956 | 43 | 80 | 97 | 90.80 | 91.51 | 86.08 | 31 / 23 | 8 / 6 | 12,249 (9,144+3,105) | 23.3 |
| `M_15` | 2549 | 42 | 77 | 102 | 79.78 | 81.82 | 56.97 | 38 / 33 | 22 / 8 | 19,372 (10,879+8,493) | 73.8 |
| `M_16` | 910 | 27 | 38 | 41 | 93.90 | 94.52 | 92.09 | 16 / 8 | 5 / 5 | 7,217 (4,972+2,245) | 5.4 |
| `M_17` | 2676 | 35 | 72 | 82 | 89.52 | 90.26 | 79.71 | 22 / 17 | 12 / 7 | 10,378 (6,231+4,147) | 97.2 |
| `M_18` | 1887 | 32 | 66 | 87 | 86.92 | 88.16 | 72.40 | 25 / 23 | 14 / 2 | 12,106 (6,971+5,135) | 96.4 |
| `M_19` | 1399 | 28 | 49 | 59 | 89.05 | 90.11 | 80.74 | 19 / 13 | 11 / 3 | 9,460 (5,445+4,015) | 71.5 |
| `M_20` | 893 | 34 | 81 | 96 | 83.33 | 86.87 | 62.08 | 21 / 17 | 13 / 2 | 10,997 (6,289+4,708) | 67.9 |
| `M_21` | 2411 | 33 | 86 | 98 | 77.62 | 79.61 | 44.36 | 24 / 19 | 24 / 7 | 16,434 (6,862+9,572) | 72.4 |
