# FRAG-SED 主实验、外部基线直引与分区块结果报告（AMI / NMI / ARI）

> **说明**：本文档汇总 `FRAG-SED` 与同行评审外部 SED 文献基线（`arXiv:2312.11891`、`arXiv:2404.08263` 及 WWW '26 `RagSEDE` / `LHG`）的对照结果、五类裁决后端按 **Track A（Dev-10 校准 + 原生精度，以留出集 `Pooled-27 HO` 为主排行）**、**Track B（零样本继承 Laya 配方 + T4 4-bit 量化迁移研究）** 与 **R3 期刊修订增补实验（调用前保守估算限额 + 代表帖选取策略消融）** 的分层总表，以及逐区块实测明细。所有聚类质量指标统一采用 **AMI / NMI / ARI**（百分制 %，按块宏平均）。完整英文期刊修订稿见 [`FRAG_SED_PAPER_DRAFT.md`](FRAG_SED_PAPER_DRAFT.md)，中文审稿核查与二审修订总表见 [`FRAG_SED_PAPER_REVIEW_GUIDE_ZH.md`](FRAG_SED_PAPER_REVIEW_GUIDE_ZH.md)；**唯一权威冻结总表见 [`PAPER_TABLES_CANONICAL.md`](PAPER_TABLES_CANONICAL.md)（`Tables 1–13`）**，完整 R2/R3 统计审计（**`864 sig rows, 170 systems, Families F1–F9`**）见 [`P0_P1_AUDIT_REPORT.md`](P0_P1_AUDIT_REPORT.md)，暴露/传播/定性/耗时诊断见 [`paper_diagnostics/`](results/paper_diagnostics/)，R3 实跑归档见 [`r3_journal_revision/`](results/r3_journal_revision/)；完整方法与实验协议见 [`FRAG_SED_Design.md`](FRAG_SED_Design.md)。

---

## 1. 主实验配置、外部文献基线与双轨总体对比

- **通用结构先验与防泄漏校准配置**：默认先验为 `total_budget = None`、`m_split = 8`、`delta = 0.12`、`tau_lo = 0.50`、`k = 4`、`split_ratio = 0.20`、`max_keywords = 0`（详见 [FRAG_SED_Design.md](FRAG_SED_Design.md) §5.6）。各防泄漏校准或迁移配方分别为：
  - **Track A（Dev-10 校准，原生精度）**：`Qwen/Qwen3-8B` (`Q5_optimal_full37`: `inclusive_story, med=2, kw=0, k=1`)、`Qwen/Qwen3-Reranker-0.6B` (`E5_optimal_combined`: `med=2, kw=0, thr=0.05, k=4`)、`laya-multilingual` (`L5_optimal_unified` / `L5_optimal_hysteresis`: `score/clean, med=1, kw=0, thr=0.70, tau_lo=0.70, k=2, ms=32, d=0.18, st=0.35`)；
  - **Track B（零样本 Laya 配方迁移，T4 4-bit `nf4_bf16`）**：`jaredpalmer/kev-9b` (`K2_laya_opt_unified` / `K3_laya_opt_hysteresis`, `T=2.1936`) 与 `Cloudflare/clef-flash` (`C2_laya_opt_unified` / `C3_laya_opt_hysteresis`, `max_length=16384`)；
  - **事后 Full-37 敏感性参考**：`E3_nokw_t0p05_med3`（Reranker `med=3`）、`E3_nokw_t0p05_k2`、`L4_opt_wo_split`、`K1_laya_opt_wo_split` 与 `C1_laya_opt_wo_split`（显式与主表防泄漏行隔离）。
- **冻结句向量编码器**：
  - `Event2018` (`M_01..M_16`, 16 blocks, **`50,188` posts** [`Dev-5: 17,027`, `HO-11: 33,161`]): `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  - `Event2012` (`M_01..M_21`, 21 blocks, **`48,587` posts** [`Dev-5: 15,892`, `HO-16: 32,695`]): `sentence-transformers/all-MiniLM-L6-v2`
- **归档结果文件**：
  - `Qwen/Qwen3-8B`（`Q5_optimal_full37`）与预算前沿：[Q5_optimal_full37 (`Event2018`)](results/calibration_qwen3_8b/Q5_optimal_full37_event2018.json)、[Q5_optimal_full37 (`Event2012`)](results/calibration_qwen3_8b/Q5_optimal_full37_event2012.json)、[Q5_opt_B20000_sr10 (`Event2018`)](results/calibration_qwen3_8b/Q5_opt_B20000_sr10_event2018.json)、[Q5_opt_B20000_sr10 (`Event2012`)](results/calibration_qwen3_8b/Q5_opt_B20000_sr10_event2012.json)、[Q5_opt_B10000 (`Event2018`)](results/calibration_qwen3_8b/Q5_opt_B10000_event2018.json)、[Q5_opt_B10000 (`Event2012`)](results/calibration_qwen3_8b/Q5_opt_B10000_event2012.json)、[Q5_opt_B5000 (`Event2018`)](results/calibration_qwen3_8b/Q5_opt_B5000_event2018.json)、[Q5_opt_B5000 (`Event2012`)](results/calibration_qwen3_8b/Q5_opt_B5000_event2012.json)
  - `Qwen/Qwen3-8B` 默认：[event2018_frag_sed_unbounded_t0p5_ms8_d0p12_results.json](results/event2018_frag_sed_unbounded_t0p5_ms8_d0p12_results.json)、[event2012_frag_sed_unbounded_t0p5_ms8_d0p12_results.json](results/event2012_frag_sed_unbounded_t0p5_ms8_d0p12_results.json)
  - `Qwen/Qwen3-Reranker-0.6B` 防泄漏校准汇总（`E5_optimal_combined`）与敏感性明细（`E3_nokw_t0p05_med3`）：[calibration_optimal_summary.csv](results/ablation_qwen3_reranker_0p6b/calibration_optimal_summary.csv)、[E5_optimal_cross_day_results.json](results/ablation_qwen3_reranker_0p6b/E5_optimal_cross_day_results.json)、[E3_nokw_t0p05_med3 (`Event2018`)](results/ablation_qwen3_reranker_0p6b/E3_nokw_t0p05_med3_event2018.json)、[E3_nokw_t0p05_med3 (`Event2012`)](results/ablation_qwen3_reranker_0p6b/E3_nokw_t0p05_med3_event2012.json)
  - `Qwen/Qwen3-Reranker-0.6B` 默认（`A1`）：[event2018_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json](results/event2018_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json)、[event2012_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json](results/event2012_frag_sed_qwen3_reranker_0p6b_unbounded_t0p5_ms8_d0p12_results.json)
  - `jaredpalmer/kev-9b`（T4 `nf4_bf16`）：[K1_laya_opt_wo_split (`Event2018`)](results/kev_9b_laya_config/K1_laya_opt_wo_split_event2018.json)、[K1_laya_opt_wo_split (`Event2012`)](results/kev_9b_laya_config/K1_laya_opt_wo_split_event2012.json)、[K2_laya_opt_unified (`Event2018`)](results/kev_9b_laya_config/K2_laya_opt_unified_event2018.json)、[K2_laya_opt_unified (`Event2012`)](results/kev_9b_laya_config/K2_laya_opt_unified_event2012.json)、[K3_laya_opt_hysteresis (`Event2018`)](results/kev_9b_laya_config/K3_laya_opt_hysteresis_event2018.json)、[K3_laya_opt_hysteresis (`Event2012`)](results/kev_9b_laya_config/K3_laya_opt_hysteresis_event2012.json)
  - `Cloudflare/clef-flash`（T4 `nf4_bf16`）：[C3_laya_opt_hysteresis (`Event2018`)](results/clef_flash_9b_laya_config/C3_laya_opt_hysteresis_event2018.json)、[C3_laya_opt_hysteresis (`Event2012`)](results/clef_flash_9b_laya_config/C3_laya_opt_hysteresis_event2012.json)、[C1_laya_opt_wo_split (`Event2018`)](results/clef_flash_9b_laya_config/C1_laya_opt_wo_split_event2018.json)、[C1_laya_opt_wo_split (`Event2012`)](results/clef_flash_9b_laya_config/C1_laya_opt_wo_split_event2012.json)、[C2_laya_opt_unified (`Event2018`)](results/clef_flash_9b_laya_config/C2_laya_opt_unified_event2018.json)、[C2_laya_opt_unified (`Event2012`)](results/clef_flash_9b_laya_config/C2_laya_opt_unified_event2012.json)
  - `laya-multilingual` 校准归档：[L4_opt_wo_split (`Event2018`)](results/calibration_laya_multilingual/L4_opt_wo_split_event2018.json)、[L4_opt_wo_split (`Event2012`)](results/calibration_laya_multilingual/L4_opt_wo_split_event2012.json)、[L5_optimal_unified (`Event2018`)](results/calibration_laya_multilingual/L5_optimal_unified_event2018.json)、[L5_optimal_unified (`Event2012`)](results/calibration_laya_multilingual/L5_optimal_unified_event2012.json)、[L1_base_noul_t0p50 (`Event2018`)](results/calibration_laya_multilingual/L1_base_noul_t0p50_event2018.json)、[L1_base_noul_t0p50 (`Event2012`)](results/calibration_laya_multilingual/L1_base_noul_t0p50_event2012.json)
  - `laya-multilingual` 默认（`choice`）：[event2018_frag_sed_laya_multilingual_choice_unbounded_t0p5_ms8_d0p12_results.json](results/event2018_frag_sed_laya_multilingual_choice_unbounded_t0p5_ms8_d0p12_results.json)、[event2012_frag_sed_laya_multilingual_choice_unbounded_t0p5_ms8_d0p12_results.json](results/event2012_frag_sed_laya_multilingual_choice_unbounded_t0p5_ms8_d0p12_results.json)

### 1.1 与已发表外部 SED 基线的文献直引对比（AMI / NMI / ARI）

以下外部基线指标精确核算自原始论文逐块报告表格（`HISEvent`: Cao et al., AAAI 2024, `arXiv:2312.11891`；`RPLM-SED`: `arXiv:2404.08263`），与本仓库采用相同的 `Event2012 (M_01..M_21)` 与 `Event2018 (M_01..M_16)` 时间块切分（其中 `Event2012 M_21` 样本数为 `2,411` vs 文献 `2,410`；`*` 表示假定已知真实事件数 $K_t^*$）：

| 方法与文献来源 | $M_0$ 监督 / 已知 $K_t^*$ | `Event2012` Full | `Event2018` Full | **`Pooled-27 HO` (主)** | `Pooled-37 Full` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `EventX` (`arXiv:2312.11891`, unsup. adapt.) | 无监督适配 / 未知 $K_t^*$ | 17.33 / 60.24 / 9.33 | 16.38 / 44.94 / 6.31 | 17.33 / 55.37 / 7.67 | 16.92 / 53.62 / 8.03 |
| `PP-GCN` (`arXiv:2404.08263`) | $M_0$ 监督 / 已知 $K_t^*$ | 44.19 / 47.71 / 34.71 | 53.56 / 55.12 / 33.94 | 48.70 / 51.74 / 34.96 | 48.24 / 50.92 / 34.38 |
| `BERT*` (`arXiv:2312.11891`) | 预训练 / 已知 $K_t^*$ | 61.00 / 64.52 / 29.86 | 47.06 / 48.69 / 22.31 | 55.52 / 58.48 / 26.26 | 54.97 / 57.68 / 26.59 |
| `KPGNN*` (`arXiv:2312.11891`) | $M_0$ 监督 / 已知 $K_t^*$ | 67.10 / 69.76 / 44.76 | 55.94 / 56.69 / 20.56 | 63.11 / 65.30 / 35.70 | 62.27 / 64.11 / 34.30 |
| `QSGNN*` (`arXiv:2312.11891`) | $M_0$ 监督 / 已知 $K_t^*$ | 68.52 / 71.05 / 45.05 | 57.50 / 59.12 / 21.75 | 64.30 / 66.63 / 36.26 | 63.76 / 65.89 / 34.97 |
| `FinEvent^k` (`arXiv:2404.08263`) | $M_0$ 监督 / 已知 $K_t^*$ | 70.19 / 72.33 / 40.76 | 58.81 / 59.56 / 39.19 | 66.11 / 68.11 / 40.04 | 65.27 / 66.81 / 40.08 |
| `FinEvent^d` (`arXiv:2404.08263`) | $M_0$ 监督 / 未知 $K_t^*$ | 77.67 / 78.76 / 64.52 | 63.25 / 67.94 / 50.31 | 70.22 / 73.56 / 56.81 | 71.43 / 74.08 / 58.38 |
| `SBERT*` (`arXiv:2312.11891`) | 预训练 / 已知 $K_t^*$ | 77.29 / 79.24 / 44.62 | 67.69 / 68.69 / 35.12 | 74.48 / 76.19 / 40.93 | 73.14 / 74.68 / 40.51 |
| `RPLM_SED^k` (`arXiv:2404.08263`) | $M_0$ 监督 / 已知 $K_t^*$ | 79.57 / 81.29 / 53.52 | 72.94 / 73.88 / 60.44 | 77.15 / 78.63 / 54.67 | 76.70 / 78.08 / 56.51 |
| `HISEvent` (`arXiv:2312.11891`) | 无监督 / 未知 $K_t^*$ | 81.67 / 82.67 / 62.90 | 80.81 / 81.50 / 62.25 | 82.56 / 83.44 / 64.52 | 81.30 / 82.16 / 62.62 |
| `RPLM_SED^d` (`arXiv:2404.08263`) | $M_0$ 监督 / 未知 $K_t^*$ | 86.33 / 87.86 / 82.19 | 75.38 / 75.94 / 67.31 | 81.00 / 82.44 / 74.44 | 81.59 / 82.70 / 75.76 |
| **`FRAG-SED` Step 0 (`2D-SE`, `B=0`)** | 零 $M_0$ 监督 + 零 Dev / 未知 $K_t^*$ | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 78.62 / 79.96 / 53.08 |
| `FRAG-SED × Qwen3-8B` (`Dev-0 Default`, `strict`) | **零 $M_0$ 监督 + 零 Dev / 未知 $K_t^*$** | 86.36 / 87.63 / 72.49 | 78.38 / 79.29 / 66.67 | 84.68 / 85.84 / 71.63 | 82.91 / 84.02 / 69.97 |
| `FRAG-SED × Qwen3-Reranker-0.6B` (`A1 Dev-0`, T4 FP16) | **零 $M_0$ 监督 + 零 Dev / 未知 $K_t^*$** | 87.49 / 88.64 / 76.35 | 79.33 / 80.18 / 69.86 | 86.18 / 87.22 / 77.36 | 83.96 / 84.98 / 73.54 |
| **`FRAG-SED × Qwen3-Reranker-0.6B` (`E5`, T4 FP16)** | 零 $M_0$ 监督 + Dev-10 校准 / 未知 $K_t^*$ | 90.41 / 91.24 / 83.79 | 81.42 / 82.11 / 74.48 | 87.51 / 88.33 / 79.97 | 86.52 / 87.29 / 79.76 |
| **`FRAG-SED × Qwen3-8B` (`Pre-Call B=5k`, `0/37` Over)** | 零 $M_0$ 监督 + Dev-10 校准 / 未知 $K_t^*$ | 89.47 / 90.30 / 82.43 | 82.12 / 82.75 / 78.25 | 88.26 / 89.01 / 84.16 | 86.29 / 87.03 / 80.62 |
| **`FRAG-SED × Qwen3-8B` (`Q5`, Soft $B=5\text{k}$)** | 零 $M_0$ 监督 + Dev-10 校准 / 未知 $K_t^*$ | 89.79 / 90.60 / 83.59 | 82.00 / 82.65 / 77.98 | 88.57 / 89.30 / 85.11 | 86.42 / 87.16 / 81.17 |
| **`FRAG-SED × Qwen3-8B` (`Q5_optimal_full37`)** | **零 $M_0$ 监督 + Dev-10 校准 / 未知 $K_t^*$** | **91.96 / 92.69 / 88.60** | **83.42 / 83.96 / 78.84** | **89.08 / 89.76 / 85.86** | **88.27 / 88.91 / 84.38** |

### 1.2 双轨公平主表与事后敏感点分离（Track A / Track B / Sensitivity）

> **统计与公平说明**：(1) 以下优先按严格防泄漏留出指标 **`Pooled-27 HO (M_06+)`** 排序；(2) 不同后端词表（Qwen3 BPE、mmBERT WordPiece、Qwen3.5 BPE）与输入壳长度不同，各模型列出的 `Tokens` 仅作同架构内部预算核算之用，不可作跨分词器绝对对比；(3) `Wall(s)` 中依托 `PairScoreCache` / 混合重放的结果均以 `—`（或明确括号说明重放命中数）区分于冷缓存实时耗时。

#### 1.2.1 Track A：Dev-10 严格防泄漏选优（原生精度，主排行）

| 裁决模型与配置 | 切分范围 | 区块数 | AMI | NMI | ARI | Calls (Sp/Mg) | 模型内 Tokens | Wall(s) / 说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-8B` 防泄漏优解 (`Q5_optimal_full37`: `inclusive_story, med=2, kw=0, k=1`)** | `Event2018` 全量 / 留出 | 16 / 11 | **83.42 / 84.55** | **83.96 / 85.11** | **78.84 / 80.40** | 1,035 (322/713) | 355,502 | `257.3s` (混合实时 API) |
| **`Qwen/Qwen3-8B` 防泄漏优解 (`Q5_optimal_full37`)** | `Event2012` 全量 / 留出 | 21 / 16 | **91.96 / 92.19** | **92.69 / 92.96** | **88.60 / 89.61** | 1,006 (559/447) | 272,804 | `272.4s` (混合实时 API) |
| **`Qwen/Qwen3-8B` (`Q5_optimal_full37`, Track A 主优)** | **Pooled-27 HO / Pooled-37 Full** | 27 / 37 | **89.08 / 88.27** | **89.76 / 88.91** | **85.86 / 84.38** | 2,041 (881/1,160) | 628,306 | `529.7s` (含 1,474 实时 API) |
| `Qwen/Qwen3-8B` 预算前沿 (`Q5_opt_B20000_sr10`) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 89.05 / 88.11 | 89.71 / 88.74 | 85.83 / 84.07 | 1,320 (277/1,043) | 414,593 | — (混合缓存重放) |
| `Qwen/Qwen3-8B` 低耗前沿 (`Q5_opt_B10000`) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 88.96 / 87.63 | 89.65 / 88.30 | 85.71 / 83.43 | 1,026 (277/749) | 313,303 | — (混合缓存重放) |
| `Qwen/Qwen3-8B` 紧预算 (`Q5_opt_B5000`) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 88.57 / 86.42 | 89.30 / 87.16 | 85.11 / 81.17 | 609 (144/465) | 182,871 | — (混合缓存重放) |
| **`Qwen/Qwen3-Reranker-0.6B` 防泄漏优解 (`E5_optimal_combined`: `med=2, kw=0, thr=0.05, k=4`)** | `Event2012` / `Event2018` Full | 21 / 16 | 90.41 / 81.42 | 91.24 / 82.11 | 83.79 / 74.48 | 1,437 (880/557) | 671,756 | T4 FP16 (详见下文) |
| **`Qwen/Qwen3-Reranker-0.6B` (`E5_optimal_combined`, 本地 GPU 防泄漏主选)** | Pooled-27 HO / Pooled-37 Full | 27 / 37 | **87.51 / 86.52** | **88.33 / 87.29** | **79.97 / 79.76** | 1,437 (880/557) | 671,756 | 依托 `PairScoreCache` 重放 |
| `Qwen/Qwen3-Reranker-0.6B` 预算 (`E4_opt_B20000`) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 87.47 / 86.38 | 88.28 / 87.15 | 79.88 / 79.51 | 1,021 (589/432) | 501,387 | — (`PairScoreCache` 重放) |
| `Qwen/Qwen3-Reranker-0.6B` 紧预算 (`E4_opt_B5000`) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 87.22 / 85.45 | 88.04 / 86.26 | 79.47 / 77.63 | 345 (160/185) | 190,627 | — (`PairScoreCache` 重放) |
| `Qwen/Qwen3-Reranker-0.6B` 默认 (`A1: med=2, kw=5, thr=0.50`) | `Event2018` / `Event2012` Full | 16 / 21 | 79.33 / 87.49 | 80.18 / 88.64 | 69.86 / 76.35 | 806 / 867 | 663,948 / 354,881 | `100.2s` / `65.1s` (冷缓存) |
| `Qwen/Qwen3-Reranker-0.6B` 默认 (`A1`) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 86.18 / 83.96 | 87.22 / 84.98 | 77.36 / 73.54 | 1,673 (880/793) | 1,018,829 | `165.4s` (T4 冷缓存) |
| `Qwen/Qwen3-8B` 默认 (`strict, med=2, kw=5`) | `Event2018` / `Event2012` Full | 16 / 21 | 78.38 / 86.36 | 79.29 / 87.63 | 66.67 / 72.49 | 796 / 918 | 420,966 / 310,929 | `1291.1s` / `1253.4s` |
| `Qwen/Qwen3-8B` 默认 (`strict`) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 84.68 / 82.91 | 85.84 / 84.02 | 71.63 / 69.97 | 1,714 (881/833) | 731,895 | `2,544.5s` (全无缓存 API) |
| `laya-multilingual` 滞回完整 (`L5_optimal_hysteresis: st=0.35`) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 83.29 / 81.23 | 84.45 / 82.35 | 64.64 / 62.58 | 785 (447/338) | 139,598 | — (`PairScoreCache` 重放) |
| `laya-multilingual` 防泄漏统一 (`L5_optimal_unified`) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 83.04 / 81.04 | 84.27 / 82.22 | 64.41 / 62.51 | 788 (447/341) | 139,514 | — (`Stage 0-3` 总计 `2,303.1s`) |
| `laya-multilingual` 默认 `noul` (`L1_base_noul_t0p50`, `thr=0.50`) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 71.89 / 69.97 | 73.06 / 71.08 | 55.23 / 52.61 | 1,266 (880/386) | 965,748 | — |
| `laya-multilingual` (`choice`, `thr=0.50`) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 70.09 / 68.60 | 71.48 / 69.90 | 49.13 / 48.04 | 1,333 (880/453) | 999,166 | `67.5s` (T4 冷缓存) |
| Step 0 Only (`2D-SE`, $B=0$) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 80.76 / 78.62 | 82.16 / 79.96 | 55.35 / 53.08 | 0 (0/0) | 0 | CPU 图熵基准 |

#### 1.2.2 Track B：零样本 Laya 配方迁移对照（T4 4-bit `nf4_bf16`，不与 Track A 作等精度排序）

| 迁移模型与配置 | 切分范围 | 区块数 | AMI | NMI | ARI | Calls (Sp/Mg) | 模型内 Tokens | 实测耗时 / 缓存 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `kev-9b` 滞回完整 (`K3_laya_opt_hysteresis: st=0.35, ms=32, d=0.18`) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 84.95 / 83.06 | 85.99 / 84.06 | 71.18 / 68.83 | 740 (447/293) | 106,422 | 重放 `79.4s`（`K1..K3` 合计 `1,488.5s`） |
| `kev-9b` 统一拆分 (`K2_laya_opt_unified: ms=32, d=0.18`) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 84.71 / 82.94 | 85.79 / 83.98 | 70.82 / 68.99 | 737 (447/290) | 105,563 | 增量混合 `910.1s` |
| `clef-flash` 滞回完整 (`C3_laya_opt_hysteresis: st=0.35, ms=32, d=0.18`) | `Event2018` / `Event2012` Full | 16 / 21 | 75.89 / 86.86 | 76.85 / 87.99 | 57.57 / 71.65 | 385 / 394 | 144,273 / 102,651 | 重放 `146.5s`（`C1..C3` 合计 `2,827.2s`） |
| `clef-flash` 滞回完整 (`C3_laya_opt_hysteresis`) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 84.33 / 82.12 | 85.42 / 83.17 | 68.95 / 65.56 | 779 (447/332) | 246,924 | 重放 `146.5s` |
| `clef-flash` 统一拆分 (`C2_laya_opt_unified`) | Pooled-27 HO / Pooled-37 Full | 27 / 37 | 84.03 / 81.84 | 85.18 / 82.95 | 68.77 / 65.44 | 779 (447/332) | 245,912 | 增量混合 `1,590.5s` |

### 1.3 事后 Full-37 敏感性配置点（Post-Hoc Sensitivity Only）

> 以下配置均在 Full-37 扫描或人工去除 Step 1 拆分对照中被识别，虽给出有价值的效率/敏感性边界参照，但不替代上文 strict Dev-10 防泄漏主表配置：

| 敏感性配置 ID | `Event2012` Full | `Event2018` Full | Pooled-27 HO | Pooled-37 Full (`3-Mean`) | Calls (Sp/Mg) | Tokens | 冷缓存 Wall(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-Reranker-0.6B` (`E3_nokw_t0p05_med3`, `med=3`) | 90.89 / 91.71 / 86.78 | 81.74 / 82.43 / 75.42 | 88.08 / 88.87 / 83.13 | 86.94 / 87.69 / 81.87 (85.50) | 1,459 (880/579) | 832,907 | `140.8s` (T4 冷缓存) |
| `Qwen3-Reranker-0.6B` (`E3_nokw_t0p05_k2`, `k=2`) | 90.14 / 90.97 / 83.46 | 82.38 / 83.02 / 77.54 | 88.19 / 88.97 / 82.70 | 86.79 / 87.53 / 80.90 (85.07) | 1,710 (880/830) | 665,724 | — |
| `jaredpalmer/kev-9b` (`K1_laya_opt_wo_split`, 4-bit) | 87.00 / 88.08 / 71.74 | 77.92 / 78.73 / 65.10 | 84.98 / 85.99 / 71.24 | 83.07 / 84.04 / 68.87 (78.66) | 292 (0/292) | 56,919 | `499.0s` (T4 冷缓存) |
| `Cloudflare/clef-flash` (`C1_laya_opt_wo_split`, 4-bit) | 86.85 / 87.95 / 71.61 | 75.81 / 76.72 / 57.41 | 84.32 / 85.37 / 68.92 | 82.08 / 83.09 / 65.47 (76.88) | 337 (0/337) | 142,666 | `1,090.1s` (T4 冷缓存) |
| `laya-multilingual` (`L4_opt_wo_split`, 322M) | 86.01 / 87.20 / 69.48 | 75.27 / 76.20 / 54.35 | 83.38 / 84.50 / 64.80 | 81.36 / 82.44 / 62.94 (75.58) | 335 (0/335) | 79,831 | — |

### 1.4 五类裁决后端选型总览与扩展跨天链接（`M_06+` Appendix Study）

| 定位与轨道 | 模型与代表配置 | Pooled-27 HO (`AMI/NMI/ARI`) | Pooled-37 Full (`AMI/NMI/ARI`) | Calls / Tokens (模型内) | 跨天 `M_06+` (FR `proto_attr@0.85` ; EN `proto@0.90`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Track A #1（API LLM 防泄漏最高精度）** | **`Qwen/Qwen3-8B` (`Q5_optimal_full37`)** | **89.08 / 89.76 / 85.86** | **88.27 / 88.91 / 84.38** | 2,041 / 628,306 | **84.78 / 68.83** ; **92.34 / 84.36** |
| **Track A #2（本地单卡 FP16 防泄漏优解）** | **`Qwen/Qwen3-Reranker-0.6B` (`E5_optimal_combined`)** | 87.51 / 88.33 / 79.97 | 86.52 / 87.29 / 79.76 | 1,437 / 671,756 | `E5`: 83.89 / 65.73 ; 91.21 / 73.92 |
| **Track A #3（超轻量 322M 端侧防泄漏）** | `convaiinnovations/laya-multilingual` (`L5_optimal_hysteresis`) | 83.29 / 84.45 / 64.64 | 81.23 / 82.35 / 62.58 | 785 / 139,598 | `L5`: 80.50 / 49.58 ; 88.12 / 49.36 |
| **Track B（零样本 4-bit 迁移最低消费）** | `jaredpalmer/kev-9b` (`K3_laya_opt_hysteresis` / `K1`) | 84.95 / 85.99 / 71.18 (`K1`: 84.98) | 83.06 / 84.06 / 68.83 (`K1`: 83.07) | 740 / 106,422 (`K1`: 292 / 56,919) | `K1`: 83.31 / 67.03 ; 89.05 / 50.84 |
| **Track B（零样本 4-bit 滞回收益迁移）** | `Cloudflare/clef-flash` (`C3_laya_opt_hysteresis`) | 84.33 / 85.42 / 68.95 | 82.12 / 83.17 / 65.56 | 779 / 246,924 | `C3`: 82.05 / 59.93 ; 88.79 / 51.21 (`C1`: 88.85 / 51.19) |
| *零验证参考基线* | *Step 0 Only (`2D-SE`, `B=0`)* | 80.76 / 82.16 / 55.35 | 78.62 / 79.96 / 53.08 | 0 / 0 | 79.24 / 46.90 ; 86.29 / 39.43 |

- **跨五类模型与 R2/R3 硬化审稿结论（与 Pass-7 审计一致）**：
  1. **代表帖去关键词（`max_keywords = 0`）呈后端与校准依赖的词元节约优势**：在未校准后端、Reranker 与 System-1（`Laya/Kev/Clef`）上去除 IDF 关键词显著提效；而在已校准的 `Qwen3-8B Q5`（`med=2, k=1`）上，`kw=2`（HO `89.43 / 86.78`, `721,521` tok, `p_holm=1.000`）、`kw=5`（`89.28 / 85.64`, `751,296` tok, `p_holm=1.000`）与 `kw=0`（`89.08 / 85.86`, `628,306` tok；Full-37 AMI `88.27` 居首）在统计上打平，`kw=0` 作为节省 `-12.9%`–`-16.4%` 输入词元的稳健默认选择。
  2. **校准后模型全面压倒外部与内部基线；零校准 `Dev-0` 在 AMI/NMI 上已显著胜出**：Track A 中防泄漏校准的 `Qwen3-8B`（`Pooled-27 HO` `89.08 / 89.76 / 85.86`）经族内 `p_holm` 显著超越 `HISEvent`（`p_holm=0.0013`）、`RPLM_SED^d`（`p_holm=5.41e-06`）与 `Step0_2DSE`（`p_holm=5.41e-06`），并在 Micro HO ARI 上领先 `IB_cosine_best` `+13.87`（`84.12` vs `70.25`）。未经任何开发集调参的 **`Q_default`**（`84.68 / 85.84 / 71.63`）与 **`A1_reranker_def`**（`86.18 / 87.22 / 77.36`）在 **AMI/NMI** 上即已显著超越 `HISEvent` 与 `RPLM_SED^d`（`p_holm <= 0.0420`），而在 **ARI** 上与 $M_0$ 监督 `RPLM_SED^d`（`74.44`）相比分别持平/略低（`p=0.9529 / 0.2687`），清晰界定信息论零校准收益与提示/阈值校准的实体级 ARI 收益。
  3. **条件性拆分安全阀与效用调度机制**：Step 2 贡献默认 `2D-SE` 起点下的核心收益，而 R2 `coarse_stress` 压力测试证实 Step 1 在粗/噪初分起点上具有不可替代的统计显著挽救收益（`p_holm=1.63e-05 / 0.0013`）；在紧预算下，**效用优先序**（`utility/cosine/size_only`）显著击败 5 种子 `Random`（`+4.75 HO AMI / +17.67 HO ARI` at `B=5k`），而紧预算性能保持不依赖预算滚存本身。

---

## 2. 本地单卡事后敏感性最优配置分区块明细（`Qwen/Qwen3-Reranker-0.6B`, `E3_nokw_t0p05_med3`）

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

---

## 4. P0 / P1、R2 与 R3 审稿硬化验证结果：内部基线、因果阶梯、压力测试与 Pass-7 统计审计

> 本节汇总本地已完结的 40 组内部基线（[internal_baselines_summary.csv](results/internal_baselines/internal_baselines_summary.csv)）、`Qwen/Qwen3-8B` P0/P1 实验（[p0_p1_qwen3_8b_summary.json](results/p0_p1_qwen3_8b/p0_p1_qwen3_8b_summary.json)）、Colab GPU P0/P1 套件（[p0_p1_gpu_summary.json](results/p0_p1_gpu/p0_p1_gpu_summary.json)）、R2 硬化套件（[r2_paper_hardening_summary.json](results/r2_paper_hardening/r2_paper_hardening_summary.json)）与 R3 期刊增补实验（[r3_journal_revision/](results/r3_journal_revision/)），以及 Pass-7 多重校正统计审计（唯一权威表见 [PAPER_TABLES_CANONICAL.md](PAPER_TABLES_CANONICAL.md) `Tables 1–13B`，完整明细见 [P0_P1_AUDIT_REPORT.md](P0_P1_AUDIT_REPORT.md) 与 [wilcoxon_bootstrap_summary.csv](results/p0_p1_audit/wilcoxon_bootstrap_summary.csv)）。

### 4.1 内部对比基线、可插拔 Step-0 与匹配预算帖对基线（Macro & Post-Weighted Micro）

| 模型 / 基线 (`sys_id`) | 类别 | `Event2012` Full | `Event2018` Full | **`Pooled-27 HO` Macro** | `P27 HO` Micro-Weighted | Calls / Tokens | Total USD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `IB_oracle_upper` (同构受限上界, 非部署) | Upper | 94.34 / 94.84 / 94.89 | 85.99 / 86.44 / 85.71 | 91.62 / 92.12 / 91.99 | 90.45 / 90.92 / 90.71 | 1,362 / 0 | — |
| **`Q5_optimal` (`FRAG-SED × Qwen3-8B`, $B=\infty$)** | **Track A** | **91.96 / 92.69 / 88.60** | **83.42 / 83.96 / 78.84** | **89.08 / 89.76 / 85.86** | **87.72 / 88.34 / 84.12** | 2,041 / 628,306 | `$0.046` |
| `Q5_B20k_sr10` (碎片级, $B=20\text{k}$) | Track A | 91.90 / 92.60 / 88.39 | 83.13 / 83.66 / 78.41 | 89.05 / 89.71 / 85.83 | 87.62 / 88.24 / 84.03 | 1,320 / 414,593 | `$0.030` |
| `Q5_B10k` (碎片级, $B=10\text{k}$) | Track A | 91.38 / 92.11 / 87.60 | 82.72 / 83.30 / 77.95 | 88.96 / 89.65 / 85.71 | 87.47 / 88.11 / 83.84 | 1,026 / 313,303 | `$0.023` |
| `Q5_B5k` (碎片级, $B=5\text{k}$) | Track A | 89.79 / 90.60 / 83.59 | 82.00 / 82.65 / 77.98 | 88.57 / 89.30 / 85.11 | 86.91 / 87.62 / 83.17 | 609 / 182,871 | `$0.013` |
| `IB_cosine_best` (`IB_cosine_nosplit_t0p70`, Dev-10 优选) | Internal | 88.68 / 89.60 / 78.08 | 79.80 / 80.44 / 67.88 | 86.56 / 87.37 / 76.28 | 83.75 / 84.57 / 70.25 | 422 / 0 | `$0.000` |
| `Q5_post_pair_B5000` (单帖对基线, $B=5\text{k}$) | Post-Pair | 82.47 / 84.05 / 56.86 | 73.05 / 74.13 / 46.21 | 80.52 / 81.94 / 54.79 | 78.34 / 79.71 / 51.20 | 788 / 190,002 | `$0.014` |
| `Q5_post_pair_B10000` (单帖对基线, $B=10\text{k}$) | Post-Pair | 82.26 / 83.88 / 56.13 | 72.53 / 73.65 / 45.09 | 80.20 / 81.67 / 53.76 | 78.05 / 79.44 / 50.25 | 1,554 / 374,746 | `$0.028` |
| `Q5_post_pair_B20000` (单帖对基线, $B=20\text{k}$) | Post-Pair | 81.73 / 83.43 / 54.37 | 72.04 / 73.19 / 42.66 | 79.62 / 81.14 / 51.29 | 77.60 / 79.04 / 47.95 | 3,086 / 744,174 | `$0.056` |
| `IB_step0_2d_se` (默认 Step-0, $B=0$) | Step-0 | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 78.73 / 80.07 / 52.28 | 0 / 0 | `$0.000` |
| `IB_step0_spherical_kmeans` (Step-0, $B=0$) | Step-0 | 65.53 / 70.97 / 22.58 | 52.27 / 57.13 / 9.21 | 61.94 / 67.32 / 17.22 | 59.28 / 64.52 / 13.92 | 0 / 0 | `$0.000` |
| `IB_step0_hdbscan` (Step-0, $B=0$) | Step-0 | 54.96 / 68.17 / 48.01 | 26.90 / 49.50 / 18.39 | 45.51 / 63.40 / 37.59 | 38.27 / 59.01 / 28.73 | 0 / 0 | `$0.000` |

### 4.2 配对统计检验、3 次重复稳定性、法语 Prompt 与主模型匿名化

- **配对 Wilcoxon、Holm-Bonferroni 校正与效应量（`Pooled-27 HO`, Pass-7）**：
  - `Q5_optimal vs Step0_2DSE`：`+8.32` AMI / `+7.60` NMI / `+30.50` ARI（`p=4.92e-07`, **`p_holm=5.41e-06`**, ARI `p_holm=2.29e-06`, `r=+0.952/+0.968`, `dz=+1.284/+1.418`, `25/0/2`）
  - `Q5_optimal vs HISEvent`：`+6.52` AMI / `+6.32` NMI / `+21.34` ARI（`p=2.09e-04`, **`p_holm=0.0013`**, ARI `p_holm=3.27e-04`, `r=+0.767/+0.831`, `23/0/4`）
  - `Q5_optimal vs RPLM_SED^d`：`+8.08` AMI / `+7.32` NMI / `+11.41` ARI（`p=4.92e-07`, **`p_holm=5.41e-06`**, ARI `p_holm=4.43e-04`, `r=+0.952/+0.815`, `26/0/1`）
  - `Q5_optimal vs IB_cosine_best`：`+2.52` AMI（`[+0.48, +4.74]`, raw `p=0.0174`, `p_holm=0.0522`, `r=+0.518`, `19/0/8`）/ `+2.39` NMI（`p=0.0151`, **`p_holm=0.0452`**）/ `+9.58` ARI（`[+2.60, +16.62]`, raw `p=0.0151`, `p_holm=0.0570`）；Micro HO ARI 为 `84.12` vs `70.25`（`+13.87`）
  - `Q5_optimal vs E5_reranker`：`+1.57` AMI / `+5.88` ARI（raw `p=0.0176 / 0.0142`, `p_holm=0.0522 / 0.0570`, NMI `p_holm=0.0452`, `20/1/6`）；`E5_reranker vs IB_cosine_best` 在宏平均上无显著差异（`+0.95 AMI`, `p_holm=0.5460`, `13/0/14`），但 Micro HO ARI 高出 `+7.62`（`77.87` vs `70.25`）
  - **零开发校准 `Dev-0`（AMI/NMI 显著超越外部基线，ARI 分层清晰）**：`Q_default`（`84.68/85.84/71.63`）在 AMI/NMI 上显著胜出 `HISEvent`（`+2.12 AMI, p_holm=0.0420; +2.40 NMI, p_holm=0.0311`）与 `RPLM_SED^d`（`+3.68 AMI, p_holm=0.0420; +3.40 NMI, p_holm=0.0311`），ARI 分别 `+7.11`（`p_holm=0.0603`）与 `-2.82`（`p=0.9529`, 非显著）；`A1_reranker_def`（`86.18/87.22/77.36`）对两者 AMI 显著（`p_holm=0.0082 / 0.0076`），ARI 对 `HISEvent` 显著（`p_holm=3.80e-04`）而对 `RPLM_SED^d`（`+2.91`, `p=0.2687`）非显著。
  - **碎片级 vs 同预算帖对基线（Rung 3 vs Rung 1）**：`Q5_B20k_sr10 vs Q5_post_pair_B20000` **`+9.43` AMI / `+34.54` ARI** (`p_holm=8.90e-07`, `26/27`)；`Q5_B10k` **`+8.76` AMI / `+31.95` ARI** (`p_holm=6.90e-07`, `26/27`)；`Q5_B5k` **`+8.05` AMI / `+30.32` ARI** (`p_holm=1.27e-06`, `26/27`)。
- **`Q5` 主模型 `Full-37` 核心部件与随机调度消融**（[P0_P1_AUDIT_REPORT.md §6.4](P0_P1_AUDIT_REPORT.md)）：
  - `Q5_wo_split`（关闭 Step 1 纯合并）：EN `91.86 / 92.55 / 88.27`、FR `83.10 / 83.60 / 78.39`、`Pooled-27 HO` **`89.03 / 89.67 / 85.90`**（Micro `87.69 / 88.28 / 84.23`，Full-37 `88.07 / 88.68 / 84.00`），仅消耗 `1,064` calls / `341,661` tokens（**`-45.6%`** Token，`$0.025`），较 `Q5_optimal` 在 HO-27 无统计显著差异（`-0.05` AMI / `+0.04` ARI, `p=0.3608 / 0.2584`）。
  - `Q5_wo_cannot_link`（关闭硬互斥注入）：EN `91.97 / 92.69 / 88.60`、FR `83.42 / 83.96 / 78.84`、`Pooled-27 HO` `89.08 / 89.76 / 85.86`（`2,041` calls / `628,570` tokens, `p=0.3173`，因 `Q5 k=1` 下 `blocked_by_cl = 0`）。
  - **效用调度 vs 同预算随机序**：紧预算 `Q5_B5k`（HO `88.57 / 89.30 / 85.11`，Full `86.42 / 81.17`）显著超越 `Q5_B5k_random`（HO `83.97 / 84.98 / 67.67`，Full `81.47 / 63.97`）**`+4.60 AMI / +17.43 ARI`**（`p=4.75e-05`, `23/27`）；`Q5_B10k`（HO `88.96 / 89.65 / 85.71`，Full `87.63 / 83.43`）亦超越 `Q5_B10k_random`（HO `86.43 / 87.24 / 76.66`，Full `83.51 / 71.21`）`+2.54` HO AMI（95% CI `[+0.83, +4.65]`, `p=0.0655`; NMI `p=0.0410`）/ `+9.06` HO ARI。
- **`Qwen3-8B Q5` 三次独立重跑（`HO-27 M_06+`）**：`Pooled-27` 为 **AMI `89.08 ± 0.000` / NMI `89.76 ± 0.000` / ARI `85.86 ± 0.000`**（`Event2012` HO AMI `92.20 ± 0.006`，`Event2018` HO ARI `80.41 ± 0.006`）。
- **法语 Prompt 与主模型 100% 匿名化 × 严谨度诊断**：
  - `Q5_fr_prompt`（`Event2018` 16 块）：Full **`83.68 / 84.23 / 79.70`**（`HO 84.75 / 85.33 / 80.48`，`1,094` calls / `451,458` tokens / `0` 解析错误），较英文 Prompt 呈 `+0.26` Full AMI / `+0.86` Full ARI 正向差异（`p=0.3225`）。
  - `Q5_anon_pseudonym` / `Q5_anon_blind`（4 类敏感表面均实现 **100.00%** 屏蔽率）：`Event2012` Pseudonym 仍保持 **`88.81 / 89.70 / 81.56`**（HO `89.68`），Blind 为 `87.46 / 88.42 / 78.03`（HO `88.17`）；针对 `Event2018` 在 `inclusive_story` 宽松提示+全脱敏下的跌落（Pseudonym Full `68.20 / 69.01 / 50.02`, HO `72.49`, `net_fm=-21,308,802`；Blind Full `60.47 / 61.38 / 40.05`），跨严谨度受控实验证实切换为 **`balanced_subevent`**（`Q5_anon_pseudonym_balanced`, `100.00%` 屏蔽率, `441,096` tok, `net_fm=-6,295,151`）即可拉回至 **`76.19 / 76.95 / 65.06`** Full（HO-11 **`79.04 / 79.80 / 68.38`**，较 `inclusive_story` 净增 `+7.99 Full AMI / +15.04 ARI, p=0.0021 / 0.0110`，并显著优于 Step-0 `+18.15 Full ARI, p=3.05e-04`），而 **`strict`**（`Q5_anon_pseudonym_strict`, `948,405` tok）更将假合并压缩至 `net_fm=-154,327`（Full **`75.12 / 76.22 / 54.79`**，HO-11 `78.02 / 79.14 / 60.04`，`15/16` 块显著超越 Step-0 `p=3.05e-04`）。
- **Colab GPU P0/P1 扩展实验（`T4 FP16`，全量完成并同步审计，详情见 [P0_P1_GPU_REPORT.md](results/p0_p1_gpu/P0_P1_GPU_REPORT.md) 与 [P0_P1_AUDIT_REPORT.md §7](P0_P1_AUDIT_REPORT.md)）**：
  - **1) `P0-2b` 可插拔 Step-0 + `FRAG-SED × Qwen3-Reranker-0.6B (E5)`（Full-37）**：

| Step-0 底座 | 阶段 | `Event2012` Full (AMI/NMI/ARI) | `Event2018` Full (AMI/NMI/ARI) | `Pooled-27 HO` (AMI/NMI/ARI) | Calls / Tokens | GPU Wall / T4 USD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `2d_se` | Step-0 (`B=0`) | 82.77/84.32/57.78 | 73.17/74.23/46.90 | 80.76/82.16/55.35 | 0 / 0 | 4.8s CPU |
| `2d_se` | `+ FRAG-SED (E5)` | **90.41/91.24/83.79** | **81.42/82.11/74.48** | **87.51/88.33/79.97** | **1,437 / 671,756** | 17.6s (replay) |
| `spherical_kmeans` | Step-0 (`B=0`) | 65.53/70.97/22.58 | 52.27/57.13/9.21 | 61.94/67.32/17.22 | 0 / 0 | 4.3s CPU |
| `spherical_kmeans` | `+ FRAG-SED (E5)` | 88.86/89.83/82.59 | 75.66/76.87/66.45 | 85.24/86.33/79.34 | 5,521 / 2,847,472 | 474.9s / `$0.046` |
| `hdbscan` | Step-0 (`B=0`) | 54.76/68.08/47.84 | 26.68/49.42/18.16 | 45.23/63.28/37.33 | 0 / 0 | 8.8s CPU |
| `hdbscan` | `+ FRAG-SED (E5)` | 83.86/85.98/77.57 | 63.78/68.79/57.16 | 79.48/82.72/74.34 | 16,563 / 16,309,549 | 2642.6s / `$0.257` |

    - `FRAG-SED` 对 `spherical_kmeans` 与 `hdbscan` 分别实现 `27/27` 块全胜挽救（`+23.31 AMI / +62.12 ARI`, `p <= 5.60e-06`；`+34.25 AMI / +37.02 ARI`, `p=1.49e-08`）；同时如实体现结构瓶颈——`2D-SE` 候选底座较两者精度更高（HO AMI `87.51` vs `85.24` / `79.48`, `p=1.21e-04` / `1.49e-08`），且节省 `3.8x / 11.5x` 调用量与 `4.2x / 24.3x` Token。

  - **2) `P0-4b` 匹配预算帖对主动学习基线 × `E5`（Full-37）**：
    - `P0_4b_post_pair_e5_B20000`：`Event2012` Full `81.70/83.41/54.33`，`Event2018` Full `71.83/73.00/42.89`，`P27 HO` `79.50/81.04/51.28`（`3,533` calls [`3513 ML / 20 CL`] / `744,051` tokens / `273.1s` cold T4 `$0.026`）。
    - `P0_4b_post_pair_e5_B10000` / `B5000`：`P27 HO` `80.11/81.58/53.35`（`374,120` tokens）与 `80.37/81.81/54.37`（`188,281` tokens）。
    - `E5_reranker`（`671,756` tokens）在 `P27 HO` 上显著超越三档预算帖对基线 **`+8.01 / +7.40 / +7.13` AMI** 与 **`+28.69 / +26.63 / +25.60` ARI**（`p <= 6.28e-06` AMI；且在接近/更小预算的 `E4_opt_B10000` [`314,695` tokens, `87.36` HO AMI / `79.43` ARI] 与 `E4_opt_B5000` [`190,627` tokens, `87.22 / 79.47`] 下优势仍达 `+7` AMI / `+25` ARI）。

  - **3) `P1-2` 强多语言句向量消融（`Event2018` Full-16 / HO-11）**：
    - **`BAAI/bge-m3`**（`M_06` 余弦分布：`rand_pair_cos` p10/p50/p95=`0.3563/0.4411/0.6496`，`knn15_cos` `0.6527/0.7452/0.9313`）：
      - `def` ($\tau_{\text{knn}}=0.50$)：`Step-0 81.61/82.24/55.49` Full (`HO 84.65`)，`Cosine Dev5-Best (thr=0.80, split=False)` `89.93/90.22/80.74` Full (`HO 89.92/90.24/79.55`)，**`FRAG-SED × E5` `91.53/91.80/87.68` Full（HO-11 `93.30/93.56/91.31`**, `1,757` calls / `1,761,796` tokens / `253.9s`）。
      - `cal`（Dev-5 无泄漏校准 $\tau_{\text{knn}}^*=0.60$, `dev5=64.6819`）：`Step-0 81.30/82.05/54.36` Full (`HO 84.13`)，`Cosine Dev5-Best (thr=0.85, split=False)` `90.40/90.75/83.26` Full (`HO 90.81/91.18/81.90`)，**`FRAG-SED × E5` `91.71/92.01/87.99` Full（HO-11 `93.67/93.93/90.98`**, Micro HO-11 `93.24/90.22`, `1,207` calls / `1,097,141` tokens / `148.9s`）。校准在提升精度的同时削减 `-31.3%` calls、`-37.7%` tokens 与 `-41.4%` GPU 耗时，并在 `Event2018` HO-11 上显著超越 `cal_step0`（`+9.53 AMI / +31.51 ARI, p=9.77e-04`）、`cal_cosine_best`（`+2.86 AMI / +9.08 ARI, p=9.77e-04 / 0.0049`）与 `MiniLM × E5`（`+10.91 AMI / +15.67 ARI, p=9.77e-04 / 0.0068`）。
    - **`intfloat/multilingual-e5-large`**（各向异性诊断：`M_06` `rand_pair_cos` p10/p50/p95=`0.7910/0.8232/0.8858`，`knn15_cos` `0.8864/0.9156/0.9693`）：Dev-5 选出 $\tau_{\text{knn}}^*=0.50$（与 `def` 一致）。`Step-0 81.89/82.47/59.05` Full (`HO 84.66`)；纯绝对阈值 `Cosine Dev5-Best (thr=0.90, split=True, dev5=0.7421)` 因向量锥压缩崩溃至 **`2.79/3.30/0.50`** Full（HO-11 `3.67/4.22/0.67`），而 **`FRAG-SED × E5` 仍取得 `89.06/89.38/83.88` Full（HO-11 `90.25/90.60/85.74`**, `1,454` calls / `1,532,662` tokens / `216.2s` cold），显著优于 `Step-0`（`+5.59 AMI, p=0.0020`）、`Cosine`（`+86.58 AMI, p=9.77e-04`）与 `MiniLM × E5`（`+7.50 AMI, p=9.77e-04`）。

### 4.3 R2 审稿硬化补充实验全量结果汇总（`158` 份本地运行 + `96` 份 Colab R2 GPU 归档全量合入）

由 [`scripts/run_r2_paper_hardening.py`](../scripts/run_r2_paper_hardening.py) 在本地完成全部 `158` 份 `Qwen3-8B` / CPU R2 运行（累计 `71,050` 次 API 实调、`47,135` 次缓存复用、`0` HTTP `401/403` 鉴权错误），并拉取合入 Colab GPU 实跑全部 `96` 份（`48` 对 EN+FR）结果（[`R2_GPU_REPORT.md`](results/r2_gpu/R2_GPU_REPORT.md), `r2_gpu_status: present`），核心发现同步冻结于 [PAPER_TABLES_CANONICAL.md](PAPER_TABLES_CANONICAL.md) `Tables 2, 3, 4C, 5C, 5D, 7, 8, 9`：

1. **三阶因果消融阶梯（`Table 3`, `F3_PostPair_CausalLadder`, `Pooled-27 HO`）**：
   - 对比 **Rung 1（`PostPair Graph Re-solve`）** vs **Rung 2a（`ClusterPair DSU noCL`）** vs **Rung 2b（`ClusterPair DSU + hard CL`）** vs **Rung 3（`FRAG-SED`）**：
     - **`Qwen3-8B` ($B=20\text{k}/10\text{k}/5\text{k}$)**：$20\text{k}$ Rung 1 `79.62/51.29` | Rung 2a `47.62/34.86`（`Event2018` `4.33/0.73`）| Rung 2b `64.18/46.63`（`blk_cl=10,679`, `+16.55 AMI vs noCL, p_holm=2.97e-04`）| Rung 3 **`89.05/85.83`**（超 Rung 2b **`+24.88 AMI / +39.20 ARI`, `p_holm=8.90e-07`**）；$10\text{k}$ Rung 3 **`88.96/85.71`**（超 Rung 2b `64.73/47.17` `+24.24 AMI`, `p_holm=8.90e-07`）；$5\text{k}$ Rung 3 **`88.57/85.11`**（超 Rung 2b `75.10/55.43` `+13.47 AMI`, `p_holm=3.34e-06`）。
     - **`Reranker E5`（Colab R2 GPU `R2_GPU_PairDSU_E5` 完整补齐）**：$20\text{k}$ Rung 2a (`noCL`) 法语崩至 `9.71/1.86`（`P27 HO 50.35/34.47`），Rung 2b (`+CL`, `blk_cl=15,327`) 挽回 `+18.28 AMI` 至 `68.63/49.84`（`p_holm=2.48e-04`），仍显著落后 `E5_reranker` **`+18.88 AMI / +30.13 ARI`**（`p_holm=4.25e-06`）；$10\text{k}$ / $5\text{k}$ Rung 2b 亦仅 `68.77` / `74.53` HO AMI（`E5_reranker +18.74 / +12.98 AMI`, `p_holm <= 2.13e-05`），完整复现三阶因果闭环。
2. **`Q5` 完整敏感性、关键词、排序偏差、正交调度与滚存解耦（`Tables 2 & 7`）**：
   - **关键词与摘要粒度**：在 `Q5` 上，`kw=0`（`89.08 / 89.76 / 85.86`, `628,306` tok）与 `kw=2`（`89.43 / 90.11 / 86.78`, `721,521` tok, `p_holm=1.000`）、`kw=5`（`89.28 / 89.95 / 85.64`, `751,296` tok, `p_holm=1.000`）打平且省 `13%–16%` 词元；`med=1`（`87.80/81.80`）低于 `med=2/3`（`89.08/85.86`, `89.24/86.11`）；`k=4` 相似度降序呈现排序敏感趋势（`88.44/82.96` vs `sim_asc` `87.68/80.27`, raw `p=0.0386` / `shuffle` `87.42/79.49`, raw `p=0.0364`, `p_holm=0.6186`）。
   - **正交调度 & 5 种子随机**：在 $B=5\text{k}/10\text{k}$ 下，`utility`（`88.57/85.11`, `88.96/85.71`）、`cosine`（`88.61/84.50`, `88.86/84.95`）与 `size_only`（`88.03/83.62`, `89.10/86.44`）总体打平，显著压倒 **`Random 5-Seed`**（$B=5\text{k}$ `83.82±0.35 / 84.83±0.32 / 67.44±1.24`，单种子 `p_holm=8.54e-04`；$B=10\text{k}$ `86.17±0.25 / 86.98±0.24 / 76.25±0.92`）。
   - **预算滚存（`no_rollover` / `sr=0`）**：`Q5_B5k == Q5_B5k_no_rollover`（`88.57 / 89.30 / 85.11`, `p=1.000`）、`Q5_B10k == Q5_B10k_no_rollover`（`88.96 / 89.65 / 85.71`），`sr=0` 与其基本重合（`88.64/84.81`, `88.93/85.82`），证明紧预算效率核心在于效用排序本身。
3. **跨验证器粗初始化压力测试（`Table 8`, `F5_CoarseStress_Safety`, `Pooled-27 HO`）**：
   - `coarse_kmeans`（Step-0 `75.39 / 47.53`）：`q5_full` `84.91 / 85.61 / 82.48` vs `q5_wo_split` `83.50 / 84.16 / 81.24`（**`+1.41 AMI / +1.24 ARI`, `p_holm=3.67e-05 / 0.0012`**, `24/0/3`）；Colab `E5` 亦显著收益（`e5_full 83.53/77.35` vs `wo_split 82.71/76.94`, **`+0.82 AMI`, `p_holm=0.0445`**），未校准 `A1` 得 `+0.61`（`82.07` vs `81.46`, `p_holm=0.3589`）。
   - `noisy_2dse`（Step-0 `83.05 / 62.70`）：强生成式 `q5_full` `89.23 / 86.72` vs `wo_split` `88.62 / 85.78`（**`+0.61 AMI / +0.94 ARI`, `p_holm=0.0029`**, `24/0/3`）；而低阈值 `e5_full`（`88.59/83.55`）与 `wo_split`（`88.51/84.24`）统计持平（`+0.08 AMI / -0.69 ARI`, `p_holm=0.9803`）。`wo_cl` 在碎片级上均无负面差异（`Q5 p_holm=1.000`, `E5 p_holm>=0.9793`）。
4. **Full-37 `BAAI/bge-m3` 对比、双后端 11 点 Step-0 网格、匿名化与多源方差（`Tables 4C, 5C, 5D, 7B, 9`）**：
   - **Full-37 `BAAI/bge-m3`（`Table 4C`, `F8_BGEM3_Full37`）**：Dev-5 校准 $\tau_{\text{knn}}^*=0.60$ 下，`bge-m3 × E5` 在 `Pooled-27 HO` 取得全仓最高分 **`91.93 / 92.51 / 86.60`**（Micro `91.42 / 91.93 / 85.18`, `P37` `90.68 / 91.24 / 85.11`, T4 `` `$0.014` ``），法语 HO-11 跃升至 **`93.67 / 93.93 / 90.98`**（仅 `-346k` FR FM），显著超越 `bge-m3 Step-0`（`+7.37 AMI`, `p_holm=1.97e-05`）与 `Cosine-Best`（`90.40`, `+1.52 AMI`, `p_holm=0.0297`）。而零样本迁移 MiniLM 调优 `Q5` 虽达 `90.69 / 91.24 / 84.78`（超 `MiniLM Q5_optimal` `+1.61`），却因法语 `inclusive_story` 过合并（FR FM `-5.23M`）而低于 `bge-m3 × E5`（FR HO `89.47/79.08`）。
   - **Step-0 11 点双后端网格（`Table 9`）**：过碎初分 $k=10, \tau=0.60$（Step-0 `74.54/40.22`）可被 `Q5` 修复至 **`89.26 / 90.03 / 86.52`** HO；而过粘连初分 $k=25, \tau=0.50$（`83.16/64.05`）限制 `Q5` 至 `87.78 / 82.48`；`E5` 横跨全部 11 格点更收窄至 **`87.35–88.17`** `P27 HO` AMI（仅 `0.82` 极差）。
   - **失败分解与预算单调性（`Table 9B`）**：`Event2018 M_09`（$K^*=31$, Step-0 `71.27/43.32`）上，`Q5_optimal` 因 `net_fm=-1,696,203` 跌至 `70.25/41.34`，而 `Q5_rubric_strict_k1` 抑合并至 `-42,808` 回升至 `76.22/61.60`（`IB_oracle_upper` `82.83/81.85`）；未校准 `A1` 在 `B=20k` 达峰值 `86.49/78.16`（高于无上限 `86.18/77.36`），而校准后 `E5` 单调增至 `87.51`。
   - **防泄漏 Dev-10 匿名化（`Table 5C`）与多源方差（`Table 5D`）**：Dev-10 分别为 `pseudonym` 选中 `balanced_subevent`（HO **`84.87 / 85.79 / 75.28`**，`+4.11 AMI / +19.93 ARI vs Step0`, `p_holm=0.0055 / 1.02e-04`），为 `blind` 选中 `strict`（HO `81.51 / 82.97 / 62.67`, `+7.31 ARI vs Step0`, `p_holm=0.0013`）；多源方差显示固定改写仅 `±0.097 AMI / ±0.529 ARI`，`temp=0.3` 仅 `±0.012 AMI / ±0.023 ARI`，随机预算调度是最大方差源。

### 4.4 Pass-7 WWW '26（`RagSEDE` & `LHG`）基线纳管与全 37 块暴露/定性诊断（[`Tables 1, 10–13`](PAPER_TABLES_CANONICAL.md)）

- **WWW '26 新晋基线精确对标（[`published_external_per_block.json`](results/p0_p1_audit/published_external_per_block.json)）**：完成 `RagSEDE` (`deepseek-r1:32b`)、`PromptSED*` 与 `CP-Tuning*` 全 37 块逐块录入及 `LHG` / `HyperSED` / `GraphHAM*` / `LLM_pseudo` (`ARI|AMI` 精确列序转换)。在 `Pooled-27 HO` 上，`Q5_optimal` (`89.08 / 89.76 / 85.86`) 超越 `RagSEDE` (`82.63 / 83.89 / 70.48`) **`+6.45 AMI / +15.38 ARI`** (`p_holm=3.02e-04 / 0.0017`)，并在法语 16 块取得 **`16/0/0`** 全胜；本地 `0.6B E5` 与 `` `$0.013` `` `Q5_B5k` 亦均以 `p_holm <= 0.0101` 显著超越 `RagSEDE`。
- **全 37 块（`98,775` 帖）暴露率、未查询传播、冷缓存耗时与 Cases 1–4 实文重放（[`paper_diagnostics/`](results/paper_diagnostics/)）**：由 [`run_efficiency_and_diagnostics.py`](../scripts/run_efficiency_and_diagnostics.py) 审计确认 `Q5_optimal` 仅暴露 **`4.08%`** 微平均（`4,028/98,775`，`Q5_wo_split` **`2.13%`**、`Q5_B5k` **`1.70%`**、`L5/K3/C3` **`1.20%`**），同时净改善 **`+45,479`** 条从未被大模型查看过的未查询帖子（`+16.71 ΔMicro-B³`），解析错误仅 `1/2,041 (0.049%)`；在 `RagSEDE` Fig. 5 三大块冷缓存基准（[`efficiency_largest_blocks.json`](results/paper_diagnostics/efficiency_largest_blocks.json), `Table 11`）上，本机 GTX 1650 Step-0 + 云端 API 实测 `Q5_optimal` 耗时 **`470.74s`**（`Q5_B5k` **`163.49s`**）、`E3` (T4+GTX1650 跨设备阶段估算) 耗时 **`109.35s`**、`E5` (本地 GTX 1650 4GB 同机冷测) 耗时 **`548.35s`**（对比 `RagSEDE` 文献单独硬件实测的 `32B` `25,560s` 与 `gpt-4o-mini` `3,120s`）；同步在 [`qualitative_cases.json`](results/paper_diagnostics/qualitative_cases.json) 以零缓存未命中重放并锁定 Cases 1–4。完整期刊修订稿与二审响应总表分别见 [`FRAG_SED_PAPER_DRAFT.md`](FRAG_SED_PAPER_DRAFT.md) 与 [`FRAG_SED_PAPER_REVIEW_GUIDE_ZH.md`](FRAG_SED_PAPER_REVIEW_GUIDE_ZH.md)。

### 4.5 R3 期刊成稿增补实验（调用前保守估算限额 + 代表帖选取策略消融）

为响应审稿 R1-M2 / R2-M1 / R2-M2 / R3-M1 / R3-M2 与二审，[`scripts/run_r3_journal_revision.py`](../scripts/run_r3_journal_revision.py) 已完成 Full-37 实跑并入库至 [`results/r3_journal_revision/`](results/r3_journal_revision/)、[`PAPER_TABLES_CANONICAL.md`](PAPER_TABLES_CANONICAL.md)（Tables `3, 3B, 13A, 13B`）与 [`P0_P1_AUDIT_REPORT.md`](P0_P1_AUDIT_REPORT.md)（**`864 sig rows, 170 systems, Families F1–F9`**）：

1. **调用前保守估算门控（`strict_budget_cap=True`, UTF-8 字节估算 `ceil(bytes/2)+48+32`, 全 37 块实测 `0/37` 超额，经验门控而非服务端强制上界）**：
   - `R3_Q5_B5k_strict`（`5,000 tokens/block` 目标）：EN `89.47 / 90.30 / 82.43`、FR `82.12 / 82.75 / 78.25`、**`P27 HO` `88.26 / 89.01 / 84.16`**（Micro `86.40 / 87.13 / 81.26`、`528` calls、`158,720` tok、最高单块 `4,651`、`` `$0.012` ``），超 `RagSEDE` `+5.64 AMI / +13.67 ARI`（`AMI p_holm=0.0026`, `ARI p_holm=0.0199`），相对软上限 `Q5_B5k`（`30/37` 超额）差异不显著（`-0.30 AMI, AMI p_holm=0.1318`）。
   - `R3_Q5_B10k_strict`（`10,000`）：**`P27 HO` `88.97 / 89.65 / 85.73`**（`288,152` tok、最高 `9,630`、`` `$0.021` ``，`AMI p_holm=1.0000` vs 软上限）。
   - `R3_Q5_B20k_strict`（`20,000`）：**`P27 HO` `89.06 / 89.72 / 85.85`**（`386,008` tok、最高 `19,522`、`` `$0.028` ``，`AMI p_holm=1.0000` vs 软上限）。
2. **代表帖选取策略消融（固定 `2D-SE`、无 Split、`U(a)`、`k=1`、`CleanConstraintDSU`, Table 3B / `F9`）**：
   - **无上限**：`2-Medoid Fragment`（`89.03 / 89.67 / 85.90`） > `1-Medoid Centroid`（`87.63 / 88.33 / 82.20`, raw `0.0090`, `AMI p_holm=0.0562`） > `1-Random Post`（`86.55 / 87.28 / 79.86`, `AMI p_holm=0.0330`） > **`1-Boundary Post`（`79.33 / 80.25 / 65.43`, FR `60.04/36.72`, `AMI p_holm=4.46e-04`, 且低于 Random `AMI p_holm=0.0072`）**；下游肯定合并会动态改写后续候选池（如 `FR M_13` 无上限下双代表帖 `86` 次、单代表帖 `72` 次）。
   - **预控 `B=10k` / `B=5k`**：`2-Medoid`（`88.96 / 85.85` 与 `88.73 / 85.62`）在每个预算点均保持最高点估计（`1-Boundary` 随预算放宽呈单调恶化：`83.76 -> 80.02 -> 79.33`）。
3. **分语料效应量、`M_21` 剔除与时序相关性检验（Tables `13A–13B`）**：已全部纳入 `EN HO-16` / `FR HO-11` 效应量、`Pooled-26`（剔除 `Event2012 M_21` 得 `+6.46 AMI`, `p=6.03e-05`）、`moving_block_bootstrap_ci`（`L=2, 3`）与 `leave_contiguous_window_out_sensitivity`（3 日滑窗删除），5 张配套图件（300 DPI PNG + PDF）见 [`docs/figures/`](figures/)。

### 4.6 同量级跨模型补充实验（5 组 Colab T4 本地冷启动，10 模型三大家族完整对照）

为在第五章（[`FRAG_SED_PAPER_DRAFT.md`](FRAG_SED_PAPER_DRAFT.md) §5.4.2 表 4–5 及图 4）呈现三类异构验证器家族共 **10 个模型** 的完整稳定性与冷启动效率对照，我们在 Google Colab `Tesla T4` 上使用各自锁定的默认最优结构参数完成了 5 组同量级本地模型补充实验（全部选定行均实测 **`pair_cache_hits = 0`**；统一总结见 [`CH5_PEER_MODELS_SUMMARY.md`](results/ch5_supplements/peer_models/CH5_PEER_MODELS_SUMMARY.md) 与 [`ch5_peer_models_consolidated.json`](results/ch5_supplements/peer_models/ch5_peer_models_consolidated.json)）：

| 模型标识（归档链接） | HuggingFace / Ollama ID | 家族 / 精度 | `Dev-10` 阈值 / 模式 | `Event2012` Full-21 | `Event2018` Full-16 | **`Pooled-27 HO`** | `Pooled-37` Avg | Calls | Tokens (`EN / FR / Total`) | Exposure | Verif Cold (`37` / `3L`) | E2E T4-Ref (`37` / `3L`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`qwen3_reranker_8b`](results/ch5_supplements/peer_models/qwen3_reranker_8b/Ch5_peer_qwen3_reranker_8b_summary.md) ([JSON](results/ch5_supplements/peer_models/qwen3_reranker_8b/Ch5_peer_qwen3_reranker_8b_summary.json)) | `Qwen/Qwen3-Reranker-8B` | 8B Cross-Encoder (`nf4_bf16`) | `thr=0.05` (`81.357`) | 90.37 / 91.20 / 84.14 | **82.59 / 83.20 / 77.27** | **88.35 / 89.10 / 82.86** | **87.01 / 87.74 / 81.17** | 1,434 | 261,954 / 405,625 / 667,579 | 3.97% | 6,133.20s / 791.51s | 6,327.02s / 830.02s |
| [`bge_reranker_v2_m3`](results/ch5_supplements/peer_models/bge_reranker_v2_m3/Ch5_peer_bge_reranker_v2_m3_summary.md) ([JSON](results/ch5_supplements/peer_models/bge_reranker_v2_m3/Ch5_peer_bge_reranker_v2_m3_summary.json)) | `BAAI/bge-reranker-v2-m3` | 0.56B Cross-Encoder (`fp16`) | `thr=0.05` (`75.117`) | 88.17 / 89.18 / 77.88 | 79.36 / 80.14 / 70.28 | 86.31 / 87.23 / 77.68 | 84.36 / 85.27 / 74.60 | 1,518 | 114,579 / 241,358 / **355,937** | **3.95%** | **39.61s / 5.79s** | **233.43s / 44.30s** |
| [`mxbai_rerank_base_v2`](results/ch5_supplements/peer_models/mxbai_rerank_base_v2/Ch5_peer_mxbai_rerank_base_v2_summary.md) ([JSON](results/ch5_supplements/peer_models/mxbai_rerank_base_v2/Ch5_peer_mxbai_rerank_base_v2_summary.json)) | `mixedbread-ai/mxbai-rerank-base-v2` | 0.5B Cross-Encoder (`fp16`) | `thr=0.85` (`76.200`) | 86.91 / 87.93 / 77.15 | 74.52 / 75.27 / 65.02 | 82.63 / 83.60 / 72.40 | 81.55 / 82.46 / 71.91 | **1,339** | 233,489 / 382,518 / 616,007 | 4.05% | 67.10s / 8.23s | 260.92s / 46.74s |
| [`deepseek_r1_8b`](results/ch5_supplements/peer_models/deepseek_r1_8b/Ch5_peer_deepseek_r1_8b_summary.md) ([JSON](results/ch5_supplements/peer_models/deepseek_r1_8b/Ch5_peer_deepseek_r1_8b_summary.json)) | `deepseek-r1:8b` | 8B LLM (`ollama_gguf`) | `generate_raw_prefill` (`Q5`) | 87.37 / 88.51 / 75.02 | 80.36 / 81.14 / 71.45 | 85.73 / 86.77 / 74.79 | 84.34 / 85.32 / 73.47 | 2,759 | 320,488 / 511,068 / 831,556 | 4.00% | 966.12s / 136.15s | 1,159.94s / 174.66s |
| [`llama31_8b`](results/ch5_supplements/peer_models/llama31_8b/Ch5_peer_llama31_8b_summary.md) ([JSON](results/ch5_supplements/peer_models/llama31_8b/Ch5_peer_llama31_8b_summary.json)) | `NousResearch/Meta-Llama-3.1-8B-Instruct` | 8B LLM (`nf4_bf16`) | `Q5 locked` (`11` err) | **90.14 / 90.98 / 83.80** | 75.60 / 76.29 / 60.10 | 85.18 / 85.98 / 76.02 | 83.86 / 84.63 / 73.55 | 1,820 | 260,805 / 289,513 / 550,318 | 4.13% | 4,925.66s / 676.64s | 5,119.48s / 715.15s |

- **核心跨家族发现**（全量 `10` 模型含原有 `Qwen3-8B`、`Qwen3-Reranker-0.6B`、`kev-9b`、`clef-flash`、`laya-multilingual` 详见 [PAPER_TABLES_CANONICAL.md §Table 14](PAPER_TABLES_CANONICAL.md)）：
  1. **`Qwen3-Reranker-8B` 规模收益显著**：在 `0.6B` 同系列上扩至 `8B`（T4 4-bit NF4，`thr=0.05`）将 `Pooled-27 HO` 从 `87.51 / 88.33 / 79.97` 推升至 **`88.35 / 89.10 / 82.86`**（法语 Full-16 提升 `+1.17 AMI / +2.79 ARI` 至 `82.59 / 77.27`），且保持 `0` 生成 Token 与 `0` 解析错误；单卡 `T4 FP16` 下的 `0.6B` 仍保持 `18×` 更快吞吐（`341.30s` vs `6,133.20s`）。
  2. **`bge-reranker-v2-m3` 的极致效率—精度平衡**：仅耗 **`39.61s`** T4 核验冷耗时与 **`355,937`** encoder tokens（`-43.2%` vs `Qwen3-8B`），即取得 **`86.31 / 87.23 / 77.68`**（`Pooled-27 HO`），全流领先 `RagSEDE (32B)` `+3.68 AMI / +7.20 ARI`。
  3. **无泄漏 `Dev-10` 校准对异构重排器的必要性**：`mxbai-rerank-base-v2` 沿用 `0.05` 时法语过合并跌至 `32.74`，而严格无泄漏 `Dev-10` 自动选中 `thr=0.85` 将其拉升至 `74.52`（`Pooled-27 HO 82.63 / 83.60 / 72.40`）。
  4. **同底座 LLM 横向对比**：与全量帖子增强的 `LHG (Llama3.1-8B)` 相比，`FragSED × Llama-3.1-8B` 在 `Event2012` 仅暴露 `4.13%` 原始帖即达 **`90.14 / 83.80`**（`+6.35 AMI / +8.97 ARI`）；`DeepSeek-R1-8B` 依托 `Ollama generate_raw_prefill` 实现 `0` 思考滞留与 `0` JSON 错误，双语均衡度大幅优于 `Llama-3.1-8B`（法语 `80.36` vs `75.60`）。


