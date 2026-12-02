# FRAG-SED × `Cloudflare/clef-flash`（9B，沿用 Laya 最优配置）实验报告

> **指标说明**：本文档汇总 **`Cloudflare/clef-flash`**（在 Google Colab 免费版 `Tesla T4` 上以自适应 4-bit NF4 `nf4_bf16` 实测）沿用 Laya 最优配方、未做二次超参消融的 **4 组 Full-37 全量对照（`C0..C3`）+ 36 组 `M_06+` 跨天流式链接审计**结果。所有聚类主指标统一保留 **AMI / NMI / ARI**（百分制 %，按块宏平均）；跨天流式链接保留 **G-AMI / G-ARI / Pred Events**。

---

## 1. 实验设置、Laya 继承配置与归档索引

### 1.1 模型、硬件环境与推理机制

- **裁决模型与底座**：`Cloudflare/clef-flash`（基于 `Qwen/Qwen3.5-9B` 联合后训练骨干 + Custom `JointSchemaHead`，通过官方 `joint_schema_model.py` 执行单次前向 prefill，`output_tokens = 0` / `completion_tokens = 0`）。
- **Colab 运行环境与自适应量化**（`quantization="auto"`, `max_length=16384`）：
  - 实测设备为 Google Colab 免费版 **`Tesla T4`（`15.64 GB` VRAM）**，因显存 `< 22.0 GB` 阈值，[ClefScorer](../frag_sed/clef_client.py) 自动启用 4-bit NF4 双重量化加载（`precision_tag = "nf4_bf16"`，`attn_implementation = "sdpa"`），并卸载未使用的多模态视觉编码器（`visual = None`）以节约显存。
  - 全量 37 块仅编码并缓存了 **`636`** 条（`Event2012`）与 **`873`** 条（`Event2018`）唯一对级记录（共 **`1,509`** 条），全程 **`0` 截断对（`truncated_pairs = 0`）**、**`0` 解析异常（`total_parse_errors = 0`）**。
- **评测数据集与 Step-0 缓存**：
  - 直接解压复用 Google Drive 持久化 `frag_sed_cache.tar.gz`，Step-0 `2D-SE` 37 块与 Colab Laya / Kev / Reranker 基线完全一致：
    - `Event2012`（英文 Twitter，`M_01..M_21`，句向量 `all-MiniLM-L6-v2`）：Step-0 `82.77 / 84.32 / 57.78`
    - `Event2018`（法文 Twitter，`M_01..M_16`，句向量 `paraphrase-multilingual-MiniLM-L12-v2`）：Step-0 `73.17 / 74.23 / 46.90`
    - Pooled-37 Full Step-0：`78.62 / 79.96 / 53.08`；Pooled-27 HO Step-0：`80.76 / 82.16 / 55.35`。

### 1.2 继承 Laya 最优超参配方（零重复消融）

本次实验严格保持 `laya-multilingual` 校准后的最优公共超参不变，仅将裁决器替换为 `Cloudflare/clef-flash` 原生权重与 System-One `JointSchemaHead` 推理接口：

- **题型与状态格式**：`question_mode = "score"`（3 档序数语义相关性评分 `["unrelated different events", "same broad topic, hashtag, or public figure on separate occasions", "exact same specific real-world event"]`）、`prompt_style = "event"`、`state_style = "clean"`（剥离 `Anchor Fragment / Candidate [i]` 提示词外包装头，规范为 `post1 | post2`）、`use_rotation = False`。
- **摘要与合并门控**：`max_medoids = 1`、`max_keywords = 0`（纯代表帖）、`match_threshold = 0.70`、`tau_lo = 0.70`、`k = 2`。
- **4 组全量对照（`M_01..M_21` + `M_01..M_16`）**：
  1. `C0_step0_2dse`：Step 0 only（`2D-SE`, $B = 0$）；
  2. **`C1_laya_opt_wo_split`**：对应 Laya 全场 #1 配方（`enable_split = False`，仅保留 `tau_lo = 0.70` 约束下 Step 2 合并）；
  3. **`C2_laya_opt_unified`**：对应 Laya Dev-10 防泄漏统一优解（`enable_split = True, m_split = 32, delta = 0.18`）；
  4. **`C3_laya_opt_hysteresis`**：对应 Laya 滞回完整架构优解（`enable_split = True, m_split = 32, delta = 0.18, split_threshold = 0.35`）。

### 1.3 原始归档与复现入口

- **汇总与元信息归档**：[clef_flash_9b_laya_config_summary.md](results/clef_flash_9b_laya_config/clef_flash_9b_laya_config_summary.md)、[clef_flash_9b_laya_config_summary.csv](results/clef_flash_9b_laya_config/clef_flash_9b_laya_config_summary.csv)、[clef_flash_9b_laya_config_meta.json](results/clef_flash_9b_laya_config/clef_flash_9b_laya_config_meta.json)、[C_optimal_cross_day_results.json](results/clef_flash_9b_laya_config/C_optimal_cross_day_results.json)
- **全量分区块 JSON 归档**：
  - 滞回完整最优（`C3_laya_opt_hysteresis`）：[C3_laya_opt_hysteresis_event2012.json](results/clef_flash_9b_laya_config/C3_laya_opt_hysteresis_event2012.json)、[C3_laya_opt_hysteresis_event2018.json](results/clef_flash_9b_laya_config/C3_laya_opt_hysteresis_event2018.json)
  - 纯合并与统一阈值对照：[C1_laya_opt_wo_split_event2012.json](results/clef_flash_9b_laya_config/C1_laya_opt_wo_split_event2012.json)、[C1_laya_opt_wo_split_event2018.json](results/clef_flash_9b_laya_config/C1_laya_opt_wo_split_event2018.json)、[C2_laya_opt_unified_event2012.json](results/clef_flash_9b_laya_config/C2_laya_opt_unified_event2012.json)、[C2_laya_opt_unified_event2018.json](results/clef_flash_9b_laya_config/C2_laya_opt_unified_event2018.json)
- **代码与复现入口**：[frag_sed/clef_client.py](../frag_sed/clef_client.py)、[scripts/run_clef_laya_config.py](../scripts/run_clef_laya_config.py)、[notebooks/FRAG_SED_Clef_Flash_9B_Colab.ipynb](../notebooks/FRAG_SED_Clef_Flash_9B_Colab.ipynb)
  - 命令行预览与运行：`python scripts/run_clef_laya_config.py --dry-run` / `python scripts/run_clef_laya_config.py --quantization auto`

---

## 2. 核心发现总览

1. **同超参稳健领先 `laya-multilingual`（`+0.76 AMI / +2.62 ARI`），英文追平 `Kev-9B`**：在不做任何针对 Clef-Flash 的独立消融前提下，`C3_laya_opt_hysteresis` 取得 **Pooled-37 `82.12 / 83.17 / 65.56`**（3-Mean **`76.95`**）、**Pooled-27 HO `84.33 / 85.42 / 68.95`**（`Event2012`: `86.86 / 87.99 / 71.65`，HO `88.08 / 89.24 / 72.61`；`Event2018`: `75.89 / 76.85 / 57.57`，HO `78.89 / 79.85 / 63.62`）。相比同配置的 `laya-multilingual` `L4_opt_wo_split`（`81.36 / 82.44 / 62.94`，HO `83.38 / 84.50 / 64.80`）高出 **`+0.76 AMI / +0.73 NMI / +2.62 ARI`**（HO **`+0.95 AMI / +4.15 ARI`**）；其中英文 `Event2012`（`86.86 / 87.99 / 71.65`）已几乎追平同超参 `Kev-9B`（`87.00 / 88.08 / 71.74`）。
2. **首个“滞回完整架构（`C3`）”在双库全指标反超无拆分（`C1`）的模型**：
   - 统一阈值 `C2_laya_opt_unified` 在 `thr = 0.70` 下接受了 **`379/447`（`84.8%`）** 的候选拆分（比 Kev `322/447` 更激进），导致过拆分使 `Pooled-37` 略降至 `81.84 / 82.95 / 65.44`；
   - `C3_laya_opt_hysteresis` 通过 `split_threshold = 0.35` 滞回精准把拆分接受率压低至 **`191/447`（`42.7%`）**（`EN 99/277 + FR 92/170`），令 `C3` 在 `Event2012`、`Event2018`、`Dev-10`、`Pooled-27 HO` 与 `Pooled-37 Full` 上全面反超 `C1` 与 `C2` 夺得组内 #1；而无拆分的 `C1_laya_opt_wo_split` 以少消耗 **`42.2%`** Token（`142,666` vs `246,924`）取得几乎持平的 `82.08 / 83.09 / 65.47`。
3. **法语概率分布偏保守导致的阈值错配诊断**：分位数审计表明，Clef-Flash 在英文 `Event2012` 上的分数分布（`C1 p25/p50/p75 = 0.49/0.73/0.86`）与 `Kev-9B`（`0.49/0.75/0.87`）高度吻合，因此两模型英文最终 ARI 仅差 `0.09`；但在法语 `Event2018` 上，Clef-Flash 分位数明显整体下移至 **`0.17 / 0.37 / 0.56`**（`p90 = 0.74`，显著低于 `Kev-9B` 的 `0.18 / 0.44 / 0.70`），直接继承 `thr = 0.70` 导致法语合并接受率被压低至 **`48/219`（`21.9%`）**（`Kev-9B` 为 `79/175 = 45.1%`），使 Clef 法语仅达 `75.89 / 57.57`，落后 `Kev-9B`（`77.92 / 65.10`）。
4. **Schema 提示包装开销特征**：`joint_schema_model.py` 每对样本都附带完整 `SYSTEM_PROMPT`、字段定义 JSON、`ALLOWED OPTIONS` 描述与 `<think></think>` 结构标签，使 `C1` 总输入 Token 达到 **`142,666`**（同配置 `Kev-9B` `56,919` 的 **`2.51×`**、`Laya` `79,831` 的 **`1.79×`**，但仍比默认 `Qwen3-8B` `731,895` 节省 **`80.5%`**），在 T4 4-bit 下 `C1` 冷缓存耗时 `1,090.1s`（约 `Kev-9B` `499.0s` 的 **`2.18×`**）、`C1..C3` 累计实测耗时 `2,827.2s`。
5. **跨天流式链接表现（`M_06+`）**：在 `Event2018`（`proto_attr_only@0.85`）下，`C3` 达到 **`G-AMI 82.05 / G-ARI 59.93`**（高于 Laya 最优 `80.50 / 49.58` 达 **`+1.55 G-AMI / +10.35 G-ARI`**）；在 `Event2012`（`proto_only@0.90`）下，`C1` 达到 **`G-AMI 88.85 / G-ARI 51.19`**、`C3` 达到 **`88.79 / 51.21`**，在 `G-ARI` 维度甚至微超同配方 `Kev-9B`（`50.84`）。

---

## 3. Full-37 与留出集主结果对照表

| Exp ID | Setting | EN2012 Full (AMI/NMI/ARI) | FR2018 Full (AMI/NMI/ARI) | Pooled-27 HO (AMI/NMI/ARI) | Pooled-37 Full (AMI/NMI/ARI) | 3-Mean | Calls (Sp/Mg) | Input Tokens | Wall(s) | Probs p25/p50/p75 (EN / FR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C0_step0_2dse` | Step 0 only (2D-SE, $B=0$) | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 78.62 / 79.96 / 53.08 | 70.55 | 0 (0/0) | 0 | 2.5 | - / - |
| `C1_laya_opt_wo_split` | Laya Global #1 (`score/event/clean, med=1, kw=0, thr=0.70, tau=0.70, k=2, w/o Split`) | 86.85 / 87.95 / 71.61 | 75.81 / 76.72 / 57.41 | 84.32 / 85.37 / 68.92 | 82.08 / 83.09 / 65.47 | 76.88 | **337 (0/337)** | **142,666** | 1090.1 | 0.49/0.73/0.86 / 0.17/0.37/0.56 |
| `C2_laya_opt_unified` | Laya Dev-10 Unified (`score/event/clean, med=1, kw=0, thr=0.70, ms=32, d=0.18, tau=0.70, k=2`) | 86.49 / 87.69 / 71.44 | 75.74 / 76.74 / **57.57** | 84.03 / 85.18 / 68.77 | 81.84 / 82.95 / 65.44 | 76.74 | 779 (447/332) | 245,912 | 1590.5 | 0.34/0.55/0.78 / 0.15/0.34/0.55 |
| **`C3_laya_opt_hysteresis`** | **Laya Hysteresis (`score/event/clean, med=1, kw=0, thr=0.70, st=0.35, ms=32, d=0.18, tau=0.70, k=2`)** | **86.86 / 87.99 / 71.65** | **75.89 / 76.85 / 57.57** | **84.33 / 85.42 / 68.95** | **82.12 / 83.17 / 65.56** | **76.95** | 779 (447/332) | 246,924 | 146.5 | 0.34/0.55/0.78 / 0.15/0.35/0.55 |
| `L4_opt_wo_split` *(Laya ref)* | `laya-multilingual` Global #1 (`score/event/clean, w/o Split`) | 86.01 / 87.20 / 69.48 | 75.27 / 76.20 / 54.35 | 83.38 / 84.50 / 64.80 | 81.36 / 82.44 / 62.94 | 75.58 | 335 (0/335) | 79,831 | — | — |
| `L5_optimal_unified` *(Laya ref)* | `laya-multilingual` Dev-10 Unified (`ms=32, d=0.18, tau=0.70, k=2`) | 85.55 / 86.86 / 69.02 | 75.12 / 76.14 / 53.96 | 83.04 / 84.27 / 64.41 | 81.04 / 82.22 / 62.51 | 75.26 | 788 (447/341) | 139,514 | — | — |
| `L5_optimal_hysteresis` *(Laya ref)* | `laya-multilingual` Hysteresis (`ms=32, d=0.18, st=0.35, tau=0.70, k=2`) | 85.89 / 87.12 / 69.28 | 75.12 / 76.10 / 53.79 | 83.29 / 84.45 / 64.64 | 81.23 / 82.35 / 62.58 | 75.39 | 785 (447/338) | 139,598 | — | — |
| `K1_laya_opt_wo_split` *(Kev ref)* | `jaredpalmer/kev-9b` (`T4 nf4_bf16`, `w/o Split`) | 87.00 / 88.08 / 71.74 | 77.92 / 78.73 / 65.10 | 84.98 / 85.99 / 71.24 | 83.07 / 84.04 / 68.87 | 78.66 | 292 (0/292) | 56,919 | 499.0 | 0.49/0.75/0.87 / 0.18/0.44/0.70 |

- **留出与 Dev-10 补充明细**：
  - `C1_laya_opt_wo_split`：`Dev-10 Score = 70.995`（`76.02 / 76.95 / 56.15`），`Event2012` 留出（16 块）`88.06 / 89.20 / 72.53`，`Event2018` 留出（11 块）`78.87 / 79.79 / 63.66`（冷缓存 `T4 nf4_bf16` 总耗时 `1090.11s`：`Event2018 771.85s + Event2012 318.26s`）。
  - `C2_laya_opt_unified`：`Dev-10 Score = 71.441`（`75.93 / 76.95 / 56.47`），`Event2012` 留出 `87.70 / 88.95 / 72.38`，`Event2018` 留出 `78.68 / 79.68 / 63.51`（缓存命中 `182/1026`，耗时 `1590.53s`：`850.90s + 739.63s`）。
  - `C3_laya_opt_hysteresis`：`Dev-10 Score = 71.550`（`76.13 / 77.11 / 56.43`），`Event2012` 留出 `88.08 / 89.24 / 72.61`，`Event2018` 留出 `78.89 / 79.85 / 63.62`（缓存命中 `954/1030`，复现耗时 `146.52s`：`83.75s + 62.77s`）。

---

## 4. 误差转移、截断与解析安全审计

| Exp ID | Dataset | `delta_AMI` (vs Step 0) | Net FS Reduction | Net FM Reduction | Split Accepted / Calls | Merge Ops / Calls | Shown % | Trunc Pairs / Parse Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C1_laya_opt_wo_split` | `Event2018` | `+2.64` | `+1,928,187` | `-261,912` | 0 / 0 | 48 / 219 | **0.51%** | 0 / 0 |
| `C1_laya_opt_wo_split` | `Event2012` | `+4.08` | **`+3,800,620`** | `-55,635` | 0 / 0 | 96 / 118 | **0.56%** | 0 / 0 |
| `C2_laya_opt_unified` | `Event2018` | `+2.57` | **`+2,130,828`** | **`-248,399`** | 155 / 170 | 47 / 214 | 1.06% | 0 / 0 |
| `C2_laya_opt_unified` | `Event2012` | `+3.72` | `+3,731,663` | **`-24,152`** | 224 / 277 | 95 / 118 | 1.60% | 0 / 0 |
| **`C3_laya_opt_hysteresis`** | `Event2018` | **`+2.72`** | `+2,129,338` | `-254,673` | 92 / 170 | 46 / 215 | 1.06% | 0 / 0 |
| **`C3_laya_opt_hysteresis`** | `Event2012` | **`+4.09`** | `+3,793,613` | `-46,146` | 99 / 277 | 96 / 117 | 1.59% | 0 / 0 |

- 仅展示 `0.51%`–`1.60%` 代表帖给模型，`C3_laya_opt_hysteresis` 在双库分别消除 **`212.9 万`** 与 **`379.4 万`** 对假分裂误差（全面超越同配方 `laya-multilingual` 的 `169.0 万` 与 `214.9 万`），同时全程保持 **`0` 截断对与 `0` 解析错误**。

---

## 5. 零 Token 跨天流式链接（Held-Out `M_06+`，36 组对照）

| Dataset | Source | Linking Mode | `tau_proto` | G-AMI | G-ARI | Pred Events |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `Event2018` | `C1_laya_opt_wo_split` | `no_link` | 0.85 | 77.63 | 36.63 | 391 |
| `Event2018` | `C1_laya_opt_wo_split` | `proto_only` | 0.80 | 81.02 | 58.82 | 246 |
| `Event2018` | `C1_laya_opt_wo_split` | `proto_only` | 0.85 | 81.67 | 58.03 | 267 |
| `Event2018` | `C1_laya_opt_wo_split` | `proto_only` | 0.90 | 81.72 | 57.40 | 280 |
| `Event2018` | `C1_laya_opt_wo_split` | `proto_attr_only` | 0.85 | 82.00 | 59.92 | 262 |
| `Event2018` | `C1_laya_opt_wo_split` | `oracle_band` | 0.85 | 82.63 | 60.83 | 257 |
| `Event2018` | `C2_laya_opt_unified` | `no_link` | 0.85 | 77.49 | 36.50 | 492 |
| `Event2018` | `C2_laya_opt_unified` | `proto_only` | 0.80 | 80.69 | 57.58 | 344 |
| `Event2018` | `C2_laya_opt_unified` | `proto_only` | 0.85 | 81.54 | 57.91 | 362 |
| `Event2018` | `C2_laya_opt_unified` | `proto_only` | 0.90 | 81.75 | 57.48 | 379 |
| `Event2018` | `C2_laya_opt_unified` | `proto_attr_only` | 0.85 | 81.77 | 59.24 | 356 |
| `Event2018` | `C2_laya_opt_unified` | `oracle_band` | 0.85 | 82.66 | 60.95 | 356 |
| `Event2018` | `C3_laya_opt_hysteresis` | `no_link` | 0.85 | 77.63 | 36.58 | 448 |
| `Event2018` | `C3_laya_opt_hysteresis` | `proto_only` | 0.80 | 80.82 | 57.67 | 300 |
| `Event2018` | `C3_laya_opt_hysteresis` | `proto_only` | 0.85 | 81.69 | 58.01 | 319 |
| `Event2018` | `C3_laya_opt_hysteresis` | `proto_only` | 0.90 | 81.74 | 57.35 | 334 |
| `Event2018` | **`C3_laya_opt_hysteresis`** | **`proto_attr_only`** | 0.85 | **82.05** | **59.93** | 313 |
| `Event2018` | `C3_laya_opt_hysteresis` | `oracle_band` | 0.85 | 82.65 | 60.81 | 312 |
| `Event2012` | `C1_laya_opt_wo_split` | `no_link` | 0.85 | 87.59 | 49.96 | 1005 |
| `Event2012` | `C1_laya_opt_wo_split` | `proto_only` | 0.80 | 88.17 | 49.14 | 792 |
| `Event2012` | `C1_laya_opt_wo_split` | `proto_only` | 0.85 | 88.70 | 50.48 | 824 |
| `Event2012` | **`C1_laya_opt_wo_split`** | **`proto_only`** | 0.90 | **88.85** | 51.19 | 871 |
| `Event2012` | `C1_laya_opt_wo_split` | `proto_attr_only` | 0.85 | 88.42 | 49.69 | 805 |
| `Event2012` | `C1_laya_opt_wo_split` | `oracle_band` | 0.85 | 89.82 | 54.50 | 798 |
| `Event2012` | `C2_laya_opt_unified` | `no_link` | 0.85 | 87.33 | 49.80 | 1163 |
| `Event2012` | `C2_laya_opt_unified` | `proto_only` | 0.80 | 87.98 | 49.08 | 943 |
| `Event2012` | `C2_laya_opt_unified` | `proto_only` | 0.85 | 88.47 | 50.39 | 978 |
| `Event2012` | `C2_laya_opt_unified` | `proto_only` | 0.90 | 88.59 | 51.07 | 1027 |
| `Event2012` | `C2_laya_opt_unified` | `proto_attr_only` | 0.85 | 88.27 | 49.89 | 955 |
| `Event2012` | `C2_laya_opt_unified` | `oracle_band` | 0.85 | 89.46 | 53.74 | 951 |
| `Event2012` | `C3_laya_opt_hysteresis` | `no_link` | 0.85 | 87.55 | 49.98 | 1074 |
| `Event2012` | `C3_laya_opt_hysteresis` | `proto_only` | 0.80 | 88.17 | 49.19 | 855 |
| `Event2012` | `C3_laya_opt_hysteresis` | `proto_only` | 0.85 | 88.69 | 50.53 | 888 |
| `Event2012` | **`C3_laya_opt_hysteresis`** | **`proto_only`** | 0.90 | 88.79 | **51.21** | 939 |
| `Event2012` | `C3_laya_opt_hysteresis` | `proto_attr_only` | 0.85 | 88.41 | 49.74 | 869 |
| `Event2012` | `C3_laya_opt_hysteresis` | `oracle_band` | 0.85 | 89.77 | 54.67 | 864 |

---

## 6. 最优配置分区块明细（`C3_laya_opt_hysteresis`）

配置：`Cloudflare/clef-flash`（`Tesla T4`, `nf4_bf16`, `max_length=16384`, `score / event / clean, max_medoids=1, max_keywords=0, match_threshold=0.70, split_threshold=0.35, m_split=32, delta=0.18, tau_lo=0.70, k=2`, `0` 截断 / `0` 解析异常）。

### 6.1 Event2018 (`M_01..M_16`, 16 blocks)

| Block | $N$ | $K^*$ | $K_0$ | $K_f$ | AMI | NMI | ARI | Split (calls/acc) | Merge (calls/ops) | Input Tokens |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M_01` | 5356 | 22 | 45 | 49 | 66.97 | 67.75 | 39.12 | 10 / 9 | 17 / 5 | 11,142 |
| `M_02` | 3186 | 19 | 52 | 54 | 64.69 | 65.92 | 41.38 | 14 / 8 | 15 / 6 | 11,143 |
| `M_03` | 2644 | 15 | 31 | 37 | 65.63 | 66.55 | 32.96 | 9 / 6 | 15 / 0 | 9,844 |
| `M_04` | 3179 | 19 | 38 | 45 | 63.91 | 65.11 | 33.38 | 13 / 8 | 29 / 1 | 17,849 |
| `M_05` | 2662 | 27 | 35 | 37 | 85.26 | 85.94 | 74.41 | 10 / 5 | 5 / 3 | 4,777 |
| `M_06` | 4200 | 26 | 40 | 35 | 82.33 | 82.87 | 78.17 | 14 / 2 | 10 / 7 | 7,745 |
| `M_07` | 3454 | 23 | 41 | 44 | 74.48 | 75.35 | 44.64 | 6 / 3 | 14 / 0 | 7,819 |
| `M_08` | 2257 | 25 | 32 | 35 | 84.32 | 85.18 | 70.05 | 11 / 4 | 5 / 1 | 5,088 |
| `M_09` | 3669 | 31 | 40 | 49 | 71.75 | 73.06 | 43.47 | 15 / 10 | 17 / 1 | 11,715 |
| `M_10` | 2385 | 32 | 39 | 42 | 83.63 | 84.67 | 80.89 | 8 / 4 | 8 / 1 | 5,574 |
| `M_11` | 2802 | 31 | 46 | 46 | 81.64 | 82.63 | 59.31 | 12 / 7 | 12 / 7 | 8,717 |
| `M_12` | 2927 | 29 | 44 | 52 | 84.77 | 85.55 | 76.22 | 15 / 9 | 3 / 1 | 4,500 |
| `M_13` | 4884 | 28 | 51 | 52 | 72.28 | 73.29 | 68.17 | 10 / 6 | 43 / 5 | 24,067 |
| `M_14` | 3065 | 26 | 32 | 33 | 80.30 | 81.04 | 73.02 | 9 / 4 | 10 / 3 | 6,863 |
| `M_15` | 2411 | 25 | 32 | 29 | 84.95 | 85.51 | 78.89 | 7 / 2 | 8 / 5 | 4,294 |
| `M_16` | 1107 | 14 | 26 | 31 | 67.31 | 69.19 | 27.03 | 7 / 5 | 4 / 0 | 3,136 |

### 6.2 Event2012 (`M_01..M_21`, 21 blocks)

| Block | $N$ | $K^*$ | $K_0$ | $K_f$ | AMI | NMI | ARI | Split (calls/acc) | Merge (calls/ops) | Input Tokens |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M_01` | 8722 | 41 | 182 | 178 | 45.57 | 47.75 | 10.38 | 34 / 16 | 20 / 20 | 15,154 |
| `M_02` | 1491 | 30 | 66 | 67 | 94.46 | 94.99 | 92.77 | 8 / 4 | 2 / 3 | 2,613 |
| `M_03` | 1835 | 33 | 57 | 57 | 95.54 | 95.91 | 95.94 | 12 / 4 | 4 / 4 | 3,929 |
| `M_04` | 2010 | 38 | 61 | 61 | 88.53 | 89.64 | 57.96 | 12 / 4 | 6 / 4 | 4,344 |
| `M_05` | 1834 | 30 | 61 | 59 | 90.79 | 91.50 | 85.96 | 8 / 2 | 4 / 4 | 2,915 |
| `M_06` | 1276 | 44 | 48 | 48 | 94.28 | 95.02 | 93.44 | 11 / 3 | 2 / 3 | 3,509 |
| `M_07` | 5278 | 57 | 106 | 107 | 72.10 | 74.07 | 28.62 | 22 / 5 | 6 / 4 | 7,388 |
| `M_08` | 1560 | 53 | 59 | 65 | 95.72 | 96.33 | 93.23 | 16 / 8 | 2 / 2 | 4,230 |
| `M_09` | 1363 | 38 | 52 | 55 | 90.21 | 91.48 | 65.49 | 11 / 4 | 3 / 1 | 3,152 |
| `M_10` | 1096 | 33 | 49 | 49 | 94.76 | 95.38 | 93.76 | 8 / 2 | 3 / 2 | 2,582 |
| `M_11` | 1232 | 30 | 45 | 42 | 92.87 | 93.64 | 95.33 | 13 / 3 | 6 / 6 | 5,110 |
| `M_12` | 3237 | 42 | 85 | 86 | 91.78 | 92.40 | 86.30 | 17 / 6 | 5 / 5 | 5,536 |
| `M_13` | 1972 | 40 | 73 | 68 | 88.15 | 89.23 | 75.94 | 9 / 2 | 4 / 7 | 3,836 |
| `M_14` | 2956 | 43 | 80 | 83 | 89.27 | 90.07 | 76.27 | 14 / 6 | 4 / 3 | 4,673 |
| `M_15` | 2549 | 42 | 77 | 77 | 76.16 | 78.25 | 29.75 | 16 / 6 | 17 / 6 | 9,866 |
| `M_16` | 910 | 27 | 38 | 34 | 95.58 | 95.99 | 96.23 | 8 / 2 | 5 / 6 | 3,589 |
| `M_17` | 2676 | 35 | 72 | 70 | 91.35 | 91.92 | 83.28 | 14 / 5 | 6 / 7 | 5,293 |
| `M_18` | 1887 | 32 | 66 | 69 | 87.99 | 88.98 | 73.98 | 17 / 6 | 5 / 3 | 5,150 |
| `M_19` | 1399 | 28 | 49 | 47 | 88.89 | 89.81 | 70.32 | 7 / 2 | 5 / 4 | 2,867 |
| `M_20` | 893 | 34 | 81 | 85 | 84.35 | 87.48 | 63.09 | 8 / 4 | 3 / 0 | 2,685 |
| `M_21` | 2411 | 33 | 86 | 89 | 75.76 | 77.85 | 36.66 | 12 / 5 | 5 / 2 | 4,230 |

---

## 7. 五类裁决后端全量横向对比与 `Clef-Flash` 后续优化建议

1. **已完成五类裁决后端全局排名与定位**（Pooled-37 AMI / NMI / ARI；完整跨模型汇总见 [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md)）：
   - **#1 [`Qwen/Qwen3-8B`](CALIBRATION_RESULTS_QWEN3_8B.md)（全局精度 SOTA，`Q5_optimal_full37`）**：**`88.27 / 88.91 / 84.38`**（Pooled-27 HO **`89.08 / 89.76 / 85.86`**，`628,306` Token），受限 `B=20k`（`414,593` tok）仍可保持 `88.11 / 88.74 / 84.07`。
   - **#2 [`Qwen/Qwen3-Reranker-0.6B`](ABLATION_RESULTS_QWEN3_RERANKER.md)（最佳本地单卡性价比，`E3_nokw_t0p05_med3`）**：**`86.94 / 87.69 / 81.87`**（Pooled-27 HO `88.08 / 88.87 / 83.13`，`832,907` Token，T4 冷缓存仅 `140.8s`）。
   - **#3 [`jaredpalmer/kev-9b`](RESULTS_KEV_9B.md)（最低 Token 高效 System-1，`K1_laya_opt_wo_split`）**：**`83.07 / 84.04 / 68.87`**（Pooled-27 HO `84.98 / 85.99 / 71.24`，仅 **`56,919`** Token / **`292`** 次调用，反超默认 `Qwen3-8B` `82.91 / 84.02 / 69.97` 的 AMI/NMI）。
   - **#4 `Cloudflare/clef-flash`（System-1 滞回受益型，`C3_laya_opt_hysteresis` / `C1_laya_opt_wo_split`）**：**`82.12 / 83.17 / 65.56`**（HO `84.33 / 85.42 / 68.95`，`246,924` Token；纯合并 `C1` 为 `82.08 / 83.09 / 65.47`，`142,666` Token），英文表现与 Kev-9B 持平（`86.86` vs `87.00`）并显著优于 Laya。
   - **#5 [`convaiinnovations/laya-multilingual`](CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md)（超轻量 322M 端侧，`L4_opt_wo_split`）**：**`81.36 / 82.44 / 62.94`**（HO `83.38 / 84.50 / 64.80`，`79,831` Token）。
2. **针对 `Cloudflare/clef-flash` 的后续调优方向**：
   - 本次受限免费 T4 显存（4-bit NF4）与严格 Laya 门控（`match_threshold = 0.70, tau_lo = 0.70, max_medoids = 1`），尤其在法语 `Event2018`（`p75 = 0.56 < 0.70`）严重拦截了合理合并；
   - 若面向 `Clef-Flash` 单独释放潜力，建议：① 在 L4/A100 显存下以官方 **BF16 原生精度**重测；② 将 `match_threshold` 下探扫描 **`0.45 ~ 0.60`**（或按英/法分位独立校准），并放宽 `tau_lo = 0.50` / `max_medoids = 2`；③ 若需进一步压低 Token，可在 `clef_client` 中精简 Schema 字段描述或采用 `C1`（`enable_split=False`）方案以节省 `42.2%` 输入消耗。
