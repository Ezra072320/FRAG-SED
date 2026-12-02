# FRAG-SED × `jaredpalmer/kev-9b`（沿用 Laya 最优配置）实验报告

> **指标说明**：本文档汇总 **`jaredpalmer/kev-9b`**（在 Google Colab 免费版 `Tesla T4` 上以自适应 4-bit NF4 `nf4_bf16` 实测）沿用 Laya 最优配方、未做二次超参消融的 **4 组 Full-37 全量对照（`K0..K3`）+ 36 组 `M_06+` 跨天流式链接审计**结果。所有聚类主指标统一保留 **AMI / NMI / ARI**（百分制 %，按块宏平均）；跨天流式链接保留 **G-AMI / G-ARI / Pred Events**。

---

## 1. 实验设置、Laya 继承配置与归档索引

### 1.1 模型、硬件环境与推理机制

- **裁决模型与底座**：`jaredpalmer/kev-9b`（基于 `Qwen/Qwen3.5-9B-Base` 冻结骨干 + rank-16 LoRA Adapter + Custom `PointerHead`），兼容 TypeSafe System-One 契约，`completion_tokens = 0`，保留 `head.pt` 自带官方校准温度 **`T = 2.1936`**（`2.193649959389252`）。
- **Colab 运行环境与自适应量化**（`quantization="auto"`）：
  - 实测设备为 Google Colab 免费版 **`Tesla T4`（`15.64 GB` VRAM）**，因显存 `< 22.0 GB` 阈值，[KevScorer](../frag_sed/kev_client.py) 自动启用 4-bit NF4 双重量化底座（`precision_tag = "nf4_bf16"`，非合并 PEFT LoRA + fp32 `PointerHead`，`attn_implementation = "sdpa"`）。
  - 全量 37 块仅编码并缓存了 **`599`** 条（`Event2012`）与 **`729`** 条（`Event2018`）唯一对级记录（共 **`1,328`** 条），全程 **`0` 截断对（`truncated_pairs = 0`）**、**`0` 解析异常（`parse_errors = 0`）**。
- **评测数据集与 Step-0 缓存**：
  - 直接解压复用 Google Drive 持久化 `frag_sed_cache.tar.gz`，Step-0 `2D-SE` 37 块与 Colab Laya / Reranker 基线完全一致：
    - `Event2012`（英文 Twitter，`M_01..M_21`，句向量 `all-MiniLM-L6-v2`）：Step-0 `82.77 / 84.32 / 57.78`
    - `Event2018`（法文 Twitter，`M_01..M_16`，句向量 `paraphrase-multilingual-MiniLM-L12-v2`）：Step-0 `73.17 / 74.23 / 46.90`
    - Pooled-37 Full Step-0：`78.62 / 79.96 / 53.08`；Pooled-27 HO Step-0：`80.76 / 82.16 / 55.35`。

### 1.2 继承 Laya 最优超参配方（零重复消融）

本次实验严格保持 `laya-multilingual` 校准后的最优公共超参不变，仅将裁决器替换为 `jaredpalmer/kev-9b` 原生权重、温度与 System-One 编码：

- **题型与状态格式**：`question_mode = "score"`（3 档序数语义相关性评分 `["unrelated different events", "same broad topic, hashtag, or public figure on separate occasions", "exact same specific real-world event"]`）、`prompt_style = "event"`、`state_style = "clean"`（剥离 `Anchor Fragment / Candidate [i]` 提示词外包装头，规范为 `post1 | post2`）、`use_rotation = False`。
- **摘要与合并门控**：`max_medoids = 1`、`max_keywords = 0`（纯代表帖）、`match_threshold = 0.70`、`tau_lo = 0.70`、`k = 2`。
- **4 组全量对照（`M_01..M_21` + `M_01..M_16`）**：
  1. `K0_step0_2dse`：Step 0 only（`2D-SE`, $B = 0$）；
  2. **`K1_laya_opt_wo_split`**：对应 Laya 全场 #1 配方（`enable_split = False`，仅保留 `tau_lo = 0.70` 约束下 Step 2 合并）；
  3. **`K2_laya_opt_unified`**：对应 Laya Dev-10 防泄漏统一优解（`enable_split = True, m_split = 32, delta = 0.18`）；
  4. **`K3_laya_opt_hysteresis`**：对应 Laya 滞回完整架构优解（`enable_split = True, m_split = 32, delta = 0.18, split_threshold = 0.35`）。

### 1.3 原始归档与复现入口

- **汇总与元信息归档**：[kev_9b_laya_config_summary.md](results/kev_9b_laya_config/kev_9b_laya_config_summary.md)、[kev_9b_laya_config_summary.csv](results/kev_9b_laya_config/kev_9b_laya_config_summary.csv)、[kev_9b_laya_config_meta.json](results/kev_9b_laya_config/kev_9b_laya_config_meta.json)、[K_optimal_cross_day_results.json](results/kev_9b_laya_config/K_optimal_cross_day_results.json)
- **全量分区块 JSON 归档**：
  - 全局最优（`K1_laya_opt_wo_split`）：[K1_laya_opt_wo_split_event2012.json](results/kev_9b_laya_config/K1_laya_opt_wo_split_event2012.json)、[K1_laya_opt_wo_split_event2018.json](results/kev_9b_laya_config/K1_laya_opt_wo_split_event2018.json)
  - 统一与滞回完整架构对照：[K2_laya_opt_unified_event2012.json](results/kev_9b_laya_config/K2_laya_opt_unified_event2012.json)、[K2_laya_opt_unified_event2018.json](results/kev_9b_laya_config/K2_laya_opt_unified_event2018.json)、[K3_laya_opt_hysteresis_event2012.json](results/kev_9b_laya_config/K3_laya_opt_hysteresis_event2012.json)、[K3_laya_opt_hysteresis_event2018.json](results/kev_9b_laya_config/K3_laya_opt_hysteresis_event2018.json)
- **代码与复现入口**：[frag_sed/kev_client.py](../frag_sed/kev_client.py)、[scripts/run_kev_laya_config.py](../scripts/run_kev_laya_config.py)、[notebooks/FRAG_SED_Kev_9B_Colab.ipynb](../notebooks/FRAG_SED_Kev_9B_Colab.ipynb)
  - 命令行预览与运行：`python scripts/run_kev_laya_config.py --dry-run` / `python scripts/run_kev_laya_config.py --quantization auto`

---

## 2. 核心发现总览

1. **同超参严格对照全面领先 `laya-multilingual`（`+1.71 AMI / +5.93 ARI`）且能耗再降 `28.7%`**：在不做任何针对 Kev-9B 的独立调参前提下，`K1_laya_opt_wo_split` 取得 **Pooled-37 `83.07 / 84.04 / 68.87`**（3-Mean **`78.66`**）、**Pooled-27 HO `84.98 / 85.99 / 71.24`**（`Event2012`: `87.00 / 88.08 / 71.74`，HO `88.22 / 89.34 / 72.70`；`Event2018`: `77.92 / 78.73 / 65.10`，HO `80.28 / 81.10 / 69.11`）。相比完全同配置的 `laya-multilingual` `L4_opt_wo_split`（`81.36 / 82.44 / 62.94`，HO `83.38 / 84.50 / 64.80`）高出 **`+1.71 AMI / +1.60 NMI / +5.93 ARI`**（HO **`+1.60 AMI / +6.44 ARI`**）。
2. **刷新全项目非零验证后端最低调用与最低 Token 纪录**：`K1_laya_opt_wo_split` 全量 37 块仅执行 **`292` 次**（`0` 拆分 / `292` 合并）前向验证、总消耗仅 **`56,919` 输入 Token**（`Event2012: 17,078`，`Event2018: 39,841`），较此前最低消耗的 Laya `L4`（`335` 次 / `79,831` tok）再降 **`28.7%`**；仅为默认 `Qwen/Qwen3-8B`（`731,895` tok）的 **`7.8%`**（**-92.2%**），却已在 Pooled-37 AMI/NMI（`83.07 / 84.04` vs `82.91 / 84.02`）与 Pooled-27 HO AMI/NMI（`84.98 / 85.99` vs `84.68 / 85.84`）上实现反超，且相比 Laya 默认 `choice`（`999,166` tok）节省 **`94.3%`** Token。
3. **令人意外的跨语言（法语）零样本泛化**：尽管 `jaredpalmer/kev-9b` 官方模型卡声明训练与校准语料为纯英文，借助 `Qwen3.5-9B-Base` 多语言底座与 `T = 2.1936` 温度校准，Kev-9B 在法语 **`Event2018`** 上表现尤为亮眼：`K1` 达到 **`77.92 / 78.73 / 65.10`**（`K2` 达 **`78.04 / 78.92 / 65.99`**），较同配方多语言小模型 Laya（`75.27 / 76.20 / 54.35`）暴增 **`+2.65 AMI / +10.75 ARI`**。
4. **拆分策略机制分析（`K1` vs `K2` vs `K3`）**：
   - `K2_laya_opt_unified`（与合并共用 `thr=0.70` 执行拆分）接受了 `322/447`（`72.0%`）候选拆分，虽然在 `Event2018`（`78.04 / 65.99`）略有增益，但令 `Event2012` 由 `87.00 / 71.74` 略降至 `86.67 / 71.27`，且总 Token 几乎翻倍（`56,919 -> 105,563`）；
   - `K3_laya_opt_hysteresis` 通过 `split_threshold = 0.35` 滞回把拆分接受率压低至 `191/447`（`42.7%`），使 `Event2012`（`86.96 / 71.73`）与 Pooled-37（`83.06 / 84.06 / 68.83`）几乎完全追平纯合并形态 `K1`。
5. **跨天流式链接刷新轻量 System-1 纪录（`M_06+`）**：基于 `K1_laya_opt_wo_split`，`Event2018` 在 `proto_attr_only@0.85` 下达到 **`G-AMI 83.31 / G-ARI 67.03`**（较 Laya 最优 `80.50 / 49.58` 暴涨 **`+2.81 G-AMI / +17.45 G-ARI`**）；`Event2012` 在 `proto_only@0.90` 下达到 **`G-AMI 89.05 / G-ARI 50.84`**（高于 Laya `88.12 / 49.36`）。
6. **未调优保守约束带来的潜在提升空间**：概率分位数审计显示，Kev-9B 在 `Event2018`（`p25/p50/p75 = 0.18/0.44/0.70`）与 `Event2012`（`0.49/0.75/0.87`）均呈现良好区分度且完全无 Laya 式“全正偏压”，当前继承 Laya 为抑制过合并而设的极严门控（`tau_lo=0.70, med=1, thr=0.70, w/o Split`）限制了高召回合并与细拆分，也解释了其当前（T4 4-bit + Laya 配方）仍低于专精调优的 `Qwen3-8B`（`88.27 / 88.91 / 84.38`）与 `Qwen3-Reranker-0.6B`（`86.94 / 87.69 / 81.87`）的原因。

---

## 3. Full-37 与留出集主结果对照表

| Exp ID | Setting | EN2012 Full (AMI/NMI/ARI) | FR2018 Full (AMI/NMI/ARI) | Pooled-27 HO (AMI/NMI/ARI) | Pooled-37 Full (AMI/NMI/ARI) | 3-Mean | Calls (Sp/Mg) | Input Tokens | Wall(s) | Probs p25/p50/p75 (EN / FR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `K0_step0_2dse` | Step 0 only (2D-SE, $B=0$) | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 78.62 / 79.96 / 53.08 | 70.55 | 0 (0/0) | 0 | 7.4 | - / - |
| **`K1_laya_opt_wo_split`** | **Laya Global #1 (`score/event/clean, med=1, kw=0, thr=0.70, tau=0.70, k=2, w/o Split`)** | **87.00 / 88.08 / 71.74** | 77.92 / 78.73 / 65.10 | **84.98 / 85.99 / 71.24** | **83.07 / 84.04 / 68.87** | **78.66** | **292 (0/292)** | **56,919** | 499.0 | 0.49/0.75/0.87 / 0.18/0.44/0.70 |
| `K2_laya_opt_unified` | Laya Dev-10 Unified (`score/event/clean, med=1, kw=0, thr=0.70, ms=32, d=0.18, tau=0.70, k=2`) | 86.67 / 87.84 / 71.27 | **78.04 / 78.92 / 65.99** | 84.71 / 85.79 / 70.82 | 82.94 / 83.98 / **68.99** | 78.64 | 737 (447/290) | 105,563 | 910.1 | 0.31/0.58/0.81 / 0.16/0.41/0.69 |
| `K3_laya_opt_hysteresis` | Laya Hysteresis (`score/event/clean, med=1, kw=0, thr=0.70, st=0.35, ms=32, d=0.18, tau=0.70, k=2`) | 86.96 / 88.08 / 71.73 | 77.93 / 78.78 / 65.03 | 84.95 / 85.99 / 71.18 | 83.06 / **84.06** / 68.83 | 78.65 | 740 (447/293) | 106,422 | 79.4 | 0.31/0.59/0.81 / 0.16/0.41/0.69 |
| `L4_opt_wo_split` *(Laya ref)* | `laya-multilingual` Global #1 (`score/event/clean, w/o Split`) | 86.01 / 87.20 / 69.48 | 75.27 / 76.20 / 54.35 | 83.38 / 84.50 / 64.80 | 81.36 / 82.44 / 62.94 | 75.58 | 335 (0/335) | 79,831 | — | — |
| `L5_optimal_unified` *(Laya ref)* | `laya-multilingual` Dev-10 Unified (`ms=32, d=0.18, tau=0.70, k=2`) | 85.55 / 86.86 / 69.02 | 75.12 / 76.14 / 53.96 | 83.04 / 84.27 / 64.41 | 81.04 / 82.22 / 62.51 | 75.26 | 788 (447/341) | 139,514 | — | — |
| `L5_optimal_hysteresis` *(Laya ref)* | `laya-multilingual` Hysteresis (`ms=32, d=0.18, st=0.35, tau=0.70, k=2`) | 85.89 / 87.12 / 69.28 | 75.12 / 76.10 / 53.79 | 83.29 / 84.45 / 64.64 | 81.23 / 82.35 / 62.58 | 75.39 | 785 (447/338) | 139,598 | — | — |

- **留出与 Dev-10 补充明细**：
  - `K1_laya_opt_wo_split`：`Dev-10 Score = 73.859`（`77.91 / 78.78 / 62.47`），`Event2012` 留出（16 块）`88.22 / 89.34 / 72.70`，`Event2018` 留出（11 块）`80.28 / 81.10 / 69.11`（冷缓存 `T4 nf4_bf16` 总耗时 `499.03s`：`Event2018 335.81s + Event2012 163.22s`）。
  - `K2_laya_opt_unified`：`Dev-10 Score = 74.851`（`78.16 / 79.09 / 64.04`），`Event2012` 留出 `87.87 / 89.08 / 72.14`，`Event2018` 留出 `80.11 / 81.01 / 68.89`（缓存命中 `180/946`，耗时 `910.09s`：`471.68s + 438.41s`）。
  - `K3_laya_opt_hysteresis`：`Dev-10 Score = 74.318`（`77.94 / 78.85 / 62.49`），`Event2012` 留出 `88.18 / 89.34 / 72.69`，`Event2018` 留出 `80.25 / 81.12 / 68.99`（缓存命中 `893/953`，复现耗时 `79.38s`：`56.37s + 23.01s`）。

---

## 4. 误差转移、截断与解析安全审计

| Exp ID | Dataset | `delta_AMI` (vs Step 0) | Net FS Reduction | Net FM Reduction | Split Accepted / Calls | Merge Ops / Calls | Shown % | Trunc Pairs / Parse Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`K1_laya_opt_wo_split`** | `Event2018` | `+4.75` | `+4,328,227` | `-617,714` | 0 / 0 | 79 / 175 | **0.51%** | 0 / 0 |
| **`K1_laya_opt_wo_split`** | `Event2012` | `+4.23` | `+4,350,287` | `-39,861` | 0 / 0 | 101 / 117 | **0.57%** | 0 / 0 |
| `K2_laya_opt_unified` | `Event2018` | **`+4.87`** | **`+5,048,490`** | `-569,126` | 132 / 170 | 80 / 173 | 1.06% | 0 / 0 |
| `K2_laya_opt_unified` | `Event2012` | `+3.90` | `+4,289,685` | **`-22,141`** | 190 / 277 | 101 / 117 | 1.59% | 0 / 0 |
| `K3_laya_opt_hysteresis` | `Event2018` | `+4.76` | `+4,289,697` | `-593,686` | 85 / 170 | 78 / 175 | 1.06% | 0 / 0 |
| `K3_laya_opt_hysteresis` | `Event2012` | `+4.20` | `+4,334,054` | `-25,126` | 106 / 277 | 101 / 118 | 1.60% | 0 / 0 |

- 仅展示 `0.51%`–`0.57%` 代表帖给模型，就在双库分别消除 `432.8 万` 与 `435.0 万` 对假分裂误差（相比同配方 Laya 的 `169.0 万` 与 `214.9 万` 提升超 `2×`），同时保持极低假合并引入与全零截断 / 解析异常。

---

## 5. 零 Token 跨天流式链接（Held-Out `M_06+`，36 组对照）

| Dataset | Source | Linking Mode | `tau_proto` | G-AMI | G-ARI | Pred Events |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `Event2018` | `K1_laya_opt_wo_split` | `no_link` | 0.85 | 78.59 | 41.34 | 375 |
| `Event2018` | `K1_laya_opt_wo_split` | `proto_only` | 0.80 | 82.10 | 63.98 | 240 |
| `Event2018` | `K1_laya_opt_wo_split` | `proto_only` | 0.85 | 82.84 | 64.90 | 258 |
| `Event2018` | `K1_laya_opt_wo_split` | `proto_only` | 0.90 | 82.72 | 64.06 | 269 |
| `Event2018` | **`K1_laya_opt_wo_split`** | **`proto_attr_only`** | 0.85 | **83.31** | **67.03** | 254 |
| `Event2018` | `K1_laya_opt_wo_split` | `oracle_band` | 0.85 | 83.61 | 66.51 | 245 |
| `Event2018` | `K2_laya_opt_unified` | `no_link` | 0.85 | 78.46 | 41.08 | 461 |
| `Event2018` | `K2_laya_opt_unified` | `proto_only` | 0.80 | 82.24 | 64.40 | 320 |
| `Event2018` | `K2_laya_opt_unified` | `proto_only` | 0.85 | 82.69 | 64.70 | 338 |
| `Event2018` | `K2_laya_opt_unified` | `proto_only` | 0.90 | 82.56 | 63.84 | 351 |
| `Event2018` | `K2_laya_opt_unified` | `proto_attr_only` | 0.85 | 83.16 | 66.85 | 333 |
| `Event2018` | `K2_laya_opt_unified` | `oracle_band` | 0.85 | 83.46 | 66.33 | 326 |
| `Event2018` | `K3_laya_opt_hysteresis` | `no_link` | 0.85 | 78.55 | 41.15 | 432 |
| `Event2018` | `K3_laya_opt_hysteresis` | `proto_only` | 0.80 | 82.24 | 64.44 | 291 |
| `Event2018` | `K3_laya_opt_hysteresis` | `proto_only` | 0.85 | 82.80 | 64.80 | 310 |
| `Event2018` | `K3_laya_opt_hysteresis` | `proto_only` | 0.90 | 82.67 | 63.94 | 322 |
| `Event2018` | `K3_laya_opt_hysteresis` | `proto_attr_only` | 0.85 | 83.26 | 66.95 | 305 |
| `Event2018` | `K3_laya_opt_hysteresis` | `oracle_band` | 0.85 | 83.57 | 66.43 | 298 |
| `Event2012` | `K1_laya_opt_wo_split` | `no_link` | 0.85 | 87.77 | 49.48 | 999 |
| `Event2012` | `K1_laya_opt_wo_split` | `proto_only` | 0.80 | 88.37 | 48.89 | 787 |
| `Event2012` | `K1_laya_opt_wo_split` | `proto_only` | 0.85 | 88.89 | 50.24 | 818 |
| `Event2012` | **`K1_laya_opt_wo_split`** | **`proto_only`** | 0.90 | **89.05** | **50.84** | 866 |
| `Event2012` | `K1_laya_opt_wo_split` | `proto_attr_only` | 0.85 | 88.62 | 49.44 | 800 |
| `Event2012` | `K1_laya_opt_wo_split` | `oracle_band` | 0.85 | 89.77 | 52.00 | 793 |
| `Event2012` | `K2_laya_opt_unified` | `no_link` | 0.85 | 87.47 | 48.93 | 1136 |
| `Event2012` | `K2_laya_opt_unified` | `proto_only` | 0.80 | 88.13 | 48.43 | 916 |
| `Event2012` | `K2_laya_opt_unified` | `proto_only` | 0.85 | 88.62 | 49.73 | 949 |
| `Event2012` | `K2_laya_opt_unified` | `proto_only` | 0.90 | 88.73 | 50.29 | 1001 |
| `Event2012` | `K2_laya_opt_unified` | `proto_attr_only` | 0.85 | 88.45 | 49.25 | 932 |
| `Event2012` | `K2_laya_opt_unified` | `oracle_band` | 0.85 | 89.39 | 51.02 | 924 |
| `Event2012` | `K3_laya_opt_hysteresis` | `no_link` | 0.85 | 87.69 | 49.37 | 1073 |
| `Event2012` | `K3_laya_opt_hysteresis` | `proto_only` | 0.80 | 88.34 | 48.85 | 855 |
| `Event2012` | `K3_laya_opt_hysteresis` | `proto_only` | 0.85 | 88.85 | 50.18 | 886 |
| `Event2012` | `K3_laya_opt_hysteresis` | `proto_only` | 0.90 | 88.96 | 50.75 | 938 |
| `Event2012` | `K3_laya_opt_hysteresis` | `proto_attr_only` | 0.85 | 88.58 | 49.39 | 868 |
| `Event2012` | `K3_laya_opt_hysteresis` | `oracle_band` | 0.85 | 89.69 | 51.92 | 862 |

---

## 6. 最优配置分区块明细（`K1_laya_opt_wo_split`）

配置：`jaredpalmer/kev-9b`（`Tesla T4`, `nf4_bf16`, `T=2.1936`, `score / event / clean, max_medoids=1, max_keywords=0, match_threshold=0.70, tau_lo=0.70, k=2, enable_split=False`, `0` 截断 / `0` 解析异常）。

### 6.1 Event2018 (`M_01..M_16`, 16 blocks)

| Block | $N$ | $K^*$ | $K_0$ | $K_f$ | AMI | NMI | ARI | Split (calls/acc) | Merge (calls/ops) | Input Tokens |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M_01` | 5356 | 22 | 45 | 34 | 73.85 | 74.38 | 61.50 | 0 / 0 | 13 / 11 | 3,187 |
| `M_02` | 3186 | 19 | 52 | 46 | 64.73 | 65.88 | 41.66 | 0 / 0 | 16 / 6 | 3,611 |
| `M_03` | 2644 | 15 | 31 | 27 | 70.81 | 71.47 | 48.41 | 0 / 0 | 10 / 4 | 2,498 |
| `M_04` | 3179 | 19 | 38 | 31 | 69.27 | 70.11 | 55.59 | 0 / 0 | 17 / 7 | 4,260 |
| `M_05` | 2662 | 27 | 35 | 32 | 85.04 | 85.69 | 74.32 | 0 / 0 | 5 / 3 | 1,155 |
| `M_06` | 4200 | 26 | 40 | 33 | 80.83 | 81.39 | 75.74 | 0 / 0 | 9 / 7 | 1,812 |
| `M_07` | 3454 | 23 | 41 | 37 | 77.72 | 78.40 | 51.43 | 0 / 0 | 11 / 4 | 2,566 |
| `M_08` | 2257 | 25 | 32 | 32 | 83.64 | 84.51 | 68.53 | 0 / 0 | 7 / 0 | 1,515 |
| `M_09` | 3669 | 31 | 40 | 32 | 78.77 | 79.57 | 72.88 | 0 / 0 | 9 / 8 | 2,211 |
| `M_10` | 2385 | 32 | 39 | 37 | 84.33 | 85.26 | 82.84 | 0 / 0 | 7 / 2 | 1,474 |
| `M_11` | 2802 | 31 | 46 | 36 | 86.83 | 87.48 | 86.22 | 0 / 0 | 7 / 10 | 1,429 |
| `M_12` | 2927 | 29 | 44 | 43 | 84.91 | 85.64 | 76.35 | 0 / 0 | 3 / 1 | 374 |
| `M_13` | 4884 | 28 | 51 | 44 | 72.74 | 73.66 | 69.10 | 0 / 0 | 39 / 7 | 9,488 |
| `M_14` | 3065 | 26 | 32 | 29 | 80.11 | 80.82 | 72.94 | 0 / 0 | 10 / 3 | 2,351 |
| `M_15` | 2411 | 25 | 32 | 26 | 85.37 | 85.88 | 76.78 | 0 / 0 | 8 / 6 | 1,280 |
| `M_16` | 1107 | 14 | 26 | 26 | 67.77 | 69.50 | 27.39 | 0 / 0 | 4 / 0 | 630 |

### 6.2 Event2012 (`M_01..M_21`, 21 blocks)

| Block | $N$ | $K^*$ | $K_0$ | $K_f$ | AMI | NMI | ARI | Split (calls/acc) | Merge (calls/ops) | Input Tokens |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M_01` | 8722 | 41 | 182 | 161 | 46.56 | 48.66 | 12.19 | 0 / 0 | 20 / 21 | 3,238 |
| `M_02` | 1491 | 30 | 66 | 63 | 94.47 | 94.98 | 92.81 | 0 / 0 | 2 / 3 | 342 |
| `M_03` | 1835 | 33 | 57 | 53 | 95.59 | 95.95 | 96.07 | 0 / 0 | 4 / 4 | 512 |
| `M_04` | 2010 | 38 | 61 | 59 | 87.92 | 89.11 | 56.24 | 0 / 0 | 6 / 2 | 696 |
| `M_05` | 1834 | 30 | 61 | 57 | 90.84 | 91.54 | 85.95 | 0 / 0 | 4 / 4 | 553 |
| `M_06` | 1276 | 44 | 48 | 44 | 95.07 | 95.69 | 95.96 | 0 / 0 | 2 / 4 | 442 |
| `M_07` | 5278 | 57 | 106 | 102 | 71.02 | 73.02 | 24.39 | 0 / 0 | 6 / 4 | 1,029 |
| `M_08` | 1560 | 53 | 59 | 57 | 95.65 | 96.25 | 93.20 | 0 / 0 | 2 / 2 | 235 |
| `M_09` | 1363 | 38 | 52 | 50 | 91.16 | 92.26 | 68.16 | 0 / 0 | 3 / 2 | 291 |
| `M_10` | 1096 | 33 | 49 | 47 | 94.80 | 95.40 | 93.61 | 0 / 0 | 3 / 2 | 335 |
| `M_11` | 1232 | 30 | 45 | 38 | 89.63 | 90.68 | 70.74 | 0 / 0 | 6 / 7 | 1,109 |
| `M_12` | 3237 | 42 | 85 | 80 | 93.15 | 93.65 | 91.39 | 0 / 0 | 5 / 5 | 663 |
| `M_13` | 1972 | 40 | 73 | 67 | 87.00 | 88.19 | 74.59 | 0 / 0 | 5 / 6 | 867 |
| `M_14` | 2956 | 43 | 80 | 75 | 91.82 | 92.39 | 87.15 | 0 / 0 | 4 / 5 | 531 |
| `M_15` | 2549 | 42 | 77 | 71 | 77.65 | 79.58 | 37.00 | 0 / 0 | 16 / 6 | 2,245 |
| `M_16` | 910 | 27 | 38 | 32 | 95.29 | 95.72 | 96.02 | 0 / 0 | 5 / 6 | 791 |
| `M_17` | 2676 | 35 | 72 | 66 | 90.00 | 90.64 | 77.80 | 0 / 0 | 6 / 6 | 1,004 |
| `M_18` | 1887 | 32 | 66 | 63 | 87.93 | 88.89 | 74.04 | 0 / 0 | 5 / 3 | 572 |
| `M_19` | 1399 | 28 | 49 | 44 | 89.18 | 90.05 | 70.54 | 0 / 0 | 5 / 5 | 588 |
| `M_20` | 893 | 34 | 81 | 81 | 83.89 | 87.02 | 62.71 | 0 / 0 | 3 / 0 | 383 |
| `M_21` | 2411 | 33 | 86 | 82 | 78.30 | 80.08 | 45.98 | 0 / 0 | 5 / 4 | 652 |

---

## 7. 五类裁决后端系统定位对比与 `Kev-9B` 后续优化建议

1. **已完成五类裁决后端全局排名与定位**（跨模型总表见 [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md)）：
   - **#1 [`Qwen/Qwen3-8B`](CALIBRATION_RESULTS_QWEN3_8B.md)（全局最高精度 SOTA，`Q5_optimal_full37`）**：Pooled-37 **`88.27 / 88.91 / 84.38`**（`628,306` Token），适合充裕算力追求上限；
   - **#2 [`Qwen/Qwen3-Reranker-0.6B`](ABLATION_RESULTS_QWEN3_RERANKER.md)（最佳本地单卡性价比，`E3_nokw_t0p05_med3`）**：Pooled-37 **`86.94 / 87.69 / 81.87`**（`832,907` Token，T4 冷缓存仅 `140.8s`），精度高且显存/耗时均极友好；
   - **#3 `jaredpalmer/kev-9b`（全项目最低 Token 高效 System-1，`K1_laya_opt_wo_split`）**：Pooled-37 **`83.07 / 84.04 / 68.87`**（仅 **`56,919`** Token / **`292`** 次调用），在沿用 Laya 超参下即全面碾压同配置 Laya 并以 `7.8%` Token 反超默认 `Qwen3-8B` 的 AMI/NMI；
   - **#4 [`Cloudflare/clef-flash`](RESULTS_CLEF_FLASH_9B.md)（System-1 滞回受益型，`C3_laya_opt_hysteresis` / `C1_laya_opt_wo_split`）**：Pooled-37 **`82.12 / 83.17 / 65.56`**（`246,924` Token；纯合并 `C1` 为 `82.08 / 83.09 / 65.47`，`142,666` Token），英文表现与 Kev-9B 持平，法语受保守分位下移限制；
   - **#5 [`convaiinnovations/laya-multilingual`](CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md)（超轻量 322M 端侧，`L4_opt_wo_split`）**：Pooled-37 **`81.36 / 82.44 / 62.94`**（`79,831` Token），模型体积极小。
2. **后续针对 `Kev-9B` 的专属潜力方向**：
   - 本次仅测试了为 322M Laya 定制的极保守配方（`tau_lo=0.70, med=1, thr=0.70`）及 T4 4-bit NF4 精度；
   - 若后续进一步测试：① 在 L4 / A100 上以官方 **BF16 零量化精度**复测；② 面向 Kev-9B 单独放宽 `tau_lo=0.50` / `med=2` 并扫描 `match_threshold`（特别是法语低阈值区间），预期可解锁更多高混杂区块（如 `Event2012 M_01/M_07/M_15` 与 `Event2018`）的合并收益。
