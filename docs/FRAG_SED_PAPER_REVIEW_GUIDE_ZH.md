# FRAG-SED 论文审稿对照、R1–R3 修订响应总表与 LaTeX 成稿指南

> **配套主稿**：[`FRAG_SED_PAPER_DRAFT.md`](FRAG_SED_PAPER_DRAFT.md)（已完成 R1–R3 与二审全面修订）  
> **数据真源**：[`PAPER_TABLES_CANONICAL.md`](PAPER_TABLES_CANONICAL.md)（Canonical Frozen Tables `1–13`）、[`P0_P1_AUDIT_REPORT.md`](P0_P1_AUDIT_REPORT.md)（`864 sig rows, 170 systems, 54 hard-block rows`, Families `F1–F9`）、[`results/r3_journal_revision/`](results/r3_journal_revision/) 与 [`results/paper_diagnostics/`](results/paper_diagnostics/)。  
> **配套成图**：[`docs/figures/fig1_architecture.png`](figures/fig1_architecture.png) .. [`fig5_runtime_exposure_anonymization.png`](figures/fig5_runtime_exposure_anonymization.png)（300 DPI PNG + 同名矢量 PDF，均已嵌入主稿）。

---

## 零、R1–R3 同行评审意见逐条修订响应总表（`2026-12-08` 完成）

| 评审意见 | 原评估问题 | 本次工程、实验与正文修订落地 |
| :--- | :--- | :--- |
| **R1-M1 / R3-M3** | 原 Proposition 1 断言单次合并消除 `ab` 对错误，且仅以 $\bar{s}$ 推下界与全局端到端次二次复杂度 | `FRAG_SED_PAPER_DRAFT.md` §3.5 改为**条件恒等式 Proposition 1**（$\Delta\mathrm{FS} = \sum_y n_{a,y}n_{c,y}$ 与 $\Delta\mathrm{FM} = \lvert C_a \rvert\lvert C_c \rvert - \sum_y n_{a,y}n_{c,y}$），诚实写明 `~5.00M` (`4,996,935`) FM 代价，并完整拆分 **Step-0 精确 kNN $\Theta(N_t^2 d)$** / `2D-SE` $O(\lvert E_t\rvert)$ / Step-2 $O(m_1^2 d)$ 初始化与 $O(m_1 d)$ 原型刷新 / **实测每块 `25–125` 次调用（37 块中 `17/37` 块 $C_{\text{call}} \ge m_0$）** 四段复杂度与内存 |
| **R1-M2 / R2-M1 / R3-M2** | 表 3 同时改变证据粒度、排序规则与 DSU 更新方式，混合策略比较与单因素粒度归因 | 在 `frag_sed/algorithm.py` 新增 `evidence_mode in {"medoid","boundary_post","random_post"}`，固定 Step-0、无拆分、`U(a)`、`k=1` 与 `CleanConstraintDSU` 规则实跑 Full-37 **代表帖选取策略消融**（正文 Table 7 / Canonical Table 3B，Fig. 3b）：`2-Medoid` (`89.03`) > `1-Medoid` (`87.63`, `-1.40`, `AMI p_holm=0.0562`) > `1-Random` (`86.55`, `AMI p_holm=0.0330`) > `1-Boundary` (`79.33`, `AMI p_holm=4.46e-04`)；明确下游合并会动态改变后续候选池，同时 Table 6 清晰界定整套策略比较 (`PostPair-Graph` 正边权重实为 `max(w, 5.0)`) |
| **R2-M2 / R3-M1 / 二审 M1** | 名义逐块上限为“调用后超限停止”；二审指出 UTF-8 估算与 `reserve=32` (`max_tokens=384`) 非可证明服务端硬上限 | 在 `frag_sed/algorithm.py` 实现调用前估算门控 `strict_budget_cap=True`（$\lceil\mathrm{bytes}/2\rceil+48+32$），实跑 `R3_Q5_{B5k,B10k,B20k}_strict` 与 `R3_ev_*_B{5k,10k}` 实测全部 **`0/37` 超额**（`88.26 / 89.01 / 84.16` at `` `$0.012` ``）；遵循经验性系统定位，将摘要、图 1、算法 1 与 Proposition 2 准确界定为“**调用前保守估算门控，37 块实测零超额（经验保护而非服务端强制硬上界）**” |
| **R2-M3** | §3.5 称全部历史配置由三指标 `Dev-10` 选出，而 Table 7B 显示 Reranker/Laya 曾使用 5 指标 | §3.5 与 Appendix A2 (Table 12) 逐行披露 `Dev-10` 选型目标：`Qwen3-8B` / `Pseudonym` / `Blind` 3 指标与 5 指标 100% 一致；`E5` (`0.05`: `87.51`) 与 `L5` (`0.70`) 为历史 5 指标选型，3 指标对应选 `E2_nokw_thr_0p01` (`87.67 / 88.40 / 82.26`) |
| **R1-M3 / R2-M4** | 对 `Cosine-Best` 的显著性未按指标区分；缺少分语料效应量、`M_21` 剔除与相邻块相关性检验；摘要将 `0.0297` 归至 FR-11 | §4.2.2 与正文 Table 3 逐指标汇报：`Q5 vs Cosine-Best` 在 `P27 HO` 仅 **NMI (`p_holm=0.0452`) < 0.05**，AMI (`0.0522`) 与 ARI (`0.0570`) 略高于 `0.05`；并汇报 `EN HO-16` / `FR HO-11` 异质性、`Pooled-26` (`M_21` 剔除 `+6.46`)、`moving_block_bootstrap_ci` (`L=2, 3`) 与 `leave_contiguous_window_out`；摘要准确标注 `0.0297` 为 `Pooled-27` HO 下 `bge-m3 × Qwen3-Reranker-0.6B` 对 `bge-m3 Cosine` 的 `p_holm`；`Pooled-37` 明确标为描述性汇总 |
| **R3-M4** | §2.2 误写双向互选 top-$k$ 与常数属性加权 | §2.2 严格按 `frag_sed/graph.py` 写明**有向邻居并集 `max(A, A^T)`** 与**时间滑窗 + 语义门限 + 类型/IDF 加权属性公式**，并在 Appendix A1 附上实测验证的 **6 节点 2 事件手工重构算例** |
| **R3-M5** | Table 11 混用 `E3` 跨设备估算 (`109.35s`) 与同机耗时；美元费用混合费率估算与租价；曾将 `32B` 显著性外推至 `4o-mini` | Table 9 与 Fig. 5a 明确区分 `Same-Device Cold`、`Published Ref` 与 `Cross-Device Stage Est.`（删去 `4o-mini` 显著性外推），成本列与 Appendix A2 严格标注 `API token-rate calculated`、`` T4 `$0.35/hr` rental estimate `` 与 `Local CPU` |
| **R1-M4 / R1-m1 / LeBoT / HyperSED / 图表排版** | `EventX`/`GraphHAM` 引文错位；缺 `LeBoT` (`ACL '26`)；`HyperSED` 协议界定；图 3 横纵口径一致性 | 修复 `EventX` (`[15]`, 区分原半监督新闻抽取与 SED 基准无监督适配)、`GraphHAM` (`[33]`, `WWW '24`)、`LeBoT` (`[32]`, `ACL '26`)；明确 `HyperSED` [26] 虽于原文表 2–3 给出逐块值但本稿 Table 2 沿用 `LHG` [20] 协议隔离均值、显著性领先结论限定在 Table 1 已对齐方法；Fig. 3 双子图横轴统一为 **`Pooled-27 HO` 实际 Token** 且全部采用可读配置名 |

### 零 B、二审核心核查点逐条落地总表（`2026-12-08 二审`）

| 二审编号 | 核查定位与问题 | 二审后定稿处理方案 |
| :--- | :--- | :--- |
| **M1** | `ceil(bytes/2)+48+32` 无远程 tokenizer/模板证明，且服务端允许 `max_tokens=384`；37 块实测 `0/37` 超额成立但属经验估算 | 采纳**经验性系统路线**：§2.1、§3.4、Algorithm 1、Proposition 2、§5–§6、摘要与 Fig. 1 统一改为“**调用前保守估算门控 $\hat{T}_{\text{est}}$，37 块实测 `0/37` 超额**”，说明服务端 `max_tokens=384` 限制并给出实现硬上界所需条件 |
| **M2** | 原第 149 行假设验证调用数远小于初始碎片数并声称次二次缩放，与主实验矛盾（37 块中 `17/37` 块 $C_{\text{call}} \ge m_0$，如 `FR M_13` `125` vs `51`） | 撤回“远小于 $m_0$”与全局“次二次”断言；§3.5 明晰四阶段精确复杂度（含初始化 $O(m_1^2 d)$、逐轮更新 $O(m_1 d)$ 的 `protos @ mu_new` 与 $O(\lvert C_{r_{\text{new}}}\rvert d)$ 重算摘要）、未封顶调用最坏上界及 `25–125` 实测区间 |
| **E1** | 表 7 中肯定的合并改变了后续质心和候选序列（`FR M_13` `86` vs `72` 次）；`2-Medoid vs 1-Medoid` 均未达 Holm `0.05` | Table 7 准确重命名为**代表帖选取策略消融**，明示动态演化的候选池特性与端到端策略归因边界；突出最把握结论（`1-Boundary` 崩溃且随预算恶化，`AMI p_holm=4.46e-04`；`2-Medoid` 三档点估计全最高，相对 `1-Medoid` `+1.26–+1.40` AMI `p_holm >= 0.0562`） |
| **E2** | §4.1 曾出现英法语料帖数对调笔误，且 Table 3 `bge-m3` 原始 `p` 值误录 | 从 `Q5_optimal` 逐块 `audit.n_posts` 动态生成 `Dataset Manifest`（`Event2012 = 48,587`, `Event2018 = 50,188`, Total `98,775`）同步全部文档与代码；Table 3 修正为精确原始 `p = 2.97e-03` (`AMI p_holm=0.0297`) 并给全篇所有 `p`/`p_holm` 显式标明对应指标名称 |
| **行文与图件** | 摘要偏长且直接混写 `25,560s -> 470.74s`；Fig. 3 X/Y 轴口径跨 37/27 块且含内部 ID；`EventX`/`HyperSED` 表述精度 | 精炼摘要仅保留 Q5 主结果、暴露/成本分母、`5k` 目标句（`88.26`, `0/37`）与带硬件/文献归因的速度对照；Fig. 3a/b 横纵轴全部锁定 `Pooled-27 HO` 口径并移除内部运行编号 |

---

## 一、WWW '26（`LHG` & `RagSEDE`）同行评审规范对标审计

对照用户提供的两篇 ACM WWW '26 录用论文（`RagSEDE` [Liu et al., 2026] 与 `LHG` [Qiu et al., 2026]），逐项核查当前论文初稿的结构合规性与学术严谨度：

| 审稿对标维度 | `RagSEDE` (`WWW '26`) 规范 | `LHG` (`WWW '26`) 规范 | **`FRAG-SED` 当前初稿合规状态** |
| :--- | :--- | :--- | :--- |
| **引言三痛点与架构图** | 图 1 左右对比传统范式 vs RagSEDE | 图 1 展示 6 步三段流水线 + C1–C3 | **完全对齐**：§1 精准锁定“单帖高冗余/全量暴露、局部图过碎片、帖对二次方崩塌”，配 **Fig. 1 Mermaid 双流图 + $a\cdot b$ 杠杆定量阐述** |
| **开放世界基准切分** | `Event2012 (M_01..M_21)` & `Event2018 (M_01..M_16)`；零 `M_0` 训练 | 同时测 closed-set `M_0` 与 open-set `M_1..M_21` | **已锁定开放世界口径**：采用零 `M_0` 开放流协议，如实披露 `Event2012 M_21` 为 `2,411` vs 文献 `2,410`；`LHG` 家族独立隔离于 **Table 1B** |
| **指标口径与列名一致性** | `NMI / AMI / ARI`（Table 1–2，保留 2 位） | **`ARI \| AMI` 列序**，无 `NMI`（Tables 2–3, 10–11） | **已纠偏并统一**：主表统一为 `AMI / NMI / ARI`（%）；`LHG`、`HyperSED`、`GraphHAM*`、`LLM_pseudo` 按精确列名反向映射为 `AMI / — / ARI`，绝不混排 |
| **消融、超参与敏感性** | Table 4（w/o KMS, KB, KBM）+ Fig. 3 ($\tau$) + Fig. 4 SEE | Table 3（MS/CS/HE 组合）+ Table 4 幻觉 Prompt + Figs. 5–6 | **显著超越**：覆盖 3 类异构验证器组件消融（Table 2）、`Q5`/`E5` 双后端 3 阶因果天梯（Table 3）、跨 `Q5`/`E5`/`A1` 条件安全压力测试（Table 8）、Full-37 `bge-m3` 对比（Table 4C）、双后端 11 点 Step-0 网格（Table 9）与 4 维方差分解（Table 5D） |
| **End-to-End 耗时与经济性** | Fig. 5 对比 `M_01 (EN)`, `M_01 (FR)`, `M_07 (EN)` | Table 5 仅测 closed-set `M_0` 运行时 | **已完成并充分披露**：**Table 9** 按 `RagSEDE` Fig. 5 三大块冷缓存基准测得 `Q5_optimal` **`470.74s`**（`Q5_B5k` **`163.49s`**、`E3` T4 跨设备估算 **`109.35s`**、`E5` GTX 1650 4GB **`548.35s`**），相对文献单独硬件测得的 `RagSEDE 32B` (`25,560s`, 双 RTX 6000 Ada) 与 `gpt-4o-mini` (`3,120s`) 并显式标注硬件与来源差异 |
| **统计显著性与防泄漏** | 未汇报显著性检验，无 `Dev/HO` 隔离 | 未汇报显著性检验，按数据集分调 $\tau,\delta$ | **学术严格度大幅领先**：首创 **`Dev-10 -> Pooled-27 HO`** 零泄漏隔离，全系配对 **Wilcoxon + Holm-Bonferroni (`F1–F9`, `864` 行 / `170` 系统) + MBB/LWO 时序稳健性 + Micro-Weighted 均值** |
| **提示词、术语与逐块附录** | Appendix A (`Prompt_E/D`) + B (Notations) + D (Stats) | Appendix A (Poincaré) + B–E (Sampling, LLMs, Algo 1–2) | **完整配齐**：Algorithm 1 + **Appendices A–F**（术语表、EN/FR Prompt 原文与脱敏规则、`Table 10A–B` 全 37 块、Track B 4-bit 迁移、Holm 总结及作图规范） |

---

## 二、Pass-7 / R3 全流暴露口径与效用公式说明

在成稿审计阶段，我们完成了全量 37 块（`98,775` 帖）逐帖暴露审计（[`exposure_propagation_error_audit.json`](results/paper_diagnostics/exposure_propagation_error_audit.json)），必须特别注意以下口径升级：

1. **原始文本暴露率 `all_shown` 权威口径修正**：
   - 旧版大纲与设计文档中曾沿用早期局部样本的“*0.51%–5.80%（峰值 6.23%）*”及“*4.7%*”表述；
   - **全 37 块精确测量值**（Table 10 / Canonical Table 12）为：
     - **`Q5_optimal`**：`4,028 / 98,775` = **`4.08%` Micro**（英文 `4.88%` / 法文 `3.30%`；按块 **Macro `4.82%`**，范围 `2.11%–10.86%`）；
     - **`Q5_wo_split`**：`2,103 / 98,775` = **`2.13%` Micro**（Macro `2.37%`，峰值 `4.48%`）；
     - **`Q5_B5k`（`` `$0.013` ``）**：`1,681 / 98,775` = **`1.70%` Micro**（Macro `2.18%`，范围 `0.60%–4.73%`）；
     - **`E5_reranker`**：`3,915 / 98,775` = **`3.96%` Micro**（`0` 解析错误）；
     - **`L5_hyst / K3_kev_hyst / C3_clef_hyst`**：**`1.20%` Micro**（约 `1,183–1,190` 帖）。
   - 该发现反而增强了论文说服力：无拆分与紧预算模式将暴露压至 **`1.70%–2.13%`**，且即使主优配置仅凭 **`4.08%`** 帖文本即可净改善 **`+45,479`** 条从未被大模型看见过的未查询帖子（mean unqueried $\Delta\text{Micro-B}^3 = +16.71$）。
2. **`U(a)` 效用公式精校**：
   - 与 [`frag_sed/algorithm.py`](../frag_sed/algorithm.py#L589-L594) 严格一致：$U(a) = \sum_{c \in B_k(a)} \max(0, s_{ac}) \cdot \ln(1 + \min(\lvert C_a \rvert, \lvert C_c \rvert))$，平局按 $\sum s_{ac}$ 打破；初稿 §3.4 与 Algorithm 1 已完全核对无误。

---

## 三、逐章节审稿与“主张—证据”全量溯源映射表

| 初稿章节 | 核心学术主张 | 对应证据 / 冻结表 / JSON 文件 | 审稿核查要点（已核/待补） |
| :--- | :--- | :--- | :--- |
| **Abstract & §1** | `89.08/89.76/85.86` HO, `` `$0.046` ``, `4.08%` 暴露，`+6.45` AMI vs `RagSEDE`；`bge-m3 × E5` 新峰 **`91.93/92.51/86.60`** | [`PAPER_TABLES_CANONICAL.md`](PAPER_TABLES_CANONICAL.md) Tables 1, 4C & 12 | 已回填 `54.3× / 6.6×`（`Q5_optimal`）、`156.3× / 19.1×`（`Q5_B5k`）、`233.8× / 28.5×`（`E3` T4）与 Full-37 `bge-m3 × E5` 新高 `91.93`（`p_holm=0.0297` vs `Cos`） |
| **§3 Method & Algo 1** | 可插拔 Step-0 + Medoids-Only `kw=0` + Hysteresis $(\theta_m,\theta_s)$ + `U(a)` + `CleanConstraintDSU` + Prop. 1–2 | [`algorithm.py`](../frag_sed/algorithm.py)、[`base_partitioners.py`](../frag_sed/base_partitioners.py)、[`llm_client.py`](../frag_sed/llm_client.py) | 符号已核对至代码行；若需缩写版 `Algo 1` 可压至 20 行 |
| **§4.2 RQ1 Main & Decoupling** | 主榜单全面 SOTA + `LHG` 同底座显著胜出 + 4 重语义/结构解耦 | Canonical Table 1, **Table 1B**, [`P0_P1_AUDIT_REPORT.md`](P0_P1_AUDIT_REPORT.md) `F1/F2` | `E5` vs `Cosine` 宏平均无显著但 **Micro ARI `77.87 vs 70.25`** 且防 `M_13` 雪崩；措辞克制、可信度极高 |
| **§4.3 RQ2 Ablation & Conditional Split** | Step-2 决定主收益（`-8.23` AMI）；3 家族反向极性；`k=1` 根除偏置；跨 `Q5/E5/A1` 条件安全（Table 8） | Canonical Tables 2, 2B, 8 & [`P0_P1_AUDIT_REPORT.md`](P0_P1_AUDIT_REPORT.md) `F4/F5` | 已合入 Colab `E5`/`A1` 压力测试：`coarse_kmeans` 上 `E5` 亦赢 `+0.82`（`p_holm=0.0445`），而 `noisy_2dse` 下 `E5` 因 `0.05` 拆分过宽持平（`-0.08/-0.69` NS），突出“高精准度拆分（`Q5 +0.61, p_holm=0.0029`）才适用于中度噪声” |
| **§4.4 RQ3 Causal Ladder** | `$0.013`–`$0.046` 预算前沿 + `Q5` & `E5` 双后端 3 阶因果天梯（`+7.13..+24.88` AMI） | Canonical Table 3 & `F3_PostPair_CausalLadder` | 已合入 Colab `E5` Rung 2a/2b (`R2_GPU_PairDSU_E5`)：`noCL` 法语崩至 `9.71`，`+CL` 拦截 `15,327` 冲突仅停于 `68.63`（`E5_reranker +18.88, p_holm=4.25e-06`），双后端完全闭环 |
| **§4.5 RQ4 Plug-0 & `bge-m3`** | 适配 `skm`/`hdbscan` 全 27/27 挽救；**Table 4C** Full-37 `bge-m3`（`E5` **`91.93`**, `Q5` `90.69`）；`me5` 锥形免疫 | Canonical Tables 4A–4C & `F8_BGEM3_Full37` | `bge-m3 × E5`（T4 `` `$0.014` ``）登顶全库 **`91.93 / 92.51 / 86.60`**（FR HO-11 `93.67 / 90.98`, `-346k` FM），而零样本迁移 MiniLM 调优 `Q5` 因 `inclusive_story` 过合并（FR FM `-5.23M`）仅 `90.69` |
| **§4.6 RQ5 Timing & Exposure** | `RagSEDE` Fig. 5 同口径三大块冷耗时对比 + 全 37 块 `all_shown` / $\Delta\text{Micro-B}^3$ | Canonical Tables 11–12 & [`exposure_propagation_error_audit.json`](results/paper_diagnostics/exposure_propagation_error_audit.json) | **已完成**：[`efficiency_largest_blocks.json`](results/paper_diagnostics/efficiency_largest_blocks.json) 已实测锁定 Step-0 (`93.26s`)、`E5` GTX 1650 (`548.35s`)、`Q5_optimal` 冷 API (`470.74s`, `0` 错) 与 `Q5_B5k` 冷 API (`163.49s`, `0` 错) 并填入 Table 11 |
| **§4.7 RQ6 Grid, Anon, Variance & Cases** | 双后端 (`Q5` & `E5`) 11 点 Step-0 网格、4 维方差（`0.000–0.097`）、100% 脱敏选优（`84.87`）、Cases 1–4 | Canonical Tables 5C, 5D, 9, 9B & [`qualitative_cases.json`](results/paper_diagnostics/qualitative_cases.json) | **Table 9** 已补齐 `+ E5` 11 点全量对照（全网格 `87.35–88.17` 仅 `0.82` 极差）；`Event2018 M_09` 负例剖析诚实可信 |

---

## 四、WWW '26 审稿人 8 大高频质疑与原文防御手册

1. **质疑 1：*“零模型余弦基线 `IB_cosine_best` 也能在 `P27 HO` 拿到 `86.56` AMI，你们大模型验证的净贡献是否被结构框架稀释了？”***
   - **原文防御锚点（§4.2.2）**：正面引用并定量拆解 4 层证据：(i) `Q5_optimal` 配对胜过最强 `Dev-10` 调优余弦 `+2.52 AMI / +9.58 ARI`（`p=0.0174/0.0151`）；(ii) 大块 **Micro ARI** 从 `70.25` 跃升至 **`84.12`**（`+13.87`，`E5` 亦达 `77.87`）；(iii) `Event2018 M_13` 上余弦雪崩假合并 `-4,585,336` 对崩至 `22.14` ARI，被 `Q5` 拉回 `76.35`；(iv) 最强 `bge-m3` 上仍叠加净赢 `+2.86 AMI / +9.08 ARI`，并在 `me5-large` 余弦坍塌（`2.79` AMI）时保底 `89.06` AMI。
2. **质疑 2：*“如何回应 WWW '26 同行工作 `LHG` 与 `RagSEDE`？为什么 `LHG` 没有逐块对比和显著性检验？”***
   - **原文防御锚点（§4.1 & §4.2.1 Tables 1/1B）**：对公开 37 块详表的 `RagSEDE` 完成逐块重构与严格 Wilcoxon+Holm 检验（`Q5` `p_holm=3.02e-04`，法国 **`16/0/0`** 全胜；即使 `0.6B` 本地 `E5` 与 `$0.013` `Q5_B5k` 也显著超越 `32B RagSEDE`）。对 `LHG`，我们在 Table 1B 如实标注 `ARI|AMI` 顺序并同底座直比 `Qwen3-8B`（`LHG 79.35/69.26` vs `FRAG-SED 91.96/88.60`）与 `Llama3.1-8B`（`83.79/74.83`）。
3. **质疑 3：*“`RagSEDE` 主打检测 + 事件演化（SEE），`FRAG-SED` 是否缺乏演化建模？”***
   - **原文防御锚点（§4.6 & Appendix E Table 6）**：附录已验证 **0-Token 跨天原型吸引链接**（`Event2018 84.78 / 68.83`，较 Step-0 `+5.54 / +21.93`；`Event2012 92.34 / 84.36`）；同时在 §6 坦诚界定本文核心聚焦低暴露高纯度 SED，可将 `RagSEDE` 的继承-遗忘结构熵图直接嫁接于 `FRAG-SED` 纯化片段之上作为自然延伸。
4. **质疑 4：*“既然主实验中 `Q5_wo_split`（`89.03`）几乎等于完整版（`89.08`），Step 1 拆分模块是不是冗余设计？”***
   - **原文防御锚点（§4.3 & Table 8）**：诚实报告 Clean `2D-SE` 下可用 **Conditional Bypass**（旁路拆分节省 `45.6%` Token 且保持 `4.08% -> 2.13%` 暴露），同时在 **`coarse_kmeans` 与 `noisy_2dse` 压力实验（Table 8）** 跨验证器定量证实：严重混叠（`coarse_kmeans`）下 `Q5`（`+1.41 AMI, p_holm=3.67e-05`）、`E5`（`+0.82 AMI, p_holm=0.0445`）与 `A1`（`+0.61 AMI`）全数受益于 Step-1 拆分；而中度噪声（`noisy_2dse`）下生成式 `Q5` 仍获显著收益（`+0.61 AMI, p_holm=0.0029`），反衬交叉编码器低阈值（`0.05`）更适合高置信合并或严格滞回阈值。
5. **质疑 5：*“为何采用 `Dev-10` 校准？如果完全不看任何开发块，性能会如何？”***
   - **原文防御锚点（§3.5, §4.2 Table 1 & Table 7B）**：引入双重隔离机制——(1) Zero-Dev `Dev-0` 默认（`Q_default 84.68` / `A1 86.18`）无需任何开发标签已显著击败 `HISEvent`、`RPLM_SED^d` 与 `RagSEDE`（`A1` `p_holm <= 0.0135`）；(2) `Dev-10` 仅接触前 `10` 块按三指标均值严格盲选 `M_06+`（Table 7B 证实目标函数对齐后 `Q5` 与匿名胜者 100% 不变），不存在 held-out 过拟合。
6. **质疑 6：*“DSU 合并不可回滚，如何看待类似 `Event2018 M_09` 的过合并失败？为什么未校准 `A1` 随预算增加反而微降？”***
   - **原文防御锚点（§3.6 Proposition 2 & §4.7 Table 9B）**：毫不讳言 `DSU` 贪心不可逆性，用 `M_09` 逐调用分解展示 `inclusive_story` 因高相关法国新闻词过合并 `-1.70M` FM 对，而 `strict` 准则可将 `M_09` 拉回 `76.22 / 61.60`；同步揭示未校准阈值 $\theta_m=0.50$ 在尾部高置信度耗尽后诱发过拆分，从而将预算非单调性转化为有理论依据的“校准必须先于扩容”准则（校准后 `E5` 严格单调上升）。
7. **质疑 7：*“`2012/2018` 事件可能已被大模型预训练记忆，实验结论是否虚高？”***
   - **原文防御锚点（§4.7 Table 5C & Appendix B.4）**：`QueryAnonymizer` 实现 **`100.00%`** 实体/标签/`@用户`/URL/年份/日期遮蔽，并在 `Dev-10` 盲选下自动切换到 `balanced_subevent`（Pseudonym `84.87 / 85.79 / 75.28` HO, `p_holm=0.0055` vs Step-0；Blind `81.51 / 82.97 / 62.67`），证明无先验历史记忆线索时模型仍能依赖关系骨架准确聚类。
8. **质疑 8：*“依赖云端 API 会不会因后端静默更新或本地显卡受限导致难以复现？”***
   - **原文防御锚点（§4.5–4.6 & §6）**：(1) **双轨交付**：本地开源单卡 0.6B 模型 **`E5_reranker`** 无需任何云端 API 即可达到 `87.51 / 79.97` HO（搭配 `BAAI/bge-m3` 更达 **`91.93 / 92.51 / 86.60`** HO，T4 全程 `143.3s` / `` `$0.014` ``）并在成本、隐私、统计显著性上全面战胜 `32B RagSEDE`；(2) 全量 `TokenLedger`（含请求 SHA-256 哈希、响应与账单）+ `PairScoreCache` + `canonical_partition_hash` 全仓归档；(3) **Table 11 实测三大块冷缓存端到端总计仅 `109.35s`（`E3` T4）/ `163.49s`（`Q5_B5k` API）/ `470.74s`（`Q5_optimal` API）/ `548.35s`（`E5` GTX1650 4GB）**，全量加速达 **`46.6×–233.8×`**（对比双 48GB Ada 上 `RagSEDE 32B` `25,560s`）与 **`5.7×–28.5×`**（对比 `gpt-4o-mini` `3,120s`）。

---

## 五、ACM `acmart (sigconf)` LaTeX 排版与作图执行路线图

WWW '26 长文标准篇幅为 **9 页正文 + 参考文献 + 在线/文末附录**（参考 `RagSEDE` / `LHG` 的 12 页总体结构）：

### 5.1 9 页正文 + 附录版面分配建议

| 所在位置 | 建议分配页数 | 内容精简与保留清单 |
| :--- | :---: | :--- |
| **Title + Abstract + §1 Intro + Fig. 1** | **1.5–1.8 页** | 紧扣 3 大痛点与 Fig. 1 通栏双图；保留 `C1–C3` 三点凝练贡献 |
| **§2 Preliminaries + §3 Methodology + Algo 1 + Prop. 1–2** | **2.2–2.5 页** | 保留 `2D-SE` 核心公式、`Summ(C)` 表达式、`sep(R,P)`、效用公式 $U(a)$、`Algorithm 1`（缩至 ~22 行）及 Proposition 1–2 正文要点 |
| **§4.1 Setup + §4.2 RQ1 (Table 1 & 1B + 4 重解耦)** | **1.5 页** | **Table 1（主表精简版：删去中间早年弱基线可省行，或保留全行双栏跨页）+ Table 1B (`LHG`) + §4.2.2 解耦四支柱** |
| **§4.3–4.4 RQ2–RQ3 (Table 2/8 + Table 3 + Fig. 2)** | **1.5 页** | 组件消融 + 条件拆分压力测试 + 匹配预算三阶因果天梯（Fig. 2 直观呈现收敛前沿与 Rung 1/2/3 鸿沟） |
| **§4.5–4.7 RQ4–RQ6 (Table 4 + Table 11–12 + Fig. 3–5 + Cases)** | **1.8–2.0 页** | Step-0 插拔 + `bge-m3` / `me5` 各向异性 + **Table 11（三大块耗时）** + Table 12（暴露/传播/错误率）+ Anon 精华 & Case 1–4 简述 |
| **§5 Related Work + §6 Conclusion + Ethics/Repro** | **0.6–0.8 页** | 精炼对比 `HISEvent`, `HyperSED`, `RagSEDE`, `LHG`, `ClusterLLM` |
| **References (pp. 9–10)** | **~1.2 页** | 使用 `ACM-Reference-Format` BibTeX（31 篇已全数核实作者与会议卷期） |
| **Appendices A–F (pp. 10–12+)** | **~2–3 页** | 术语表、Prompt 原文与脱敏规则、`Table 10A–B`（全 37 块对照）、Track B 4-bit（Table 6）、全 sensitivity 网格（Tables 7, 9, 9B）及 Holm 汇总 |

### 5.2 高质量矢量图表（Figs. 1–5，已全部生成并嵌入正文）

[`scripts/generate_paper_figures.py`](../scripts/generate_paper_figures.py) 已输出 5 张出版级双子图（300 DPI PNG + 同名矢量 PDF，存放于 [`docs/figures/`](figures/) 并已内嵌于 [`FRAG_SED_PAPER_DRAFT.md`](FRAG_SED_PAPER_DRAFT.md)）：
1. **Fig. 1**（[`fig1_architecture.png`](figures/fig1_architecture.png) / `.pdf`，§1）：闭环架构（`Step 0 -> Step 1 -> U(a) k=1 -> CleanConstraintDSU`）与条件 $\Delta\mathrm{FS}/\Delta\mathrm{FM}$ 杠杆（`M_01` `26,392` 对/`+20.75M` FS 及 Full-37 `4.08%` 暴露 / `+45,479` 净改善 / `5.00M` FM 代价）。
2. **Fig. 2**（[`fig2_per_block_paired_diff.png`](figures/fig2_per_block_paired_diff.png) / `.pdf`，§4.2）：按日留出块配对差（vs `RagSEDE` AMI & vs Cosine ARI，显式呈现 `EN HO-16 +3.13` vs `FR HO-11 +11.28` 异质性与 `FR M_09` 负例回归）。
3. **Fig. 3**（[`fig3_actual_token_frontier_and_controlled.png`](figures/fig3_actual_token_frontier_and_controlled.png) / `.pdf`，§4.4）：(a) 统一锁定 **`Pooled-27 HO`** 口径的真实 Token 前沿（含 `0/37` 实测零超额 `Pre-Call Cap` vs 后扣费上限、`PostPair-Graph`、`PostPair-DSU` 与 5 种子随机带）；(b) 代表帖选取策略消融（`2-Medoid` > `1-Medoid` > `1-Random` > `1-Boundary`）。
4. **Fig. 4**（[`fig4_anisotropy_bgem3_polarity.png`](figures/fig4_anisotropy_bgem3_polarity.png) / `.pdf`，§4.5）：(a) Full-37 `BAAI/bge-m3` 跃升（`91.93 / 86.60`）配 `FR M_06` 分位插图；(b) `Qwen3-Reranker-0.6B` / `laya-multilingual` / `Qwen3-8B` 反向校准极性曲线。
5. **Fig. 5**（[`fig5_runtime_exposure_anonymization.png`](figures/fig5_runtime_exposure_anonymization.png) / `.pdf`，§4.6）：(a) 三大块冷缓存耗时（实体纹/斜线/点状严格隔离同设备冷测、文献引用与跨设备阶段估算）；(b) `100%` 表面脱敏 × 严谨度 `Dev-10` 选优。

### 5.3 LaTeX 迁移自检速查
- [ ] 将所有 Markdown 反引号美元符 `` `$0.046` `` 转为正统 LaTeX `\$0.046`；
- [ ] 确保正文表格中 `LHG` 数据列标注 `(ARI | AMI -> AMI / — / ARI)` 并与主表严格隔离；
- [ ] 通篇 `M_21` 样本差异注脚（`2,411` vs `2,410`）、`Dev-10` 历史五/三指标口径说明与 `Pooled-37` 描述性定位保持一致；
- [ ] 直接使用 [`docs/figures/fig1_architecture.pdf`](figures/fig1_architecture.pdf) .. `fig5_runtime_exposure_anonymization.pdf` 与第五章图件 [`fig_ch5_hyperparam_sensitivity.pdf`](figures/fig_ch5_hyperparam_sensitivity.pdf)、[`fig_ch5_model_efficiency.pdf`](figures/fig_ch5_model_efficiency.pdf) 矢量 PDF 插入 LaTeX `\includegraphics`。

### 5.4 同量级跨模型补充实验归档同步（`2026-12-15` 完成）

- 已完成 `5` 组同量级本地 Colab `Tesla T4` 冷启动对比实验并全部入库归档至 [`results/ch5_supplements/peer_models/CH5_PEER_MODELS_SUMMARY.md`](results/ch5_supplements/peer_models/CH5_PEER_MODELS_SUMMARY.md)（全 10 模型真源同步至 [`PAPER_TABLES_CANONICAL.md`](PAPER_TABLES_CANONICAL.md) Table 14、`EXPERIMENT_RESULTS.md` §4.6 及 `FRAG_SED_PAPER_DRAFT.md` §5.4.2 表 4–5）：
  1. **Cross-Encoder 家族**：`Qwen3-Reranker-8B`（`nf4_bf16`, `Dev-10` `thr=0.05`, HO `88.35 / 89.10 / 82.86`, `6,133.20s` verif / `6,327.02s` E2E）、`BAAI/bge-reranker-v2-m3`（`fp16`, `thr=0.05`, HO `86.31 / 87.23 / 77.68`, `39.61s` verif / `233.43s` E2E）、`mixedbread-ai/mxbai-rerank-base-v2`（`fp16`, `Dev-10` `thr=0.85`, HO `82.63 / 83.60 / 72.40`, `67.10s` verif / `260.92s` E2E）。
  2. **Generative 8B LLM 家族**：`deepseek-r1:8b`（Ollama GGUF `generate_raw_prefill`, HO `85.73 / 86.77 / 74.79`, `0` parse errors, `966.12s` verif / `1,159.94s` E2E）、`Meta-Llama-3.1-8B-Instruct`（`nf4_bf16`, HO `85.18 / 85.98 / 76.02`, EN `90.14 / 83.80` 显著领先 `LHG`, `4,925.66s` verif / `5,119.48s` E2E）。
- **第五章效率图重绘**：[`fig_ch5_model_efficiency.png`](figures/fig_ch5_model_efficiency.png)（`.pdf`）已升级为双栏水平分组条形图（对数时间轴），完整展示紧凑决策（3）、交叉编码重排（4）与生成式 8B LLM（3）共 **10** 个模型的零缓存冷启动 Token 与耗时对照。
