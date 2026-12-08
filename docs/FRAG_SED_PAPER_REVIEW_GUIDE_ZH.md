# FRAG-SED 论文审稿对照、修改导航与 LaTeX 成稿指南（WWW '26 对齐版）

> **配套主稿**：[`FRAG_SED_PAPER_DRAFT.md`](FRAG_SED_PAPER_DRAFT.md)  
> **数据真源**：[`PAPER_TABLES_CANONICAL.md`](PAPER_TABLES_CANONICAL.md)（Tables 1–12）、[`P0_P1_AUDIT_REPORT.md`](P0_P1_AUDIT_REPORT.md)（Pass-6 全量统计审计）与 [`results/paper_diagnostics/`](results/paper_diagnostics/)。  
> **用途**：供作者快速审查 [`FRAG_SED_PAPER_DRAFT.md`](FRAG_SED_PAPER_DRAFT.md) 是否达到 ACM WWW '26 成稿标准、核对所有“主张—证据”可追溯性、预演审稿人反驳口径并推进 `acmart (sigconf)` LaTeX 排版与作图。

---

## 一、WWW '26（`LHG` & `RagSEDE`）同行评审规范对标审计

对照用户提供的两篇 ACM WWW '26 录用论文（`RagSEDE` [Liu et al., 2026] 与 `LHG` [Qiu et al., 2026]），逐项核查当前论文初稿的结构合规性与学术严谨度：

| 审稿对标维度 | `RagSEDE` (`WWW '26`) 规范 | `LHG` (`WWW '26`) 规范 | **`FRAG-SED` 当前初稿合规状态** |
| :--- | :--- | :--- | :--- |
| **引言三痛点与架构图** | 图 1 左右对比传统范式 vs RagSEDE | 图 1 展示 6 步三段流水线 + C1–C3 | **完全对齐**：§1 精准锁定“单帖高冗余/全量暴露、局部图过碎片、帖对二次方崩塌”，配 **Fig. 1 Mermaid 双流图 + $a\cdot b$ 杠杆定量阐述** |
| **开放世界基准切分** | `Event2012 (M_01..M_21)` & `Event2018 (M_01..M_16)`；零 `M_0` 训练 | 同时测 closed-set `M_0` 与 open-set `M_1..M_21` | **已锁定开放世界口径**：采用零 `M_0` 开放流协议，如实披露 `Event2012 M_21` 为 `2,411` vs 文献 `2,410`；`LHG` 家族独立隔离于 **Table 1B** |
| **指标口径与列名一致性** | `NMI / AMI / ARI`（Table 1–2，保留 2 位） | **`ARI \| AMI` 列序**，无 `NMI`（Tables 2–3, 10–11） | **已纠偏并统一**：主表统一为 `AMI / NMI / ARI`（%）；`LHG`、`HyperSED`、`GraphHAM*`、`LLM_pseudo` 按精确列名反向映射为 `AMI / — / ARI`，绝不混排 |
| **消融、超参与敏感性** | Table 4（w/o KMS, KB, KBM）+ Fig. 3 ($\tau$) + Fig. 4 SEE | Table 3（MS/CS/HE 组合）+ Table 4 幻觉 Prompt + Figs. 5–6 | **显著超越**：覆盖 3 类异构验证器组件消融（Table 2）、`Q5`/`E5` 双后端 3 阶因果天梯（Table 3）、跨 `Q5`/`E5`/`A1` 条件安全压力测试（Table 8）、Full-37 `bge-m3` 对比（Table 4C）、双后端 11 点 Step-0 网格（Table 9）与 4 维方差分解（Table 5D） |
| **端到端耗时与经济性** | Fig. 5 对比 `M_01 (EN)`, `M_01 (FR)`, `M_07 (EN)` | Table 5 仅测 closed-set `M_0` 运行时 | **已完成并超越**：**Table 11** 按 `RagSEDE` Fig. 5 三大块冷缓存全流程（Embed+Graph+2DSE+Verif）实测完成：`Q5_optimal` 共 **`470.74s`**（**`54.3× / 6.6×`** 加速于 `RagSEDE` `32B`/`4o-mini`）、`Q5_B5k` **`163.49s`**（**`156.3× / 19.1×`**）、`E3` T4 **`109.35s`**（**`233.8× / 28.5×`**）、`E5` GTX 1650 4GB **`548.35s`**（**`46.6× / 5.7×`**） |
| **统计显著性与防泄漏** | 未汇报显著性检验，无 `Dev/HO` 隔离 | 未汇报显著性检验，按数据集分调 $\tau,\delta$ | **学术严格度大幅领先**：首创 **`Dev-10 -> Pooled-27 HO`** 零泄漏隔离，全系配对 **Wilcoxon + Holm-Bonferroni (`F1–F8`, `732` 行 / `155` 系统) + 10k Bootstrap 95% CI + Micro-Weighted 均值** |
| **提示词、术语与逐块附录** | Appendix A (`Prompt_E/D`) + B (Notations) + D (Stats) | Appendix A (Poincaré) + B–E (Sampling, LLMs, Algo 1–2) | **完整配齐**：Algorithm 1 + **Appendices A–F**（术语表、EN/FR Prompt 原文与脱敏规则、`Table 10A–B` 全 37 块、Track B 4-bit 迁移、Holm 总结及作图规范） |

---

## 二、Pass-6 口径关键纠偏提示（修改旧文档必读）

在成稿审计阶段，我们完成了全量 37 块（`98,775` 帖）逐帖暴露审计（[`exposure_propagation_error_audit.json`](results/paper_diagnostics/exposure_propagation_error_audit.json)），必须特别注意以下口径升级：

1. **原始文本暴露率 `all_shown` 权威口径修正**：
   - 旧版大纲与设计文档中曾沿用早期局部样本的“*0.51%–5.80%（峰值 6.23%）*”及“*4.7%*”表述；
   - **Pass-6 全 37 块精确测量值**（Table 12）为：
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

### 5.2 高质量矢量图表（Figs. 1–5）作图清单

建议在撰写 LaTeX 时直接用 Python `matplotlib/seaborn` + PDF 矢量导出（字体调至 8–9pt 匹配 `sigconf`），数据源一一对应如下：
1. **Fig. 1** (`TikZ` 或 Illustrator / Figma 矢量图)：算法流程严格按 `frag_sed/algorithm.py`，数字标注严格取自 `Event2012 M_01`（`26,392` FS single-call merge / `20.75M` FS resolved / `4.08%` Full-37 exposure）。
2. **Fig. 2**（三阶因果与预算前沿图）：直接读取 `PAPER_TABLES_CANONICAL.md` Table 2B & Table 3 数据绘制双子图（左：`HO AMI`，右：`HO ARI`，同时涵盖 `Q5` 与 `E5` 的 Rung 1 / 2a / 2b / 3 及 `5-Seed` 阴影误差带）。
3. **Fig. 3**（各向异性诊断与 Full-37 `bge-m3` 对比图）：读取 `docs/results/p0_p1_audit/p0_p1_audit.json` 与 Tables 4B–4C；展示 `me5-large` 余弦高密度分布（`p50=0.8232`）以及 Full-37 `bge-m3` 下 `E5 (91.93)` vs `Q5 (90.69)` vs `Cosine-Best (90.40)`。
4. **Fig. 4**（`RagSEDE` Fig. 5 对标加速柱状图 + 暴露/未查询增益散点图）：读取 [`results/paper_diagnostics/efficiency_largest_blocks.json`](results/paper_diagnostics/efficiency_largest_blocks.json) 与 Table 12（对数坐标清晰呈现数小时 vs 百秒量级鸿沟）。
5. **Fig. 5**（反向阈值极性与 100% 匿名化交互图）：读取 Table 5C 与 Table 7 关键点（呈现 `Qwen3-8B / Reranker / Laya` 截然相反的调参方向与 `Dev-10` 对匿名的自适应选优）。

### 5.3 LaTeX 迁移自检速查
- [ ] 将所有 Markdown 反引号美元符 `` `$0.046` `` 转为正统 LaTeX `\$0.046`；
- [ ] 确保正文表格中 `LHG` 数据列的注脚明确标注 `(ARI | AMI -> AMI / — / ARI)`；
- [ ] 通篇 `M_21` 样本差异注脚（`2,411` vs `2,410`）与 `Dev-10 -> Pooled-27 HO` 划分在 §4.1 明确说明；
- [ ] 将当前文档中 Part A 的实测冷缓存秒数与加速倍数同步更新至 LaTeX Abstract、§1 C2 与 Table 11。
