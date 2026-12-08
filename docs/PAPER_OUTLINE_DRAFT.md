# FRAG-SED 论文成稿蓝图与写作大纲（Markdown Draft Blueprint）

> **用途说明**：本文档作为正式 LaTeX 排稿与矢量图绘制前的完整成稿蓝图；完整英文 WWW '26 初稿见 [`FRAG_SED_PAPER_DRAFT.md`](FRAG_SED_PAPER_DRAFT.md)，中文审稿导航见 [`FRAG_SED_PAPER_REVIEW_GUIDE_ZH.md`](FRAG_SED_PAPER_REVIEW_GUIDE_ZH.md)。全部主表与消融数字均**严格单次四舍五入并冻结自** [`PAPER_TABLES_CANONICAL.md`](PAPER_TABLES_CANONICAL.md)（Pass-6 `Tables 1–12`）与 [`P0_P1_AUDIT_REPORT.md`](P0_P1_AUDIT_REPORT.md)（`732` 条配对/Holm 校正检验、覆盖 `155` 系统、`F1–F8`）及 [`paper_diagnostics/`](results/paper_diagnostics/)；方法与理论定义同步对齐 [`FRAG_SED_Design.md`](FRAG_SED_Design.md)。

---

## 0. 元信息、投稿定位与定稿级英文摘要草稿

- **英文题目**：**Fragment-Level Selective Verification for Budget-Constrained Streaming Social Event Detection**
- **方法简称**：**`FRAG-SED`**
- **建议版面配比（8–9 页双栏顶会正文章节预算）**：
  - **§1 Introduction & Contributions (`1.0p`)**
  - **§2 Related Work (`1.0p`)**
  - **§3 Methodology & Invariants (`2.0p`, 含 Fig. 1 架构图与 Algorithm 1 伪代码)**
  - **§4 Experiments, Ablations & Deep-Dive Analysis (`3.75p`, 含 Tables 1–4 & 7–9 关键缩表与 Figs. 2–5)**
  - **§5 Limitations, Ethics & Conclusion (`0.75p`)**
  - **References + Appendix（含 Table 5 扩表、Table 5C–5D 匿名/多源方差、Track B `kev-9b`/`clef-flash` & 跨天链接 Table 6、Table 7–9 敏感性扫描与诊断、逐块 37 块详表与 Prompt 模板）**

### Publication-Ready English Abstract Draft (~230 words)

> Streaming social event detection (SED) must cluster evolving message blocks without knowing the ground-truth event count $K_t^*$ or leaking sensitive user text. While unsupervised structural-entropy graph clustering (`2D-SE`) produces pure local event fragments without initial-block ($M_0$) training, it suffers severe false splits across sub-events, paraphrases, and multilingual tags. Conversely, naive post-pair LLM active querying scales quadratically and stalls under tight token budgets. We propose **`FRAG-SED`**, a base-partition-agnostic, fine-tuning-free framework that performs **fragment-level selective verification** above any unsupervised step-0 partitioner. By verifying medoids-only fragment summaries (`kw=0`, cutting token overhead by `12.9%–43%`) under utility-prioritized scheduling and a transitive `CleanConstraintDSU`, affirming a single $(a,b)$ merge eliminates $a \cdot b$ false splits in one call while exposing only **`4.08%`** micro (`4.82%` macro; `2.13%` without split and `1.70%` at $B=5\text{k}$) of `98,775` raw posts across all `37` blocks. Under strict leak-free calibration (`Dev-10` $\to$ `Pooled-27` held-out evaluation across English `Event2012` and French `Event2018`), zero-$M_0$ `FRAG-SED × Qwen3-8B` reaches **`89.08 / 89.76 / 85.86`** (`Pooled-27 HO` AMI/NMI/ARI) and `88.27 / 88.91 / 84.38` (`Full-37`) at only `` `$0.046` `` USD total, significantly surpassing WWW '26 `RagSEDE` (`82.63 / 83.89 / 70.48`, `p_holm=3.02e-04`), unsupervised `HISEvent` (`82.56 / 83.44 / 64.52`, `p_holm=0.0013`), and $M_0$-supervised `RPLM_SED^d` (`81.00 / 82.44 / 74.44`, `p_holm=6.88e-06`), while upgrading step-0 embeddings to `BAAI/bge-m3` lifts local `0.6B` `E5` to **`91.93 / 92.51 / 86.60`** HO (`93.67 / 90.98` on `Event2018 HO-11`, `p_holm=0.0297` vs. cosine merging). Zero-dev defaults (`84.68` / `86.18` HO AMI) already significantly outperform `HISEvent` and `RPLM_SED^d` on NMI (`p_holm <= 0.0415`), while a `` `$0.013` `` tight-budget run (`Q5_B5k`, `88.57` AMI) and conditional split-disabled mode (`Q5_wo_split`, `89.03` AMI, `-45.6%` tokens on clean `2D-SE`) preserve peak accuracy; conversely, under `coarse_kmeans` and `noisy_2dse` stress tests, Step 1 splitting yields significant safety gains on `Q5` (`+1.41/+0.61` AMI, `p_holm=3.67e-05 / 0.0029`) and on `E5` under `coarse_kmeans` (`+0.82` AMI, `p_holm=0.0445`). A 3-rung matched-budget causal ladder across both `Q5` and `E5` further confirms that fragment-level verification outperforms post-pair graph re-solve and post-pair ClusterDSU (`+7.13..+24.88` HO AMI, `p_holm <= 2.13e-05`), while additional diagnostics decouple structural vs. semantic gains, characterize opposite calibration polarities across verifier families, resolve embedding cone anisotropy, and verify robustness under 100% leak-free anonymized prompting.

---

## 1. §1 Introduction 结构设计与核心贡献（C1–C3）

### 1.1 叙事主线（Problem -> Gap -> Insight -> Contributions）
1. **流式任务约束**：社交事件以离散时间块 $\{M_1, \dots, M_T\}$ 连续到达，每块包含未知数量 $K_t^*$ 的突发事件；实际系统难以获取滞后的人工标注（包括冷启动历史块 $M_0$），且不能将全量个人推文批量外传至外部 LLM。
2. **三类现有范式的系统性失配**：
   - *无监督图聚类 / 冻结句向量*：局部碎片纯度高，但对子事件演进、异构话题标签和转述极易产生**假分裂（False Splits）**（默认单遍 `2D-SE` 在 `Pooled-27 HO` 上 AMI `80.76` 但 ARI 仅 `55.35`；在 `Event2012 M_01` 上 ARI 低至 `2.64`）。
   - *$M_0$ 有监督 GNN / Pairwise LM*（`KPGNN`, `QSGNN`, `FinEvent`, `RPLM-SED`）：依赖首周窗口事件标注并在跨语言或长时段演化中发生退化（`RPLM_SED^d` 在 `Event2018 Full-16` 降至 `75.38` AMI / `67.31` ARI）。
   - *单帖对主动语义查询*（Post-Pair Verification）：每次校验仅覆盖 1 对帖子，在可实用预算 $B \in \{5\text{k}, 10\text{k}, 20\text{k}\}$ 下连最难的碎片缝合都杯水车薪（仅达 `51.29–54.79` HO ARI）。
3. **核心洞见**：基础无监督分区产出的碎片规模与误差结构呈现高度不对称性——**假分裂主导且集中在较大纯碎片之间**。把大语言模型/交叉编码器从“帖对裁判”提升为“**簇碎片裁判**”，合并规模为 $(a, b)$ 的双碎片即可一步消除 $a \cdot b$ 对假分裂（在 `Event2012 M_01` 单块净消除 `+20,753,064` 对假分裂），并在统一界面下精确控制暴露面与 API 预算。

### 1.2 重构后的三项核心贡献（严格对齐 [FRAG_SED_Design.md](FRAG_SED_Design.md) §1 与 Pass-5 审计）
- **C1（碎片级选择性验证、效用优先调度与三层因果天梯实证）**：在无监督基础碎片之上通过统一决策算子与尺寸杠杆效用键 $U(a)$ 执行局部验证（受限模式下以 `split_ratio=0.20` 与结余滚存作为有界预算工程保护细节，R2 已证实关闭滚存 `p=1.000`）。**三层同预算因果对照天梯**（`Table 3`：`Post-Pair Graph` Rung 1、`Post-Pair + Cluster DSU [noCL/CL]` Rung 2、原生 `FRAG-SED` Rung 3）证实，单用帖对判别驱动簇 DSU 在 `noCL` 下于 `Q5` 与 `E5` 双后端均发生崩盘（`Event2018` `4.33` / `9.71`）、加入硬互斥恢复至 `64.18` / `68.63`（$B=20\text{k}$），而原生碎片验证分别在 `Qwen3-8B` 与 `E5` 上超出前两阶基线 **`+7.13..+24.88` HO AMI / `+24.43..+39.20` ARI**（全部 **`p_holm <= 2.13e-05`**）；$B=5\text{k}$ 紧预算下 `U(a)` 显著优于 5 种子 `Random`（`88.57 / 85.11` vs `83.82±0.35 / 67.44±1.24`, `p_holm=8.54e-04` vs `seed=42`），正交拆解证实单用 `Cosine-Only` / `Size-Only` 亦稳健而组合键最具紧预算优势。
- **C2（跨裁决架构反极性校准、摘要/位置偏置剖析与非对称机制的条件安全边界）**：首次系统揭示三类验证后端在同一框架下的**相反校准极性**（交叉编码器 `0.50 -> 0.05`；System-1 `0.50 -> 0.70` 并配滞回拆分；对话 LLM 配 `inclusive_story` + `k=1` 即时刷新原型并消除 `k=4` 下 `sim_asc`/`shuffle` `-0.77..-1.02` AMI 位置偏置）。如实剖析 **`max_keywords=0`**：跨 5 架构统一减 `12.9%–43%` Token 且提升 `Reranker`/`System-1`/`Dev-0`，而在已校准 `Q5 (k=1)` 上 `kw=0/2/5` 无显著差异（`p_holm=1.000`）。同时以 `wo_split`（干净 `2D-SE` 维持 `89.03 / 85.90` HO, `-45.6%` tok）vs **`coarse_stress` 压力测试（`Table 8`：`coarse_kmeans` 上 `Q5 +1.41, p_holm=3.67e-05`、`E5 +0.82, p_holm=0.0445`；`noisy_2dse` 上 `Q5 +0.61, p_holm=0.0029` 而 `E5` 持平 `-0.08/-0.69` NS）** 及 Rung 2 `CL vs noCL`（`Q5 p_holm=2.97e-04`, `E5 p_holm=2.48e-04`）精确界定 Step 1 拆分与硬 `cannot-link` 的条件安全价值。
- **C3（零 $M_0$ 监督、未知 $K_t^*$ 下的低暴露稳健检测、结构/语义解耦与多源审计）**：全程无需 $M_0$ 与 $K_t^*$，全 37 块（`98,775` 帖）精确仅暴露 **`4.08%` 微平均**（`Q5_wo_split` **`2.13%`** / `Q5_B5k` **`1.70%`** / `L5,K3,C3` **`1.20%`**；宏平均 `4.82%`）文本，净改善 `+45,479` 未查询帖子。**零开发校准 `Dev-0` 默认配置**（`Q_default` `84.68` / `A1` `86.18`）已在 **AMI/NMI** 上统计显著胜过 `HISEvent` 与 `RPLM_SED^d`（`NMI p_holm <= 0.0415`；`A1` 全胜 `HISEvent`/`RPLM_SED^d`/`RagSEDE` `p_holm <= 0.0135`），`Dev-10` 校准 `Q5_optimal` 跃升至 **`89.08 / 89.76 / 85.86`**（仅 `` `$0.046` ``，AMI/NMI/ARI 全面胜过 `RagSEDE`, `HISEvent` 与 `RPLM_SED^d` `p_holm <= 0.0017`）。结合强余弦基线（`86.56`；`Q5` 原始 `p=0.0174 / p_holm=0.0522`，NMI `p_holm=0.0452`，Micro ARI `84.12 vs 70.25`；`E5` Micro ARI `77.87 vs 70.25`）、11 点 Step-0 网格（`Table 9A`：`k=10` `89.26` vs `k=25` `87.78`）、`bge-m3` / `me5-large` 消融、**防泄漏 `Dev-10` 100% 匿名化（`Table 5C`：`balanced` `84.87/75.28`, `blind` `81.51/62.67`）**与 **4 维方差分解（`Table 5D`）**，确立完整可信边界。

---

## 2. §2 Related Work 分类体系与 BibTeX 核验清单

### 2.1 三条相关文献主线（面向 2024–2026 视角）
1. **Streaming Social Event Detection (Unsupervised, GNN, PLM & Structural Entropy)**：
   - 早期增量/聚簇路线：`EventX`、基于异构图的 `PP-GCN`、`KPGNN`、`QSGNN` 与基于深度强化学习图表示的 `FinEvent`（均依赖 $M_0$ 监督微调且在未知 $K_t^*$ 时往往需借助外部密度聚类）。
   - 无监督结构熵路线：`HISEvent`（AAAI 2024, `arXiv:2312.11891`）利用二维结构熵在未知 $K_t^*$ 下超越多代有监督 GNN；`SocialED`（基准库，提供统一 `Event2012/Event2018` `.npy` 时序块协议）。
   - $M_0$ 预训练成对增强语言模型：`RPLM-SED`（`arXiv:2404.08263`）基于成对关系微调语言模型并接 DBSCAN（`RPLM_SED^d`），成为目前强监督 SOTA 对手。
   - **差异定位**：现有结构熵方法止步于初始静态图划分，缺乏后验语义缝合；而 `RPLM-SED` 等成对判别仍需 $M_0$ 事件监督微调且工作在全图帖对粒度。`FRAG-SED` 在免训练的轻量 Step-0 上以极低比例碎片交互实现跨域泛化。
2. **LLM- and Cross-Encoder-Assisted Clustering & Active Constraint Selection**：
   - 将语言模型用于聚类分层判别、少样本簇概括或成对 `must-link / cannot-link` 主动查询——代表工作包括 **`ClusterLLM`**（Yuwei Zhang, Zihan Wang, and Jingbo Shang, *"ClusterLLM: Large Language Models as a Guide for Text Clustering"*, **EMNLP 2023**）与 **`LLM Few-Shot Clustering`**（Vijay Viswanathan, Kiril Gashteovski, Carolin Lawrence, Tongshuang Wu, and Graham Neubig, *"Large Language Models Enable Few-Shot Clustering"*, **TACL, Vol. 12, 2024**, `arXiv:2307.01850`）等；
   - **差异定位**：现有 LLM 聚类方法多面向静态文本集或固定单帖对约束查询，缺乏面向不对称流式图碎片的尺寸杠杆调度、三阶因果粒度剖析以及跨异构验证器（Cross-Encoder / System-1 / Chat LLM）反向阈值极性的系统刻画；`FRAG-SED` 通过匹配预算三阶因果天梯（`Table 3`）直接定量证明 **碎片级 vs 帖对图重构 / 帖对+簇DSU** `+8.05..+24.88` HO AMI / `+25.60..+39.20` ARI 差距。
3. **Zero-Shot Reranker Calibration, Vector Cone Anisotropy & Anti-Memorization Evaluation**：
   - 句向量空间各向异性（Anisotropy）导致绝对余弦阈值失效的问题；大模型提示词粒度、列表位置偏置与旧事件记忆质疑。
   - **差异定位**：本文实证了 `intfloat/multilingual-e5-large` 在绝对余弦门控下的灾难性坍塌（`2.79` AMI）与碎片神经判别的韧性（`89.06` AMI），量化了 `k=4` 下的列表位置偏置，并在 **100% 四类表面实体/标签/年份/URL 遮蔽 + 严格防泄漏 `Dev-10` 严谨度选择** 中给出了抗记忆实证。

### 2.2 BibTeX 引用核验清单（成稿冻结前必核）

| 类别 | 目标论文 / 模型引用 | 当前核验状态 | 成稿前核查动作 |
| :--- | :--- | :--- | :--- |
| **主对照已精确核对** | `HISEvent` (Cao et al., AAAI 2024, `arXiv:2312.11891`) | **已精确逐块核对** | 补全正式 AAAI 2024 卷期页码与官方 BibTeX |
| **主对照已精确核对** | `RPLM-SED` (`arXiv:2404.08263`, 含 `FinEvent^d/k`, `PP-GCN`) | **已精确逐块核对** | 核实该预印本截至 2026 是否已有正式会议/期刊接收信息并更新 BibTeX |
| **主对照历史文献** | `EventX` (2020), `BERT` (2019), `KPGNN` (WWW 2021), `QSGNN`, `SBERT` (EMNLP 2019), `Event2012` (CIKM 2013), `Event2018` (LREC 2020) | 指标已按主来源核准 | 逐篇从 ACL Anthology / DBLP / CrossRef 核验准确作者、年份与会议名 |
| **LLM 聚类代表文献** | **`ClusterLLM`** (Zhang, Wang, Shang, **EMNLP 2023**)；**`LLM Few-Shot Clustering`** (Viswanathan, Gashteovski, Lawrence, Wu, Neubig, **TACL 2024**, `arXiv:2307.01850`) | **作者、篇名与刊物已联网核准** | 从 ACL Anthology 官方 BibTeX 直接导入（并视篇幅补充 2024–2026 近作） |
| **底座编码与裁决模型** | `Qwen3` (`Qwen3-8B`, `Qwen3-Reranker-0.6B`), `Qwen3.5`, `BAAI/bge-m3`, `multilingual-e5-large`, `MiniLM`, `laya-multilingual`, `kev-9b`, `clef-flash` | 模型名与仓库实跑完全一致 | 检索官方 Technical Report / arXiv / HuggingFace Model Card 规范引用条目 |

---

## 3. §3 Methodology (`FRAG-SED`) 写作规划与核心规范

1. **§3.1 Streaming Problem Formulation & Exposure Tracking**：形式化流块 $M_t$、零 $M_0$ 监督与未知 $K_t^*$ 设定；定义归一化句向量 $\mathbf{e}_i \in \mathbb{S}^{d-1}$、双预算开关 $B_{\text{total}} \in \mathbb{Z}_{\ge 0} \cup \{\text{None}\}$、展示追踪掩码 `all_shown` $\in \{0,1\}^{N_t}$。
2. **§3.2 Step 0: Base-Partition-Agnostic Initialization**：阐述统一接口 [`build_base_partition`](../frag_sed/base_partitioners.py) 及其默认单遍轻量 `2D-SE`（$\mathbf{A} = \mathbf{A}_{\text{sem}} + \alpha \mathbf{A}_{\text{attr}}$, $k_{\text{knn}}=15, \alpha=0.50$），对比插拔底座 `spherical_kmeans` ($K_{\text{init}}=\mathrm{round}(2.5\sqrt{N_t})$) 与 `hdbscan`；交代确定性规范哈希 [`canonical_partition_hash`](../frag_sed/partition_cache.py) 审计 BLAS 微差。
3. **§3.3 Medoids-Only Summaries & Unified Decision Operator $\mathcal{Q}_{\theta_m, \theta_s}$**：
   - 公式展示 $\mathrm{Summ}(C) = (\lvert C \rvert, \mathrm{medoids}_{[:M]}(C), \mathrm{kw}_{[:W]}(C))$ 及 `max_keywords=0` + `clean_empty_keywords=True` 消除“边缘词表不重合假负偏置”的动因。
   - 统一描述 3 类算子接口（JSON 生成式 LLM、单次 prefill 概率交叉编码 Reranker、System-1 `score/choice3/clean` 模型），突出其共享的 **拆合滞回双阈值 $(\theta_{\text{match}}, \theta_{\text{split}})$** 与 **解析错误隔离语义（`parse_errors`/`failed_pairs` 绝不污染硬互斥约束）**。
4. **§3.4 Step 1 Hysteresis Split, Step 2 Utility-Prioritized Merge & `2:8` Rollover**：
   - **Step 1**：仅当 `enable_split=True` 且 $\lvert C \rvert \ge m_{\text{split}}$ 时运行最远点初始化 2-means 得 $(R, P)$，保留 $\mathrm{sep}(R, P) \ge \delta$ 并按 $\mathrm{sep}(R, P)\cdot\ln(1+\lvert P \rvert)$ 排队，用滞回阈值 $\theta_{\text{split}} \le \theta_{\text{match}}$ 判别；未命中才拆分并写入互斥集合 $\mathcal{D}_{\text{CL}}$。明确给出无假合并主导几何下的**条件关闭门控策略**（`wo_split` 节省 `41%–46%` 开销）。
   - **Step 2**：构建 `CleanConstraintDSU` 载入 $\mathcal{D}_{\text{CL}}$；初始化剩余预算 $R_{\text{merge}} \leftarrow \max(0, R_{\text{total}})$；用单位原型余弦 $s_{ac} \ge \tau_{\text{lo}}$ 筛选候选邻居并按尺寸期望收益 $U(a)$ 排序（在 $k=1$ 时精确体现每跳最高消除 $a \cdot b$ 对假分裂的杠杆）；每跳取最多 $k$ 个（原型更新前邻域批窗口）调用 $\mathcal{Q}_{\theta_m,\theta_s}(a^*, B_k(a^*))$，选中则执行受 `CleanConstraintDSU` 保护的 `Union` 并以 $O(d)$ 增量向量和 $\mathbf{v}_r = \sum_{i \in C_r}\mathbf{e}_i$ 即时重算原型；未选中写入互斥集合 `N_CL`。
5. **§3.5 Algorithm 1 Pseudocode, Complexity & Safety Invariants**：
   - 配结构框 **Algorithm 1（FRAG-SED Full Pipeline）**：覆盖 Step 0 $\to$ 预算零点旁路 $\to$ Step 1 `2:8` 限额拆分 $\to$ 剩余全额结转 $R_{\text{merge}}$ $\to$ Step 2 效用优先 + DSU 增量维护 $\to$ Step 3 重编号输出。
   - **理论性质要点**：(a) 原型刷新 $O(d)$ 避免重复全成员求和；(b) **Anytime Safe Invariance**：在任意时刻耗尽 $R_{\text{merge}}$ 终止，当前并查集与互斥表均保持完备传递一致性；(c) **诚实边界注记**：阐明 DSU 合并的在线不可逆性及对高精度前端/滞回拆分阀的依赖。

---

## 4. §4 Experiments & Deep-Dive Analysis（严格一对一映射冻结主表 Tables 1–9）

> 所有实验子节、数值、效应量与 `p` / `p_holm` 值均锁定于 [PAPER_TABLES_CANONICAL.md](PAPER_TABLES_CANONICAL.md)（`Tables 1–12`）与 [P0_P1_AUDIT_REPORT.md](P0_P1_AUDIT_REPORT.md)（Pass-6, `732` 行检验 / `155` 系统）。

### 4.1 Experimental Setup, Data Alignment & Leak-Free Tracks
- **数据集切分严格对齐**：
  - `Event2012`（英文 21 评测块 `M_01..M_21`，`all-MiniLM-L6-v2`）：注脚如实说明 `M_21` 在当前 `SocialED` `.npy` 切分含 `2,411` 帖（`HISEvent` Table 6 为 `2,410` 帖），前 20 块及 `Event2018` 全 16 块（`M_01..M_16`, `paraphrase-multilingual-MiniLM-L12-v2`）与文献 `100%` 一致。外部文献前 9 项采用原论文同切分精确算均值，强竞争对手 `HISEvent` 与 `RPLM_SED^d` 完成逐块重构以支持配对检验。
  - 两种对比范式均不使用 $M_0$ 事件标签、亦不传真实 $K_t^*$。
- **双轨防泄漏评估体系**：
  - **`Dev-0 Default`**：零任何开发块调参直接使用先验默认超参；
  - **`Track A (Leak-Free Native Precision, 主榜单)`**：仅在固定隔离前缀 **`Dev-10`（`Event2012 M_01..M_05` + `Event2018 M_01..M_05`）** 按 `ami_nmi_ari` 选优（已通过 `run_p0_statistical_audit.py` §4 证实 `Qwen3-8B` Dev-10 胜者无漂移），盲测未知 **`Pooled-27 HO (M_06+)`**（主排行基准）并汇报 `Pooled-37 Full` 与按帖数加权 **Micro-Weighted** 均值；
  - **`Track B (Zero-Shot NF4 Transfer, Appendix)`**：T4 4-bit 量化下无调参继承 Laya 配方迁移研究。
- **统一经济性与复现口径**：禁止跨词表直接对比绝对 Token 数，统一核算 SiliconFlow API 实际 USD（`$0.07/$0.28 per 1M`）与冷缓存墙钟 / T4 GPU-Hours（`$0.35/hr`），重放运行一律标 `— (cached)`。

### 4.2 Main Benchmark Results (**Canonical Table 1**)
- **要点 1（Track A SOTA 与经济性）**：`Q5_optimal` 达到 `Event2012` Full **`91.96 / 92.69 / 88.60`**、`Event2018` Full **`83.42 / 83.96 / 78.84`**、**`Pooled-27 HO` `89.08 / 89.76 / 85.86`**（Micro `87.72 / 88.34 / 84.12`）、`Pooled-37 Full` **`88.27 / 88.91 / 84.38`**，全量总计仅 `` `$0.046` ``（`Q5_B5k` `88.57 / 89.30 / 85.11` HO 仅 `` `$0.013` ``）。`E5_reranker` 单卡 T4 FP16 达到 `87.51 / 88.33 / 79.97` HO（Full `86.52 / 87.29 / 79.76`）。
- **要点 2（Zero-Dev 零开发调参在 AMI/NMI 上已显著超越强基线）**：零调参的 `Q_default`（HO `84.68 / 85.84 / 71.63`）在 AMI/NMI 上超越 `HISEvent`（`+2.12 AMI, p=0.0162, p_holm=0.0420`; NMI `+2.40, p_holm=0.0311`）与 `RPLM_SED^d`（`+3.68 AMI, p_holm=0.0420`；ARI `-2.82, p=0.9529`）；`A1_reranker_def`（HO `86.18 / 87.22 / 77.36`, 仅 `` `$0.016` `` T4）同样在 AMI/NMI 上显著超越 `HISEvent`（`p_holm=0.0082`）与 `RPLM_SED^d`（`p_holm=0.0076`；ARI `+2.91, p=0.2687`），清晰界定“零校准即赢结构轮廓、Dev-10 校准补齐实体级 ARI”。
- **要点 3（校准峰值 Wilcoxon + Holm-Bonferroni 显著性）**：`Q5_optimal` 在 `Pooled-27 HO` 经族内 `p_holm` 校正显著超越 `Step0_2DSE`（`+8.32 AMI / +30.50 ARI`, `p_holm=5.41e-06 / 2.29e-06`）、`HISEvent`（`+6.52 AMI / +21.34 ARI`, `p_holm=0.0013 / 3.27e-04`）、`RPLM_SED^d`（`+8.08 AMI / +11.41 ARI`, `p_holm=5.41e-06 / 4.43e-04`），并与 `IB_cosine_best`（`+2.52 AMI / +9.58 ARI`, raw `p=0.0174 / 0.0151`, `p_holm=0.0522 / 0.0570`, NMI `p_holm=0.0452`）及 `E5_reranker`（`+1.57 AMI`, raw `p=0.0176, p_holm=0.0522`）拉出稳定优势。

### 4.3 Budget Frontier & 3-Rung Causal Ablation Ladder (**Canonical Tables 3 & 7**)
- **预算平滑前推与滚存解耦**：在 `Qwen3-8B` 上从紧预算 $B=5\text{k}$（`182,871` tok, `` `$0.013` ``, HO `88.57/85.11`）、$B=10\text{k}$（`313,303` tok, `` `$0.023` ``, HO `88.96/85.71`）到 $B=20\text{k}$ (`sr=0.10`, `414,593` tok, `` `$0.030` ``, HO `89.05/85.83`)，仅用无上限 `66%` Token 即可触及收敛平台；取消 `rollover` 或设 `sr=0` 与主紧预算几乎完全重合（`Q5_B5k == no_rollover`, `p=1.000`）。同时，未校准 `A1` 在 `B=20k` 达非单调峰值（`86.49/78.16` vs 无上限 `86.18/77.36`），而经校准 `E5` 单调递增（`Table 9B`）。
- **三阶因果消融阶梯（Fragment vs. Post-Pair Graph vs. Cluster-DSU）**：严格匹配 `B=20k/10k/5k` 下，Rung 1（`PostPair Graph`）仅得 `79.62 / 80.20 / 80.52` HO AMI；Rung 2a（`Cluster DSU noCL`）在 `B=20k/10k` 崩至 `47.62 / 57.56`（法语 `4.33/0.73`）；Rung 2b（`Cluster DSU + CL`）升至 `64.18 / 64.73 / 75.10`（`+16.55 AMI`, `p_holm=2.97e-04` at `20k`）；Rung 3 原生 `FRAG-SED`（`89.05 / 88.96 / 88.57`）彻底抛离 Rung 2b **`+24.88 / +24.24 / +13.47` HO AMI** 与 **`+39.20 / +38.55 / +29.68` HO ARI**（`p_holm <= 3.34e-06`）。在 `E5` 上完整复现三阶结果：`noCL` 法语崩至 `9.71`（`B=20k`），`+CL` 拦截 `15,327` 冲突止步于 `68.63–74.53`（`+18.28 AMI`, `p_holm=2.48e-04`），`E5_reranker` 领先 Rung 2b `+12.98..+18.88 AMI`（`p_holm <= 2.13e-05`）并领先 Rung 1 (`P0-4b`) `+7.13..+8.01 AMI`（`p_holm <= 6.90e-07`）。

### 4.4 深度专题：解耦“框架结构红利”与“语义验证净收益”（必读主打分析节）
- 主动直面强审查问题：*“既然零模型余弦阈值基线 `IB_cosine_nosplit_t0p70` 也能在 `P27 HO` 上拿到 `86.56 / 87.37 / 76.28`，那么 `FRAG-SED` 的提升到底来自骨架还是 LLM/重排模型？”*
- 给出 **四重定量解耦证据**：
  1. **总体统计显著净胜**：即使以 Dev-10 优选后的最强无参数余弦阈值 `IB_cosine_best`（`86.56 / 76.28`）为锚，`Q5_optimal` 仍以 **`+2.52 HO AMI / +9.58 HO ARI`** 实现配对显著胜出（`p=0.0174 / 0.0151`, `19/27` 胜出），追近非部署同构理论图上界 `IB_oracle_upper`（`91.62 / 91.99`）的绝大部分可实现空间。
  2. **大混杂块 Micro-Weighted 差距拉大**：按帖子数加权后，`IB_cosine_best` 的 HO ARI 跌至 **`70.25`**（Micro AMI `83.75`），而 `E5` 保持 `77.87`（AMI `85.99`）、`Q5_optimal` 保持 **`84.12`**（AMI `87.72`），主语义模型与纯余弦之间 ARI 差距从宏平均 `+9.58` 扩大至 **`+13.87`**。
  3. **多话题混杂块雪崩假合并对比（`Event2018 M_13`, $K^*=28$）**：在 [P0_P1_AUDIT_REPORT.md §5](P0_P1_AUDIT_REPORT.md) 中，`IB_cosine_best` 发生 **`-4,585,336`** 对雪崩假合并导致 ARI 从 Step-0 `46.49` 崩溃至 **`22.14`**（AMI `59.96`）；而 `Q5_optimal` 将 ARI 拉升至 **`76.35`**（AMI `78.90`, `net_fm=-257,959`），`E5_reranker` 升至 **`67.46`**（AMI `74.53`）。
  4. **强语义编码器上的叠加收益与各向异性韧性（`P1-2`）**：当把法语编码器升级至最强开源嵌入 `BAAI/bge-m3` 并用 Dev-5 无泄漏校准后，`FRAG-SED × E5` 在 `Event2018 HO-11` 仍显著击败已校准 `bge-m3 Cosine Best`（`93.67` vs `90.81` AMI, **`+2.86 AMI / +9.08 ARI`**, `p=9.77e-04 / 0.0049`）；而面对 `multilingual-e5-large` 的余弦锥形各向异性（`rand_pair_cos` p50 高达 `0.8232`），绝对阈值基线 `Cosine Best` 彻底崩盘至 **`2.79` Full / `3.67` HO-11 AMI**，碎片级神经语义验证仍稳定提升至 **`89.06` Full / `90.25` HO-11 AMI**（`p=9.77e-04`）。

### 4.5 Component, Scheduling, Stress-Safety & Calibration Polarity (**Canonical Tables 2, 7 & 8**)
- **三大模型家族的相反校准极性 & `k=4` 位置偏置**：
  - *Cross-Encoder (`Qwen3-Reranker-0.6B`)*：降阈值 $\theta_m: 0.50 \to 0.05$、`med=2` 与 `kw=0`（`E5` `87.51 / 79.97` HO）。
  - *Dialogue LLM (`Qwen3-8B`)*：`inclusive_story + k=1 + med=2 + kw=0` 升至 `89.08 / 85.86` HO；在 `k=4` 下将候选从 `sim_desc`（`88.44/82.96`）改为 `sim_asc`/`shuffle` 会下跌 `-0.77 / -1.02` HO AMI（raw `p=0.0386 / 0.0364`, `p_holm=0.6186`），而 `k=1` 根除该列表位置偏置。
  - *System-1 (`laya-multilingual`)*：反向上调门控 `0.50 -> 0.70` 配 `split_threshold=0.35`（`L5_hyst` `83.29 / 64.64`）。
- **部件边界、条件安全（`Table 8`）、正交调度 & 关键词归因**：
  - `wo_split` 在默认 `2D-SE` 上维持 `89.03 / 85.90` HO（`-45.6%` tok, `` `$0.025` ``），而 **`coarse_stress`（`Table 8`）** 揭示跨验证器分裂边界：严重混叠 `coarse_kmeans` 上 `Q5`（`+1.41 AMI, p_holm=3.67e-05`）、`E5`（`+0.82 AMI, p_holm=0.0445`）与 `A1`（`+0.61 AMI`）均显著受益于 Step 1 拆分；`noisy_2dse` 下生成式 `Q5` 仍获 `+0.61 AMI / +0.94 ARI`（`p_holm=0.0029`）净提升，而 `E5` 因低阈值（`0.05`）拆分过宽仅持平（`-0.08 / -0.69` NS）。`Q5` 下 `kw=0/2/5`（`89.08/89.43/89.28`, `p_holm=1.000`）打平，明确 `kw=0` 作为减词元默认值。
  - 正交调度（`Table 2 & 7`）中 `utility`、`cosine` 与 `size_only` 在单档预算打平，均显著击败 **`Random 5-Seed`**（$B=5\text{k}$ `83.82±0.35 / 67.44±1.24`, 单种子 `p_holm=8.54e-04`）。

### 4.6 Pluggable Base Partitioners, 11-Point Step-0 Grid & Multilingual Upgrade (**Canonical Tables 4A–4C & 9**)
- **表 4A（`P0-2b` Full-37）**：`FRAG-SED` 对 `spherical_kmeans`（`61.94/17.22 -> 85.24/79.34` HO, `p=1.49e-08`）与 `hdbscan`（`45.23/37.33 -> 79.48/74.34` HO, `p=1.49e-08`）实现 **27/27 全胜**，并展现 `2D-SE` `4.2x–24.3x` Token 优势。
- **表 9A（11-Point Step-0 Grid, `Q5` & `E5` 双后端）**：过碎前端（$k=10, \tau=0.60$，Step-0 `74.54/40.22`）仍可被 `Q5` 修复至 **`89.26 / 90.03 / 86.52`** HO；过粘连前端（$k=25, \tau=0.50$，Step-0 `83.16/64.05`）受假合并制约跌至 `87.78 / 82.48`；$\alpha \in \{0.00, 1.00\}$ 稳定在 `88.49 / 88.88`。`E5` 在全部 11 格点更紧缩于 **`87.35–88.17`** `P27 HO` AMI（仅 `0.82` 极差）。
- **表 4B & 4C（Strong Multilingual Encoders, Full-37 `BAAI/bge-m3`）**：Dev-5 校准 $\tau_{\text{knn}}^*=0.60$ 下，`bge-m3 × E5` 在 `Event2018 HO-11` 达 **`93.67 / 93.93 / 90.98`**，在 Full-37 **`Pooled-27 HO` 登顶 `91.93 / 92.51 / 86.60`**（Micro `91.42 / 85.18`, `P37 Full` `90.68 / 85.11`, T4 `` `$0.014` ``, `p_holm=0.0297` vs `Cosine-Best` `90.40`）；而零样本迁移 `MiniLM`-调优 `Q5` 亦达 `90.69 / 91.24 / 84.78` HO（超 `MiniLM Q5_optimal` `+1.61`），却因法语 `inclusive_story` 产生 `-5.23M` FM（vs `E5` `-346k`）而略逊于 `bge-m3 × E5`。

### 4.7 Determinism, Multi-Source Variance & Leak-Free 100% Anonymization (**Canonical Tables 5 & 5C–5D**)
- **四维方差分解（`Table 5D`, `HO-27`）**：`temp=0.0` 重跑 **`±0.000`**；`temp=0.3` 3 种子 **`89.07±0.012 / 85.86±0.023`**；3 条同义改写 **`89.06±0.097 / 85.50±0.529`**；`B=5k/10k` 5 种子随机调度为最大方差源（`±0.348/±1.237` 与 `±0.248/±0.923`）。
- **母语法语 Prompt（`Q5_fr_prompt`）**：`Event2018` Full `83.68 / 84.23 / 79.70`（`+0.26 AMI, p=0.3225` vs EN）。
- **全 100.00% 屏蔽下严格防泄漏 `Dev-10` 匿名化（`Tables 5A–5C`）**：`Dev-10`（`Table 7B` 证实 3 指标与 5 指标选型一致）为 **`pseudonym` 选中 `balanced_subevent`**（`Pooled-27 HO` **`84.87 / 85.79 / 75.28`**, 超 Step-0 `+4.11 AMI / +19.93 ARI, p_holm=0.0055 / 1.02e-04`），为 **`blind` 选中 `strict`**（HO `81.51 / 82.97 / 62.67`, `+7.31 ARI, p_holm=0.0013`；事后 `blind_balanced` 可达 `82.34 / 71.45`），在 `Event2018` 上亦将 `inclusive_story` 过度合并（`net_fm=-21.31M`）拉升 `+7.99 AMI / +15.04 ARI`，彻底排除记忆作弊。

---

## 5. §5 拟绘制 5 张高清矢量图详细规格（Planned Figures Spec）

| 图号与位置 | 图形主题 | 数据源路径（均已归档） | X 轴 / Y 轴 / 图例序列 | 视觉标注解读（Punchline） |
| :--- | :--- | :--- | :--- | :--- |
| **Fig. 1** (§3, 通栏跨页概念+机制图) | `FRAG-SED` 三步闭环架构与 $(a\cdot b)$ 碎片级杠杆原理图 | 算法逻辑自 [`algorithm.py`](../frag_sed/algorithm.py)；数字标注取自 `M_01` (`Q5_optimal` vs `Step0_2DSE`) | 左栏：Streaming Block $M_t \to$ Pluggable Step-0 $\to$ Optional/Hysteresis Step-1 $\to$ Utility `k=1` Step-2 + `2:8` Rollover + `CleanConstraintDSU`；右栏：`Post-Pair (1 pair/call)` vs `Fragment Union (a·b pairs/call)` 对比示意 | 突出 **“仅暴露 `4.08%`（无拆 `2.13%` / $5\text{k}$ `1.70%`）文本 + `a·b` 杠杆 (`M_01` `+20.75M` FS 消除)”** 与 **“随时预算中断不破坏 DSU 一致性”** |
| **Fig. 2** (§4.3, Pareto 前沿双子图) | **Token 预算 Pareto 前沿：`FRAG-SED` vs `Post-Pair + Cluster DSU` vs `Random` vs `Cosine`** | [p0_p1_audit.json](results/p0_p1_audit/p0_p1_audit.json)（`Q5_B5k/10k/20k/optimal`、`R2_sched_*`、`Q5_post_pair_*`、`R2_pair_dsu_*`、`E4_opt_*`、`P0_4b_post_pair_*`、`IB_cosine_best`、`Step0_2DSE`） | (a) `Qwen3-8B` 总 Token（或 USD `` `$0–$0.056` ``） vs `Pooled-27 HO` AMI & ARI（含 `95% Bootstrap CI` 阴影条）；(b) `Reranker E5` 同尺度对照 | 用阴影差直观展现 **同预算下 `Fragment > Rung 1 & Rung 2` (`+8.05..+24.88 AMI / +25.60..+39.20 ARI`)**、**`Utility > Random 5-Seed`**，以及仅用 `` `$0.013` `` 领先外部基线 |
| **Fig. 3** (§4.5, 双栏反极性对照图) | **三类裁决架构反极性校准曲线与 `wo_split` / `coarse_stress` 条件开关** | [calibration_optimal_summary.csv](results/ablation_qwen3_reranker_0p6b/calibration_optimal_summary.csv)、[calibration_laya_multilingual](results/calibration_laya_multilingual/)、[calibration_qwen3_8b](results/calibration_qwen3_8b/)、[p0_p1_audit.json](results/p0_p1_audit/p0_p1_audit.json) | (a) Threshold $\theta_m \in [0.01, 0.85]$ vs `Dev-10` AMI/ARI；(b) Clean `2D-SE` (`wo_split -45.6%`) vs `coarse_kmeans / noisy_2dse`（`full > wo_split`, `p_holm <= 0.0013`）条件对照 | 直观展现“不存在全局通用阈值”与 **`Step 1` 在粗糙/含噪起点上的不可替代安全保护作用** |
| **Fig. 4** (§4.4 & §4.6, 分组柱状+分布诊断图) | **可插拔底座挽救（`P0-2b`）与 Full-37 多语言嵌入各向异性解耦（`Tables 4B–4C`）** | [p0_p1_gpu_summary.json](results/p0_p1_gpu/p0_p1_gpu_summary.json), [r2_gpu_summary.json](results/r2_gpu/r2_gpu_summary.json) & [p0_p1_audit.json](results/p0_p1_audit/p0_p1_audit.json) | (a) `2d_se` / `spherical_kmeans` / `hdbscan` Before (`B=0`) vs After (`+FRAG-SED E5`) HO AMI/ARI；(b) `rand_pair_cos` Boxplot + Full-37 `bge-m3` (`Step-0 84.55`, `Cosine 90.40`, `Q5 90.69`, `E5 91.93`) & `me5-large` (`Cos 2.79 -> E5 89.06`) | 清晰对比 **`me5-large` 锥压缩 (`Cos 2.79` vs `89.06`)** 及 **Full-37 `bge-m3 × E5` 登顶 `91.93 / 86.60` (`HO-11 93.67`)** |
| **Fig. 5** (§4.7, 匿名化 × 严谨度诊断图) | **100% 表面脱敏下提示词严谨度对 Net FS/FM 消长的调控作用（`Event2018`）** | [p0_p1_audit.json](results/p0_p1_audit/p0_p1_audit.json)（`Step0_2DSE`、`Q5_anon_blind`、`Q5_anon_pseudonym`、`Q5_anon_pseudonym_balanced`、`Q5_anon_pseudonym_strict`、`Q5_optimal`） | 左 Y 轴：`Event2018 Full-16 / HO-11` AMI & ARI 柱状/折线；右 Y 轴：Net FS / Net FM 消长双条（`strict` `-0.15M` $\to$ `balanced` `-6.30M` $\to$ `inclusive` `-21.31M`） | 一图看清 **100% 匿名后调至 `balanced_subevent` 将 ARI 从 `50.02` 拉回 `65.06` (`+18.15` vs Step-0)** 的真实机制 |

---

## 6. §6 定性案例研究实证归档（已由 `qualitative_cases.json` 真实重放锁定）

> **目的**：在实验分析与 Error Analysis 中提供 3–4 条直观的定性文本案例（均来自仓库已归档区块轨迹，脱敏或保留匿名表面示例用于论文展示，严格不重打包数据集）：

1. **Case 1 — 假分裂雪崩缝合（`Event2012 M_01`, $K^*=41$）**：
   - *对比对象*：`Step0_2DSE`（`182` 簇, ARI `2.64`） vs `Q5_optimal`（`151` 簇, AMI **`83.15`**, ARI **`80.78`**, 净消假分裂 **`+20,753,064`**）。
   - *抽取动作*：从 [Q5_optimal_full37_event2012.json](results/calibration_qwen3_8b/Q5_optimal_full37_event2012.json) 与 Step-0 分区对齐最大事件的若干子碎片文本，展示无重合实体/话题标签却描述同一突发大事件的碎片（如不同视角报道或转发改写）如何被 `Q5` 的代表帖摘要识别并一键 DSU 合并。
2. **Case 2 — 余弦雪崩假合并 vs 语义边界守门（`Event2018 M_13`, $K^*=28$）**：
   - *对比对象*：`IB_cosine_best`（ARI 崩至 **`22.14`**, `net_fm=-4,585,336`） vs `Q5_optimal`（ARI **`76.35`**）。
   - *抽取动作*：读取 [internal_baselines](results/internal_baselines/) 中 `IB_cosine_nosplit_t0p70` 在 `M_13` 的合并轨迹，展示法语相似通用句式或高频背景词如何在固定余弦门槛 $\tau_{\cos}=0.70$ 下引发跨事件“桥接传递雪崩合并”，而 `Qwen3-8B` 与 `E5` 成功拒绝桥接。
3. **Case 3 — 长尾混合大事件过合并（`Event2018 M_09`, $K^*=31$, Honest Failure Analysis & `strict` Rescue, Table 9B）**：
   - *对比对象*：`Step0_2DSE`（`71.27 / 43.32`）、`Q5_optimal`（`70.25 / 41.34`, `net_fm=-1,696,203`）、`Q5_rubric_balanced_k1`（`72.99 / 46.48`, `net_fm=-797,574`）、`Q5_rubric_strict_k1`（**`76.22 / 61.60`**, `net_fm=-42,808`）、`K3_kev_hyst`（`79.07 / 72.96`）、`IB_oracle_upper`（`82.83 / 81.85`）。
   - *抽取动作*：定位 `Q5_optimal` 与 `Q5_rubric_strict_k1` 在 `M_09` 的合并差异记录，剖析 `inclusive_story` 如何将同周关联政经议题误判为同事件而产生过度合并，以及严格准则对 `net_fm` 的直接抑制作用。
4. **Case 4 — `max_keywords=0` 如何避免假负偏置（`E5` / `A8_wo_keywords`）**：
   - *对比对象*：`A1`（含关键词 `med=2, kw=3`） vs `A8_wo_keywords`（去关键词 `med=2, kw=0`, HO ARI `77.36 -> 80.86`, `-22.4%` tokens）。
   - *抽取动作*：对比 [ablation_summary.csv](results/ablation_qwen3_reranker_0p6b/ablation_summary.csv) 与单对评分缓存 `PairScoreCache`，选取一对属同一事件但 IDF 关键词集合完全互斥导致打分被显著拉低的样本对展示对比分数变化。

---

## 7. §7 Limitations, Reproducibility & Ethics Statement 草稿要点

1. **Limitations（局限性如实披露）**：
   - *DSU 贪心合并的在线不可逆性*：一旦通过确认合并执行 `Union`，后续轮次无法拆分已合并的超级簇；尽管滞回拆合门槛与严格准则可将绝大多数块压低，极端长尾关联故事仍可能发生局部过合并（如 `Event2018 M_09`）。引入局部可撤销/图重切分验证是直接的未来延伸方向。
   - *轻量 Step-0 多语言句向量瓶颈*：默认 `paraphrase-multilingual-MiniLM-L12-v2` 使得 `Event2018` 在 Step-0 即落后 `Event2012` ~9.6 点（`73.17` vs `82.77`）；`P1-2` 消融证实升级至 `BAAI/bge-m3` 可将法语 `HO-11` 抬升至 **`93.67 / 93.93 / 90.98`**。
   - *Track B 量化显存与单卡条件*：`kev-9b` 与 `clef-flash` 受免费版 16GB T4 限制以 4-bit NF4 并沿用 Laya 配方测试，尚未完成原生 BF16 与独立 Dev-10 校准。
   - *第三方云端推理权重版本漂移风险*：尽管本地全盘归档 `TokenLedger`（含 `canonical_request_hash` 与完整返回），第三方 API 长期服务版本更新可能带来微小差异，故建议以公开归档 JSON 与本地可复现开源 `Reranker` / `bge-m3` 为双重核验锚点。
2. **Reproducibility Statement（可复现性保障）**：
   - 完整发布单遍确定性 Step-0（含 `verify_step0_manifest` 置换不变哈希校验）、`TokenLedger` 与 `PairScoreCache` 结构、全套统计检验脚本 [`run_p0_statistical_audit.py`](../scripts/run_p0_statistical_audit.py)、[`PAPER_TABLES_CANONICAL.md`](PAPER_TABLES_CANONICAL.md) 及全部无泄漏 Dev-10 / GPU / API 归档 JSON/CSV。
3. **Ethics & Privacy Statement（伦理与隐私声明）**：
   - 严格遵守 `Event2012` / `Event2018` 学术发布许可：**仅开源预测聚类标签、统计摘要与公开推文 ID**，绝不重新分发含用户账号原文的语料库。
   - 结构化 `all_shown` 全 37 块审计（[`exposure_propagation_error_audit.json`](results/paper_diagnostics/exposure_propagation_error_audit.json)）确认外部模型全量仅接触 **`4.08%`** 的代表帖摘要（`Q5_wo_split` 仅 `2.13%`, `Q5_B5k` `1.70%`, `L5/K3/C3` `1.20%`），净改善 **`+45,479`** 未查询帖子（`+16.71 ΔMicro-B³`）；且 `Pseudonym` / `Blind` 模式配合 `balanced_subevent` 准则证明系统可在 **100.00% 遮蔽实体、标签、年份与 URL** 的强隐私合规约束下依然超越未脱敏无监督起点。

---

## 8. §8 Appendix 组织清单

| 附录节 | 核心内容与对应权威文档/数据源 |
| :--- | :--- |
| **Appendix A: Track B 4-Bit Transfer & Zero-Token Cross-Day Linking** | **Canonical Table 6**：完整汇报 `kev-9b`（`K2/K3`, HO `84.95/71.18`）与 `clef-flash`（`C2/C3`, HO `84.33/68.95`）迁移对照，以及零额外验证开销的 `M_06+` 跨天全局事件链接（`G-AMI / G-ARI`：`Event2018` `79.24 -> 84.78 / 68.83`；`Event2012` `86.29 -> 92.34 / 84.36`），并显式标注 `oracle_band` 为 `is_deployable=False` 理论上界。 |
| **Appendix B: Post-Hoc Full-37 Sensitivity Points & Full Hyperparameter Sweeps** | **Canonical Tables 7–9 + Sub-sweeps**：隔离汇报 `E3_nokw_t0p05_med3`（HO `88.08 / 83.13`, 140.8s 冷缓存 `` `$0.014` ``）、`E3_nokw_t0p05_k2`（`88.19 / 82.70`）、`Dev-10` 5-vs-3 指标对照（`Table 7B`）、11 点 Step-0 网格与预算非单调/单块失败诊断（`Table 9`），及全量 Sweep（`96` Reranker / `170` Laya / `16` 余弦）。 |
| **Appendix C: Step-0 Cache Parity, Statistical Sign-Test Details & Per-Block Breakdown** | [P0_P1_AUDIT_REPORT.md](P0_P1_AUDIT_REPORT.md) Pass-6 全量内容：37 块本地与 Colab 浮点一致性审计、全部 **`732` 行 Wilcoxon + Bootstrap 95% CI + Holm-Bonferroni (`p_holm`, Families `F1–F8`) / 效应量 (`r, dz`) 结果（覆盖 `155` 系统）**、Hard-Block（`54` 行）与全 37 块逐块 AMI/NMI/ARI 明细表。 |
| **Appendix D: Prompt Engineering, Anonymizer Regex Rules & Safety Invariants** | `strict` / `balanced_subevent` / `inclusive_story` / `asymmetric` 与法语/同义改写 Prompt 全文，[`anonymizer.py`](../frag_sed/anonymizer.py) 4 类敏感表面遮蔽规则，以及 P0/P1 & R2 Colab GPU 归档报告（[R2_GPU_REPORT.md](results/r2_gpu/R2_GPU_REPORT.md), [P0_P1_GPU_REPORT.md](results/p0_p1_gpu/P0_P1_GPU_REPORT.md)）。 |
