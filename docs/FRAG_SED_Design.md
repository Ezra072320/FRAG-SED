# FRAG-SED：面向预算受限流式社交事件检测的簇碎片级选择性验证方法

> **文档说明**：本文档定义 **`FRAG-SED`** 的核心方法规范、理论性质、面向成稿的严格实验设计与已归档验证结果。所有符号、接口、超参数与代码仓库严格对齐；评测主指标统一采用 **AMI / NMI / ARI**（百分制 %，按块宏平均），外部基线指标均直接引自原始同行评审论文（`arXiv:2312.11891` 与 `arXiv:2404.08263`）在相同流式分块切分下的已发表逐块数据，不作修改或重跑推断。

---

## 1. 题目、方法简称与核心贡献

- **英文题目**：**Fragment-Level Selective Verification for Budget-Constrained Streaming Social Event Detection**
- **中文题目**：**面向预算受限流式社交事件检测的簇碎片级选择性验证方法**
- **方法简称**：**`FRAG-SED`**（**Frag**ment-Level Selective Verification for **S**ocial **E**vent **D**etection）

本文工作严格聚焦于以下 **三项可实证检验的核心贡献（C1–C3）**：
1. **C1（碎片级选择性验证、效用优先调度与三层因果天梯实证）**：在无监督基础碎片之上，通过统一决策算子 $\mathcal{Q}_{\theta_m,\theta_s}$ 与基于尺寸杠杆的效用优先调度键 $U(a)$ 执行局部验证（受限模式下支持按 `split_ratio=0.20` 配比先拆分、后将剩余额度结转至合并的工程安全保护）。在**三层同预算因果对照天梯**（Rung 1 帖对图重构 `Post-Pair Graph`、Rung 2 帖对证据 + 簇级 DSU `Post-Pair + Cluster DSU [noCL/CL]`、Rung 3 原生碎片级 `FRAG-SED`）中，单借帖对判别驱动簇 DSU 因缺乏代表帖共识且受单对噪音放大，无互斥时甚至坍塌至 `47.62 AMI`（`Event2018` 仅 `4.33`）；开启硬互斥仍仅达 `64.18`（$B=20\text{k}$），而原生碎片级验证在 `Qwen3-8B` 与 `Qwen3-Reranker-0.6B` 上稳定超越两类帖对基线 **`+8.05..+24.88` HO AMI / `+25.60..+39.20` ARI**（全部 **`p_holm <= 1.46e-06`**）。在 $B=5\text{k}$ 紧预算下，`U(a)` 显著优于 5 种子随机调度（`88.57 / 85.11` vs `83.82±0.35 / 67.44±1.24`, `p_holm=8.54e-04` vs `seed=42`），正交拆解证实单用 `Cosine-Only`（`88.61/84.50`）或 `Size-Only`（`88.03/83.62`）亦具强韧性而组合键取得紧预算最优稳定性。注：实证亦表明 `2:8` 结余滚存仅属有界预算工程保护细节（`Q5` 下 `B=5k/10k` 关闭滚存与主配置同分 `p=1.0000`，`sr=0.0` 纯合并可达 `88.64/88.93`）。
2. **C2（跨裁决架构的反极性校准、摘要/位置偏置解剖与非对称机制的条件安全边界）**：首次系统揭示三类验证后端在同一框架下的相反校准极性——交叉编码器（`Qwen3-Reranker-0.6B`）需大幅下调阈值（`0.50 -> 0.05`）；System-1 多语言小模型（`laya-multilingual`）需上调阈值/余弦门控（`0.50 -> 0.70`）并配滞回拆分（$\theta_{\text{split}} < \theta_{\text{match}}$）；对话大模型（`Qwen3-8B`）受益于 `inclusive_story` 准则与聚焦批窗口 `k=1`（消除 `k=4` 下 `sim_asc`/`shuffle` 的 `-0.77..-1.02` AMI 列表位置偏置，将 HO ARI 从 `82.96` 提至 `85.86`）。对 **`max_keywords=0` 纯代表帖**作诚实归因：跨五类模型统一削减 `12.9%–43%` Token 且显著提升 Cross-Encoder（`A8` ARI `+3.50`）、System-1 与 `Dev-0` 默认精度；而在校准后的 `Q5 (k=1)` 上，`kw=0/2/5` 间 HO AMI/ARI 差异不具统计显著性（`89.08 / 89.43 / 89.28`, `p_holm=1.000`）。同时精确界定 **Step 1 拆分与硬互斥 `cannot-link` 的条件效用边界**：在默认假分裂主导的 `2D-SE` 底座上，Step 2 贡献全部核心增益（`Q5_wo_merge` 跌 `-8.23 AMI / -30.48 ARI, p_holm=1.22e-05`），`Q5_wo_split` 维持 `89.03 / 85.90` HO（`p=0.3608`）并省 `45.6%` Token（`$0.025`），`Q5 (k=1)` 上 `blocked_by_cl=0`；然而在**粗粒度/高污染 Step-0 压力测试（`coarse_kmeans` 与 `noisy_2dse`）**中，开启 Step-1 拆分带来统计显著的稳健净增益（`+1.41 AMI / +1.24 ARI`, `p_holm=1.63e-05 / 5.83e-04` 与 `+0.61 AMI, p_holm=0.0013`），且 `CleanConstraintDSU` 在 `Post-Pair + Cluster DSU`（Rung 2）上防止雪崩坍塌（`B=20k` `47.62 -> 64.18` HO AMI, `p_holm=1.62e-04`）。
3. **C3（零 $M_0$ 监督与未知 $K_t^*$ 下的低暴露稳健检测、结构/语义解耦及多源方差与抗记忆审计）**：无需 $M_0$ 事件训练与真实 $K_t^*$，在全 37 块仅暴露 **`4.08%`** 微平均（`4.82%` 宏平均；`Q5_wo_split` `2.13%`；`Q5_B5k` `1.70%`；`L5/K3/C3` `1.20%`）代表帖下，净改善 `+45,479` 未查询帖子；零开发调参的 **`Dev-0` 默认配置** `Q_default`（HO `84.68`）与 `A1`（`86.18`）已在 **AMI/NMI** 上显著超越 `HISEvent`（`82.56`, `NMI p_holm <= 0.0415`）与 `RPLM_SED^d`（`81.00`, `NMI p_holm <= 0.0415`; `A1` 更全胜 `RagSEDE` `p_holm <= 0.0328`），经严格防泄漏 `Dev-10` 校准的 `Q5_optimal` 跃升至 **`89.08 / 89.76 / 85.86`**（仅 `` `$0.046` ``），在 AMI、NMI 与 **ARI** 上全面统计显著领先 `RagSEDE`（`p_holm=3.02e-04`）、`HISEvent`（`p_holm <= 0.0020`）与 `RPLM_SED^d`（`p_holm <= 6.33e-04`）。进一步结合无模型强余弦基线 `IB_cosine_nosplit_t0p70`（`86.56 / 76.28`：`Q5_optimal` 原始配对显著 `+2.52 AMI / +9.58 ARI, p=0.0174 / 0.0151`, `p_holm=0.0522 / 0.0570`, NMI `p_holm=0.0452`, 大块 Micro ARI `84.12 vs 70.25`；`E5` 宏平均 `+0.95 AMI, p=0.5460` 非显著而 Micro ARI 显著占优 `77.87 vs 70.25`）、11 点 Step-0 网格（低 `k=10..15` 纯碎片优于高 Step-0 AMI 混杂 `k=25`：`89.26 vs 87.78`）、`BAAI/bge-m3` / 各向异性 `me5-large` 消融、**严格防泄漏 `Dev-10` 全 37 块 100% 匿名化**（Pseudonym 选 `balanced_subevent` 达 `84.87/75.28` HO, `p_holm <= 0.0055` vs Step-0；Blind 选 `strict` 达 `81.51/62.67` HO）及 **4 维方差分解**（重复 `std=0.000`、`temp=0.3` `std=0.012`、同义改写 `std=0.097`）确立完备可信边界。

---

## 2. 摘要与总体定位

流式社交事件检测（Streaming Social Event Detection, SED）要求在事件数 $K_t^*$ 持续演化且未知的社交媒体实时流中按时间块完成事件发现。现有基于图结构熵（如 `HISEvent`）与冻结句向量的无监督方法无需标注即可生成高纯度局部碎片，但面对同一宏观事件跨越子事件、多视角评论、多语种或异构话题标签时仍易出现系统性**过度切碎（False Splits）**；反之，若在聚类外围直接对单帖或帖对调用大语言模型（LLM）判别语义等价性，查询复杂度接近 $O(N_t^2)$ 且极易泄露原始文本。

`FRAG-SED` 提出底座无关、免微调的三步式闭环框架：在 **Step 0**（可插拔无监督基础分区，默认轻量级单遍二维结构熵 `2D-SE`）产出初始碎片 $\mathcal{C}^{(0)}$ 后，通过统一决策算子 $\mathcal{Q}_{\theta_m,\theta_s}(a, \{c_1, \dots, c_m\})$ 顺序执行 **Step 1（可选/滞回门控的嫌疑大碎片拆分验证）** 与 **Step 2（效用优先 $k$-way 合并验证）**，并原生支持 **单块总预算受限模式（$B_{\text{total}} \in \mathbb{Z}_{\ge 0}$）** 与 **无预算全量模式（$B_{\text{total}} = \text{None}$）**。

在 `Event2012`（英文 21 块）与 `Event2018`（法文 16 块）流式基准上，采用严格防泄漏的 **`Dev-10`（$M_1..M_5$）校准 $\to$ `Pooled-27 HO`（$M_6+$）留出评测** 协议（Track A 原生精度校准模型）：
- **`Qwen/Qwen3-8B`（`Q5_optimal_full37`, JSON API）** 在 `Pooled-27 HO` 达到 **AMI 89.08 / NMI 89.76 / ARI 85.86**（`Pooled-37 Full` **88.27 / 88.91 / 84.38**），在完全不依赖 $M_0$ 标注、不知道真实 $K_t^*$ 且全 37 块仅暴露 **`4.08%`**（Micro；Macro `4.82%`；`wo_split` `2.13%`）帖文本的条件下，超出 WWW '26 `RagSEDE`（`82.63 / 83.89 / 70.48`, `p_holm=3.02e-04`）、`HISEvent`（`82.56 / 83.44 / 64.52`, `p_holm=0.0013`）与 `RPLM_SED^d`（`81.00 / 82.44 / 74.44`, `p_holm=6.88e-06`）；极端紧预算 `Q5_opt_B5000`（`` `$0.013` ``）仅暴露 **`1.70%`** 仍保持 **`88.57 / 89.30 / 85.11`**（HO），而零拆分模式 `Q5_wo_split` 在节省 `45.6%` Token 下亦维持 **`89.03 / 89.67 / 85.90`**（HO）。
- **`Qwen/Qwen3-Reranker-0.6B`（`E5_optimal_combined`, Dev-10 防泄漏校准，单卡 T4 FP16）** 达到 `Pooled-27 HO` **87.51 / 88.33 / 79.97**（`Full-37` **86.52 / 87.29 / 79.76**），同样大幅高于外部强基线；在法语 `Event2018` 上将轻量 `MiniLM` 底座升级为 `BAAI/bge-m3`（Dev-5 校准 $\tau_{\text{knn}}^*=0.60$）后，`FRAG-SED × E5` 进一步跃升至 **`91.71 / 92.01 / 87.99` Full（HO-11 `93.67 / 93.93 / 90.98`）**。
- 此外，零开发校准默认基线 `Q_default`（HO `84.68 / 85.84 / 71.63`）与 `A1`（`86.18 / 87.22 / 77.36`）即显著超越 `HISEvent` 与 `RPLM_SED^d`；独立 **Track B（零样本继承 Laya 保守配方、T4 4-bit NF4 量化迁移研究）** 则在 （Track B，详见 §6.3 与 [PAPER_OUTLINE_DRAFT.md](PAPER_OUTLINE_DRAFT.md)） 中验证了 `kev-9b`（HO `84.95`）与 `clef-flash`（HO `84.33`）的跨模型迁移特性。

---

## 3. 设计动因

1. **碎片级验证的成对修正杠杆与批窗口 $k$ 的真实作用**：设 Step 0 产出两个属于同一事件但未合并的碎片 $C_a, C_c$，规模分别为 $a=|C_a|, b=|C_c|$。逐对帖子查询每次至多修复 $1$ 对关系，而碎片级单次肯定判别通过并查集 `Union(a, c)` 可一次性修复 **$a \cdot b$** 对假分裂关系。参数 $k$ 表示**每次原型在线刷新前的每锚点批处理邻居窗口上限**：对于独立前向打分的交叉编码器（`Reranker`），$k \in \{2, 4\}$ 可减少外层调度循环次数同时保持高精度；而对于多候选注意力易分散的对话式大模型（`Qwen3-8B`），聚焦批窗口 `k=1`（即逐对即时更新原型向量 $\mathbf{v}_r$ 并释放新邻域）能消除保守漏选并带来最大单步增益（Dev-10 综合分 `80.51 -> 83.71`）。
2. **非对称误差几何、条件关闭拆分与滞回门槛**：真实社交事件通常由突发报道、转评扩散、次生讨论与多语/多标签话题演进组成，因此 `2D-SE` 无监督基础分区呈现显著的“假分裂主导、少数大簇混杂（假合并）”非对称形态。一方面，在假分裂主导且Step 2已能稳定收敛的高语义后端下，合并阶段贡献绝大部分精度增益，条件关闭 Step 1（`enable_split=False`）即可节省 `41%–46%` 验证开销；另一方面，若保留拆分并共用过高匹配门槛（即 $p < \theta_m$ 即拆开），中等置信度的同事件子话题将被频繁过拆并写入互斥边。因此引入 **双门槛滞回拆分门控**（仅当规模 $|C| \ge m_{\text{split}}$、2-means 分离度 $\mathrm{sep} \ge \delta$ 且同一概率 $p < \theta_{\text{split}} \le \theta_{\text{match}}$ 时才拆开）以及受限预算下 **`2:8` 拆合软分配（未用完拆份额度全额结余流向合并）**。
3. **余弦邻域剪枝 $\tau_{\text{lo}}$ 与真实余额驱动精确终止**：全对候选验证随碎片数呈 $O(K_1^2)$ 增长。合并阶段保留原型余弦门限 $s_{ac} \ge \tau_{\text{lo}}$ 裁剪绝大部分无关组合，受限模式下直接按模型真实返回消耗（`prompt_tokens + completion_tokens`）实时扣减余额并按最大期望成对收益 $U(a)$ 排序，确保任何预算截面均可随时返回无约束冲突的一致簇划分。

---

## 4. 问题形式化定义

### 4.1 流式时间块与冻结表示

按时间先后到达的社交消息流记为 $\{M_0, M_1, \dots, M_T\}$（依领域惯例，$M_0$ 汇集首段 7 天消息窗口，仅用于兼容对比有监督流式模型的冷启动基准；`FRAG-SED` 本身不在 $M_0$ 上训练任何事件分类或图表示参数）。对于任意待聚类时间块 $M_t$（含 $N_t = |M_t|$ 条帖子），每条帖子 $i \in M_t$ 携带原始文本 $x_i$、时间戳 $\mathrm{ts}_i$、轻量属性（命名实体 $E_i$、话题标签 $H_i$、用户 $u_i$/提及 $U_i$、词元 $L_i$）与冻结多语言/单语编码器提取的单位 $L_2$ 归一化句向量 $\mathbf{e}_i \in \mathbb{S}^{d-1}$。在真实事件数 $K_t^*$ 未知且无块内标注的约束下，算法目标是在给定单块验证预算 $B_{\text{total}}$ 内输出预测簇划分 $\hat{\mathbf{y}}_t \in \{0, \dots, K_f-1\}^{N_t}$ 与隐私/暴露追踪掩码 `all_shown` $\in \{0,1\}^{N_t}$。

### 4.2 双预算模式与结余滚存机制

框架接收块级总预算 $B_{\text{total}} \in \mathbb{Z}_{\ge 0} \cup \{\text{None}\}$ 与拆分占比 $\rho_{\text{split}} \in [0, 1]$（默认 `0.20`）：
- **受限预算模式（$B_{\text{total}} \in \mathbb{Z}_{\ge 0}$）**：
  - 当 $B_{\text{total}} = 0$ 时跳过 Step 1 与 Step 2，直接返回 Step 0 基础分区（`0` 验证开销）；
  - 当 $B_{\text{total}} > 0$ 时初始化块总余额 $R_{\text{total}} \leftarrow B_{\text{total}}$、拆分阶段上限 $R_{\text{split}} \leftarrow \mathrm{round}(\rho_{\text{split}} B_{\text{total}})$。Step 1 仅在 $R_{\text{split}} > 0 \land R_{\text{total}} > 0$ 时依次推进并在每次查询后从 $R_{\text{split}}$ 与 $R_{\text{total}}$ 扣除真实账本开销 $c_{\text{billed}} = \text{pt} + \text{ct}$；Step 1 结束（或禁用/耗尽拆分额度）后，**Step 2 继承全部剩余总余额** $R_{\text{merge}} \leftarrow \max(0, R_{\text{total}})$（可通过 `rollover_unused_split=False` 关闭对照；R2 实证在 `Q5 B=5k/10k` 下该开关仅作为受限预算工程保障，对精度影响为 `0.00`）。
- **无预算全量模式（$B_{\text{total}} = \text{None}$）**：
  - 置 $R_{\text{split}} = R_{\text{merge}} = R_{\text{total}} = \text{None}$，在结构门控 $(\text{enable\_split}, m_{\text{split}}, \delta, \tau_{\text{lo}})$ 约束下无截断遍历全部满足条件的嫌疑拆分对与合并包，用于测定“结构剪枝后的收敛全量精度”。

---

## 5. `FRAG-SED` 核心方法设计

### 5.1 总体架构流程

```mermaid
flowchart TD
    IN["流式时间块 M_t + 单位嵌入 E_t + 预算 B_total (默认 2:8 滚存; None 为全量)"]
    S0["Step 0: 可插拔无监督基础分区 (默认轻量级 2D-SE)\n也可插拔 spherical_kmeans / hdbscan -> 初始碎片 C^(0)"]
    ZB{"B_total == 0 ?"}
    S1["Step 1: 可选 / 滞回门控嫌疑碎片拆分验证\n若 enable_split 且 |C| >= m_split: 球面 2-means (R, P), sep >= delta\n调用 Q(R, {P}; theta_split): 未选中则拆分为 R, P 并注入硬 cannot_link"]
    DSU["Step 2 初始化: 构建 CleanConstraintDSU\n载入硬 cannot_link, 精确增量维护 v_r = sum e_i 与原型矩阵 S\n继承剩余总预算 R_merge = max(0, R_total) (或 None)"]
    S2{"R_merge > 0 (或 None) 且存在 s_ac >= tau_lo 的合法邻居?"}
    SEL["效用优先选取锚点组合 (a*, B_k(a*))\n取前 k 个满足 s_ac >= tau_lo 且非互斥/非已询/非失败的邻居\n调用 Q(a*, B_k(a*); theta_match) -> 未选中记入 N_CL, 选中按序 DSU 合并"]
    S3["Step 3: 连续重编号输出簇划分 y_hat_t 与展示掩码 all_shown"]

    IN --> S0
    S0 --> ZB
    ZB -->|"是 (0 Token)"| S3
    ZB -->|"否"| S1
    S1 --> DSU
    DSU --> S2
    S2 -->|"是"| SEL
    SEL --> S2
    S2 -->|"预算耗尽或无合法候选"| S3
```

### 5.2 Step 0：可插拔无监督基础分区（Base-Partition Agnostic）

`FRAG-SED` 对初始碎片生成器保持解耦（代码接口见 [`frag_sed/base_partitioners.py`](../frag_sed/base_partitioners.py) 的 `build_base_partition(method=...)`），原生支持三类免真实 $K_t^*$ 基础分区器：
1. **默认轻量级单遍 `2D-SE`（[`frag_sed/graph.py`](../frag_sed/graph.py), [`frag_sed/structural_entropy.py`](../frag_sed/structural_entropy.py)）**：构图 $\mathbf{A} = \mathbf{A}_{\text{sem}} + \alpha \mathbf{A}_{\text{attr}}$（默认 $\alpha = 0.50$），其中语义图 $\mathbf{A}_{\text{sem}}$ 为每条帖子选取余弦 $\ge 0.50$ 的前 $k_{\text{knn}}=15$ 近邻，属性图 $\mathbf{A}_{\text{attr}}$ 基于实体/标签/用户分桶频率对数阻尼与时间滑窗加权共现；随后经单遍凝聚与局部节点微调最小化二维结构熵 $H^2(G;\mathcal{P})$。相比文献 `HISEvent` 采用的多层级全局稳定点重算方案（`distiluse` 多语言嵌入，在 `Event2018` 上直接取得 `80.81` AMI），本文 Step 0 有意选择**单遍轻量 `2D-SE` + `MiniLM` 嵌入**（`Event2018` Step 0 为 `73.17` AMI）以保持较低预处理延迟，从而把跨视角碎片归并交由 Step 1–2 选择性验证完成。
2. **可插拔对照基座**：同时提供过分割先验 **`spherical_kmeans`**（固定启发式 $K_{\text{init}} = \mathrm{round}(2.5\sqrt{N_t})$，无需已知 $K_t^*$）与 **`hdbscan`**（基于单位球面欧氏距离运行，并将全部 `-1` 离散噪声点打散为互异单点簇以防错误聚合），用于验证 `FRAG-SED` 框架对不同前置聚类器的普适提升能力。
3. **跨环境确定性哈希校验**：通过 [`frag_sed/partition_cache.py`](../frag_sed/partition_cache.py) 提供的 `canonical_partition_hash` 与 `verify_step0_manifest` 计算簇编号置换不变指纹，快速隔离本机与 Colab 不同 BLAS 浮点微差引起的 $\pm 1$ 初始簇抖动（例如本地重算仅在 `Event2012 M_05` 与 `Event2018 M_01` 出现 $\pm 1$ 簇微调，其余 35 块完全一致）。

### 5.3 纯代表帖摘要与统一滞回选择算子 $\mathcal{Q}_{\theta_m, \theta_s}$

任意活跃碎片 $C$ 在合并过程中通过累加精确成员向量和 $\mathbf{v}_C = \sum_{i \in C} \mathbf{e}_i$ 即时刷新单位原型 $\boldsymbol{\mu}_C = \mathbf{v}_C / \|\mathbf{v}_C\|_2$（复杂度 $O(d)$，无须反复重算全量均值），其紧致摘要 [`ClusterSummary`](../frag_sed/summary.py) 表示为：
$$\mathrm{Summ}(C) = \Bigl(\lvert C \rvert,\ \mathrm{medoids}_{[:M]}(C),\ \mathrm{kw}_{[:W]}(C)\Bigr)$$
- **代表帖 $\mathrm{medoids}_{[:M]}$**：按成员与原型 $\boldsymbol{\mu}_C$ 余弦相似度降序去重选取至多 $M = \text{max\_medoids}$ 条代表帖（截断至 140 字符）。
- **默认去关键词（`max_keywords = 0`, Medoids-Only）**：对照实验表明，即便经过簇级 IDF 过滤，每个碎片仍常保留若干独有话题标签或边角实体词，`keywords: ...` 列表会增加 `12.9%–43%` 输入长度并在 Cross-Encoder（`E5`/`A8`）、System-1 与 `Dev-0` 默认配置中触发“关键词不重合即非同一事件”的假负向偏置（在校准后 `Q5 k=1` 上 `kw=0/2/5` 精度统计等价，均位于 `89.08..89.43` HO AMI、`p_holm=1.000`）。因此将 **Medoids-Only（`max_keywords = 0` 且 `clean_empty_keywords = True`）** 确立为兼顾精度泛化与 Token 经济的统一默认表示（保留 `max_keywords > 0` 作为消融选项）。

统一算子 $\mathcal{Q}_{\theta_m, \theta_s}(a, \{c_1, \dots, c_m\}) \to S \subseteq \{1, \dots, m\}$ 通过相同接口封装三类验证后端，并统一暴露双阈值滞回字段 $(\theta_{\text{match}}, \theta_{\text{split}})$：
1. **JSON 生成式大模型后端（[`frag_sed/llm_client.py`](../frag_sed/llm_client.py)）**：单次向 OpenAI 兼容接口打包 $m \le k$ 个候选并解析严格 JSON `{"matches": [<int>, ...]}`；遇到格式或超界异常时隔离计入 `parse_errors` 与 `failed_pairs` 而不引入虚假互斥约束。`make_llm_prompt_builder` 原生支持 4 种事件粒度准则（`strict` / `balanced_subevent` / `inclusive_story` / `asymmetric`）、英/法语对照指令钩子（`prompt_lang="en"|"fr"`）及逐查询抗记忆脱敏钩子（`anon_mode="pseudonym"|"blind"`，联动 [`frag_sed/anonymizer.py`](../frag_sed/anonymizer.py)）。
2. **交叉编码概率重排后端（[`frag_sed/reranker.py`](../frag_sed/reranker.py)）**：`Qwen3RerankerClient` 将每个 $(a, c_j)$ 构造为官方 `<Instruct>/<Query>/<Document>` 文本对执行单次前向 prefill 抽取 `yes/no` 归一化 logit 概率 $p(a, c_j)$，支持 **拆合双阈值滞回**（Step 1 使用 `split_threshold`，Step 2 使用 `match_threshold`）、`completion_tokens = 0`、零解析错误与阈值无关缓存 `PairScoreCache`。
3. **非自回归 System-1 概率决策后端家族（[`frag_sed/laya_client.py`](../frag_sed/laya_client.py), [`frag_sed/kev_client.py`](../frag_sed/kev_client.py), [`frag_sed/clef_client.py`](../frag_sed/clef_client.py)）**：统一封装 `laya-multilingual`（322M mmBERT）、`jaredpalmer/kev-9b`（`Qwen3.5-9B-Base` + LoRA + `PointerHead`, 官方温度 `T=2.1936`）与 `Cloudflare/clef-flash`（`Qwen3.5-9B` + `JointSchemaHead`），共同支持 3 档序数相关性（`score`）、三选一吸纳同主题桶（`choice3`）与二元原语、`clean` 状态剥离、`split_threshold < match_threshold` 滞回与精度隔离 `PairScoreCache`。

### 5.4 Step 1：可选与滞回门控的嫌疑大碎片拆分验证

针对碎片过大的潜在混杂簇，Step 1 作为**可门控/可滞回调制模块**（`enable_split ∈ {True, False}`，且概率后端支持独立 $\theta_{\text{split}} \le \theta_{\text{match}}$）运行：
1. 对 $\mathcal{C}^{(0)}$ 中满足 $\lvert C \rvert \ge m_{\text{split}}$ 的每个候选碎片运行确定性最远点初始化（最小原型余弦节点对为双种子，并列取最小原始下标）的球面 2-means（至多 15 轮），得到规模有序的二分 $(R, P)$ 满足 $\lvert P \rvert \le \lvert R \rvert$。
2. 计算语义分离度：
   $$\mathrm{sep}(R, P) = \frac{1}{\lvert P \rvert}\sum_{i \in P} \mathbf{e}_i^\top \boldsymbol{\mu}_P - \boldsymbol{\mu}_R^\top \boldsymbol{\mu}_P$$
   仅保留 $\mathrm{sep}(R, P) \ge \delta$ 的嫌疑候选并按期望收益优先键 $\mathrm{sep}(R, P) \cdot \ln(1 + \lvert P \rvert)$ 降序排队。
3. 当允许拆分（`enable_split=True` 且 $R_{\text{split}}, R_{\text{total}} > 0$ 或无预算）时，调用滞回阈值下的算子 $\mathcal{Q}_{\theta_m, \theta_s}(R, \{P\})$：若调用有效且判别为非同一事件（即 $1 \notin S$，对于概率后端等价于 $p(R, P) < \theta_{\text{split}}$），则执行拆分并将无序互斥对 $(R, P)$ 注入初始硬互斥集合 $\mathcal{D}_{\text{CL}}$；否则保留原碎片。

> **为什么需要滞回 $\theta_{\text{split}} < \theta_{\text{match}}$、条件 `enable_split` 开关与 `cannot-link` 的真实作用边界？** 在统一单阈值（$\theta_{\text{split}} = \theta_{\text{match}} = 0.70$）下，将较高概率阈值兼用作拆开判据会导致得分落在 $[0.35, 0.70)$ 灰色地带的合法大簇子话题遭到错误拆分（例如 `Clef-Flash C2` 拆分接受率高达 `379/447 = 84.8%`），随后被 `cannot_link` 永久阻断复合；降低拆分门限 $\theta_{\text{split}} = 0.35$（`C3` / `L5_hyst`）将接受率压至 `42.7%` 并解除过度阻断。同时，实证消融精确刻画了两者在不同初始几何下的条件效用：（1）在假分裂主导的默认 `2D-SE` 底座上，关闭 Step 1（`wo_split`）在 `Q5`（HO `89.03` vs `89.08`, `-45.6%` tok）、`E5`（`87.66` vs `87.51`）、`L4`（`83.38` vs `83.29`）与 `K1`（`84.98` vs `84.95`）上逼近或持平完整模式；**但在粗粒度/高污染底座（`coarse_kmeans` 与 `noisy_2dse`，Table 8）下，`enable_split=True` 成为统计显著的关键机制（`coarse_kmeans Q5`: `+1.41 AMI / +1.24 ARI`, `p_holm=1.63e-05`；`noisy_2dse Q5`: `+0.61 AMI, p_holm=0.0013`）**。（2）类似地，`CleanConstraintDSU` 中的硬 `cannot-link` 是保护传递一致性的安全不变量——它在高精度 `Q5` (`k=1`) 下零触发退化（`blocked_by_cl=0`），而在 **`Post-Pair + Cluster DSU` 噪音合并底座（Table 3）** 上通过拦截 `858–10,679` 次跨簇违约合并防止坍塌（`B=20k` `47.62 -> 64.18` HO AMI, `p_holm=1.62e-04`），在 `E5` 上则以 `-2.10` ARI 刚性换取传递互斥。

### 5.5 Step 2：余弦剪枝与效用优先 $k$-way 合并验证

1. 初始化 [`CleanConstraintDSU`](../frag_sed/algorithm.py)（基于 $\mathcal{C}^{(1)}$ 与 $\mathcal{D}_{\text{CL}}$），在线维护活跃根集合 $\mathcal{A}$、精确向量和 $\mathbf{v}_r$、原型余弦相似度矩阵 $\mathbf{S}$、对称硬互斥邻接集 $\mathcal{N}_{\text{CL}}(r)$ 及已查询邻接集 $\mathcal{N}_{\text{Q}}(r)$。并查集 `Union(r_a, r_c)` 在合并时继承并自动校验双方的 `cannot-link` 闭包，杜绝任何间接传递违约合并。
2. 每轮在 $R_{\text{merge}} > 0$（或无预算）条件下，从多帖活跃碎片 $a \in \mathcal{A}$（$\lvert C_a \rvert \ge 2$，避免离散单帖污染锚点排序）中筛选合法候选邻居：
   $$\mathcal{E}(a) = \Bigl\{c \in \mathcal{A} \setminus \{a\} : s_{ac} \ge \tau_{\text{lo}},\ c \notin \mathcal{N}_{\text{CL}}(a),\ c \notin \mathcal{N}_{\text{Q}}(a),\ \{a, c\} \notin \text{failed\_pairs}\Bigr\}$$
   对每个锚点取余弦最高的至多 $k$ 个合法邻居构成候选包 $\mathcal{B}_k(a)$，按期望成对修正收益键选取全局最优锚点组合 $(a^*, \mathcal{B}_k(a^*))$：
   $$U(a) = \left(\sum_{c \in \mathcal{B}_k(a)} \max(0, s_{ac}) \cdot \ln\bigl(1 + \min(\lvert C_a \rvert, \lvert C_c \rvert)\bigr),\ \sum_{c \in \mathcal{B}_k(a)} s_{ac}\right)$$
3. 执行 $\mathcal{Q}_{\theta_m,\theta_s}(a^*, \mathcal{B}_k(a^*))$ 并立即扣减真实计费 Token；未匹配邻居加入双向互斥集 $\mathcal{N}_{\text{CL}}$（防止后续循环重复查询与传递合并），匹配邻居按 $s_{a^*c}$ 降序逐一执行无冲突合并并在线刷新摘要、原型矩阵行/列与暴露掩码 `all_shown`，直至无合法候选或 $R_{\text{merge}} \le 0$。

### 5.6 统一默认配置与防泄漏 Dev-10 自动校准规则

为消除针对不同后端手工反复试参带来的方法复杂度与调参泄漏风险，`FRAG-SED` 将配置体系收束为 **"一组通用结构默认值 + 一套自动防泄漏 Dev-10 校准协议"**：
- **通用结构默认先验（零后端相关调参）**：`m_split = 8, delta = 0.12, tau_lo = 0.50, split_ratio = 0.20, max_keywords = 0`。其中 `tau_lo = 0.50` 与 `max_keywords = 0` 直接来自结构与信息论先验，`split_ratio = 0.20` 在 `Reranker` 与 `Qwen3-8B` 受限前沿中稳定占优。
- **防泄漏自动校准规则（Strictly `Dev-10 = M_01..M_05`, 目标 `(AMI + NMI + ARI)/3`）**：当接入新的裁决后端 $\mathcal{M}$ 时，仅允许在留出集严格隔离的前导 10 个开发块（`Event2012 M_01..M_05` + `Event2018 M_01..M_05`）上，依据统一目标函数：
  $$\mathcal{J}_{\text{Dev}}(\theta) = \frac{1}{10} \sum_{b \in \text{Dev-10}} \frac{\mathrm{AMI}_b + \mathrm{NMI}_b + \mathrm{ARI}_b}{3}$$
  自动完成阈值/决策原语（如 `inclusive_story` vs `score`）与打包粒度（`k ∈ {1,2,4}`）的一轮筛选（通用校准器实现见 [`frag_sed/baselines.py`](../frag_sed/baselines.py) 的 `calibrate_prob_thresholds_on_dev` 及脚本参数 `--dev-objective ami_nmi_ari`），之后参数冻结并在其余 **`Pooled-27 HO`（$M_6+$）** 上完成单次盲测汇报。

> **历史探索轮目标说明**：项目早期运行完的 96 组 Reranker、170 组 Laya 及 28 组 Qwen3-8B 探索脚本曾采用 5 指标开发集均分 `(ARI + NMI + AMI + Micro-B3 + Macro-B3)/5`（现作为 `--dev-objective legacy_5metric` 保留以便完整重放既有归档）；自本修订版起，默认选优准则统一锁定为与论文主评测指标严格一致的 `(AMI + NMI + ARI)/3`（`dev_objective="ami_nmi_ari"`）。

### 5.7 理论性质、成对修正杠杆与复杂度分析

1. **成对修正杠杆与边效率上界**：在无冲突并查集合并过程中，若当前事件真实簇内存在 $r \ge 2$ 个未合并碎片，规模为 $s_1, \dots, s_r$，则单次成功将 $C_i$（$|C_i|=a$）与 $C_j$（$|C_j|=b$）合并且不引入外部错连时，块内精确消去的假分裂帖子对（False Splits）数严格等于 $\Delta \mathrm{FS} = a \cdot b$。对比单帖级查询（至多 $1$ 对/次）或 Step 0 构图边级查询（通常跨越密集重叠边且无簇级聚拢），碎片级优先选大簇邻居 $\ln(1 + \min(a,b))$ 使每次成功调用具备超线性成对误差修复杠杆，这在代码审计指标 `net_false_split_reduction` 中表现为：**单块仅消耗约 30–60 次调用即可修复数百万至两千余万对假分裂**（例如 `Q5_optimal_full37` 在两库共消除 $3.58 \times 10^7$ 对假分裂，全 37 块仅展示 `4.08%` 微平均代表帖）。
2. **Hard Cannot-Link 一致性与有限终止性保证**：
   - *单调互斥一致性*：每次查询未匹配对 $\{u, v\}$（Step 1 分裂对及 Step 2 否定边）均实时记入全局不可合并闭合图 `CleanConstraintDSU`；后续任意候选项 $(x, y)$ 仅当两簇连通分量内部不存在任何跨越 $\mathcal{N}_{\text{CL}}$ 的节点对时才允许合并，从而从构造上保证任意已拒绝跨事件对绝不通过多跳传递合并复合，且该不变量随验证步数单调增强。
   - *有限预算终止与最坏查询上界*：对任意含 $K_0 = |\mathcal{C}^{(0)}|$ 个碎片的区块，Step 1 至多发起 $\lvert\{C \in \mathcal{C}^{(0)} : |C| \ge m_{\text{split}}\}\rvert \le \lfloor N_t / m_{\text{split}} \rfloor$ 次拆分，使总碎片段数 $K_1 \le 2 K_0$；Step 2 中每个无序活跃根对 $\{a, c\}$ 经由 $\mathcal{N}_{\text{Q}}$、$\mathcal{N}_{\text{CL}}$ 与 DSU 合并严格至多被成功查询一次（$O(K_1^2)$ 最坏上界，且受 $s_{ac} \ge \tau_{\text{lo}}$ 强稀疏剪枝实际仅线性于 $K_1$，实测全 37 块总计仅约 $0.3\text{k}$–$2.0\text{k}$ 次调用）。受限模式下每次真实扣除 $c_{\text{billed}} \ge 1$ 后 $R_{\text{total}}$ 严格单调递减，必然在有限步内停机并返回合法划分。
3. **路由器自身渐近时间与空间复杂度**：设 Step 1 后活跃碎片数为 $K_1$、有效合并操作数为 $M_{\text{ops}} < K_1$、验证循环总轮数为 $R$、句向量维度为 $d$。初始化全部原型与矩阵 $\mathbf{S} = \mathbf{M}\mathbf{M}^\top \in \mathbb{R}^{K_1 \times K_1}$ 耗时 $O(N_t d + K_1^2 d)$；每次执行合并时仅按两簇精确向量和 $\mathbf{v}_{r} \leftarrow \mathbf{v}_a + \mathbf{v}_c$ 更新 1 行/1 列余弦值，单次合并维护耗时 $O(K_1 d)$，全程路由器本身额外计算开销为 **$O(N_t d + K_1^2 d + R \cdot K_1 + M_{\text{ops}} K_1 d)$**、空间开销为 **$O(K_1^2)$**（由于块内典型 $K_1 \approx 30$–$180$，CPU 调度总耗时通常 $< 0.2$ 秒/块，远小于神经网络前向或 API RTT）。

### 5.8 形式化伪代码（Algorithm 1）

```text
Algorithm 1: FRAG-SED (Budgeted & Unbounded Fragment-Level Selective Verification)
--------------------------------------------------------------------------------
Input : Block M_t (N_t posts), L2-normalized embeddings E_t,
        base partitioner method (default "2d_se"),
        total_budget B_total in Z_{>=0} U {None}, split_ratio rho (0.20),
        pack size k (default 4, calibrated per family), tau_lo (0.50),
        enable_split in {True, False}, m_split (8), delta (0.12),
        summary shape (max_medoids, max_keywords=0),
        decision operator Q_{theta_m, theta_s}
Output: Contiguous partition labels y_hat_t, prompt exposure mask all_shown

 1: all_shown <- [False] * N_t;  D_CL <- empty set
 2: C^(0) <- BuildBasePartition(method, M_t, E_t)              // Step 0
 3: if B_total == 0 then return ContiguousRelabel(C^(0)), all_shown
 4: R_total <- B_total;  R_split <- None if B_total is None else round(B_total * rho)
 5: // --- Step 1: Optional / Hysteresis-Gated Split Verification ---
 6: C^(1) <- copy of C^(0)
 7: if enable_split then
 8:     Q_split <- []
 9:     for each fragment C in C^(0) with |C| >= max(2, m_split) do
10:         (R, P) <- DeterministicSpherical2Means(E_t[C])        // |P| <= |R|
11:         if |P| > 0 and |R| > 0 then
12:             sep <- intra(P) - dot(mu_R, mu_P)
13:             if sep >= delta then append (sep * ln(1 + |P|), cid(C), R, P) to Q_split
14:     sort Q_split by (-score, cid)
15:     for each (_, cid, R, P) in Q_split do
16:         if R_split is not None and (R_split <= 0 or R_total <= 0) then break
17:         (S, billed, valid) <- Q(Summ(R), [Summ(P)], mode="frag_split", thr=theta_s)
18:         MarkDisplayedMedoids(all_shown, R, {P})
19:         if R_split is not None then R_split <- R_split - billed; R_total <- R_total - billed
20:         if valid and (1 not in S) then replace C with R, P in C^(1); add (R, P) to D_CL
21: // --- Step 2: Utility-Guided k-Way Merge Verification (Unused Split Budget Rolls Over) ---
22: Init CleanConstraintDSU & active roots A over C^(1) with D_CL;  failed_pairs <- {}
23: R_merge <- None if R_total is None else max(0, R_total)
24: while R_merge is None or R_merge > 0 do
25:     select (best_a, best_pack) maximizing U(a) over a in A (|C_a| >= 2) and top-k E(a; tau_lo)
26:     if best_a is None then break
27:     (S, billed, valid) <- Q(Summ(best_a), [Summ(c) for c in best_pack], mode="frag_merge", thr=theta_m)
28:     MarkDisplayedMedoids(all_shown, best_a, best_pack)
29:     if R_merge is not None then R_merge <- R_merge - billed; R_total <- R_total - billed
30:     if not valid then add {{best_a, c} : c in best_pack} to failed_pairs
31:     else update N_Q, N_CL, DSU.Union & incrementally refresh v_r / S_mat
32:     if R_merge is not None and R_merge <= 0 then break
33: // --- Step 3: Output Contiguous Partition ---
34: return ContiguousRelabel([Find(frag_of(i)) for i in 1..N_t]), all_shown
```

### 5.9 通用默认值与 Dev-10 后端自适应校准表

| 参数类别 | 参数名 | 通用先验默认（不调参） | Track A：`Qwen/Qwen3-8B` (API, Dev-10 校准) | Track A：`Qwen3-Reranker-0.6B` (FP16, Dev-10 校准 `E5`) | Track A：`laya-multilingual` (322M, Dev-10 校准 `L5`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 预算配比 | `total_budget` / `split_ratio` | `None` / `0.20` | `None`（受限 `5k..20k, sr=0.10/0.20`） | `None`（受限 `5k..20k, sr=0.20`） | `None`（受限 `5k, sr=0.20`） |
| 碎片摘要 | `max_medoids` / `max_keywords` | `2` / `0`（纯代表帖） | `2` / **`0`** | `2` / **`0`**（敏感性 `med=3`） | **`1`** / **`0`**（适配 256 head） |
| 合并控制 | `tau_lo` / `k` | `0.50` / `4` | `0.50` / **`1`**（逐对消除保守漏选） | `0.50` / `4`（低耗可选 `k=2`） | **`0.70`** / **`2`** |
| 拆分门控 | `enable_split` / `m_split` / `delta` | `True` / `8` / `0.12` | `True` / `8` / `0.12` | `True` / `8` / `0.12` | `True` / **`32`** / **`0.18`** |
| 裁决与滞回 | `prompt_style` 或 $(\theta_m, \theta_s)$ | `strict` / `(0.50, None)` | **`inclusive_story`** / JSON | $\theta_m = \mathbf{0.05}$, $\theta_s = \text{None}$ | **`score/clean`**, $\theta_m=\mathbf{0.70}$, $\theta_s=\mathbf{0.35}$ |

> **Track B 零样本迁移研究说明**：`jaredpalmer/kev-9b` 与 `Cloudflare/clef-flash`（均在 Colab T4 上受显存阈值约束以 4-bit `nf4_bf16` 量化运行）在未进行独立 Dev-10 校准的前提下直接继承上表最右侧 `laya-multilingual` 配方（`score/event/clean, med=1, kw=0, thr=0.70, tau_lo=0.70, k=2`，`Unified: ms=32, d=0.18` 与 `Hysteresis: st=0.35`），构成单独的**跨精度配方迁移对照轨（Track B）**。

---

## 6. 论文面向实验设计与已归档验证结果（Paper-Ready Experimental Setup）

### 6.1 数据集切分对齐、防泄漏划分与基础嵌入说明

- **标准流式基准（与 `HISEvent` & `RPLM-SED` 严格逐块对齐）**：
  - **`Event2012`（英文 Twitter）**：初始窗口 `M_0`（前 7 天，20,254 帖 / 155 事件，仅作外部分基准的冷启动历史块，**本方法不使用其标签**）+ 增量评测流 **`M_01..M_21`**（共 **21 块**）。其中 `M_01..M_20` 帖子数与事件数与 `HISEvent` Table 6 完全一致；`M_21` 在当前 `SocialED` `.npy` 切分中含 **`2,411`** 帖 / `33` 事件（较 `HISEvent` 论文 Table 6 的 `2,410` 帖多出 `1` 条，其余 36 块零差异）。
  - **`Event2018`（法文 Twitter）**：`M_0`（14,328 帖 / 79 事件，本方法不用其标签）+ 增量评测流 **`M_01..M_16`**（共 **16 块**），逐块帖子数与事件数与 `HISEvent` Table 7 及 `RPLM-SED` **100% 完全一致**。
- **零泄漏开发/留出划分（Dev-10 vs Primary Held-Out Pooled-27）**：
  - **`Dev-10` 开发集（仅 10 块）**：固定为两库最初 5 个流式块 `Event2012 M_01..M_05` + `Event2018 M_01..M_05`，仅用于超参数、Prompt 与阈值校准选优；
  - **`Pooled-27 HO` 主留出测试集（27 块，主排名依据）**：`Event2012 M_06..M_21`（16 块）+ `Event2018 M_06..M_16`（11 块）宏平均，全程对超参选择完全隔离；
  - **`Pooled-37 Full`（37 块）**：汇报全部 `21 + 16 = 37` 块均值以与已发表全流基准（如 `HISEvent`、`RPLM-SED` 汇报的全块均值）直接对齐。
- **冻结句向量与 Step 0 保守起点**：默认使用轻量 `all-MiniLM-L6-v2`（`Event2012`）与 `paraphrase-multilingual-MiniLM-L12-v2`（`Event2018`）。在法语 `Event2018` 上，本文单遍 Step 0 `2D-SE` 起点为 `73.17` AMI（低于 `HISEvent` 论文多层级 + `distiluse` 图结构的 `80.81`），令后续 `FRAG-SED` 的验证净增益处于**严格保守基线之上**。

### 6.2 与已发表外部 SED 基线的文献直引对比

下表直接引用同行评审论文 **Cao et al. (AAAI 2024, `arXiv:2312.11891`)** 与 **RPLM-SED (`arXiv:2404.08263`)** 在完全相同 `Event2012 (M_1..M_21)` 与 `Event2018 (M_1..M_16)` 增量流切分下的已发表逐块平均指标（精确算自原文表格逐块均值，所有数值为百分制 `%`；`*` 表示推理时给定了真实事件数 $K_t^*$）：

| 方法与文献来源 | 训练/监督依赖 | 需已知 $K_t^*$? | `Event2012` Full (AMI/NMI/ARI) | `Event2018` Full (AMI/NMI/ARI) | `Pooled-27 HO` (AMI/NMI/ARI) | `Pooled-37 Full` (AMI/NMI/ARI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `EventX` (`arXiv:2312.11891`) | 无监督 | 否 | 17.33 / 60.24 / 9.33 | 16.38 / 44.94 / 6.31 | 17.33 / 55.37 / 7.67 | 16.92 / 53.62 / 8.03 |
| `PP-GCN` (`arXiv:2404.08263`) | $M_0$ 监督微调 | 是 | 44.19 / 47.71 / 34.71 | 53.56 / 55.12 / 33.94 | 48.70 / 51.74 / 34.96 | 48.24 / 50.92 / 34.38 |
| `BERT*` (`arXiv:2312.11891`) | 预训练编码 + $K$-means | 是 | 61.00 / 64.52 / 29.86 | 47.06 / 48.69 / 22.31 | 55.52 / 58.48 / 26.26 | 54.97 / 57.68 / 26.59 |
| `KPGNN*` (`arXiv:2312.11891`) | $M_0$ 监督图网络 | 是 | 67.10 / 69.76 / 44.76 | 55.94 / 56.69 / 20.56 | 63.11 / 65.30 / 35.70 | 62.27 / 64.11 / 34.30 |
| `QSGNN*` (`arXiv:2312.11891`) | $M_0$ 监督图网络 | 是 | 68.52 / 71.05 / 45.05 | 57.50 / 59.12 / 21.75 | 64.30 / 66.63 / 36.26 | 63.76 / 65.89 / 34.97 |
| `FinEvent^k` (`arXiv:2404.08263`) | $M_0$ 强化学习图 + $K$-means | 是 | 70.19 / 72.33 / 40.76 | 58.81 / 59.56 / 39.19 | 66.11 / 68.11 / 40.04 | 65.27 / 66.81 / 40.08 |
| `FinEvent^d` (`arXiv:2404.08263`) | $M_0$ 强化学习图 + DBSCAN | 否 | 77.67 / 78.76 / 64.52 | 63.25 / 67.94 / 50.31 | 70.22 / 73.56 / 56.81 | 71.43 / 74.08 / 58.38 |
| `SBERT*` (`arXiv:2312.11891`) | 预训练句向量 + $K$-means | 是 | 77.29 / 79.24 / 44.62 | 67.69 / 68.69 / 35.12 | 74.48 / 76.19 / 40.93 | 73.14 / 74.68 / 40.51 |
| `RPLM_SED^k` (`arXiv:2404.08263`) | $M_0$ pairwise LM + $K$-means | 是 | 79.57 / 81.29 / 53.52 | 72.94 / 73.88 / 60.44 | 77.15 / 78.63 / 54.67 | 76.70 / 78.08 / 56.51 |
| `HISEvent` (`arXiv:2312.11891`) | 无监督多层级 2D-SE | 否 | 81.67 / 82.67 / 62.90 | 80.81 / 81.50 / 62.25 | 82.56 / 83.44 / 64.52 | 81.30 / 82.16 / 62.62 |
| `RPLM_SED^d` (`arXiv:2404.08263`) | $M_0$ pairwise LM + DBSCAN | 否 | 86.33 / 87.86 / 82.19 | 75.38 / 75.94 / 67.31 | 81.00 / 82.44 / 74.44 | 81.59 / 82.70 / 75.76 |
| `FRAG-SED` Step 0 Only (`2D-SE`, $B=0$) | 零 $M_0$ 监督 / 零开发集 | 否 | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 78.62 / 79.96 / 53.08 |
| `FRAG-SED × Qwen3-8B` (`Dev-0 Default`) | **零 $M_0$ 监督 / 零开发集** | 否 | 86.36 / 87.63 / 72.49 | 78.38 / 79.29 / 66.67 | 84.68 / 85.84 / 71.63 | 82.91 / 84.02 / 69.97 |
| `FRAG-SED × Qwen3-Reranker-0.6B` (`A1 Dev-0`) | **零 $M_0$ 监督 / 零开发集** | 否 | 87.49 / 88.64 / 76.35 | 79.33 / 80.18 / 69.86 | 86.18 / 87.22 / 77.36 | 83.96 / 84.98 / 73.54 |
| `FRAG-SED × Qwen3-Reranker-0.6B` (`E5`, T4 FP16) | 零 $M_0$ 监督 + Dev-10 校准 | 否 | 90.41 / 91.24 / 83.79 | 81.42 / 82.11 / 74.48 | 87.51 / 88.33 / 79.97 | 86.52 / 87.29 / 79.76 |
| `FRAG-SED × Qwen3-8B` (`Q5`, $B=5,000$) | 零 $M_0$ 监督 + Dev-10 校准 | 否 | 89.79 / 90.60 / 83.59 | 82.00 / 82.65 / 77.98 | 88.57 / 89.30 / 85.11 | 86.42 / 87.16 / 81.17 |
| **`FRAG-SED × Qwen3-8B` (`Q5_optimal_full37`)** | **零 $M_0$ 监督 + Dev-10 校准** | **否** | **91.96 / 92.69 / 88.60** | **83.42 / 83.96 / 78.84** | **89.08 / 89.76 / 85.86** | **88.27 / 88.91 / 84.38** |

> **文献对照注**：(1) 同一基准模型在 `HISEvent` 与 `RPLM-SED` 两篇论文中的重跑实现存在轻微差异（如 `RPLM-SED` 报告 `QSGNN` EN ARI `41.86` / FR ARI `34.56`，`KPGNN` FR ARI `35.56`，`EventX` FR ARI `1.44`），上表严格以各自首次发表主来源表标注并附上确切 arXiv 编号；(2) 所有 `FRAG-SED` 行均在**完全不使用 $M_0$ 事件监督、不知真实 $K_t^*$** 条件下跑于**轻量化 `MiniLM` Step-0** 之上，未经开发块调参的 `Dev-0` 默认配置（`Q_default` / `A1`）已在 `Pooled-27 HO` **AMI/NMI** 上统计显著领先 `HISEvent`（`p_holm=0.0420 / 0.0082`, 注意 `Q_default` AMI 95% CI 为 `[-0.13, +4.13]`）与 `RPLM_SED^d`（`p_holm=0.0420 / 0.0076`, ARI 经 `Dev-10` 校准后由非显著超越为 `85.86` `p_holm=4.43e-04`）；所有论文冻结主表（Tables 1–9）严格源自 [PAPER_TABLES_CANONICAL.md](PAPER_TABLES_CANONICAL.md) 单精度计算。

### 6.3 双轨公平对比与事后敏感点严格剥离

为保证评测学术规范，避免混排不同开发策略、硬件精度或不同分词器词表造成的偏差，已完成结果严格划分为 **Track A（主表：Dev-10 防泄漏选优 + 原生精度）**、**Track B（副表：零样本配方迁移 + T4 4-bit 量化）** 与 **事后 Full-37 敏感性点（附录）**：

1. **Track A：Dev-10 严格防泄漏选优（原生精度，按主指标 `Pooled-27 HO` 排序）**：

| 裁决模型与防泄漏配置 | 精度 / Tokenizer | `Event2012` Full | `Event2018` Full | **`Pooled-27 HO` (主)** | `Pooled-37 Full` | Calls (Sp/Mg) | 模型内 Tokens | 实测耗时 / 缓存说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-8B` (`Q5_optimal_full37`, $B=\infty$)** | API (BF16/FP8) / Qwen3 | **91.96 / 92.69 / 88.60** | **83.42 / 83.96 / 78.84** | **89.08 / 89.76 / 85.86** | **88.27 / 88.91 / 84.38** | 2,041 (881/1,160) | 628,306 | `529.7s`（含 1,474 实时 API） |
| `Qwen/Qwen3-8B` (`Q5_opt_B20000_sr10`) | API / Qwen3 | 91.90 / 92.60 / 88.39 | 83.13 / 83.66 / 78.41 | 89.05 / 89.71 / 85.83 | 88.11 / 88.74 / 84.07 | 1,320 (277/1,043) | 414,593 | 缓存/API 混合重放 |
| `Qwen/Qwen3-8B` (`Q5_opt_B10000`) | API / Qwen3 | 91.38 / 92.11 / 87.60 | 82.72 / 83.30 / 77.95 | 88.96 / 89.65 / 85.71 | 87.63 / 88.30 / 83.43 | 1,026 (277/749) | 313,303 | 缓存/API 混合重放 |
| `Qwen/Qwen3-8B` (`Q5_opt_B5000`) | API / Qwen3 | 89.79 / 90.60 / 83.59 | 82.00 / 82.65 / 77.98 | 88.57 / 89.30 / 85.11 | 86.42 / 87.16 / 81.17 | 609 (144/465) | 182,871 | 缓存/API 混合重放 |
| **`Qwen/Qwen3-Reranker-0.6B` (`E5_optimal_combined`)** | T4 FP16 / Qwen3 | 90.41 / 91.24 / 83.79 | 81.42 / 82.11 / 74.48 | 87.51 / 88.33 / 79.97 | 86.52 / 87.29 / 79.76 | 1,437 (880/557) | 671,756 | 单卡本地 T4 推理 |
| `Qwen/Qwen3-Reranker-0.6B` (`E4_opt_B20000`) | T4 FP16 / Qwen3 | 90.31 / 91.15 / 83.51 | 81.23 / 81.94 / 74.27 | 87.47 / 88.28 / 79.88 | 86.38 / 87.15 / 79.51 | 1,021 (589/432) | 501,387 | 依托 `PairScoreCache` 重放 |
| `Qwen/Qwen3-Reranker-0.6B` (`E4_opt_B5000`) | T4 FP16 / Qwen3 | 89.32 / 90.28 / 81.12 | 80.38 / 81.19 / 73.06 | 87.22 / 88.04 / 79.47 | 85.45 / 86.26 / 77.63 | 345 (160/185) | 190,627 | 依托 `PairScoreCache` 重放 |
| `Qwen/Qwen3-Reranker-0.6B` 默认 (`A1`) | T4 FP16 / Qwen3 | 87.49 / 88.64 / 76.35 | 79.33 / 80.18 / 69.86 | 86.18 / 87.22 / 77.36 | 83.96 / 84.98 / 73.54 | 1,673 (880/793) | 1,018,829 | `165.4s`（T4 冷缓存全跑） |
| `Qwen/Qwen3-8B` 默认 (`strict`, JSON API) | API / Qwen3 | 86.36 / 87.63 / 72.49 | 78.38 / 79.29 / 66.67 | 84.68 / 85.84 / 71.63 | 82.91 / 84.02 / 69.97 | 1,714 (881/833) | 731,895 | `2,544.5s`（无缓存 API 实测） |
| `laya-multilingual` 滞回 (`L5_optimal_hysteresis`) | T4 FP32 / mmBERT | 85.89 / 87.12 / 69.28 | 75.12 / 76.10 / 53.79 | 83.29 / 84.45 / 64.64 | 81.23 / 82.35 / 62.58 | 785 (447/338) | 139,598 | 依托 `PairScoreCache` 重放 |
| `laya-multilingual` 统一 (`L5_optimal_unified`) | T4 FP32 / mmBERT | 85.55 / 86.86 / 69.02 | 75.12 / 76.14 / 53.96 | 83.04 / 84.27 / 64.41 | 81.04 / 82.22 / 62.51 | 788 (447/341) | 139,514 | Stage 0–3 累计 `2,303.1s` |
| Step 0 Only (`2D-SE`, $B=0$) | CPU | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 78.62 / 79.96 / 53.08 | 0 (0/0) | 0 | CPU 图熵求解 |

2. **Track B：零样本配方迁移对照（直接继承 Laya `score/clean` 配方 + T4 4-bit NF4 `nf4_bf16` 量化，未独立 Dev-10 调优，不与 Track A 作等精度排序）**：

| 迁移模型与配置 | 量化 / Tokenizer | `Event2012` Full | `Event2018` Full | `Pooled-27 HO` | `Pooled-37 Full` | Calls (Sp/Mg) | 模型内 Tokens | 冷缓存实测 Wall(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `jaredpalmer/kev-9b` (`K3_laya_opt_hysteresis`) | T4 4-bit / Qwen3.5 | 86.96 / 88.08 / 71.73 | 77.93 / 78.78 / 65.03 | 84.95 / 85.99 / 71.18 | 83.06 / 84.06 / 68.83 | 740 (447/293) | 106,422 | 缓存重放 `79.4s`（`K2` `910.1s`） |
| `jaredpalmer/kev-9b` (`K2_laya_opt_unified`) | T4 4-bit / Qwen3.5 | 86.67 / 87.84 / 71.27 | 78.04 / 78.92 / 65.99 | 84.71 / 85.79 / 70.82 | 82.94 / 83.98 / 68.99 | 737 (447/290) | 105,563 | 增量冷/热混合 `910.1s` |
| `Cloudflare/clef-flash` (`C3_laya_opt_hysteresis`) | T4 4-bit / Qwen3.5 | 86.86 / 87.99 / 71.65 | 75.89 / 76.85 / 57.57 | 84.33 / 85.42 / 68.95 | 82.12 / 83.17 / 65.56 | 779 (447/332) | 246,924 | 缓存重放 `146.5s`（`C2` `1,590.5s`） |
| `Cloudflare/clef-flash` (`C2_laya_opt_unified`) | T4 4-bit / Qwen3.5 | 86.49 / 87.69 / 71.44 | 75.74 / 76.74 / 57.57 | 84.03 / 85.18 / 68.77 | 81.84 / 82.95 / 65.44 | 779 (447/332) | 245,912 | 增量冷/热混合 `1,590.5s` |

3. **事后 Full-37 敏感性与纯合并扩展点（Sensitivity Points Only — 非 Dev-10 主选配置）**：

| 敏感性配置 ID | 说明与超参差异（相对同系列防泄漏模型） | `Event2012` Full | `Event2018` Full | `Pooled-27 HO` | `Pooled-37 Full` | Tokens | 定位说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-Reranker` (`E3_nokw_t0p05_med3`) | Full-37 扫描发现：`med=3` 替代 Dev-10 `med=2` | 90.89 / 91.71 / 86.78 | 81.74 / 82.43 / 75.42 | 88.08 / 88.87 / 83.13 | 86.94 / 87.69 / 81.87 | 832,907 (`140.8s` 冷缓存) | 事后敏感性最优（非 Dev-10 选中） |
| `Qwen3-Reranker` (`E3_nokw_t0p05_k2`) | Full-37 扫描发现：`k=2` 替代 `k=4` | 90.14 / 90.97 / 83.46 | 82.38 / 83.02 / 77.54 | 88.19 / 88.97 / 82.70 | 86.79 / 87.53 / 80.90 | 665,724 | 法语高分 / 低耗敏感性点 |
| `Kev-9B` (`K1_laya_opt_wo_split`) | `enable_split=False`（纯合并） | 87.00 / 88.08 / 71.74 | 77.92 / 78.73 / 65.10 | 84.98 / 85.99 / 71.24 | 83.07 / 84.04 / 68.87 | 56,919 (`499.0s` 冷缓存) | 继承 Laya `L4` 的纯合并敏感对照 |
| `Clef-Flash` (`C1_laya_opt_wo_split`) | `enable_split=False`（纯合并） | 86.85 / 87.95 / 71.61 | 75.81 / 76.72 / 57.41 | 84.32 / 85.37 / 68.92 | 82.08 / 83.09 / 65.47 | 142,666 (`1,090.1s` 冷缓存) | 继承 Laya `L4` 的纯合并敏感对照 |
| `Laya` (`L4_opt_wo_split`) | Full-37 事后确认去除 Step 1 | 86.01 / 87.20 / 69.48 | 75.27 / 76.20 / 54.35 | 83.38 / 84.50 / 64.80 | 81.36 / 82.44 / 62.94 | 79,831 | 同家族全量纯合并上限参考 |

> **跨分词器 Token 不可比性与延迟统计原则**：`Qwen3`（BPE）、`mmBERT`（WordPiece）与 `Qwen3.5`（BPE）及不同模型包装模板（如 `Clef` 附带 Schema 系统壳、Laya 截断至 `256` token）使用截然不同的词表与计费结构，**严禁跨架构直接按原始 Token 绝对数作横向排序**（单后端内部同词表预算缩放如 `-43.3%` 则严格可比）。跨后端横向经济性比较应统一以 [`summarize_backend_cost`](../frag_sed/metrics.py) 产出的 **API 实际 USD / GPU-Hours、冷缓存端到端耗时、以及单次推理 `p50 / p95` 延迟**为准，绝不将命中 `PairScoreCache` 的重放耗时混为真实运行延迟。

### 6.4 内部机制验证基线、R2 审稿硬化套件与 Pass-5 统计显著性审计

完整的内部机制消融、非神经基线、三阶因果消融阶梯、粗初始化压力测试、Step-0 网格敏感性、多源方差拆解、防泄漏 Dev-10 匿名化校准、Holm-Bonferroni 多重校正统计审计（`492 sig rows`, `114 systems`, `54 hard-block rows`）与 R2 审稿硬化表已沉淀至 [P0_P1_AUDIT_REPORT.md](P0_P1_AUDIT_REPORT.md) 与唯一权威冻结总表 [PAPER_TABLES_CANONICAL.md](PAPER_TABLES_CANONICAL.md)（`Tables 1–9`，底层归档见 [internal_baselines_summary.csv](results/internal_baselines/internal_baselines_summary.csv)、[p0_p1_qwen3_8b_summary.json](results/p0_p1_qwen3_8b/p0_p1_qwen3_8b_summary.json)、[r2_paper_hardening_summary.json](results/r2_paper_hardening/r2_paper_hardening_summary.json)、[p0_p1_gpu_summary.json](results/p0_p1_gpu/p0_p1_gpu_summary.json) 与 [p0_p1_audit.json](results/p0_p1_audit/p0_p1_audit.json)）：

1. **已验证核心机制对照、R2 机制消融与 `Q5`/`E5` Full-37 敏感性**：
   - **R2 审稿硬化套件全量完结（`158` 份本地 API/CPU 运行 + `96` 份 Colab GPU 运行）**：由 [run_r2_paper_hardening.py](../scripts/run_r2_paper_hardening.py) 完成 `pair_dsu`、`sched`、`anon_leakfree`、`variance`、`sens`、`coarse_stress`、10 点 `step0_sens` 与导出 `BAAI/bge-m3` 上 `Q5` 全量运行（累计 `71,050` 次实调与 `47,135` 次缓存命中，`0` HTTP `401/403` 错误），并与 Colab GPU 96 份产出（[`R2_GPU_REPORT.md`](results/r2_gpu/R2_GPU_REPORT.md)）一起冻结至 Pass-6 审计（`732` 行检验 / `155` 系统 / `F1–F8`）。
   - **三阶因果消融阶梯（为什么碎片级验证有效：`Table 3`, `F3_PostPair_CausalLadder`）**：在匹配预算 $B \in \{20\text{k}, 10\text{k}, 5\text{k}\}$ 下分离“单帖对约束粒度”与“碎片代表性粒度”——`Qwen3-8B` 上 Rung 1（`PostPair Graph Re-solve`, `79.62 / 80.20 / 80.52` HO AMI）受制于单边对全图微扰极弱；Rung 2a（`Cluster-level Pair DSU noCL`）因传递假合并崩盘至 `47.62/34.86`（$B=20\text{k}$ 法语 `4.33/0.73`）；Rung 2b 注入硬互斥（`CL`, `blk_cl = 10,679 / 8,442 / 858`）虽大幅拉升（`+16.55 AMI`, `p_holm=2.97e-04` at `20k`），仍仅达 `64.18/46.63`、`64.73/47.17`、`75.10/55.43`；Rung 3 碎片级 `FRAG-SED` 较最强 Rung 2b 再暴涨 **`+24.88 / +24.24 / +13.47 AMI`**（`p_holm <= 3.34e-06`）。Colab `R2_GPU_PairDSU_E5` 完整复现相同三阶规律：`E5` Rung 2a (`noCL`) 法语崩至 `9.71`，Rung 2b (`+CL`, `blk_cl <= 15,327`) 达 `68.63–74.53`（`+18.28 AMI`, `p_holm=2.48e-04`），`E5_reranker` 领先 Rung 2b `+12.98..+18.88 AMI`（`p_holm <= 2.13e-05`）且领先 Rung 1 (`P0-4b`) `+7.13..+8.01 AMI`（`p_holm <= 6.90e-07`）。
   - **跨验证器部件消融、条件拆分价值与关键词交互（`Table 2 & Table 8`）**：在高质量默认 `2D-SE` 起点上，`Q5_wo_split`（HO `89.03 / 89.67 / 85.90`, `341,661` tok, `-45.6%`, `` `$0.025` ``）与完整 `Q5_optimal`（`89.08 / 89.76 / 85.86`）在 HO-27 无统计显著差异（`p=0.3608`）；`Q5_wo_cannot_link` 因 `k=1` 下 `blocked_by_cl=0` 与主模型重合；而关闭合并 `Q5_wo_merge` 暴跌至 `80.85 / 82.30 / 55.38`（`-8.23 AMI`, `p_holm=1.22e-05`）。**`Table 8` (`F5_CoarseStress_Safety`) 精确界定 Step 1 的条件安全边界**：严重混叠 `coarse_kmeans` 上 `Q5`（`+1.41 AMI, p_holm=3.67e-05`）、`E5`（`+0.82 AMI, p_holm=0.0445`）与 `A1`（`+0.61 AMI`）均显著受益；中度噪声 `noisy_2dse` 下生成式 `Q5` 仍获显著提升（`+0.61 AMI / +0.94 ARI`, `p_holm=0.0029`），而 `E5` 低阈值（`0.05`）拆分过于宽松致与 `wo_split` 打平（`+0.08 / -0.69`, `p_holm=0.9803`）。此外，`kw=0/2/5` 在 `Q5` 上打平（`p_holm=1.000`）故默认 `kw=0` 省 `13%–16%` 词元。
   - **正交效用调度与预算滚存实证（`Table 2 & Table 7`）**：在 $B=5\text{k}$ / $10\text{k}$ 下，`utility`、`cosine` 与 `size_only` 总体打平，均显著压倒 5 种子 `Random` 基线（$B=5\text{k}$ `83.82±0.35 / 67.44±1.24`, `p_holm=8.54e-04`）。同时 `no_rollover` 与默认 `B=5k/10k` 等价（`p=1.000`）。
   - **双后端 Step-0 11 点敏感性网格与困难块失败分解（`Table 9`）**：Step-0 kNN 网格横跨 `74.54` 到 `83.16`（`8.62` AMI 跨度），`Q5` 均稳健收拢至 `87.72–89.26` HO AMI，而 `E5` 更收窄于 **`87.35–88.17` AMI（`0.82` 极差）**。`Event2018 M_09`（`Table 9B`）上 `Q5_rubric_strict_k1` 将 `net_fm` 从 `-1.70M` 压回 `-42,808`（`76.22/61.60`）；未校准 `A1` 呈非单调峰值（`B=20k 86.49`），校准 `E5` 单调递增至 `87.51`。
2. **结构框架增益 vs. 语义验证增益的显式解耦与统计显著性（`Dev-0`, `Dev-10` 5-vs-3 指标与 `Holm-Bonferroni`）**：
   - **零模型余弦基线解耦**：`IB_cosine_nosplit_t0p70`（`IB_cosine_best`）在 `Pooled-27 HO` 达 **`86.56 / 87.37 / 76.28`**（Micro `83.75 / 84.57 / 70.25`），证明过分割+DSU 带来显著结构基线；`Q5_optimal` 在 HO-27 上提供 **`+2.52 AMI`（`p=0.0174`, `p_holm=0.0522`, `r=+0.518`）、`+2.39 NMI`（`p_holm=0.0452`）与 `+9.58 ARI`（`p=0.0151`, `p_holm=0.0570`）** 及 **`+13.87` Micro ARI**（`84.12` vs `70.25`），并在高分辨 `bge-m3`（HO-11 `93.67` vs `90.81`, `p_holm=0.0049`）及各向异性 `me5-large`（神经验证 `89.06` vs 余弦崩溃 `2.79` Full AMI）上确立不可替代的语义净收益；`E5` 与 `IB_cosine_best` 宏平均 `AMI/ARI` 无显著差异（`+0.95 AMI`, `p_holm=0.5460`, `13/0/14`），但在 Micro HO ARI 上优势达 `+7.62`（`77.87` vs `70.25`）。
   - **Holm-Bonferroni 与零校准 `Dev-0` 细粒度声明**：`Q5_optimal` 经族内 `p_holm` 校正后全面显著击败 `Step0_2DSE`（`+8.32 AMI / +30.50 ARI`, `p_holm=5.41e-06 / 2.29e-06`）、`HISEvent`（`+6.52 AMI / +21.34 ARI`, `p_holm=0.0013 / 3.27e-04`）与 `RPLM_SED^d`（`+8.08 AMI / +11.41 ARI`, `p_holm=5.41e-06 / 4.43e-04`）。未经过任何开发集调参的 **`Q_default`（`84.68 / 85.84 / 71.63`）** 与 **`A1_reranker_def`（`86.18 / 87.22 / 77.36`）** 在 **AMI 与 NMI** 上均显著超越 `HISEvent`（`p_holm=0.0420/0.0311` 与 `0.0082/0.0044`）与 `RPLM_SED^d`（`p_holm=0.0420/0.0311` 与 `0.0076/0.0044`），而在 **ARI** 上未校准 `Q_default`/`A1` 相对 `RPLM_SED^d`（`74.44`）未达显著或略低（`-2.82`, `p=0.9529`；`+2.91`, `p=0.2687`），说明 `R2` 框架零校准即稳赢信息论轮廓恢复，而达到实体级高 ARI 仍受益于 `Dev-10` 提示/阈值校准。统一 `Dev-10` 三指标（`AMI+NMI+ARI`）vs 五指标比较见 `Table 7B`（`Qwen3-8B` 与 `R2 Anon` 选中配方完全一致）。
   - **多源方差拆解（`Table 5D`, `HO-27`）与防泄漏匿名化 `Dev-10` 选择（`Table 5C`）**：`temp=0.0` 独立重跑标准差 **`0.000`**；3 条改写提示模板仅 **`±0.097 AMI / ±0.529 ARI`**（`89.06±0.097 / 85.50±0.529`）；`temp=0.3` 3 种子 **`89.07±0.012 / 85.86±0.023`**；`B=5k/10k` 随机调度 5 种子方差最大（`±0.348/±1.237` 与 `±0.248/±0.923`）。在 **100.00%** 四类敏感表面屏蔽下，严格的 `Dev-10` 校准为 `pseudonym` 选中 `balanced_subevent`（HO **`84.87 / 85.79 / 75.28`**, 超 Step-0 `+4.11 AMI / +19.93 ARI`, `p_holm=0.0055 / 1.02e-04`），为 `blind` 选中 `strict`（HO `81.51 / 82.97 / 62.67`, `+7.31 ARI`, `p_holm=0.0013`；事后 `blind_balanced` 可达 `82.34 / 71.45`）。
3. **Colab GPU 扩展套件（P0/P1 & R2 GPU 全量入库并完成 [R2_GPU_REPORT.md](results/r2_gpu/R2_GPU_REPORT.md) / [P0_P1_GPU_REPORT.md](results/p0_p1_gpu/P0_P1_GPU_REPORT.md)）**：
   - **P0/P1 GPU（T4 FP16 全量入库）**：`P0-2b` 可插拔 `spherical_kmeans`（`61.94/17.22 -> 85.24/79.34`）与 `hdbscan`（`45.23/37.33 -> 79.48/74.34`）均获 `27/27` 挽救；`P0-4b` 同预算 `E5` 帖对基线仅 `79.50–80.37` HO AMI（`51.28–54.37` ARI），落后 `E5_reranker` `+7.13..+8.01 AMI / +25.60..+28.69 ARI`（`p_holm <= 6.90e-07`）；`P1-2` `BAAI/bge-m3` 将 `Event2018` HO-11 拉至 **`93.67 / 93.93 / 90.98`**（`+10.91 AMI`, `p_holm=0.0049`）。
   - **R2 GPU 硬化套件（`r2_gpu_status: present`, `96` 份 GPU 产出 + Full-37 `bge-m3 × Q5` 同步合入）**：已通过 [FRAG_SED_R2_GPU_Hardening_Colab.ipynb](../notebooks/FRAG_SED_R2_GPU_Hardening_Colab.ipynb) 实测完成并解包合入 `docs/results/r2_gpu/`——(1) `E5` Rung 2a/2b Cluster-DSU 完整复现了 `Q5` 的崩盘与 `+CL` 拦截（`P27 HO`: `noCL 50.35–72.51` vs `+CL 68.63–74.53`, `E5_reranker +12.98..+18.88 AMI`, `p_holm <= 2.13e-05`）；(2) `E5` 11 点 Step-0 网格收敛于 `87.35–88.17`（仅 `0.82` 极差）；(3) 跨 `E5`/`A1` 粗粒度测试显示 `coarse_kmeans` 上 `+0.82 AMI`（`p_holm=0.0445`），而 `noisy_2dse` 持平（`-0.08/-0.69` NS）；(4) **Full-37 `BAAI/bge-m3` (`Table 4C`, `F8_BGEM3_Full37`)** 上 `bge-m3 × E5`（Dev-5 $\tau_{\text{knn}}^*=0.60$, T4 `` `$0.014` ``）取得全仓最高分 **`91.93 / 92.51 / 86.60`**（Micro `91.42 / 85.18`, `P37 90.68 / 85.11`, `p_holm=0.0297` vs `Cosine-Best`），而未针对密集法语重校准的 `MiniLM`-调优 `Q5` 止步于 `90.69 / 91.24 / 84.78`（因法语 `-5.23M` FM 过合并）。

### 6.5 扩展研究：零 Token 跨天流式链接（`M_06+`，Appendix Study）

在 `M_01..M_05` 初始化滑动记忆窗后，对留出流式块 `M_06+` 执行零额外 LLM/重排开销的跨天簇原型链接（`frag_sed/cross_day.py`）。拼接跨天全局预测划分与真实时间全局事件标签后，计算全局 **`G-AMI`**、**`G-ARI`** 与预测跨天总事件数 **`Pred Events`**。已验证部署级策略（`is_deployable = True`）代表结果如下：
- **`Event2018`（`proto_attr_only`, $\tau_{\text{proto}}=0.85$）**：Step 0 起点 `G-AMI 79.24 / G-ARI 46.90`，经 **`Clef-Flash C3`** 提升至 `82.05 / 59.93`、**`Kev-9B K1`** 达 `83.31 / 67.03`、**`Reranker E5`** 达 `83.89 / 65.73`（`A1`: `83.92 / 69.91`）、**`Qwen3-8B Q5`** 达到 **`84.78 / 68.83`**（223 事件）。
- **`Event2012`（`proto_only`, $\tau_{\text{proto}}=0.90$）**：Step 0 起点 `86.29 / 39.43`（`proto_attr_only@0.85` 为 `86.15 / 39.17`），经 **`Clef-Flash C1 / C3`** 提升至 `88.85 / 51.19` 与 `88.79 / 51.21`、**`Kev-9B K1`** 达 `89.05 / 50.84`、**`Reranker E5`** (`proto_attr_only`) 达 `91.33 / 74.32`、**`Qwen3-8B Q5`** 达 **`92.34 / 84.36`**（889 事件；同配 `no_link` `G-ARI` 为 `87.03`）。
- **上界标记澄清**：代码与报告中出现的 `oracle_band` 模式在链接时查验历史真实簇多数标签，已显式标注 **`is_deployable = False, upper_bound_oracle = True`**，仅作为理论参照上界，不用于任何可部署声明。

---

## 7. 仓库实现与复现入口索引

| 模块 / 脚本 | 核心职责与对应设计章节 |
| :--- | :--- |
| [`frag_sed/algorithm.py`](../frag_sed/algorithm.py), [`frag_sed/summary.py`](../frag_sed/summary.py) | Step 1–3 核心逻辑、`CleanConstraintDSU`、全消融开关与可配置代表帖摘要（§4, §5.3–§5.8） |
| [`frag_sed/base_partitioners.py`](../frag_sed/base_partitioners.py), [`frag_sed/graph.py`](../frag_sed/graph.py), [`frag_sed/structural_entropy.py`](../frag_sed/structural_entropy.py), [`frag_sed/partition_cache.py`](../frag_sed/partition_cache.py) | 可插拔 Step 0（`2d_se` / `spherical_kmeans` / `hdbscan`）、2D-SE 求解与置换不变分区指纹核验 `verify_step0_manifest`（§5.2） |
| [`frag_sed/reranker.py`](../frag_sed/reranker.py), [`frag_sed/llm_client.py`](../frag_sed/llm_client.py), [`frag_sed/laya_client.py`](../frag_sed/laya_client.py), [`frag_sed/kev_client.py`](../frag_sed/kev_client.py), [`frag_sed/clef_client.py`](../frag_sed/clef_client.py) | 三类统一裁决后端（统一支持 `split_threshold` 滞回、`PairScoreCache` 与 `anon_mode` / `prompt_lang` 钩子）（§5.3–§5.4） |
| [`frag_sed/baselines.py`](../frag_sed/baselines.py), [`frag_sed/pairwise_baseline.py`](../frag_sed/pairwise_baseline.py), [`scripts/run_internal_baselines.py`](../scripts/run_internal_baselines.py), [`scripts/run_p0_p1_qwen3_8b.py`](../scripts/run_p0_p1_qwen3_8b.py), [`scripts/run_r2_paper_hardening.py`](../scripts/run_r2_paper_hardening.py), [`scripts/run_efficiency_and_diagnostics.py`](../scripts/run_efficiency_and_diagnostics.py), [`scripts/run_p0_statistical_audit.py`](../scripts/run_p0_statistical_audit.py), [`scripts/build_p0_p1_colab_notebook.py`](../scripts/build_p0_p1_colab_notebook.py), [`scripts/build_r2_colab_notebook.py`](../scripts/build_r2_colab_notebook.py) | `CosineThresholdClient`、`OracleDecisionClient`、3 层帖对基线、Qwen3-8B P0/P1 & R2 API 硬化套件、`RagSEDE` Fig.5 效率/暴露/Cases 1–4 诊断、Pass-6 统计审计及 [P0_P1_AUDIT_REPORT.md](P0_P1_AUDIT_REPORT.md) / [Tables 1–12](PAPER_TABLES_CANONICAL.md)（§5.6, §6.4） |
| [`frag_sed/metrics.py`](../frag_sed/metrics.py), [`frag_sed/anonymizer.py`](../frag_sed/anonymizer.py), [`frag_sed/cross_day.py`](../frag_sed/cross_day.py), [`frag_sed/ledger.py`](../frag_sed/ledger.py) | $O(N)$ 精确审计、Wilcoxon 检验、Bootstrap CI、加权微平均、USD/延迟统计、抗记忆审计、跨天链接与 `TokenLedger`（§6.3–§6.5） |
| [`scripts/run_frag_sed.py`](../scripts/run_frag_sed.py), [`scripts/run_ablation_reranker.py`](../scripts/run_ablation_reranker.py), [`scripts/run_calibration_opt_reranker.py`](../scripts/run_calibration_opt_reranker.py), [`scripts/run_calibration_opt_laya.py`](../scripts/run_calibration_opt_laya.py), [`scripts/run_calibration_opt_qwen3_8b.py`](../scripts/run_calibration_opt_qwen3_8b.py), [`scripts/run_kev_laya_config.py`](../scripts/run_kev_laya_config.py), [`scripts/run_clef_laya_config.py`](../scripts/run_clef_laya_config.py) | 各裁决后端端到端校准与复现入口；完整英文 WWW '26 初稿见 [FRAG_SED_PAPER_DRAFT.md](FRAG_SED_PAPER_DRAFT.md)，中文审稿导航见 [FRAG_SED_PAPER_REVIEW_GUIDE_ZH.md](FRAG_SED_PAPER_REVIEW_GUIDE_ZH.md)，逐块档案见 [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md)、[CALIBRATION_RESULTS_QWEN3_8B.md](CALIBRATION_RESULTS_QWEN3_8B.md)、[ABLATION_RESULTS_QWEN3_RERANKER.md](ABLATION_RESULTS_QWEN3_RERANKER.md)、[CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md](CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md)、[RESULTS_KEV_9B.md](RESULTS_KEV_9B.md)、[RESULTS_CLEF_FLASH_9B.md](RESULTS_CLEF_FLASH_9B.md) |
| [`tests/test_frag_sed.py`](../tests/test_frag_sed.py) | 全离线单元测试套件（覆盖核心算法、Reranker 滞回、内部基线、插拔 Step-0、统计检验与成本核算、匿名化/法语 Prompt 及指纹校准） |

---

## 8. 可复现性、局限性与伦理声明

1. **可复现性保障与 API 快照声明**：所有本地确定性组件（2D-SE 构图与求解、球面 2-means、DSU 合并、`PairScoreCache`）在固定种子与相同浮点后端下完全可复现；全量商业/云端 JSON API 调用通过 `TokenLedger` 持久化 `canonical_request_hash`、完整响应与真实账单 Token。由于第三方 API 服务模型权重可能随时间静默升级，开源仓库同步归档全部区块预测结果与 `meta.json` 以便长期核验。
2. **技术局限性**：
   - *DSU 贪心合并的非可逆性*：Step 2 一旦执行 `Union` 合并即不可在线回滚；尽管 `CleanConstraintDSU` 与滞回门槛已将净假合并显著压低，长尾极端相似但独立的新闻串并仍依赖 Step 1 或未来可回滚多步修正机制。
   - *轻量化 Step 0 句向量瓶颈（已由 `P1-2` 与 Full-37 `Table 4C` 实证并给出最优组合）*：默认 `paraphrase-multilingual-MiniLM-L12-v2` 在法语 `Event2018` 上初始 AMI（`73.17`）显著低于英文（`82.77`），导致此前法语峰值系统地较英文低约 `8–9` 点；替换为 `BAAI/bge-m3`（Dev-5 校准 $\tau_{\text{knn}}^*=0.60$）后，`FRAG-SED × E5` 将 `Event2018` 抬升至 **`91.71 / 92.01 / 87.99`**（HO-11 **`93.67 / 93.93 / 90.98`**）、`Pooled-27 HO` 达全仓新高 **`91.93 / 92.51 / 86.60`**（而无重校准迁移 `MiniLM`-调优 `Q5` 则因 `inclusive_story` 过合并止步于 `90.69 / 84.78`）；同时在各向异性 `multilingual-e5-large` 上 `Cosine` 崩至 `2.79` 而 `FRAG-SED × E5` 保持 `89.06` Full / `90.25` HO-11。
   - *Track B 量化显存约束*：`kev-9b` 与 `clef-flash` 受免费版 T4 16GB VRAM 限制仅以 4-bit NF4 实测并沿用 Laya 配方，尚未测量其原生 BF16 精度与独立 Dev-10 校准上限。
3. **数据许可与隐私伦理声明**：
   - `Event2012` 与 `Event2018` 数据遵循社交平台学术共享条款，发布与共享实验产物时**只分发预测标签、统计摘要与公开帖子 ID**，绝不重新打包分发含个人账号原始推文语料库或 API 密钥；
   - 通过 [`exposure_propagation_error_audit.json`](results/paper_diagnostics/exposure_propagation_error_audit.json) 全 37 块（`98,775` 帖）`all_shown` 审计确认外部模型实际仅接触 **`4.08%`** 微平均（`4.82%` 宏平均，`Q5_wo_split` **`2.13%`**，`Q5_B5k` **`1.70%`**，`L5/K3/C3` **`1.20%`**）的代表帖摘要，且通过 `Pseudonym / Blind` 模式进一步支持不泄露真实人物实体与精确日期的隐私合规部署。
