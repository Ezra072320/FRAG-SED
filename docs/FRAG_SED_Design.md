# FRAG-SED：面向预算受限与全量流式社交事件检测的簇碎片级选择性大语言模型验证

> **文档说明**：本文档定义重整后的核心方法 **`FRAG-SED`** 的完整理论动机、总预算驱动与无预算双模式算法规格、纯先验超参数体系与待执行实验协议。**所有机制设计严格立足于开放世界流式社交事件检测的问题本质与先验结构推导，不依赖历史测试结果反推，亦不预先写入未执行实验的任何结果数值。**

---

## 1. 题目

- **英文题目**：**Fragment-Level Selective LLM Verification for Budget-Constrained Streaming Social Event Detection**
- **中文题目**：**面向预算受限流式社交事件检测的簇碎片级选择性大语言模型验证方法**
- **方法简称**：**`FRAG-SED`**（**Frag**ment-Level Selective LLM Verification for **S**ocial **E**vent **D**etection）

---

## 2. 摘要

流式社交事件检测（Streaming Social Event Detection, SED）旨在事件数量 $K_t^*$ 未知且语言表达高度多样的社交媒体实时流中，按时间块自动聚类并发现现实世界事件。现有方案面临两难瓶颈：一方面，基于结构熵与静态句向量的无监督方法（如二维结构熵 2D-SE）无需标注训练即可快速产出高纯度局部聚集，但由于同一宏观现实事件天然由多个子事件、子视角及异构关键词组成，表面特征切分往往将一个事件打散为大量碎片；另一方面，直接将大语言模型（LLM）作用于单帖改写或贴对关系的范式，在面临按块规定的总 Token 预算 $B_{\text{total}}$ 时成本过高，单次调用仅能修正局部极少数帖间关系。

针对上述问题结构，本文提出简洁、免微调、底座无关的三步式框架 **`FRAG-SED`**。在完成 Step 0 无监督基础分组获得初始碎片集合后，系统同时支持**单块总预算驱动模式（$B_{\text{total}} \in \mathbb{Z}_{\ge 0}$）**与**无预算全量判断模式（$B_{\text{total}} = \text{None}$）**：
1. **基于事件粒度先验的拆合预算配比**：鉴于真实社会事件的宏观粒度远大于局部语义切分（单一事件包含大量子话题与阶段反应），粗分组后形成的碎片中“同事件被过度拆碎”占主导，而过度拆分碎片极易放大错误，因此在有限总预算 $B_{\text{total}}$ 下，系统仅需规定块级总预算，并按默认 **`2:8`（拆分占比 `split_ratio = 0.20`，合并占比 `80%`）** 的先验比例进行软分配，后续亦可在实验中系统考察不同配比对检测效果的影响；
2. **剩余可用 Token 驱动的拆合执行流程**：不再对单次请求做繁琐的前置字符估损截断或设置固定绝对余弦门槛，而是由拆、合阶段各自维护实时剩余可用 Token。在拆分阶段（Step 1），遍历全部可拆初始碎片（$\lvert C \rvert \ge 2$）按球面 2-means 语义分离度降序排队的怀疑度，持续交由 LLM 裁决并写入硬互斥（`cannot_link`），直至拆份额度耗尽（或全量遍历完毕）；未用完的拆份额度自然留存给合并阶段（Step 2）。在合并阶段，持续挑选效用得分最高的“锚碎片 + 至多 $k$ 个合法活跃邻居”组合交由同一选择算子 $\mathcal{Q}$ 裁决，并借助维护精确向量和与 `cannot_link` 传播的干净并查集（`CleanConstraintDSU`）在线更新原型，直至剩余 Token 耗尽（或全量候选均已判断完毕），耗尽后直接返回当前已聚簇的结果（Step 3）。

---

## 3. 问题本质与设计动因（纯先验推导）

在开放世界流式社交事件检测中，未知未来消息与未知事件数 $K_t^*$ 决定了任何设计决策必须直接从任务本身的结构特征先验出发：

### 3.1 碎片级语义验证 vs 帖子级调用的成对收益机制

设当前时间块 $M_t$ 经 Step 0 无监督 2D-SE 初步聚类后得到一系列高纯度初始碎片 $\mathcal{C}^{(0)}$。如果将 LLM 调用作用在两个碎片 $C_a$（规模 $a = \lvert C_a \rvert$）与 $C_c$（规模 $b = \lvert C_c \rvert$）之间：
- **帖子/边对粒度**每次正面判断最多只能将 1 条帖子并入目标簇（修正 $O(\lvert C_{\text{target}} \rvert)$ 对关系）或决定 1 对帖子关系；
- **簇碎片粒度**一次确认合并可以直接消除 $a \cdot b$ 对假分裂关系；同样地，一次将 $1$ 个锚碎片与至多 $k$ 个活跃邻碎片打包的选择调用 $\mathcal{Q}(a, \{c_1, \dots, c_m\})$ 可将系统提示与锚点上下文摊销至 $m$ 次对比。

### 3.2 为什么“重合并、轻拆分”并采用 `2:8` 默认配比？

从社交事件本身的语义结构可直接推知：
1. **事件的宏观聚合粒度大于局部文本相似度**：现实世界的突发事件（如一场重要赛事、自然灾害、政治辩论或公共政策发布）横跨不同子话题、不同参与方视角与不同传播阶段，在粗分组阶段极易被表层词汇差异和较高的局部构图门槛切分成众多小碎片。
2. **拆分具有误差放大风险**：当上游图划分已经把紧密相关的消息聚到一起后，再在碎片内部强行二分并交由黑盒 LLM 裁决时，同一事件下属不同子情节之间的正常表达差异很容易被误判为“两个不同事件”，一旦误拆并写入互斥约束，便会人为制造新的过碎片化误差。
3. **先验分配原则**：因此，在总预算 $B_{\text{total}}$ 下不应均分或重仓投入拆分操作，而应把有限预算的绝大部分留给收益确定性更高、更具全局意义的碎片合并验证——默认设定 **拆 : 合 = `2 : 8`**（`split_ratio = 0.20`），并在独立消融中考察 `0:10`、`1:9`、`2:8`、`3:7`、`5:5` 等不同配比的权衡曲线。

### 3.3 为什么必须由总预算驱动探索边界，而非写死特征硬门槛？

1. **避免非预算阈值提前截停**：在旧式设计中，给拆分施加最小规模门槛（如 $\lvert C \rvert \ge 8$）或分离度下限、给合并施加固定绝对余弦下界（如 $\tau_{\text{lo}} = 0.50$），等同于用先验写死的几何硬阈值截断搜索空间——即便总预算仍有大量富余或处于无预算模式，系统也会在扫完高相似对后强行终止，使“总预算 $B_{\text{total}}$”无法真正成为控制探索深度的杠杆。
2. **直接按真实消耗余额终止**：只需维护一个总预算 `total_budget` 与实时剩余可用 Token（无预算时设为 `None`）。只要当前阶段剩余额度 `> 0`，系统就按可疑度/效用优先级持续向大模型发起判断；一旦真实计费累计耗尽余额（剩余 `<= 0`），立即安全退出并返回当前并查集上的聚簇标签；当 `total_budget = None` 时，两个阶段各自无缝覆盖全部可拆碎片与全部合法合并候选。

### 3.4 主要贡献

1. **总预算与全量双模式兼容的 `FRAG-SED` 框架**：将簇碎片拆分与 $k$-way 合并统一于单一多候选选择算子 $\mathcal{Q}$，去除了冗余的局部尺寸过滤、前检估算硬阻断与绝对余弦阈值截断，由真实剩余可用 Token（或无预算全量遍历）直接控制验证深度。
2. **基于事件粒度先验的非对称拆合资源分配**：基于现实事件包含多子事件的先验结构特性，提出默认 `2:8` 的轻拆分/重合并总预算分配策略及拆转合自然留存机制，既抑制拆分误伤放大，又确保未用完的拆份额度可无缝流向高收益合并阶段。
3. **严格可审计的实现与独立评测体系**：形成仅含 3 个清晰超参数（$B_{\text{total}}$、`split_ratio`、$k$）的零依赖运行代码，支持精确账本计费（`TokenLedger`）、防泄漏未展示子集审计（`Unseen-Subset AMI`）、三级脱敏（`frag_sed/anonymizer.py`）及零 Token 跨天流式链接（`frag_sed/cross_day.py`）。

---

## 4. 问题形式化定义

### 4.1 流式时间块与冻结表示

按时间先后顺序到达的离散社交媒体消息流记为 $\{M_0, M_1, \dots, M_T\}$。时间块 $M_t$ 内含 $N_t = |M_t|$ 条按时间戳与消息 ID 升序排列的帖子 $\{1, \dots, N_t\}$，每条帖子 $i$ 包含原始文本 $x_i$、时间戳 $\mathrm{ts}_i$、轻量结构化属性（命名实体 $E_i$、话题标签 $H_i$、用户 $u_i$ 与提及 $U_i$、词元 $L_i$）以及由冻结句向量编码器提取的单位 $L_2$ 归一化嵌入 $\mathbf{e}_i \in \mathbb{S}^{d-1}$。流式检测目标是在未知真实事件数 $K_t^*$ 的条件下，输出与真实划分 $\mathcal{Y}_t^*$ 一致的预测标签 $\hat{\mathbf{y}}_t$。

### 4.2 总预算约束与无预算全量模式

对每个时间块 $M_t$，系统接收块级总预算参数 $B_{\text{total}} \in \mathbb{Z}_{\ge 0} \cup \{\text{None}\}$ 与拆合分配比例 $\rho_{\text{split}} \in [0, 1]$（默认 $\rho_{\text{split}} = 0.20$，对应 `2:8`）：

- **总预算受限模式（$B_{\text{total}} \ge 0$）**：
  - 若 $B_{\text{total}} = 0$，跳过全部 LLM 调用，直接返回 Step 0 基础分区标签；
  - 若 $B_{\text{total}} > 0$，初始化：
    $$B_{\text{split}} = \mathrm{round}(\rho_{\text{split}} \cdot B_{\text{total}}), \qquad R_{\text{total}} \leftarrow B_{\text{total}}, \qquad R_{\text{split}} \leftarrow B_{\text{split}}$$
    Step 1 仅检验 $R_{\text{split}} > 0 \;\land\; R_{\text{total}} > 0$；每次 API 返回真实消耗 $c_{\text{billed}} = \text{prompt\_tokens} + \text{completion\_tokens}$ 后，执行 $R_{\text{split}} \leftarrow R_{\text{split}} - c_{\text{billed}}$ 与 $R_{\text{total}} \leftarrow R_{\text{total}} - c_{\text{billed}}$。Step 1 结束后，Step 2 直接继承块内全部剩余额度：
    $$R_{\text{merge}} \leftarrow \max(0, R_{\text{total}})$$
    此后每轮校验 $R_{\text{merge}} > 0$，调用后执行 $R_{\text{merge}} \leftarrow R_{\text{merge}} - c_{\text{billed}}$ 与 $R_{\text{total}} \leftarrow R_{\text{total}} - c_{\text{billed}}$；一旦 $R_{\text{merge}} \le 0$，立即终止并返回当前 DSU 分区结果。
- **无预算全量判断模式（$B_{\text{total}} = \text{None}$）**：
  - 置 $R_{\text{split}} = R_{\text{merge}} = R_{\text{total}} = \text{None}$；
  - Step 1 对全部可拆初始碎片（$\lvert C \rvert \ge 2$）完成全量球面 2-means 拆分判断；
  - Step 2 持续迭代选择最高效用候选包交由 LLM 判断，直至图上不再存在任何未查询且非互斥的合法候选组合。

所有调用（包括命中本地缓存的回放）均真实记录入 `TokenLedger`，保障费用可回放审计。

---

## 5. `FRAG-SED` 核心方法设计

### 5.1 总体流程图

```mermaid
flowchart TD
    IN["流式时间块 M_t + 单位句向量 E_t + 总预算 B_total (默认 2:8 拆合配比; 或 None 表示无预算)"]
    S0["Step 0: 无监督基础分区 Backbone (默认 2D-SE)\n生成初始碎片集合 C^(0)"]
    ZB{"B_total == 0 ?"}
    S1["Step 1: 全碎片遍历拆分验证\n遍历全部 |C| >= 2 碎片 -> 球面 2-means (R, P)\n按 sep * ln(1+|P|) 降序排队\n只要 R_split > 0 且 R_total > 0 (或无预算) 持续调用 Q(R, {P})\n若未选中则拆分并写入 cannot_link(R, P), 实时扣减剩余 Token"]
    DSU["Step 2 准备: 初始化干净并查集 CleanConstraintDSU\n注入 Step 1 硬 cannot_link, 计算精确向量和 v_r 与原型矩阵\n继承剩余总预算 R_merge = max(0, R_total) (或 None)"]
    S2{"R_merge > 0 (或 None) 且存在可合并多帖锚碎片?"}
    SEL["选取最高效用组合 (a*, B_k(a*))\n遍历全部未互斥、未查询且非 failed 的活跃邻居, 取相似度前 k 个\n调用统一算子 Q(a*, B_k(a*)), 实时扣减剩余 Token\n未选中 -> 写入 cannot_link; 选中 -> DSU 合并并在线刷新摘要与原型行"]
    S3["Step 3: 连续重编号输出当前聚簇标签 y_hat_t 与展示掩码 all_shown"]

    IN --> S0
    S0 --> ZB
    ZB -->|"是 (0 Token)"| S3
    ZB -->|"否"| S1
    S1 --> DSU
    DSU --> S2
    S2 -->|"是"| SEL
    SEL --> S2
    S2 -->|"预算耗尽或无剩余合法组合"| S3
```

### 5.2 Step 0：即插即用无监督基础分区

采用 HISEvent 范式的二维结构熵（2D-SE）构造稀疏消息图并产出初始碎片集合 $\mathcal{C}^{(0)}$：
1. 构建无向加权邻接矩阵 $\mathbf{A} = \mathbf{A}_{\text{sem}} + \alpha \mathbf{A}_{\text{attr}}$（默认 $\alpha = 0.5$），其中语义图 $\mathbf{A}_{\text{sem}}$ 取每节点相似度 $\ge 0.50$ 的前 $k_{\text{knn}}=15$ 近邻，属性图 $\mathbf{A}_{\text{attr}}$ 基于时间窗口与桶频率阻尼连接共享实体、话题标签或用户的帖子。
2. 在图 $G=(V_t, \mathbf{A})$ 上通过凝聚合并与节点微调最小化二维结构熵 $H^2(G;\mathcal{P})$，将帖子聚为局部紧凑的高纯度碎片集合 $\mathcal{C}^{(0)}$。Step 0 仅作为可替换的前置底座，后续 Steps 1–3 不绑定特定基础聚类算法。

### 5.3 统一选择算子 $\mathcal{Q}$ 与紧凑碎片摘要

任意活跃碎片 $C$ 表示为其紧凑三元组摘要 $\mathrm{Summ}(C) = (\lvert C \rvert,\ \mathrm{medoids}_{[:2]}(C),\ \mathrm{kw}_{[:5]}(C))$：
- 维护精确成员嵌入和 $\mathbf{v}_C = \sum_{i \in C} \mathbf{e}_i$ 与单位原型 $\boldsymbol{\mu}_C = \mathbf{v}_C / \|\mathbf{v}_C\|_2$；
- 选取最靠近 $\boldsymbol{\mu}_C$ 的至多 $2$ 条文本去重代表帖（每条最多展示 140 字符）；
- 选取基于块级碎片 IDF 排序的前 $5$ 个实体/话题词/词元关键词。

统一算子 $\mathcal{Q}(a, \{c_1, \dots, c_m\}) \to S \subseteq \{1, \dots, m\}$ 要求模型以严格 JSON `{"matches": [<int>, ...]}` 返回与锚碎片 $a$ 描述同一具体现实事件的候选编号：
- 解析合法时，选中编号建立合并依据，未选中编号写入对称 `cannot_link`；
- 若出现 API 异常、非法 JSON 或越界索引，则仅递增 `parse_errors` 并将本轮无序对记录至 `failed_pairs`（**不写入任何 must-link 或 cannot-link**），实现含噪错误隔离；
- 每次查询将展示的 `medoids[:2]` 记入布尔掩码 `all_shown`，用于严格防泄漏评估。

### 5.4 Step 1：全碎片可疑度排序的拆分验证

1. **全量可拆碎片遍历**：对 Step 0 产出的**每一个满足 $\lvert C \rvert \ge 2$ 的初始碎片**（不再设置最小碎片规模上限 `>= 8` 与最小分离度硬截断），在成员嵌入上执行确定性最远点初始化的球面 2-means（至多 15 轮收敛），得到二分结果 $(R, P)$，约定 $\lvert P \rvert \le \lvert R \rvert$（仅跳过各向量完全重合导致某侧为空的退化零方差碎片）。
2. **可疑度计算与降序队列**：计算口袋内聚度与跨部原型余弦差值及排序分数：
   $$\mathrm{sep}(R, P) = \frac{1}{\lvert P \rvert}\sum_{i \in P} \mathbf{e}_i^\top \boldsymbol{\mu}_P - \boldsymbol{\mu}_R^\top \boldsymbol{\mu}_P, \qquad \mathrm{score}_{\text{split}}(R, P) = \mathrm{sep}(R, P) \cdot \ln(1 + \lvert P \rvert)$$
   将全部非退化候选按 $\mathrm{score}_{\text{split}}$ 从高到低排列（同分按碎片编号稳定排序）。
3. **剩余 Token 驱动执行**：循环遍历队列，只要（处于无预算模式，或同时满足 $R_{\text{split}} > 0$ 且 $R_{\text{total}} > 0$），即调用 $\mathcal{Q}(R, \{P\})$，扣减真实计费 Token；若返回合法且 $1 \notin S$，则将 $C$ 正式拆分为 $R$ 与 $P$ 并记入初始硬互斥集合 $\mathcal{D}_{\text{CL}}$；一旦 $R_{\text{split}} \le 0$ 或 $R_{\text{total}} \le 0$ 立即停止 Step 1。

### 5.5 Step 2：总预算剩余额度驱动的多候选合并验证

1. **干净状态与剩余预算衔接**：以 $\mathcal{C}^{(1)}$ 与 $\mathcal{D}_{\text{CL}}$ 初始化 `CleanConstraintDSU`，维护每个活跃根 $r \in \mathcal{A}$ 的精确向量和 $\mathbf{v}_r$、单位原型 $\boldsymbol{\mu}_r$、实时摘要与对称邻居集合 $\mathcal{N}_{\text{CL}}(r)$、$\mathcal{N}_{\text{Q}}(r)$。若为总预算模式，则合并可用额度继承 Step 1 之后的全部块内剩余 Token：$R_{\text{merge}} \leftarrow \max(0, R_{\text{total}})$。
2. **无硬余弦门槛的效用挑选**：每轮迭代检查 $R_{\text{merge}} > 0$（无预算时跳过）。遍历所有多帖活跃锚碎片 $a \in \mathcal{A}$（$\lvert C_a \rvert \ge 2$），收集全部满足合法条件（$c \neq a$、未互斥、未查询、不在 `failed_pairs`）的活跃邻居（**不设固定余弦下界 $\tau_{\text{lo}}$**），按原型余弦 $s_{ac} = \boldsymbol{\mu}_a^\top \boldsymbol{\mu}_c$ 降序取前 $m = \min(k, \lvert \mathcal{E}(a) \rvert)$ 个形成候选包 $\mathcal{B}_k(a)$，按二元组效用键排序选取最优锚点 $a^*$：
   $$U(a) = \left(\sum_{c \in \mathcal{B}_k(a)} \max(0, s_{ac}) \cdot \ln\bigl(1 + \min(\lvert C_a \rvert, \lvert C_c \rvert)\bigr),\ \sum_{c \in \mathcal{B}_k(a)} s_{ac}\right)$$
   该设计优先处理高相似度且兼具成对修正杠杆的组合；随着高相似度对逐渐消解或进入更充裕/无预算区间，第二分量自然接力按序覆盖其余未决碎片组合，直至候选池彻底清空或 Token 耗尽。
3. **在线更新与终止**：调用 $\mathcal{Q}(a^*, \mathcal{B}_k(a^*))$ 并立即从 $R_{\text{merge}}$ 与 $R_{\text{total}}$ 扣除真实消耗；写入 $\mathcal{N}_{\text{Q}}$、$\mathcal{N}_{\text{CL}}$，按相似度降序对通过互斥检验的匹配项执行 DSU 合并并在线刷新摘要与原型矩阵行/列。随后若 $R_{\text{merge}} \le 0$，立刻停止并返回当前聚类状态（Step 3）。

### 5.6 形式化伪代码（Algorithm 1）

```text
Algorithm 1: FRAG-SED (Total-Budget & Unbounded Streaming Event Verification)
--------------------------------------------------------------------------------
Input : Message block M_t (N_t posts), L2-normalized embeddings E_t,
        total_budget B_total in Z_{>=0} U {None}, split_ratio rho (default 0.20),
        pack size k (default 4)
Output: Contiguous partition labels y_hat_t, prompt exposure mask all_shown

 1: all_shown <- [False] * N_t;  D_CL <- empty set
 2: C^(0) <- BasePartition(M_t, E_t)                       // Step 0: 2D-SE base fragments
 3: if B_total == 0 then return ContiguousRelabel(C^(0)), all_shown
 4: if B_total is None then
        R_total <- None;  R_split <- None
    else
        R_total <- B_total;  R_split <- round(B_total * rho)
 5: // --- Step 1: Split Verification across ALL fragments (|C| >= 2) ---
 6: Q_split <- []
 7: for each fragment C in C^(0) with |C| >= 2 do
 8:     (R, P) <- DeterministicSpherical2Means(E_t[C])    // |P| <= |R|
 9:     if |P| > 0 and |R| > 0 then
10:         sep <- intra(P) - dot(mu_R, mu_P)
11:         append (sep * ln(1 + |P|), cid(C), R, P) to Q_split
12: sort Q_split by (-score, cid)
13: C^(1) <- copy of C^(0)
14: for each (_, cid, R, P) in Q_split do
15:     if R_split is not None and (R_split <= 0 or R_total <= 0) then break
16:     (S, billed, valid) <- CallLLM(Q(Summ(R), [Summ(P)]))
17:     MarkDisplayedMedoids(all_shown, R, {P})
18:     if R_split is not None then R_split <- R_split - billed; R_total <- R_total - billed
19:     if valid and (1 not in S) then
20:         replace C with R, P in C^(1);  add (R, P) to D_CL
21: // --- Step 2: Utility-Guided k-Way Merge Verification ---
22: Init CleanConstraintDSU & active roots A over C^(1) with D_CL;  failed_pairs <- {}
23: R_merge <- None if R_total is None else max(0, R_total)
24: while R_merge is None or R_merge > 0 do
25:     best_key <- None;  best_a <- None;  best_pack <- []
26:     for each a in A with |C_a| >= 2 do
27:         E_a <- {c in A\{a} : c not in N_CL(a), c not in N_Q(a), {a, c} not in failed_pairs}
28:         if E_a is empty then continue
29:         B_a <- top-k elements of E_a sorted by (-S_mat[a, c], c)
30:         key <- (sum_{c in B_a} max(0, S_mat[a, c]) * ln(1 + min(|C_a|, |C_c|)), sum_{c in B_a} S_mat[a, c])
31:         if best_key is None or key > best_key then (best_key, best_a, best_pack) <- (key, a, B_a)
32:     if best_a is None then break
33:     (S, billed, valid) <- CallLLM(Q(Summ(best_a), [Summ(c) for c in best_pack]))
34:     MarkDisplayedMedoids(all_shown, best_a, best_pack)
35:     if R_merge is not None then R_merge <- R_merge - billed; R_total <- R_total - billed
36:     if not valid then add {{best_a, c} : c in best_pack} to failed_pairs
37:     else update N_Q, N_CL, DSU.Union & refresh summaries/S_mat
38:     if R_merge is not None and R_merge <= 0 then break
39: // --- Step 3: Output ---
40: return ContiguousRelabel([Find(frag_of(i)) for i in 1..N_t]), all_shown
```

### 5.7 极简核心超参数总表（仅 3 个方法超参数）

| 符号 | 参数名（代码） | 物理含义 | 默认值 | 计划对照范围 |
|---|---|---|---|---|
| $B_{\text{total}}$ | `total_budget` | 单时间块总 Token 预算；设为 `None` 即启动无预算全量判断模式 | `20,000` / `None` | `{0, 2k, 5k, 10k, 20k, 50k, None}` |
| $\rho_{\text{split}}$ | `split_ratio` | 拆分阶段在总预算中的默认分配比例（拆 : 合） | `0.20`（`2:8`） | `{0.0, 0.1, 0.2, 0.3, 0.5}` |
| $k$ | `k` | Step 2 每次多候选合并查询打包的最大候选碎片数 | `4` | `{1, 2, 4, 6}` |

---

## 6. 实验与验证规划（纯方法本体）

为系统检验上述新设定在受限预算与无预算场景下的行为特性，待执行的独立验证计划包括：

1. **总预算规模效应曲线（$B_{\text{total}} \in \{0, 2\text{k}, 5\text{k}, 10\text{k}, 20\text{k}, 50\text{k}, \text{None}\}$）**：检验去除非预算硬阈值与前置估算截断后，随着 $B_{\text{total}}$ 递增直至无预算全量判断，聚类质量（ARI / NMI / AMI 与 Micro/Macro-$B^3$）是否呈现预期的一致性演进，以及剩余 Token 利用率（`split_tokens`、`merge_tokens`、`stopped_by_budget`）。
2. **拆合预算配比对照（`split_ratio` $\in \{0.0, 0.10, 0.20, 0.30, 0.50\}$）**：在统一总预算 $B_{\text{total}}$ 下对比不同拆/合资源比例的实际效果，直接验证基于“事件粒度大于局部碎片”先验推理提出的 `2:8` 轻拆分策略是否优于高拆分比例，同时观测过度拆分导致的假分裂放大效应。
3. **打包粒度与核心机制验证**：检验 $k \in \{1, 2, 4, 6\}$ 的提示词摊销效率、Step 1 全碎片遍历的真实精度/召回表现、基于 `all_shown` 掩码的 `Unseen-Subset AMI` 泛化验证，以及配合 `frag_sed/anonymizer.py` 的三级抗记忆审计与 `frag_sed/cross_day.py` 的跨天无 Token 原型链接扩展。
