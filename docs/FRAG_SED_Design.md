# FRAG-SED：面向预算受限与全量流式社交事件检测的簇碎片级选择性验证方法

> **文档说明**：本文档定义 **`FRAG-SED`** 的方法规格、算法实现与已完成实验结论，内容与当前仓库代码及全量归档结果严格对齐；所有评测指标统一保留 **AMI / NMI / ARI**（百分制 %）。

---

## 1. 题目与方法简称

- **英文题目**：**Fragment-Level Selective LLM Verification for Budget-Constrained Streaming Social Event Detection**
- **中文题目**：**面向预算受限流式社交事件检测的簇碎片级选择性验证方法**
- **方法简称**：**`FRAG-SED`**（**Frag**ment-Level Selective Verification for **S**ocial **E**vent **D**etection）

---

## 2. 摘要

流式社交事件检测（Streaming Social Event Detection, SED）旨在事件数 $K_t^*$ 未知的社交媒体实时流中按时间块聚类并发现现实事件。基于二维结构熵（2D-SE）与冻结句向量的无监督方法无需标注即可快速生成高纯度局部碎片，但由于同一宏观事件常跨子话题、多视角与异构表达，易将一个事件过度切碎；反之，直接对单帖或帖对调用大模型进行语义判别则开销过高。

本文提出简洁、免微调、底座无关的三步式框架 **`FRAG-SED`**，在 Step 0 无监督 2D-SE 初始碎片之上，通过统一多候选选择算子 $\mathcal{Q}$ 顺序执行 **Step 1 嫌疑大碎片拆分验证** 与 **Step 2 效用优先 $k$-way 合并验证**，支持**单块总预算受限模式（$B_{\text{total}} \in \mathbb{Z}_{\ge 0}$）**与**无预算全量模式（$B_{\text{total}} = \text{None}$）**：
1. **事件粒度先验的非对称调度与门控**：基于现实事件“过度拆碎占主导、误拆放大误差”的结构特性，有限总预算按默认 **`2:8`**（`split_ratio = 0.20`）软分配给拆分与合并阶段（未用完拆份额度自然留给合并），并辅以拆分门控（规模 $m_{\text{split}} = 8$、语义分离度 $\delta = 0.12$）与合并原型余弦下界（$\tau_{\text{lo}} = 0.50$）。
2. **多类可插拔裁决后端与协同校准**：统一算子 $\mathcal{Q}$ 同时支持 OpenAI 兼容 JSON 对话大模型（`BudgetedLLMClient`）、轻量级交叉编码重排模型（`Qwen3RerankerClient` / `Qwen/Qwen3-Reranker-0.6B`，单次前向 `yes/no` logit 概率，`completion_tokens = 0`）与非自回归 System-1 决策模型家族（`LayaDecisionClient` / `laya-multilingual`、`KevDecisionClient` / `jaredpalmer/kev-9b`、`ClefDecisionClient` / `Cloudflare/clef-flash`）。全量 `Event2012`（21 块）+ `Event2018`（16 块）五模型系统校验证明：**`Qwen/Qwen3-8B`** 采用 **`inclusive_story` + 纯代表帖（`med=2, kw=0`）+ 逐对验证（`k=1`）** 取得全场最高精度（Pooled-37 **AMI 88.27 / NMI 88.91 / ARI 84.38**，Pooled-27 HO **89.08 / 89.76 / 85.86**，`628,306` Token）；**`Qwen/Qwen3-Reranker-0.6B`** 采用 **`med=3, kw=0, thr=0.05`** 取得本地单卡性价比最优（**86.94 / 87.69 / 81.87**，Colab T4 冷缓存约 `141` 秒）；**`jaredpalmer/kev-9b`**（T4 4-bit 沿用 Laya 配方 `score / clean, med=1, kw=0, thr=0.70, tau_lo=0.70, k=2, w/o Split`）仅耗 **`56,919` Token / `292` 次调用**即达 **83.07 / 84.04 / 68.87**（刷新全项目最低 Token）；**`Cloudflare/clef-flash`**（T4 4-bit 沿用 Laya 滞回配方 `C3_laya_opt_hysteresis` / 纯合并 `C1_laya_opt_wo_split`）分别达 **82.12 / 83.17 / 65.56**（`246,924` Token）与 **82.08 / 83.09 / 65.47**（`142,666` Token）；**`laya-multilingual`** 同配方达 **81.36 / 82.44 / 62.94**（`79,831` 编码器 Token）。

---

## 3. 设计动因

1. **碎片级验证的成对修正杠杆**：设初始碎片 $C_a, C_c$ 规模分别为 $a, b$。相比单帖/边对查询，碎片级单次确认合并可一次性修复 $a \cdot b$ 对假分裂关系；将 1 个锚碎片与至多 $k$ 个活跃邻居打包为统一查询 $\mathcal{Q}(a, \{c_1, \dots, c_m\})$ 可摊销指令与锚点上下文成本。
2. **“重合并、轻拆分”与双重嫌疑门控**：现实事件跨越多个子情节与传播阶段，Step 0 局部构图切分主要产生假分裂；对小碎片或内部一致碎片强行拆分并施加互斥约束易造成不可逆假分裂。因此以最小规模 $m_{\text{split}}$ 与球面 2-means 分离度 $\delta$ 仅筛选混杂嫌疑大簇，并在受限预算下采用 `2:8` 拆合配比将主体预算留给合并验证。
3. **余弦邻域门 $\tau_{\text{lo}}$ 与真实余额驱动终止**：合并阶段保留原型余弦下界 $\tau_{\text{lo}}$ 剪除明显无关的 $O(K^2)$ 碎片组合；受限模式下直接按每次调用的真实计费 Token（`prompt_tokens + completion_tokens`）实时扣减余额并在 `<= 0` 时即时返回当前并查集结果，无需前置字符估算阻断。

---

## 4. 问题形式化定义

### 4.1 流式时间块与冻结表示

按时间顺序到达的消息流记为 $\{M_0, M_1, \dots, M_T\}$。时间块 $M_t$ 含 $N_t = |M_t|$ 条帖子，每条帖子 $i$ 含原始文本 $x_i$、时间戳 $\mathrm{ts}_i$、轻量属性（命名实体 $E_i$、话题标签 $H_i$、用户 $u_i$ / 提及 $U_i$、词元 $L_i$）及冻结句向量编码器提取的单位 $L_2$ 归一化嵌入 $\mathbf{e}_i \in \mathbb{S}^{d-1}$。目标是在真实事件数 $K_t^*$ 未知时输出预测划分 $\hat{\mathbf{y}}_t$。

### 4.2 总预算受限与无预算双模式

接收块级总预算 $B_{\text{total}} \in \mathbb{Z}_{\ge 0} \cup \{\text{None}\}$ 与拆合配比 $\rho_{\text{split}} \in [0, 1]$（默认 `0.20`）：

- **总预算受限模式（$B_{\text{total}} \ge 0$）**：
  - $B_{\text{total}} = 0$ 时跳过全部验证，直接输出 Step 0 基础分区；
  - $B_{\text{total}} > 0$ 时初始化 $R_{\text{total}} \leftarrow B_{\text{total}}$、$R_{\text{split}} \leftarrow \mathrm{round}(\rho_{\text{split}} B_{\text{total}})$。Step 1 仅在 $R_{\text{split}} > 0 \land R_{\text{total}} > 0$ 时执行并扣除真实消耗 $c_{\text{billed}}$；Step 1 结束后，Step 2 继承全部块内剩余额度 $R_{\text{merge}} \leftarrow \max(0, R_{\text{total}})$，持续合并验证直至 $R_{\text{merge}} \le 0$ 或无合法候选。
- **无预算全量模式（$B_{\text{total}} = \text{None}$）**：
  - $R_{\text{split}} = R_{\text{merge}} = R_{\text{total}} = \text{None}$，无截断完成 Step 1 全部嫌疑碎片拆分验证与 Step 2 全部满足 $s_{ac} \ge \tau_{\text{lo}}$ 的合并验证。

---

## 5. `FRAG-SED` 核心方法设计

### 5.1 总体流程图

```mermaid
flowchart TD
    IN["流式时间块 M_t + 单位句向量 E_t + 预算 B_total (默认 2:8 配比; None 为无预算)"]
    S0["Step 0: 无监督 2D-SE 基础分区\n构造稀疏语义+属性图并最小化二维结构熵 -> 初始碎片 C^(0)"]
    ZB{"B_total == 0 ?"}
    S1["Step 1: 嫌疑大碎片拆分验证\n筛选 |C| >= m_split (8) -> 球面 2-means (R, P)\n过滤 sep >= delta (0.12) -> 按 sep * ln(1+|P|) 降序排队\n调用统一算子 Q(R, {P}); 未选中则拆分并写入 cannot_link(R, P)"]
    DSU["Step 2 准备: 初始化 CleanConstraintDSU\n注入 Step 1 硬 cannot_link, 计算精确向量和 v_r 与原型矩阵\n继承剩余总预算 R_merge = max(0, R_total) (或 None)"]
    S2{"R_merge > 0 (或 None) 且存在 s_ac >= tau_lo 的合法候选?"}
    SEL["选取最高效用锚点组合 (a*, B_k(a*))\n筛选 s_ac >= tau_lo (0.50) 且未互斥/未查询/非 failed 的活跃邻居, 取前 k 个\n调用统一算子 Q(a*, B_k(a*)) (JSON LLM / Reranker / System-1 概率裁决)\n未选中 -> cannot_link; 选中 -> DSU 合并并在线刷新摘要与原型"]
    S3["Step 3: 连续重编号输出聚簇标签 y_hat_t 与展示掩码 all_shown"]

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

### 5.2 Step 0：无监督 2D-SE 基础分区

采用 HISEvent 范式构造稀疏消息图并求解二维结构熵（`frag_sed/graph.py`, `frag_sed/structural_entropy.py`）：
1. 构建无向加权邻接矩阵 $\mathbf{A} = \mathbf{A}_{\text{sem}} + \alpha \mathbf{A}_{\text{attr}}$（$\alpha = 0.5$），语义图 $\mathbf{A}_{\text{sem}}$ 取每节点余弦 $\ge 0.50$ 的前 $k_{\text{knn}}=15$ 近邻，属性图 $\mathbf{A}_{\text{attr}}$ 结合时间窗口与桶频阻尼连接共享实体、话题标签或用户的帖子。
2. 通过凝聚合并与节点微调最小化二维结构熵 $H^2(G;\mathcal{P})$，产出高纯度初始碎片 $\mathcal{C}^{(0)}$。

### 5.3 可配置碎片摘要与统一选择算子 $\mathcal{Q}$

任意活跃碎片 $C$ 维护精确成员嵌入和 $\mathbf{v}_C = \sum_{i \in C} \mathbf{e}_i$ 与单位原型 $\boldsymbol{\mu}_C = \mathbf{v}_C / \|\mathbf{v}_C\|_2$，其摘要表示为 $\mathrm{Summ}(C) = (\lvert C \rvert,\ \mathrm{medoids}_{[:M]}(C),\ \mathrm{kw}_{[:W]}(C))$（`frag_sed/summary.py`）：
- **代表帖 $\mathrm{medoids}_{[:M]}$**：按与 $\boldsymbol{\mu}_C$ 余弦相似度降序选取至多 $M = \text{max\_medoids}$ 条文本去重帖子（每条截断至 140 字符）；
- **关键词 $\mathrm{kw}_{[:W]}$**：可选提取至多 $W = \text{max\_keywords}$ 个块级碎片 IDF（或 Raw-TF）实体/话题标签/词元。当 `max_keywords = 0` 时为**纯代表帖模式（Medoids-Only）**，消除了碎片间独有 IDF 词造成的假负向干扰。

统一算子 $\mathcal{Q}(a, \{c_1, \dots, c_m\}) \to S \subseteq \{1, \dots, m\}$ 支持三种可插拔裁决后端：
1. **JSON 对话大模型后端（`frag_sed/llm_client.py`）**：单次打包 $m \le k$ 个候选并要求模型返回严格 JSON `{"matches": [<int>, ...]}`；异常或越界仅记入 `parse_errors` 与 `failed_pairs`，不写入错误约束。`make_llm_prompt_builder` 支持 4 种事件判别准则（`strict` / `balanced_subevent` / `inclusive_story` / `asymmetric`）以及纯代表帖干净头部模式（`clean_empty_keywords=True`）。
2. **轻量级概率重排裁决后端（`frag_sed/reranker.py`）**：基于 `Qwen/Qwen3-Reranker-0.6B` 对包内每对 $(a, c_j)$ 以官方 `<Instruct>/<Query>/<Document>` 格式执行单次前向推理，计算 `yes/no` logit 归一化概率 $p_{\text{yes}}(a, c_j)$ 并以 $p_{\text{yes}} \ge \theta_{\text{match}}$ 判定匹配（`completion_tokens = 0`、`0` 解析错误）。配合阈值无关的持久化对级缓存 `PairScoreCache`，精确累加所有计分对的真实输入 Token，并支持全量阈值与预算快速复现。
3. **非自回归 System-1 决策后端家族（`frag_sed/laya_client.py`, `frag_sed/kev_client.py`, `frag_sed/clef_client.py`）**：支持 `convaiinnovations/laya-multilingual`（322M mmBERT）、`jaredpalmer/kev-9b`（`Qwen3.5-9B-Base` + LoRA r=16 + `PointerHead`, `T=2.19`, 自适应 BF16/4-bit NF4）与 `Cloudflare/clef-flash`（`Qwen3.5-9B` + `JointSchemaHead`, `output_tokens=0`, 自适应 BF16/4-bit NF4 并卸载未使用视觉编码器），统一执行单次前向 `score` / `choice3` / `choice` / `noul` 原语判别（`completion_tokens = 0`），支持 `clean` 状态头剥离与拆合滞回双阈值（`split_threshold < match_threshold`），并接入精度/温度隔离的持久化对级缓存 `PairScoreCache`。

每次查询均将展示的代表帖记入掩码 `all_shown`，所有调用记入账本 `TokenLedger`。

### 5.4 Step 1：规模与分离度门控的拆分验证

1. 对 $\mathcal{C}^{(0)}$ 中满足 $\lvert C \rvert \ge m_{\text{split}}$ 的碎片运行确定性最远点初始化的球面 2-means（至多 15 轮），得到二分 $(R, P)$ 且 $\lvert P \rvert \le \lvert R \rvert$（跳过退化零方差碎片）。
2. 计算语义分离度：
   $$\mathrm{sep}(R, P) = \frac{1}{\lvert P \rvert}\sum_{i \in P} \mathbf{e}_i^\top \boldsymbol{\mu}_P - \boldsymbol{\mu}_R^\top \boldsymbol{\mu}_P$$
   仅保留 $\mathrm{sep}(R, P) \ge \delta$ 的候选并按 $\mathrm{sep}(R, P) \cdot \ln(1 + \lvert P \rvert)$ 降序排列。
3. 在 $R_{\text{split}} > 0 \land R_{\text{total}} > 0$（或无预算）时依次调用 $\mathcal{Q}(R, \{P\})$；若返回合法且 $1 \notin S$，则拆分为 $R, P$ 并写入初始硬互斥集合 $\mathcal{D}_{\text{CL}}$。

### 5.5 Step 2：余弦下界约束与效用优先合并验证

1. 用 $\mathcal{C}^{(1)}$ 与 $\mathcal{D}_{\text{CL}}$ 初始化 `CleanConstraintDSU`，在线维护活跃根集合 $\mathcal{A}$、精确向量和 $\mathbf{v}_r$、原型相似度矩阵 $\mathbf{S}$、对称互斥集 $\mathcal{N}_{\text{CL}}(r)$ 与已查询集 $\mathcal{N}_{\text{Q}}(r)$。总预算模式下继承 $R_{\text{merge}} \leftarrow \max(0, R_{\text{total}})$。
2. 每轮在 $R_{\text{merge}} > 0$（或无预算）条件下，对所有多帖活跃锚碎片 $a \in \mathcal{A}$（$\lvert C_a \rvert \ge 2$）筛出合法邻居：
   $$\mathcal{E}(a) = \Bigl\{c \in \mathcal{A} \setminus \{a\} : s_{ac} \ge \tau_{\text{lo}},\ c \notin \mathcal{N}_{\text{CL}}(a),\ c \notin \mathcal{N}_{\text{Q}}(a),\ \{a, c\} \notin \text{failed\_pairs}\Bigr\}$$
   取余弦前 $m = \min(k, \lvert \mathcal{E}(a) \rvert)$ 个组成候选包 $\mathcal{B}_k(a)$，按效用键选取最优锚点 $a^*$：
   $$U(a) = \left(\sum_{c \in \mathcal{B}_k(a)} \max(0, s_{ac}) \cdot \ln\bigl(1 + \min(\lvert C_a \rvert, \lvert C_c \rvert)\bigr),\ \sum_{c \in \mathcal{B}_k(a)} s_{ac}\right)$$
3. 调用 $\mathcal{Q}(a^*, \mathcal{B}_k(a^*))$ 并扣减真实消耗；未选中项写入 $\mathcal{N}_{\text{CL}}$，选中项按相似度降序执行无冲突 DSU 合并并在线刷新摘要与原型矩阵行/列，直至无合法候选或 $R_{\text{merge}} \le 0$，连续重编号输出 $\hat{\mathbf{y}}_t$（Step 3）。

### 5.6 形式化伪代码（Algorithm 1）

```text
Algorithm 1: FRAG-SED (Total-Budget & Unbounded Streaming Event Verification)
--------------------------------------------------------------------------------
Input : Block M_t (N_t posts), L2-normalized embeddings E_t,
        total_budget B_total in Z_{>=0} U {None}, split_ratio rho (0.20),
        pack size k (4), tau_lo (0.50), m_split (8), delta (0.12),
        summary shape (max_medoids, max_keywords), decision operator Q
Output: Contiguous partition labels y_hat_t, prompt exposure mask all_shown

 1: all_shown <- [False] * N_t;  D_CL <- empty set
 2: C^(0) <- BasePartition_2DSE(M_t, E_t)                 // Step 0
 3: if B_total == 0 then return ContiguousRelabel(C^(0)), all_shown
 4: R_total <- B_total;  R_split <- None if B_total is None else round(B_total * rho)
 5: // --- Step 1: Split Verification (|C| >= m_split, sep >= delta) ---
 6: Q_split <- []
 7: for each fragment C in C^(0) with |C| >= max(2, m_split) do
 8:     (R, P) <- DeterministicSpherical2Means(E_t[C])    // |P| <= |R|
 9:     if |P| > 0 and |R| > 0 then
10:         sep <- intra(P) - dot(mu_R, mu_P)
11:         if sep >= delta then append (sep * ln(1 + |P|), cid(C), R, P) to Q_split
12: sort Q_split by (-score, cid);  C^(1) <- copy of C^(0)
13: for each (_, cid, R, P) in Q_split do
14:     if R_split is not None and (R_split <= 0 or R_total <= 0) then break
15:     (S, billed, valid) <- Q(Summ(R), [Summ(P)])
16:     MarkDisplayedMedoids(all_shown, R, {P})
17:     if R_split is not None then R_split <- R_split - billed; R_total <- R_total - billed
18:     if valid and (1 not in S) then replace C with R, P in C^(1); add (R, P) to D_CL
19: // --- Step 2: Utility-Guided k-Way Merge Verification ---
20: Init CleanConstraintDSU & active roots A over C^(1) with D_CL;  failed_pairs <- {}
21: R_merge <- None if R_total is None else max(0, R_total)
22: while R_merge is None or R_merge > 0 do
23:     select (best_a, best_pack) maximizing U(a) over a in A (|C_a| >= 2) and top-k E(a)
24:     if best_a is None then break
25:     (S, billed, valid) <- Q(Summ(best_a), [Summ(c) for c in best_pack])
26:     MarkDisplayedMedoids(all_shown, best_a, best_pack)
27:     if R_merge is not None then R_merge <- R_merge - billed; R_total <- R_total - billed
28:     if not valid then add {{best_a, c} : c in best_pack} to failed_pairs
29:     else update N_Q, N_CL, DSU.Union & refresh summaries/S_mat
30:     if R_merge is not None and R_merge <= 0 then break
31: // --- Step 3: Output ---
32: return ContiguousRelabel([Find(frag_of(i)) for i in 1..N_t]), all_shown
```

### 5.7 超参数体系与实测最优配置

| 类别 | 参数名（代码） | 物理含义 | 代码默认值 | 已完成实测扫描范围 | `Qwen/Qwen3-8B` 双数据集全量最优推荐 | `Qwen3-Reranker-0.6B` 双数据集全量最优推荐 | `laya-multilingual` 双数据集全量最优推荐 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 预算调度 | `total_budget` | 单块总 Token 预算（`None` 为无预算全量） | `None` / `20,000` | `{0, 2k, 5k, 10k, 20k, 50k, None}` | `None`（受限可选 `20k sr=0.10` 或 `10k sr=0.20`） | `None`（受限预算推荐 `20,000`） | `None`（低耗可选 `5,000`） |
| 预算调度 | `split_ratio` | 受限模式下 Step 1 拆份额度占比 | `0.20`（`2:8`） | `{0.00, 0.10, 0.20, 0.30, 0.50, 0.80}` | **`0.10`**（`B=20k`）/ **`0.20`**（`B=10k`） | **`0.20`**（保持默认） | **`0.20`**（配合低预算限拆更佳） |
| 合并控制 | `k` | Step 2 每次查询最多打包的候选碎片数 | `4` | `{1, 2, 4, 6}` | **`1`**（逐对聚焦，消除多候选保守漏选） | **`4`**（低 Token / 法语最优可选 `2`） | **`2`** |
| 合并控制 | `tau_lo` | Step 2 合并候选原型余弦下界 | `0.50` | `{0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70}` | **`0.50`**（保持默认） | **`0.50`**（保持默认） | **`0.70`**（高余弦保护合并） |
| 拆分门控 | `m_split` | Step 1 嫌疑碎片最小帖子数下限 | `8` | `{2, 4, 8, 16, 32}` | **`8`**（保持默认） | **`8`**（保持默认） | **`w/o Split`**（完整架构用 **`32`**） |
| 拆分门控 | `delta` | Step 1 球面 2-means 语义分离度下界 | `0.12` | `{0.00, 0.06, 0.12, 0.18, 0.24}` | **`0.12`**（保持默认） | **`0.12`**（保持默认） | **`w/o Split`**（完整架构用 **`0.18`**） |
| 摘要构成 | `max_medoids` | 每个碎片展示的代表帖上限 | `2` | `{0, 1, 2, 3, 4}` | **`2`**（保持默认） | **`3`**（纯代表帖全局最优；低 Token 用 `2`） | **`1`**（`clean` 状态适配 256 head） |
| 摘要构成 | `max_keywords` | 每个碎片展示的关键词上限（`0` 为纯代表帖） | `5`（IDF） | `{0, 3, 5 (IDF / Raw-TF)}` | **`0`**（干净无关键词头） | **`0`**（纯代表帖显著提点且省 Token） | **`0`**（纯代表帖跨模型普适有效） |
| 判别配置 | `prompt_style` / `match_threshold` | JSON 判别准则或概率阈值 | `strict` / `0.50` | 4 套 JSON 准则 / `{0.01..0.95}` | **`inclusive_story`** | **`0.05`**（双数据集全量最优拐点） | **`0.70`**（`score`, 滞回 `st=0.35`） |

> 注：`jaredpalmer/kev-9b`（`K1_laya_opt_wo_split`）与 `Cloudflare/clef-flash`（`C3_laya_opt_hysteresis` / `C1_laya_opt_wo_split`）直接沿用上表 `laya-multilingual` 最优超参列，未作二次消融。

---

## 6. 仓库实现与已完成实验总览（AMI / NMI / ARI）

### 6.1 实际代码与实验入口

| 模块 / 文件 | 职责 |
| :--- | :--- |
| `frag_sed/algorithm.py`, `frag_sed/summary.py` | 核心三步算法、`CleanConstraintDSU`、全部消融开关与可配置碎片摘要（含纯代表帖模式） |
| `frag_sed/reranker.py`, `frag_sed/llm_client.py`, `frag_sed/laya_client.py`, `frag_sed/kev_client.py`, `frag_sed/clef_client.py` | `Qwen/Qwen3-Reranker-0.6B`、OpenAI 兼容 JSON 客户端（含 `make_llm_prompt_builder`）、`laya-multilingual` / `kev-9b` / `clef-flash` System-1 适配器与 `PairScoreCache` |
| `frag_sed/graph.py`, `frag_sed/structural_entropy.py`, `frag_sed/partition_cache.py` | Step 0 稀疏语义+属性构图、2D-SE 求解器与分区磁盘缓存 |
| `frag_sed/anonymizer.py`, `frag_sed/cross_day.py`, `frag_sed/metrics.py`, `frag_sed/ledger.py` | 抗记忆脱敏审计、零 Token 跨天流式链接、精确指标评测与真实 Token 账本 |
| `scripts/run_frag_sed.py` | 通用 API 推理命令行入口（支持 `--total-budget` 与 `--unbounded`） |
| `scripts/run_ablation_reranker.py`, `scripts/run_calibration_opt_reranker.py`, `scripts/run_calibration_opt_laya.py`, `scripts/run_calibration_opt_qwen3_8b.py`, `scripts/run_kev_laya_config.py`, `scripts/run_clef_laya_config.py` | `Qwen3-Reranker-0.6B`（96 组）、`laya-multilingual`（170 组）、`Qwen3-8B`（28 组）校准脚本及 `kev-9b` / `clef-flash`（沿用 Laya 配方）运行器 |
| `notebooks/FRAG_SED_Qwen3_Reranker_0p6B_{Ablation,Calibration_Opt}_Colab.ipynb`, `notebooks/FRAG_SED_Laya_Multilingual_Calibration_Opt_Colab.ipynb`, `notebooks/FRAG_SED_Kev_9B_Colab.ipynb`, `notebooks/FRAG_SED_Clef_Flash_9B_Colab.ipynb` | Colab GPU 自包含一键复现 Notebook（覆盖 Reranker、Laya、Kev-9B 与 Clef-Flash 9B） |
| `tests/test_frag_sed.py` | 离线单元测试（覆盖核心算法、全部消融开关、Laya/Kev/Clef 原语、LLM Prompt 校准与 `PairScoreCache` 复用） |

### 6.2 多裁决模型与全量最优配置主结果

评测覆盖 `Event2012`（英文 Twitter，全量 `M_01..M_21` 21 块 / 留出 `M_06..M_21` 16 块，句向量 `all-MiniLM-L6-v2`）与 `Event2018`（法文 Twitter，全量 `M_01..M_16` 16 块 / 留出 `M_06..M_16` 11 块，句向量 `paraphrase-multilingual-MiniLM-L12-v2`）。除注明外，均使用 `total_budget = None, m_split = 8, delta = 0.12, tau_lo = 0.50`：

| 裁决模型与配置 | `Event2012` Full (AMI/NMI/ARI) | `Event2018` Full (AMI/NMI/ARI) | Pooled-27 HO (AMI/NMI/ARI) | Pooled-37 Full (AMI/NMI/ARI) | Calls (Sp/Mg) | Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Step 0 Only (`2D-SE`, $B=0$) | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 78.62 / 79.96 / 53.08 | 0 (0/0) | 0 |
| `laya-multilingual` (`choice`, `thr=0.50`) | 82.99 / 84.38 / 66.69 | 49.72 / 50.90 / 23.57 | 70.09 / 71.48 / 49.13 | 68.60 / 69.90 / 48.04 | 1,333 (880/453) | 999,166 |
| `laya-multilingual` 默认 `noul` (`L1_base_noul_t0p50`, `thr=0.50`) | 85.31 / 86.45 / 72.41 | 49.84 / 50.92 / 26.61 | 71.89 / 73.06 / 55.23 | 69.97 / 71.08 / 52.61 | 1,266 (880/386) | 965,748 |
| `laya-multilingual` 防泄漏优解 (`L5_optimal_unified`) | 85.55 / 86.86 / 69.02 | 75.12 / 76.14 / 53.96 | 83.04 / 84.27 / 64.41 | 81.04 / 82.22 / 62.51 | 788 (447/341) | 139,514 |
| `laya-multilingual` 滞回完整 (`L5_optimal_hysteresis`, `st=0.35`) | 85.89 / 87.12 / 69.28 | 75.12 / 76.10 / 53.79 | 83.29 / 84.45 / 64.64 | 81.23 / 82.35 / 62.58 | 785 (447/338) | 139,598 |
| `laya-multilingual` 全量最优 (`L4_opt_wo_split`: `score, med=1, kw=0, thr=0.70, tau=0.70, k=2`) | 86.01 / 87.20 / 69.48 | 75.27 / 76.20 / 54.35 | 83.38 / 84.50 / 64.80 | 81.36 / 82.44 / 62.94 | 335 (0/335) | 79,831 |
| `Cloudflare/clef-flash` (`C2_laya_opt_unified`: `ms=32, d=0.18`, T4 4-bit) | 86.49 / 87.69 / 71.44 | 75.74 / 76.74 / 57.57 | 84.03 / 85.18 / 68.77 | 81.84 / 82.95 / 65.44 | 779 (447/332) | 245,912 |
| `Cloudflare/clef-flash` (`C1_laya_opt_wo_split`: `w/o Split`, T4 4-bit) | 86.85 / 87.95 / 71.61 | 75.81 / 76.72 / 57.41 | 84.32 / 85.37 / 68.92 | 82.08 / 83.09 / 65.47 | 337 (0/337) | 142,666 |
| `Cloudflare/clef-flash` (`C3_laya_opt_hysteresis`: `st=0.35, ms=32, d=0.18`, T4 4-bit) | 86.86 / 87.99 / 71.65 | 75.89 / 76.85 / 57.57 | 84.33 / 85.42 / 68.95 | 82.12 / 83.17 / 65.56 | 779 (447/332) | 246,924 |
| `Qwen/Qwen3-8B` (JSON API, 默认 `med=2, kw=5`) | 86.36 / 87.63 / 72.49 | 78.38 / 79.29 / 66.67 | 84.68 / 85.84 / 71.63 | 82.91 / 84.02 / 69.97 | 1,714 (881/833) | 731,895 |
| `jaredpalmer/kev-9b` (`K2_laya_opt_unified`: `ms=32, d=0.18`, T4 4-bit) | 86.67 / 87.84 / 71.27 | 78.04 / 78.92 / 65.99 | 84.71 / 85.79 / 70.82 | 82.94 / 83.98 / 68.99 | 737 (447/290) | 105,563 |
| `jaredpalmer/kev-9b` (`K3_laya_opt_hysteresis`: `st=0.35`, T4 4-bit) | 86.96 / 88.08 / 71.73 | 77.93 / 78.78 / 65.03 | 84.95 / 85.99 / 71.18 | 83.06 / 84.06 / 68.83 | 740 (447/293) | 106,422 |
| `jaredpalmer/kev-9b` (`K1_laya_opt_wo_split`: `score, med=1, kw=0, thr=0.70, k=2`, T4 4-bit) | 87.00 / 88.08 / 71.74 | 77.92 / 78.73 / 65.10 | 84.98 / 85.99 / 71.24 | 83.07 / 84.04 / 68.87 | **292 (0/292)** | **56,919** |
| `Qwen/Qwen3-Reranker-0.6B` 默认 `A1` (`med=2, kw=5, thr=0.50`) | 87.49 / 88.64 / 76.35 | 79.33 / 80.18 / 69.86 | 86.18 / 87.22 / 77.36 | 83.96 / 84.98 / 73.54 | 1,673 (880/793) | 1,018,829 |
| `Qwen/Qwen3-Reranker-0.6B` 低耗优解 `E3_nokw_t0p05_k2` (`med=2, kw=0, thr=0.05, k=2`) | 90.14 / 90.97 / 83.46 | 82.38 / 83.02 / 77.54 | 88.19 / 88.97 / 82.70 | 86.79 / 87.53 / 80.90 | 1,710 (880/830) | 665,724 |
| `Qwen/Qwen3-Reranker-0.6B` 本地 GPU 最优 `E3_nokw_t0p05_med3` (`med=3, kw=0, thr=0.05, k=4`) | 90.89 / 91.71 / 86.78 | 81.74 / 82.43 / 75.42 | 88.08 / 88.87 / 83.13 | 86.94 / 87.69 / 81.87 | 1,459 (880/579) | 832,907 |
| `Qwen/Qwen3-8B` 低耗优解 `Q5_opt_B10000` (`B=10k, sr=0.20`) | 91.38 / 92.11 / 87.60 | 82.72 / 83.30 / 77.95 | 88.96 / 89.65 / 85.71 | 87.63 / 88.30 / 83.43 | 1,026 (277/749) | 313,303 |
| `Qwen/Qwen3-8B` 预算优解 `Q5_opt_B20000_sr10` (`B=20k, sr=0.10`) | 91.90 / 92.60 / 88.39 | 83.13 / 83.66 / 78.41 | 89.05 / 89.71 / 85.83 | 88.11 / 88.74 / 84.07 | 1,320 (277/1,043) | 414,593 |
| **`Qwen/Qwen3-8B` 全局最优 `Q5_optimal_full37` (`inclusive_story, med=2, kw=0, k=1`)** | **91.96 / 92.69 / 88.60** | **83.42 / 83.96 / 78.84** | **89.08 / 89.76 / 85.86** | **88.27 / 88.91 / 84.38** | 2,041 (881/1,160) | 628,306 |

- 分区块完整明细见 [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md)；`Qwen/Qwen3-8B` 校准明细见 [CALIBRATION_RESULTS_QWEN3_8B.md](CALIBRATION_RESULTS_QWEN3_8B.md)；Reranker 96 组消融见 [ABLATION_RESULTS_QWEN3_RERANKER.md](ABLATION_RESULTS_QWEN3_RERANKER.md)；`kev-9b`（沿用 Laya 配方）见 [RESULTS_KEV_9B.md](RESULTS_KEV_9B.md)；`clef-flash` 9B（沿用 Laya 配方）见 [RESULTS_CLEF_FLASH_9B.md](RESULTS_CLEF_FLASH_9B.md)；`laya-multilingual` 170 组校准见 [CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md](CALIBRATION_RESULTS_LAYA_MULTILINGUAL.md)。

### 6.3 关键机制验证与核心结论

| 对照维度 | 关键实验对照（`Qwen/Qwen3-Reranker-0.6B`） | Pooled-27 HO (AMI/NMI/ARI) | Pooled-37 Full (AMI/NMI/ARI) | Tokens | 核心结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| 预算效率 | `C1_B5000`（`sr=0.20`，仅 18.6% `A1` tok） | 86.04 / 87.00 / 76.11 | 83.76 / 84.71 / 72.54 | 189,124 | 仅用不到 1/5 Token 即超越默认无预算 `Qwen3-8B` |
| 预算效率 | `C1_B20000`（`sr=0.20`，省 44.9% tok） | 86.49 / 87.47 / 78.16 | 84.23 / 85.20 / 74.26 | 561,714 | 默认配置下反超无预算 `A1`，且 `sr=0.20` 取得峰值 |
| 效用调度 | `C1_B10000` (Utility) vs `C3_B10k_random` | 86.21/87.17/76.79 vs 84.37/85.43/68.88 | 84.09/85.03/73.42 vs 81.87/82.92/65.35 | 332k vs 336k | 效用优先调度在受限预算下高出随机顺序 `+7.91 ARI` |
| 事件指令 | `A1_full_default` vs `A13_minimal_instruct` | 86.18/87.22/77.36 vs 84.07/85.31/70.00 | 83.96/84.98/73.54 vs 82.08/83.27/67.65 | 1,019k vs 927k | 去除事件粒度判别规则导致 ARI 暴跌 `-7.36` |
| 纯代表帖 | `A8_wo_keywords`（`med=2, kw=0, thr=0.50`） | 87.18 / 88.10 / 80.86 | 85.26 / 86.16 / 77.40 | 790,650 | 去除 IDF 关键词同时提升精度（`+3.86` Full ARI）并省 `22.4%` Token |
| 阈值+纯代表帖 | `E5_optimal_combined`（`med=2, kw=0, thr=0.05`） | 87.51 / 88.33 / 79.97 | 86.52 / 87.29 / 79.76 | 671,756 | 校准后去除 Step 1 拆分使 Full ARI 降 `0.93`；`B=20k`（`501k` tok）即逼近无预算上限（`86.38/87.15/79.51`） |
| 抗记忆脱敏 | `D1_anon_pseudonym`（100% 实体/标签/年份掩码） | 83.04 / 84.35 / 66.48 | 80.75 / 82.02 / 63.20 | 1,559,825 | 完全遮蔽命名实体与年份后仍较 Step 0 提升 `+10.12` Full ARI |

- **零 Token 跨天流式链接（Held-Out `M_06+`）**：在 `Event2018` (`proto_attr_only`) 上，`Clef-Flash 9B`（`C3_laya_opt_hysteresis`）达 `G-AMI 82.05 / G-ARI 59.93`，`Kev-9B`（`K1_laya_opt_wo_split`）达 `83.31 / 67.03`（较同配方 Laya `80.50 / 49.58` 提升 `+17.45 G-ARI`），`Qwen3-Reranker-0.6B` (`A1`) 推至 `83.92 / 69.91`，校准后的 **`Qwen/Qwen3-8B` (`Q5_optimal_full37`)** 进一步刷新至 **`G-AMI 84.78`**（`G-ARI 68.83`）；在 `Event2012` 上，`Clef-Flash 9B`（`C1` `proto_only, 0.90`）达 `88.85 / 51.19`（`C3`: `88.79 / 51.21`），`Kev-9B` (`proto_only, 0.90`) 达 `89.05 / 50.84`，Reranker `E5` (`proto_attr_only`) 推至 `91.33 / 74.32`，而 **`Qwen/Qwen3-8B` (`Q5_optimal_full37`, `proto_only, 0.90`)** 进一步推高至 **`G-AMI 92.34 / G-ARI 84.36`**（`+44.93 G-ARI` vs 同模式 Step-0 `39.43`）。
