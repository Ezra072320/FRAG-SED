# FRAG-SED: Fragment-Level Selective Verification over Structural Entropy for Streaming Unsupervised Social Event Detection

## Abstract

Streaming open-world Social Event Detection (SED) partitions daily chronologically arriving social message blocks under unknown true event counts $K_t^*$, zero historical event supervision ($M_0$), and strict verification cost constraints. Existing unsupervised graph methods based on two-dimensional structural entropy (`2D-SE` / `HISEvent`) eliminate $M_0$ labels but leave substantial **false-split fragmentation** across sub-events, paraphrases, and hashtags, whereas recent LLM-based SED systems either prompt an LLM on every incoming post (`LHG`) or execute retrieval-augmented generation over an evolving keyword memory (`RagSEDE`), requiring hours on large blocks and exposing most stream text. We propose **`FRAG-SED`**, a base-partition-agnostic, fine-tuning-free framework that performs **fragment-level selective verification** above unsupervised Step-0 partitions. Rather than querying raw post pairs, `FRAG-SED` summarizes each structural fragment with compact keyword-free (`W=0`) centroid medoids (`med=2`), orders merges by size-leveraged utility $U(a)$, prevents premature false-merge avalanches with a transitive `CleanConstraintDSU`, and gates each verification call using a conservative pre-call UTF-8 token-estimation heuristic. Evaluating chronologically across `37` daily open-set blocks (`98,775` posts across English `Event2012` [`48,587`] and French `Event2018` [`50,188`]) under prefix-only calibration (`Dev-10` $\to$ `Pooled-27` held-out), `FRAG-SED × Qwen3-8B` achieves **`89.08 / 89.76 / 85.86`** (`AMI / NMI / ARI`, `%`) on `27` held-out blocks—outperforming unsupervised `RagSEDE` by **`+6.45` AMI / `+15.38` ARI** (`AMI p_holm=3.02e-04`, `ARI p_holm=0.0017`, `11/0/0` French held-out sweep)—while placing **`4.08%`** (`4,028 / 98,775` unique raw posts across `37` blocks; `2.13%` without Step-1 splitting) into verifier inputs at `` `$0.046` `` calculated token-rate API cost and net-improving **`+45,479`** unqueried posts (`+16.71` $\Delta\mathrm{Micro\text{-}B}^3$). With a target of `5,000` verification tokens per block, `FRAG-SED` achieved **`88.26`** macro AMI (`89.01` NMI / `84.16` ARI) on `27` held-out blocks, and recorded usage stayed below the target in all `37` evaluated blocks (`0/37` recorded overshoots; `` `$0.012` `` calculated API cost). Representative-policy ablations confirm centroid medoids avoid boundary-post false-merge collapse (`-9.70` AMI, `AMI p_holm=4.46e-04`), and `FRAG-SED` also transfers cleanly to a local `0.6B` cross-encoder and calibrated multilingual embeddings (`91.93` HO AMI under `BAAI/bge-m3`). On the three largest open-set blocks (`19,356` posts total), cold-cache execution finishes in `470.74s` (`163.49s` at soft `5k`) using local GTX 1650 Step-0 plus cloud API inference, versus literature-reported `25,560s` (`RagSEDE` `32B`, dual RTX 6000 Ada) and `3,120s` (`gpt-4o-mini`).

**CCS Concepts:** • **Information systems** $\to$ *Clustering*; *Social networks*; • **Computing methodologies** $\to$ *Artificial intelligence*.

**Keywords:** Social Event Detection, Structural Entropy, Selective Verification, Large Language Models, Cross-Encoder Reranking, Budgeted Streaming Clustering

---

## 1. Introduction

Social media platforms have become a vital source of real-time signals for emerging real-world events, drawing increasing attention to automated event analysis from large-scale, informal, and heterogeneous social message streams [1, 2, 14]. Social Event Detection (SED) focuses on automatically identifying and clustering social messages that pertain to the same real-world event across sequentially arriving daily message blocks [3, 4]. Under realistic open-world deployment, novel events emerge continuously with an unknown number of events per block, imbalanced cluster sizes, and no labeled historical blocks for supervision [4, 12]. Effective open-world SED underpins a wide range of downstream applications, including disaster response, public-opinion monitoring, community discovery, and downstream event evolution analysis [2, 12, 18].

Existing approaches to social event detection largely follow two lines of research. The first follows a representation–clustering paradigm, where social messages are encoded into latent representations and subsequently grouped into event clusters. Several studies [3, 17, 19, 21, 33] construct heterogeneous message graphs over social attributes (e.g., users, entities, and hashtags) and train graph neural networks (GNNs) to capture structural dependencies among messages, while other works [11, 24, 25] leverage the contextual semantics of pre-trained language models (PLMs) such as BERT [5] and SBERT [22] via contrastive or relational prompt tuning. These representations are typically partitioned with K-Means or DBSCAN [6], whereas unsupervised graph methods [4, 8, 26] remove historical label requirements by applying structural entropy minimization [10], contrastive graph learning, or hyperbolic geometry. More recently, a second line of work [12, 20] introduces large language models (LLMs) directly into unsupervised SED through full-stream pseudo-labeling or retrieval-augmented generation (RAG) [9] over a dynamic event knowledge base, complementing broader LLM-assisted text clustering efforts [28, 32].

However, existing approaches still face three critical challenges in streaming, open-world, unsupervised social event detection. **First**, representation–clustering methods struggle with supervision dependence and partition fragmentation. Supervised and few-shot GNN or PLM approaches [3, 11, 19, 21, 24, 25, 33] rely on labeled historical blocks for representation learning or prompt tuning, causing their detection quality to deteriorate when unseen events, topics, or languages appear in open-world streams. Unsupervised graph and structural-entropy methods [4, 8, 26] eliminate historical training labels, yet sparse local neighborhoods and lexical diversity—such as sub-events, paraphrases, and distinct hashtags describing the same storyline—frequently fracture coherent events into numerous small fragments, whereas coarser or noisier clustering alternatives risk conflating distinct events. **Second**, existing LLM-based unsupervised methods incur substantial computational overhead, heavy raw-text exposure, and lack explicit budget control. Full-stream pseudo-labeling approaches [20] query an LLM across every incoming post, while RAG-based frameworks [12] repeatedly invoke generation and keyword-memory maintenance across high-volume daily streams, resulting in lengthy execution times and exposing large portions of user text. Similarly, querying raw post pairs [28] or assigning individual posts to fixed cluster medoids [32] under-utilizes the multi-message structure already discovered by unsupervised clustering, lacks strict per-block token budget enforcement, and risks cascading false merges under naive transitive closure. **Third**, existing LLM-enhanced SED pipelines are tightly coupled to monolithic generative models and complex open-ended tasks. Requiring an LLM to generate event names, extract evolving keywords, or classify posts against an expanding memory [12, 20] precludes the direct use of lightweight cross-encoder rerankers or specialized decision models, leaving practitioners unable to trade off detection accuracy, computational resources, and deployment constraints within a unified framework.

![Overview of the FRAG-SED fragment-level selective verification framework](figures/fig1_architecture.png)
**Figure 1: Overview of the proposed FRAG-SED framework and fragment-level selective verification paradigm.** *(a) Given an incoming daily message block, FRAG-SED constructs an initial unsupervised fragment partition, optionally audits potentially impure fragments for splitting, prioritizes candidate fragment pairs for verification using compact representative posts under a per-block token budget, and updates cluster equivalence with transitive cannot-link protection to ensure anytime consistency. (b) Elevating verification from individual post pairs to structural fragments allows each accepted fragment merge to resolve cross-fragment relationships collectively rather than edge by edge.*

To tackle these three aforementioned challenges, we propose a base-partition-agnostic, fine-tuning-free framework for streaming, open-world social event detection under explicit verification token budgets, namely **FRAG-SED** (*Fragment-Level Selective Verification for Social Event Detection*). As illustrated in Figure 1, FRAG-SED decouples unsupervised structural partitioning from selective neural verification across three cohesive design principles. **First**, rather than relying on labeled historical blocks or binding to a single clustering algorithm, FRAG-SED accepts initial fragment partitions generated by diverse unsupervised clustering methods—such as structural entropy minimization, spherical K-Means, or density-based clustering—optionally splits potentially contaminated fragments, and summarizes each fragment using only a small number of keyword-free representative posts (centroid medoids) to prevent disjoint-keyword mismatches and minimize raw-text exposure. **Second**, to operate effectively within a given per-block verification token budget, FRAG-SED shifts selective verification from individual posts to utility-prioritized fragment pairs, couples pre-call token-budget estimation with an anytime-consistent constraint union-find mechanism that enforces transitive cannot-link constraints and isolates malformed outputs, and propagates each confirmed merge across all members of the merged fragments while preventing false-merge avalanches. **Third**, FRAG-SED reduces the neural verifier's task to a simple pairwise equivalence decision—judging whether two fragments describe the same real-world event—thereby eliminating complex open-ended generation and allowing the same unified interface to accommodate generative language models, cross-encoder rerankers, and dedicated compact decision models according to detection quality, computational capacity, and deployment needs. In summary, the main contributions of this paper are as follows:

- We propose **FRAG-SED**, a framework for detecting open-world social events in daily message streams under a given verification token budget. The framework supports multiple unsupervised clustering methods to generate initial fragments and then uses a small number of representative posts to selectively verify and merge fragments describing the same event.
- **FRAG-SED** simplifies the model's task to judging whether two fragments describe the same real-world event, making it compatible with generative language models, reranking models, and dedicated decision models, and enabling flexible verifier selection based on detection quality, computational resources, and deployment requirements.
- Extensive experiments on two public datasets demonstrate that **FRAG-SED** achieves better overall detection performance than all competing baselines in the main experiments, while maintaining high detection quality under limited budgets, reducing verification token usage, and shortening runtime.

---

## 2. Related Work

### 2.1 Graph- and PLM-Based Social Event Detection

Supervised incremental GNNs such as `PP-GCN` [17], `KPGNN` [3], `FinEvent` [19], `QSGNN` [21], and `GraphHAM` [33], alongside prompt-tuned encoders `CP-Tuning` [24], `RPLM-SED` [11], and `PromptSED` [25], learn event representations on closed-set historical block $M_0$ and deteriorate when unseen topics or languages emerge in open-world streams, while industrial streaming and contrastive graph approaches [7, 8] extend incremental clustering without label-free selective neural verification. Unsupervised structural methods—`HISEvent` [4] (built over two-dimensional structural entropy minimization [10]), hyperbolic `HyperSED` [26], and the unsupervised benchmark adaptation of `EventX` [15] (originally semi-supervised news event extraction)—eliminate labeled $M_0$ blocks, yet local neighborhood sparsity and lexical diversity still fracture sub-events and paraphrases into isolated fragments. `FRAG-SED` builds directly on unsupervised Step-0 partitions such as `HISEvent` (as well as coarser alternatives like spherical $K$-means and density clustering) while selectively repairing both residual fragmentation and cross-event mixing through compact fragment-level verification.

### 2.2 LLMs for Clustering and Social Event Detection

In general text clustering, `ClusterLLM` [28] (using LLM triplet feedback to fine-tune encoders and pairwise prompts to calibrate granularity), `Few-Shot LLM Clustering` [29], and concurrent `LeBoT` (`ACL '26`) [32] (selecting medoids inside static clusters and querying single post-to-medoid cluster assignments) demonstrate strong semantic judgment from pretrained language models. Within SED, supervised `LSED` [30] and `SED-Aug` [31] leverage LLMs to enrich labeled training corpora, while unsupervised systems `LHG` (`WWW '26`) [20] and `RagSEDE` (`WWW '26`) [12] apply generative LLMs (`Llama3.1-8B` [16], `Qwen3-8B` [27], `deepseek-r1:32b`) directly via `100%`-post pseudo-labeling or KMS+RAG+KB evolution loops. Unlike those pipelines, `FRAG-SED` shifts verification to **pairwise fragment equivalence** using keyword-free medoid summaries under explicit per-block token budgets, supports dialogue LLMs, lightweight cross-encoder rerankers, and compact decision models through one unified interface, enforces transitive cannot-link constraints via `CleanConstraintDSU`, and bounds exposure to a small fraction of unique raw posts.

---

## 3. Preliminaries and Problem Formulation

### 3.1 Streaming Daily Open-World Social Event Detection

Following the open-world benchmark formulation of `HISEvent` [4] and `RagSEDE` [12], a chronological social stream $S = \{M_1, M_2, \dots, M_T\}$ consists of consecutive daily message blocks. Each block $M_t = \{m_1, \dots, m_{N_t}\}$ comprises $N_t$ messages, each equipped with raw text $x_i$, L2-normalized unit embedding $\mathbf{e}_i \in \mathbb{S}^{d-1}$, timestamp $t_i$, and sparse discrete attributes—extracted named entities $\mathcal{E}_i$, hashtags $\mathcal{H}_i$, and user identifier $u_i$. Our primary setting enforces four operational conditions on every block $M_t$:

1. **Daily intra-block clustering with zero $M_0$ labels:** Each block $M_t$ is partitioned independently at arrival time without future lookahead or historical $M_0$ event annotations for representation or classifier training. Cross-day prototype linking is evaluated separately as a zero-token modular extension (Appendix C).
2. **Unknown event cardinality ($K_t^*$):** The ground-truth event count $K_t^*$ per block is unobserved and varies widely (`14–57`).
3. **Strict separation of calibration vs. zero-dev baselines:** When tuning hyperparameters (`rubric`, $\theta_m, \theta_s, k$), methods observe only the chronological prefix `Dev-10` (`M_01..M_05` per corpus) and run frozen once on the held-out stream `Pooled-27` (`M_06+`); uncalibrated **`Dev-0 Default`** baselines require zero tuning blocks. English and French streams execute independently under their respective encoders, and cross-corpus findings distinguish dataset effects cleanly rather than conflating cross-lingual zero-shot transfer with in-corpus prefix calibration.
4. **Per-block token budgets & explicit text exposure:** Budgets $B_{\text{total}} \in \mathbb{Z}_{\ge 0} \cup \{\infty\}$ are allocated per block in **`tokens/block`** alongside split share $\rho_s \in [0, 1]$ and an exact boolean exposure mask `all_shown` $\in \{0,1\}^{N_t}$. We distinguish two enforcement regimes: **pre-call estimation gating (`strict_budget_cap=True`)**, which checks a conservative pre-call UTF-8 token estimate plus completion reserve before dispatching each query—empirically keeping recorded spend below $B_{\text{total}}$ across all `37/37` evaluated blocks (`0/37` recorded overshoots)—versus legacy **`soft_postcall`**, which charges actual tokenizer usage after each response and halts only once the running total crosses $B_{\text{total}}$.

### 3.2 Multi-View Message Graph and 2D Structural Entropy

Exact reproducibility of Step-0 fragments requires matching our graph construction (`frag_sed/graph.py`) in full detail. For block $M_t$ ordered by timestamp, let $S_{\text{pos}} \in \mathbb{R}^{N_t \times N_t}$ hold pairwise positive cosine similarities clipped at zero.
1. **Semantic Edges (Union of Directed Top-$k_{\text{knn}}$):** For each node $i$, we retain up to $k_{\text{knn}}$ largest non-self neighbors $j \neq i$ whose similarity satisfies $\mathbf{e}_i^\top \mathbf{e}_j \ge \tau_{\text{knn}}$ (experimental default $k_{\text{knn}}=15$, $\tau_{\text{knn}}=0.50$; library fallback `0.25`). Forming matrix $A$ with directed entries $A_{ij} = \mathbf{e}_i^\top \mathbf{e}_j$, the symmetric semantic adjacency is the **directed union** $W_{\text{sem}} = \max(A, A^\top)$ (not mutual top-$k$).
2. **Attribute Co-Occurrence Edges (Windowed, IDF- & Cosine-Modulated):** For each attribute $a$ of type $\tau(a) \in \{\text{ent}, \text{tag}, \text{usr}\}$ with type weight $(w_{\text{ent}}, w_{\text{tag}}, w_{\text{usr}}) = (1.0, 1.2, 0.6)$ and block posting list $P(a)$ sorted by message index (`m = |P(a)| >= 2`), candidate pairs within sliding index half-window $h_{\text{eff}}(m)$ ($h = \max(1, \lfloor w/2 \rfloor) = 6$ for $w=12$, capped to $\min(h, 4)$ when hub frequency $m > 300$) and above minimum semantic gate $s_{\min}(m)$ (`0.05` normally, `0.35` when $m > 300$) accumulate edge weight:
   $$W_{\text{attr}}(i, j) = \sum_{\substack{a \in \mathcal{A}_i \cap \mathcal{A}_j \\ \lvert \mathrm{pos}(i)-\mathrm{pos}(j) \rvert \le h_{\text{eff}}(m_a) \\ \mathbf{e}_i^\top \mathbf{e}_j \ge s_{\min}(m_a)}} \frac{w_{\tau(a)}}{\log_2(2 + m_a)} \max(0, \mathbf{e}_i^\top \mathbf{e}_j).$$
3. **Combined Graph & 2D-SE Minimization:** Total edge weight is $w(i, j) = W_{\text{sem}}(i, j) + \alpha \cdot W_{\text{attr}}(i, j)$ ($\alpha = 0.50$). A concrete 6-node worked example demonstrating unilateral top-$1$ retention, zero-cosine attribute suppression, multi-attribute weight accumulation, and exact 2D-SE recovery is provided in **Appendix A1**. Under Li and Pan's structural information theory [10], a two-level encoding tree $\mathcal{T}$ partitions $V_t$ into $\Pi_0 = \{C_1, \dots, C_{m_0}\}$ minimizing:
   $$H^{\mathcal{T}}(G_t) = -\sum_{\gamma \in \mathcal{T},\, \gamma \neq \lambda} \frac{g_\gamma}{\mathrm{vol}(G_t)} \log_2 \frac{\mathrm{vol}(\gamma)}{\mathrm{vol}(\gamma^-)},$$
   where $\lambda$ is the root, $\gamma^-$ is $\gamma$'s parent, $\mathrm{vol}(\gamma)$ is total incident edge degree in $T_\gamma$, and $g_\gamma$ is the boundary cut weight. Greedy 2D-SE minimization plus local node moves yields high-purity over-segmented fragments $\Pi_0$ without knowing $K_t^*$.

---

## 4. Methodology: The `FRAG-SED` Framework

Given $M_t$, `FRAG-SED` executes four stages (`frag_sed/algorithm.py`): pluggable Step-0 initialization, keyword-free medoid summarization, conditional Step-1 split refinement, and utility-prioritized Step-2 merging with strict pre-call budget gating and `CleanConstraintDSU`.

### 4.1 Step 0: Base-Partition-Agnostic Initialization

To ensure `FRAG-SED` does not depend on one clustering family, Step 0 accepts any unsupervised partition $\Pi_0$:
- **`2d_se` (Default):** Multi-view kNN + attribute graph ($k_{\text{knn}}=15, \tau_{\text{knn}}=0.50, \alpha=0.50$) followed by greedy 2D-SE minimization and boundary refinement.
- **`spherical_kmeans`:** L2-normalized spherical $K$-means with a label-free heuristic $K_0 = \max(2, \mathrm{round}(2.5\sqrt{N_t}))$.
- **`hdbscan`:** Density clustering (`min_cluster_size=5`); unclustered noise points (`-1`) become singleton clusters so all $N_t$ messages remain partitioned.

Step 0 logs a permutation-invariant `canonical_partition_hash` for exact cross-machine verification and exits immediately at zero verifier cost when $B_{\text{total}} = 0$.

### 4.2 Keyword-Free Medoid Summaries & Unified Verifier Interface

Passing full clusters overflows context limits and exposes raw posts, while TF-IDF cluster keywords induce **disjoint-keyword false negatives** when co-referent fragments use distinct hashtags (`#debate2012` vs. `#presidentialdebate`, quantified in Appendix D). We summarize each fragment $C$ via:
$$\mathrm{Summ}(C) = \big(\lvert C \rvert,\; \mathrm{Medoids}_{M}(C),\; \mathrm{KW}_{W}(C)\big),$$
where $\mathrm{Medoids}_{M}(C)$ selects the $M$ members (default $M=2$) with highest cosine similarity to the normalized cluster centroid $\mu_C = \sum_{i \in C} \mathbf{e}_i / \lVert \sum_{i \in C} \mathbf{e}_i \rVert_2$, clean-truncated to `140` characters, and $\mathrm{KW}_{W}(C)$ sets **`W=0`** by default (omitting keywords entirely). Every member shown marks `all_shown[m] = True`.

To evaluate **representative-selection policies** (Appendix D) while holding Step 0, initial fragments, scheduler utility $U(a)$, $k=1$, and `CleanConstraintDSU` update rules fixed, `_select_step2_evidence_views` swaps only the Step-2 textual view shown for pair $(C_a, C_c)$: `medoid` (`M=2` or `M=1` centroid medoids), `boundary_post` (the single closest cross-fragment pair $(u^*, v^*) = \arg\max_{u \in C_a, v \in C_c} \mathbf{e}_u^\top \mathbf{e}_v$ with $k=1$), or `random_post` (uniformly sampled pair seeded deterministically). Note that because positive answers merge clusters and update centroids immediately, subsequent candidate pools evolve dynamically per arm.

**Unified Verifier Interface $\mathcal{Q}_{\theta_m, \theta_s}$.** Three model families share the identical contract $\mathcal{Q}_{\theta_m, \theta_s}(a, [c_1, \dots, c_k]) \mapsto \mathcal{M} \subseteq \{1,\dots,k\}$:
1. **Dialogue LLMs (`Qwen3-8B`, `DeepSeek-R1-8B`, `Llama-3.1-8B`):** Deterministic JSON (`temperature=0.0`, `enable_thinking=False`) `{"matches": [<int>, ...]}` under structured rubrics (`strict`, `balanced_subevent`, `inclusive_story`). Malformed JSON increments `parse_errors` and records `(a, c)` in `failed_pairs` without corrupting hard constraints $N_{\text{CL}}$.
2. **Cross-Encoders (`Qwen3-Reranker-8B`, `Qwen3-Reranker-0.6B`, `bge-reranker-v2-m3`, `mxbai-rerank-base-v2`):** Single prefill pass scoring $p_{\text{match}} \in [0, 1]$ (`completion_tokens=0`; `yes/no` log-softmax under task instruction `EVENT_INSTRUCT` for Qwen3 rerankers, sigmoid classifier probability for sequence-classification rerankers), thresholding $p_{\text{match}} \ge \theta_m$ (merge) or $\ge \theta_s$ (split).
3. **Compact System-1 Models (`kev-9b`, `clef-flash`, `laya-multilingual`):** Continuous sequence scoring with asymmetric hysteresis ($\theta_s < \theta_m$) or three-way classification.

### 4.3 Step 1: Conditional & Hysteresis Split Refinement

Coarse partitioners or dense noisy graphs can conflate distinct events sharing broad topical terms. Before merging, Step 1 evaluates fragments with $\lvert C \rvert \ge m_{\text{split}}$ (`8`) using **deterministic farthest-first spherical 2-means** (seed $i_1$ farthest from $\mu_C$, $i_2$ farthest from $\mathbf{e}_{i_1}$), obtaining $(R, P)$ and computing cosine separability:
$$\mathrm{sep}(R, P) = \frac{1}{\lvert P \rvert} \sum_{i \in P} \mathbf{e}_i^\top \mu_P - \mu_R^\top \mu_P.$$
Fragments with $\mathrm{sep}(R, P) \ge \delta$ (`0.12`) are ranked descending by $\mathrm{sep}(R, P)\ln(1 + \lvert P \rvert)$ and audited up to split budget $B_{\text{split}} = \lfloor \rho_s B_{\text{total}} \rfloor$ ($\rho_s = 0.20$). Rejected pairs (`1 not in matches` under $\theta_s \le \theta_m$) cleave $C$ into $R, P$ and register a hard cannot-link $(R, P)$; unused $B_{\text{split}}$ rolls into Step-2 merge headroom $R_{\text{merge}}$. On high-purity default `2D-SE`, Step 1 triggers conservatively, whereas on coarse Step-0 partitions it provides statistically significant protection against topic mixing (Section 5.3).

### 4.4 Step 2: Utility-Prioritized Merging, Strict Pre-Call Capping & `CleanConstraintDSU`

Remaining fragments are managed in `CleanConstraintDSU`, maintaining active roots $\mathcal{R}$, member lists, vector sums $\mathbf{v}_r = \sum_{i \in C_r} \mathbf{e}_i$, sizes $n_r = \lvert C_r \rvert$, symmetric cannot-link sets $N_{\text{CL}}[r]$, and queried sets $N_Q[r]$. Unconstrained candidates for anchor $a$ ($n_a \ge 2$) must satisfy prototype cosine $s_{ac} = \mu_a^\top \mu_c \ge \tau_{\text{lo}}$ (`0.50`) and exclude $N_{\text{CL}}[a] \cup N_Q[a] \cup \mathrm{failed\_pairs}$. Letting $B_k(a)$ contain the top-$k$ valid candidates sorted descending by $s_{ac}$, Step 2 selects anchor $a^*$ maximizing merge utility:
$$U(a) = \sum_{c \in B_k(a)} \max(0, s_{ac}) \cdot \ln\!\big(1 + \min(n_a, n_c)\big),$$
setting packing width $k=1$ for dialogue LLMs to eliminate multi-candidate list-position bias. Accepted unions merge $r_a, r_c$ by size, transfer $N_{\text{CL}}$ and $N_Q$ symmetrically across neighbors, update $\mathbf{v}_{r_{\text{new}}} \leftarrow \mathbf{v}_{r_a} + \mathbf{v}_{r_c}$ in $O(d)$ time, and refresh row/column $r_{\text{new}}$ of `sim_mat`.

**Pre-Call Heuristic Budget Estimation (`strict_budget_cap=True`).** Legacy post-call accounting stops only *after* a query finishes, permitting small single-call overshoots when remaining headroom falls below one prompt's size. Under pre-call estimation gating (`tokens/block`), before issuing any Step-1 split or Step-2 merge request with system/user strings `(sys_msg, user_msg)`, the controller computes a deterministic pre-call heuristic token estimate from raw prompt UTF-8 bytes plus completion reserve:
$$\hat{T}_{\text{est}} = \left\lceil \frac{\mathrm{bytes}(\text{sys\_msg} + \texttt{"\textbackslash n"} + \text{user\_msg})}{2} \right\rceil + 48 + T_{\text{res}},$$
with default `reserve_completion_tokens=32` ($T_{\text{res}}=32$). If $\hat{T}_{\text{est}} > R_{\text{split}}$ (in Step 1, cleanly allowing remaining budget to roll over to Step 2) or $\hat{T}_{\text{est}} > R_{\text{total}}$ (overall per-block allowance), the call is **skipped before execution**. Because server-side chat-template overhead and remote tokenizers are opaque locally and upstream requests permit `max_tokens=384` beyond $T_{\text{res}}=32$, $\hat{T}_{\text{est}}$ acts as a **conservative empirical pre-call guard** (keeping recorded spend below target in all `37/37` evaluated blocks at `5k/10k/20k` without altering inference parameters or prompt cache keys) rather than a provable mathematical ceiling; enforcing a worst-case hard bound would further require exact/bounded prompt tokenization and clamping server `max_tokens` to remaining headroom. Step 3 compacts surviving roots into contiguous cluster labels $0 \dots K_f - 1$. Algorithm 1 summarizes the full execution loop.

```text
Algorithm 1: FRAG-SED Streaming Fragment-Level Selective Verification
Input: Block M_t = {x_i, e_i}, Step-0 partitioner P_0, verifier Q_{theta_m,theta_s},
       per-block target B_total in Z>=0 U {inf}, split ratio rho_s, strict_budget_cap,
       evidence_mode in {"medoid","boundary_post","random_post"}, params (m_split,delta,tau_lo,k)
Output: Cluster labels L_t, raw-post exposure mask all_shown in {0,1}^{N_t}, token/audit stats

1.  L_init <- P_0(M_t); init frag_to_members, all_shown <- 0
2.  if B_total == 0 then return L_init, all_shown
3.  R_total <- B_total; R_split <- floor(rho_s * B_total); init D_CL <- [], D_Q <- []
4.  if enable_split then
5.      S <- { (sep(R,P)*ln(1+|P|), C, R, P) : |C|>=m_split, (R,P)<-2Means(C), sep>=delta }
6.      for each (_, C, R, P) in SortDescending(S) do
7.          if strict_budget_cap and T_est(Summ(R), [Summ(P)]) > min(R_split, R_total) then break
8.          if R_split <= 0 or R_total <= 0 then break
9.          resp, toks <- Q_{theta_s}(Summ(R), [Summ(P)])   // marks all_shown; debits R_split, R_total
10.         if resp is valid and 1 not in resp.matches then
11.             replace C with R, P; if use_cannot_link then D_CL.append((R, P))
12. R_merge <- (inf if B_total is inf else max(0, R_total))   // unused split headroom rolls over
13. dsu <- CleanConstraintDSU(frag_to_members, emb, D_CL, D_Q); precompute sim_mat
14. while R_merge > 0 and |dsu.active_roots| >= 2 do
15.     pick a* maximizing U(a) over s_ac >= tau_lo and c not in N_CL[a] U N_Q[a] U failed_pairs
16.     if no valid (a*, B_k(a*)) exists then break
17.     views <- SelectEvidenceViews(a*, B_k(a*), evidence_mode)
18.     if strict_budget_cap and T_est(views) > R_merge then break
19.     resp, toks <- Q_{theta_m}(views)                        // marks all_shown; R_merge -= toks
20.     if resp is invalid then mark (a*, c) in failed_pairs; continue
21.     for each (idx, c) in enumerate(B_k(a*), 1) do
22.         dsu.add_queried(a*, c)
23.         if idx not in resp.matches and use_cannot_link then dsu.add_cannot_link(a*, c)
24.     for each c in accepted(resp.matches) do
25.         ra, rc <- dsu.find(a*), dsu.find(c)
26.         if ra != rc and dsu.can_merge(ra, rc) then
27.             r_new <- dsu.union(ra, rc)                     // O(d) v_r update + N_CL remap
28.             refresh Summ(r_new) and row/col r_new of sim_mat
29. return CompactLabels(dsu), all_shown
```

### 4.5 Conditional Theory, Complexity Decomposition & Model-Selection Provenance

**Proposition 1 (Conditional Pairwise Identity of Fragment Unions).** *Let two active disjoint fragments $C_a, C_c \subset M_t$ contain ground-truth event counts $n_{a,y} = \lvert \{i \in C_a : y_i = y\} \rvert$ and $n_{c,y} = \lvert \{j \in C_c : y_j = y\} \rvert$ for each true event $y$. Merging $(C_a, C_c)$ flips exactly $\lvert C_a \rvert \lvert C_c \rvert$ cross-fragment pair relations simultaneously, partitioning identically into resolved false-split pairs and newly introduced false-merge pairs:*
$$\Delta\mathrm{FS}_{\text{resolved}}(C_a, C_c) = \sum_{y} n_{a,y} n_{c,y}, \qquad \Delta\mathrm{FM}_{\text{added}}(C_a, C_c) = \lvert C_a \rvert \lvert C_c \rvert - \sum_{y} n_{a,y} n_{c,y}.$$
*Consequences & Non-Vacuous Scope:* (1) Only in the **conditional pure same-event limit** ($C_a, C_c \subseteq Y_y$) does one merge resolve all $\lvert C_a \rvert \lvert C_c \rvert$ false splits with $\Delta\mathrm{FM}=0$; (2) if fragments are impure or belong to different events, one false union introduces up to $\lvert C_a \rvert \lvert C_c \rvert$ false-merge errors; (3) global mean fragment size $\bar{s} = N_t / m_0$ alone establishes **no worst-case lower bound** per merge (e.g., merging small size-2 fragments resolves at most $4$ pairs while unrelated giant components inflate $\bar{s}$); and (4) because single post-pair querying via `ClusterDSU` can also trigger parent-fragment union, isolating end-to-end strategy choices from representative-selection policy effects requires holding initial fragments, scheduler utility $U(a)$, and DSU rules fixed separately from full strategy comparisons (Appendix D). We report both empirical $\Delta\mathrm{FS}$ (`+35.79M`) and empirical $\Delta\mathrm{FM}$ (`5.00M` tradeoff) across the `98,775`-post stream in Appendix A2.

**Four-Stage Complexity, Peak-Memory & Verifier Call Decomposition.** Runtime and memory decompose cleanly across four stages for block size $N_t$, embedding dimension $d$, initial fragment count $m_0 \le N_t$, post-split fragment count $m_1 \le 2m_0$, and verifier calls $C_{\text{call}}$:
1. *Step-0 kNN + Attribute Graph (`frag_sed/graph.py`):* Our exact similarity implementation computes dense matrix products in $\Theta(N_t^2 d)$ time and $O(N_t^2)$ (or chunked) peak memory (`N_t <= 8,722`, `18.3s–29.1s` including SE on `EN M_01` locally; approximate nearest-neighbor indexing such as FAISS is optional for much larger $N_t$ and not used here).
2. *Step-0 2D-SE Solver:* Operates on sparse edges $\lvert E_t \rvert = O(k_{\text{knn}} N_t)$ in $O(\lvert E_t \rvert)$ per greedy pass.
3. *Step-2 Candidate Enumeration & `CleanConstraintDSU`:* Initializes the $m_1 \times m_1$ prototype cosine table in $O(m_1^2 d)$ time ($O(m_1^2)$ storage), scans and sorts eligible active neighbors in $O(m_t^2 + m_t d_c \log d_c)$ per iteration, updates $\mathbf{v}_{r_{\text{new}}}$ in $O(d)$, refreshes row/column $r_{\text{new}}$ via $O(m_1 d)$ active-prototype dot products (`protos @ mu_new`), and recomputes medoids in $O(\lvert C_{r_{\text{new}}} \rvert d)$.
4. *Neural Verifier Calls:* Uncapped Step-1 audit issues at most $m_{\text{elig}} \le \lfloor N_t / m_{\text{split}} \rfloor \le m_0$ calls, and Step-2 pairwise verification issues at most $\binom{m_1}{2}$ distinct pair queries (`m_1 = m_0 + sp_acc`) plus any malformed-JSON retry slots (`1 / 2,041` error observed). Empirically in unbounded `Q5_optimal`, verifier calls span **`25–125` calls/block**; note `C_call >= m_0` holds in `17/37` blocks (`1/21` English, `16/16` French—e.g., `Event2018 M_13` runs `125` calls over `m_0=51` initial fragments due to Step-1 audits and rejected candidate pairs), while pre-call budgeting stops once $\hat{T}_{\text{est}}$ exceeds remaining headroom and real call counts remain orders of magnitude smaller than $\binom{N_t}{2}$ post pairs on evaluated benchmarks.

**Proposition 2 (Anytime Partition Consistency and Empirical Pre-Call Budget Stopping).** *At any step—including preemption by budget exhaustion or malformed verifier JSON—`CleanConstraintDSU` maintains: (i) a valid partition covering all $N_t$ posts; (ii) isolation of parse failures into `failed_pairs` rather than $N_{\text{CL}}$; and (iii) transitive non-contradiction ($\forall u, w \in C_r,\ (u, w) \notin D_{\text{CL}}$). Budget adherence is distinct from partition consistency: under legacy `soft_postcall`, termination waits until a query pushes spend above $B_{\text{total}}$ (`30/37` overshoots at `B=5k`). Enabling `strict_budget_cap=True` checks $\hat{T}_{\text{est}}$ before each call and empirically kept recorded spend strictly below target on all `37/37` evaluated blocks (`0/37` overshoots across `5k/10k/20k`, peaking at `4,651 / 9,630 / 19,522` tokens, with max observed output of `6` tokens across `12,500` local ledger entries). Because server-side chat-template tokenization is unverified locally and requests permit `max_tokens=384` beyond $T_{\text{res}}=32$, `strict_budget_cap=True` is an empirical pre-call guard rather than a provable worst-case ceiling (which would additionally require exact/bounded prompt tokenization and clamping server `max_tokens` to remaining headroom). Online Step-2 unions remain irreversible, explaining residual over-merging in high-overlap blocks (`Event2018 M_09`).*

**Leak-Free `Dev-10` Calibration & Objective Provenance Disclosure.** Chronological evaluation splits the `37` blocks strictly into prefix **`Dev-10`** (`Event2012 M_01..M_05` + `Event2018 M_01..M_05`) and blind held-out **`Pooled-27`** (`M_06+`). Historically, Stage-1 calibration sweeps scored `Dev-10` using a legacy 5-metric composite (`AMI, NMI, ARI, Micro-B3, Macro-B3`), whereas our aligned protocol maximizes the balanced 3-metric score $\frac{1}{3}(\mathrm{AMI} + \mathrm{NMI} + \mathrm{ARI})$. As audited directly in **Appendix A2** (canonical Table 7B): `Qwen3-8B` (`Q2_k1` / `Q5_optimal`: `89.08 / 89.76 / 85.86` HO), `Pseudonym Anonymization` (`balanced_subevent`), and `Blind Anonymization` (`strict`) are **100% invariant** across objectives. On `Qwen3-Reranker-0.6B`, legacy 5-metric selected threshold `0.05` (`E5`: `87.51 / 88.33 / 79.97` HO) whereas 3-metric selects `0.01` (`E2_nokw_thr_0p01`: `87.67 / 88.40 / 82.26` HO); on `laya-multilingual`, Stage-1 5-metric selected `0.70` (`79.37`) vs. 3-metric `0.60` (`76.35`), and Stages 1–3 5-metric selected `L4_opt_B5000` (`83.13`, `L5_hyst` `83.29`) vs. 3-metric `L3_tau0p70` (`82.20`). Both selection paths use **zero held-out labels**; all retained historical `E5` and `L5` configurations are tagged explicitly with their selection objective in Appendix A2, alongside **`Dev-0 Default`** baselines requiring zero dev blocks (`A1` `0.6B`, `Q_default`).

---

## 5. Experiments

In this section, we conduct extensive experiments to evaluate the effectiveness, component necessity, hyperparameter sensitivity, cross-model stability, and cold-cache efficiency of **FragSED** against state-of-the-art baselines.

### 5.1 Experimental Setups

**Datasets.** Following the open-world benchmark protocol of `HISEvent` [4] and `RagSEDE` [12], we evaluate chronologically across `37` daily open-set message blocks (`98,775` posts total; closed-set historical block $M_0$ excluded throughout):
- **`Event2012` [13] (English):** `21` daily blocks (`M_01..M_21`, `48,587` posts; `Dev-5 = 15,892`, `HO-16 = 32,695`; `27–57` events per block; default 384-d embeddings from `sentence-transformers/all-MiniLM-L6-v2`). Note that the `SocialED` benchmark distribution contains `2,411` posts in `M_21` versus `2,410` in [4, 20]; exclusion checks (`Pooled-26`) verify negligible impact (`+6.46` vs. `+6.45` AMI against `RagSEDE`).
- **`Event2018` [14] (French):** `16` daily blocks (`M_01..M_16`, `50,188` posts; `Dev-5 = 17,027`, `HO-11 = 33,161`; `14–32` events per block; default 384-d embeddings from `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`). All hyperparameters and verifier selections observe strictly the prefix `Dev-10` (`M_01..M_05` per corpus) and execute frozen once on the `27` held-out blocks (`Pooled-27 HO`, `65,856` posts); `Pooled-37` denotes the descriptive unweighted average across all `37` open-set blocks.

**Baselines.** We compare against `18` published baselines covering three paradigms: (i) $M_0$-supervised GNN and PLM methods—`PP-GCN*` [17], `KPGNN*` [3], `QSGNN*` [21], `GraphHAM*†` [33], `FinEvent^d*` [19], `CP-Tuning*` [24], `PromptSED*` [25], `RPLM_SED^k*` [11], and `RPLM_SED^d` [11]—plus clustering baselines `BERT*` [5] and `SBERT*` [22] (`*` denotes $M_0$ supervision or known event count $K_t^*$); (ii) unsupervised structural and hyperbolic methods—unsupervised `EventX` [15] (per [3, 4]), `HyperSED†` [26], and `HISEvent` [4]; and (iii) recent LLM-based unsupervised SED methods—`LLM_pseudo†` (`Llama3.1-8B`) [16, 20], `LHG (Qwen3-8B)†` [20], `LHG (Llama3.1-8B)†` [20], and `RagSEDE` (`deepseek-r1:32b`) [12]. Baselines with public per-block archives (`HISEvent`, `RPLM_SED^d`, `RagSEDE`, `PromptSED*`, `CP-Tuning*`) are evaluated directly on `Pooled-27 HO` and `Pooled-37`, while methods cited from Qiu et al. [20] (`†`) preserve their published corpus-level averages (`NMI` omitted in source).

**Evaluation Metrics.** Following [4, 11, 12], we report three standard clustering metrics in `%`: Adjusted Mutual Information (**AMI**), Normalized Mutual Information (**NMI**), and Adjusted Rand Index (**ARI**) [23]. Paired significance on `Pooled-27 HO` uses two-sided Wilcoxon signed-rank tests with Holm–Bonferroni correction (`p_holm`).

**Implementation Details.** Unless otherwise specified, **FragSED** denotes our optimal default configuration built over `2D-SE` Step-0 partitions ($k_{\text{knn}}=15, \tau_{\text{knn}}=0.50, \alpha=0.50$) using `Qwen3-8B` (`temperature=0.0`, `enable_thinking=False`, `inclusive_story`) with keyword-free 2-medoid summaries (`med=2, kw=0`), single-candidate packing (`k=1`), split size cutoff $m_{\text{split}}=8$, split separability threshold $\delta = 0.12$, merge candidate gate $\tau_{\text{lo}} = 0.50$, and `CleanConstraintDSU`. In cross-model stability evaluations (Section 5.4.2), peer 8B LLMs (`Llama-3.1-8B` and `DeepSeek-R1-8B`) inherit the exact locked `Q5` structural defaults (`med=2, kw=0, k=1, inclusive_story`), while peer cross-encoder rerankers inherit the locked `E5` structural defaults (`med=2, kw=0, k=4`) with leak-free `Dev-10` threshold selection over $\{0.05, 0.15, 0.30, 0.50, 0.70, 0.85\}$. Cold-cache efficiency benchmarks enforce zero pair-cache hits (`pair_cache_hits = 0` / `cached_calls = 0`): `Qwen3-8B` runs via SiliconFlow API alongside local Step-0 (`NVIDIA GeForce GTX 1650`), whereas Step-0 GPU cold baselines and all nine local GPU verifiers across the three model families (`laya-multilingual` 322M FP32, `jaredpalmer/kev-9b` NF4, `Cloudflare/clef-flash` NF4, `mixedbread-ai/mxbai-rerank-base-v2` FP16, `BAAI/bge-reranker-v2-m3` FP16, `Qwen/Qwen3-Reranker-0.6B` FP16, `Qwen/Qwen3-Reranker-8B` NF4, `NousResearch/Meta-Llama-3.1-8B-Instruct` NF4, and `deepseek-r1:8b` via Ollama GGUF) execute end-to-end on Google Colab `Tesla T4`.

---

### 5.2 Overall Performance

Table 1 summarizes the overall detection performance of **FragSED** against all `18` external baselines across `Event2012`, `Event2018`, `Pooled-27 HO`, and `Pooled-37`. **FragSED** achieves the strongest overall results across both corpora and both pooled evaluations (**`89.08 / 89.76 / 85.86`** on `Pooled-27 HO` and **`88.27 / 88.91 / 84.38`** across `Pooled-37`).

**Table 1: Overall open-world detection comparison (`AMI / NMI / ARI` in %, `—` indicates omitted in source). Best results are in bold and second-best per column are italicized. `*` indicates $M_0$ supervision or known $K_t^*$; `†` denotes corpus-level averages quoted from [20].**

| Method | Supervision / Setting | `Event2012` Full-21 (`AMI / NMI / ARI`) | `Event2018` Full-16 (`AMI / NMI / ARI`) | `Pooled-27` HO (`AMI / NMI / ARI`) | `Pooled-37` Avg (`AMI / NMI / ARI`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `EventX` [15] | Unsupervised adapt. | 17.33 / 60.24 / 9.33 | 16.38 / 44.94 / 6.31 | 17.33 / 55.37 / 7.67 | 16.92 / 53.62 / 8.03 |
| `PP-GCN*` [17] | $M_0$ GNN, known $K_t^*$ | 44.19 / 47.71 / 34.71 | 53.56 / 55.12 / 33.94 | 48.70 / 51.74 / 34.96 | 48.24 / 50.92 / 34.38 |
| `BERT*` [5] | Pretrained + $K$-means | 61.00 / 64.52 / 29.86 | 47.06 / 48.69 / 22.31 | 55.52 / 58.48 / 26.26 | 54.97 / 57.68 / 26.59 |
| `KPGNN*` [3] | $M_0$ GNN, known $K_t^*$ | 67.10 / 69.76 / 44.76 | 55.94 / 56.69 / 20.56 | 63.11 / 65.30 / 35.70 | 62.27 / 64.11 / 34.30 |
| `QSGNN*` [21] | $M_0$ GNN, known $K_t^*$ | 68.52 / 71.05 / 45.05 | 57.50 / 59.12 / 21.75 | 64.30 / 66.63 / 36.26 | 63.76 / 65.89 / 34.97 |
| `GraphHAM*†` [33] | $M_0$ Hyperbolic GNN | 62.00 / — / 51.00 | 73.00 / — / 77.00 | — | — |
| `FinEvent^d*` [19] | $M_0$ RL-GNN + DBSCAN | 77.67 / 78.76 / 64.52 | 63.25 / 67.94 / 50.31 | 70.22 / 73.56 / 56.81 | 71.43 / 74.08 / 58.38 |
| `SBERT*` [22] | Pretrained + $K$-means | 77.29 / 79.24 / 44.62 | 67.69 / 68.69 / 35.12 | 74.48 / 76.19 / 40.93 | 73.14 / 74.68 / 40.51 |
| `CP-Tuning*` [24] | $M_0$ Prompt | 75.81 / 77.81 / 48.62 | 57.44 / 58.75 / 29.50 | 67.67 / 69.56 / 41.48 | 67.86 / 69.57 / 40.35 |
| `PromptSED*` [25] | $M_0$ Topic Prompt | 78.81 / 80.57 / 52.95 | 61.88 / 63.25 / 33.19 | 71.59 / 73.37 / 45.19 | 71.49 / 73.08 / 44.41 |
| `RPLM_SED^k*` [11] | $M_0$ PLM, known $K_t^*$ | 79.57 / 81.29 / 53.52 | 72.94 / 73.88 / 60.44 | 77.15 / 78.63 / 54.67 | 76.70 / 78.08 / 56.51 |
| `RPLM_SED^d` [11] | $M_0$ Pairwise LM | 86.33 / 87.86 / *82.19* | 75.38 / 75.94 / 67.31 | 81.00 / 82.44 / *74.44* | 81.59 / 82.70 / *75.76* |
| `HyperSED†` [26] | Unsup. Hyperbolic | 82.00 / — / 80.00 | 74.00 / — / 73.00 | — | — |
| `HISEvent` [4] | Unsupervised `2D-SE` | 81.67 / 82.67 / 62.90 | 80.81 / *81.50* / 62.25 | 82.56 / 83.44 / 64.52 | 81.30 / 82.16 / 62.62 |
| `LLM_pseudo†` [16, 20] | Unsup. 100%-Post LLM | 80.00 / — / 68.00 | 75.00 / — / 67.00 | — | — |
| `LHG (Qwen3-8B)†` [20] | Unsup. LLM + HGCN | 79.35 / — / 69.26 | — | — | — |
| `LHG (Llama3.1-8B)†` [20] | Unsup. LLM + HGCN | 83.79 / — / 74.83 | *81.29* / — / *76.07* | — | — |
| `RagSEDE` [12] | Unsup. KMS + `32B` RAG | *88.10* / *89.00* / 77.38 | 73.25 / 74.75 / 59.94 | *82.63* / *83.89* / 70.48 | *81.68* / *82.84* / 69.84 |
| **`FragSED` (Ours)** | **Zero-$M_0$ Selective Verif.** | **91.96 / 92.69 / 88.60** | **83.42 / 83.96 / 78.84** | **89.08 / 89.76 / 85.86** | **88.27 / 88.91 / 84.38** |

![Chronological per-block paired differences on Event2012 and Event2018 held-out blocks](figures/fig2_per_block_paired_diff.png)
**Figure 2: Chronological held-out block differences (`Event2012 M_06..M_21`, `Event2018 M_06..M_16`).** *(a) `FragSED` minus `RagSEDE` AMI: unanimous gains across all `11/11` French blocks (`+11.28`, peaking at `FR M_16: +24.40`) alongside `+3.13` mean gain on English blocks (`11/0/5`). (b) `FragSED` minus calibrated cosine ARI: resolving dense false splits (`FR M_13: +54.20`, `EN M_07: +58.92`) while surfacing residual vulnerability on high-overlap `FR M_09` (`-32.56` ARI).*

Three key findings emerge from Table 1 and Figure 2:
1. **Superiority Over Unsupervised Graph & Entropy Baselines:** Even without closed-set $M_0$ training, **FragSED** surpasses `HISEvent` on `Pooled-27 HO` by **`+6.52` AMI / `+6.32` NMI / `+21.34` ARI** (`AMI p_holm=0.0013`, `ARI p_holm=4.50e-04`), driven primarily by resolving heavy false-split fragmentation in English blocks (`+9.69` `EN HO-16` AMI, `16/0/0` win ratio, `p=3.05e-05`) while raising French ARI by `+15.40`. Compared with $M_0$-supervised `RPLM_SED^d`, **FragSED** achieves gains of **`+8.08` AMI / `+7.32` NMI / `+11.41` ARI** on `Pooled-27 HO` (`AMI p_holm=6.88e-06`, `ARI p_holm=6.33e-04`).
2. **Superiority Over LLM-Based Unsupervised SED Baselines:** On `Pooled-27 HO`, **FragSED** outperforms the RAG-driven `RagSEDE (deepseek-r1:32b)` by **`+6.45` AMI / `+5.87` NMI / `+15.38` ARI** (`AMI p_holm=3.02e-04`, `NMI p_holm=2.21e-04`, `ARI p_holm=0.0017`, winning `22/27` held-out blocks), including an unbroken **`11/0/0` sweep** across French `Event2018 HO-11` (`+11.28` AMI, `p=9.77e-04`) and a `+3.13` AMI lift on English `HO-16` (`p=0.0507`). Against `LHG` (`WWW '26`), **FragSED** exceeds `LHG (Llama3.1-8B)` by `+8.17` AMI / `+13.77` ARI on `Event2012` and `+2.13` AMI / `+2.77` ARI on `Event2018`, and exceeds `LHG (Qwen3-8B)` by `+12.61` AMI / `+19.34` ARI on `Event2012` using the same `Qwen3-8B` backbone without HGCN training.
3. **Retention Under Tight Token Budgets & Temporal Checks:** Notably, pre-call budget gating (`Pre-Call 5k`, `158,720` total tokens with `0/37` per-block overshoots; full budget registry in Appendix A2) still preserves **`88.26 / 89.01 / 84.16`** on `Pooled-27 HO`, beating `RagSEDE` by `+5.64` AMI (`p_holm=0.0026`). Across `M_21`-excluded (`Pooled-26`: `+6.46` AMI vs. `RagSEDE`), circular moving-block bootstrap (`L=2, 3`), and leave-3-contiguous-days-out temporal checks, improvements over `RagSEDE`, `HISEvent`, and `RPLM_SED^d` remain strictly positive and statistically significant (`all_p_lt_0p05=True`).

---

### 5.3 Ablation Study

To isolate the structural contribution of each neural verification module without altering hyperparameters, we evaluate four module configurations—**`FragSED` (Full: Split + Merge)**, **`w/o Split`** (Merge only), **`w/o Merge`** (Split only), and **`Step-0 Only`** ($B=0$)—across both default `2D-SE` and deliberately contaminated **coarse $K$-means** (`spherical_kmeans`, $K_0 \approx 0.5\sqrt{N_t}$) initializations.

**Table 2: Module-level ablation study under default `2D-SE` and coarse $K$-means initial partitions (`AMI / NMI / ARI` in %, fixed optimal configuration).**

| Step-0 Base | Module Variant | `Event2012` Full-21 | `Event2018` Full-16 | `Pooled-27` HO | `Pooled-37` Avg | Calls (`Sp / Mg`) | Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2D-SE` (Default) | **`FragSED` (Full)** | **91.96 / 92.69 / 88.60** | **83.42 / 83.96 / 78.84** | **89.08 / 89.76 / 85.86** | **88.27 / 88.91 / 84.38** | 2,041 (881 / 1,160) | 628,306 |
| `2D-SE` (Default) | `w/o Split` | 91.86 / 92.55 / 88.27 | 83.10 / 83.60 / 78.39 | 89.03 / 89.67 / **85.90** | 88.07 / 88.68 / 84.00 | 1,064 (0 / 1,064) | 341,661 |
| `2D-SE` (Default) | `w/o Merge` | 82.72 / 84.33 / 57.51 | 73.30 / 74.42 / 46.93 | 80.85 / 82.30 / 55.38 | 78.65 / 80.05 / 52.93 | 881 (881 / 0) | 255,616 |
| `2D-SE` (Default) | `Step-0 Only` ($B=0$) | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 78.62 / 79.96 / 53.08 | 0 (0 / 0) | 0 |
| `Coarse K-Means` | **`FragSED` (Full)** | **88.63 / 89.33 / 87.30** | **78.32 / 78.90 / 73.23** | **84.91 / 85.61 / 82.48** | **84.18 / 84.82 / 81.22** | 1,419 (635 / 784) | 440,860 |
| `Coarse K-Means` | `w/o Split` | 87.17 / 87.85 / 86.02 | 76.88 / 77.39 / 71.73 | 83.50 / 84.16 / 81.24 | 82.72 / 83.33 / 79.84 | 762 (0 / 762) | 247,178 |
| `Coarse K-Means` | `w/o Merge` | 80.59 / 81.87 / 57.27 | 65.74 / 67.03 / 31.59 | 76.40 / 77.73 / 48.30 | 74.17 / 75.45 / 46.16 | 635 (635 / 0) | 186,665 |
| `Coarse K-Means` | `Step-0 Only` ($B=0$) | 79.34 / 80.57 / 56.18 | 65.19 / 66.41 / 31.44 | 75.39 / 76.65 / 47.53 | 73.22 / 74.45 / 45.48 | 0 (0 / 0) | 0 |

**Module Roles Across Partition Regimes.** Table 2 reveals clean, complementary roles for Step-1 **Split** and Step-2 **Merge**:
1. **Merge Dominance Under Over-Segmented `2D-SE`:** Default `2D-SE` produces high-purity fragments that suffer primarily from over-segmentation (`ARI = 55.35` HO). Removing the Merge module (`w/o Merge`) collapses `Pooled-27 HO` back to `Step-0` levels (`-8.23` AMI / `-30.48` ARI vs. Full, `p_holm=1.22e-05`), confirming Step-2 fragment merging drives the primary consolidation gains (`+35.79M` resolved false-split pairs, Appendix A2). Conversely, because `2D-SE` leaves very few contaminated clusters, disabling Split (`w/o Split`) maintains statistical parity on `2D-SE` (`89.03` vs. `89.08` HO AMI, `p_holm=1.0000`) while cutting `45.6%` of tokens.
2. **Necessity of Split Under Coarse Clustering:** When initialization relies on coarser partitions such as `Coarse K-Means` (`Step-0 Pooled-37 = 73.22 / 74.45 / 45.48`), clusters frequently conflate distinct events. Running Split alone (`w/o Merge`) improves fragment purity over `Step-0` (`+0.95 / +1.00 / +0.68` Pooled-37), and full `FragSED` achieves `84.18 / 84.82 / 81.22` (`+10.96 / +10.37 / +35.74` Pooled-37; `+9.52` HO AMI vs. `Step-0`, `p_holm=9.80e-07`). Crucially, removing Split under coarse clustering (`w/o Split`) causes a consistent, statistically significant drop across both corpora (`-1.46` EN AMI, `-1.44` FR AMI, `-1.46 / -1.49 / -1.38` Pooled-37; `-1.41` HO AMI, `p_holm=3.67e-05`), demonstrating that Step-1 splitting is indispensable for preserving high purity when `FRAG-SED` operates over non-`2D-SE` or coarse base partitioners.

---

### 5.4 Robustness Analysis

#### 5.4.1 Hyperparameter Sensitivity

We examine the single-factor sensitivity of **FragSED** across the two core structural-gating hyperparameters on all `37` daily blocks—the merge cosine candidate cutoff $\tau_{\mathrm{lo}} \in [0.35, 0.70]$ and the split separability threshold $\delta \in [0.00, 0.48]$—while holding **all other modules and optimal settings strictly fixed** (`enable_split=True`, `enable_merge=True`, $m_{\text{split}}=8$, $k=1$, `med=2, kw=0`, `inclusive_story`). Confidence-threshold calibration across lightweight verifier architectures is analyzed separately in Appendix A2 and Appendix D.

![Full-37 hyperparameter sensitivity curves for tau_lo and delta](figures/fig_ch5_hyperparam_sensitivity.png)
**Figure 3: Full-37 hyperparameter sensitivity for (a) merge candidate gate $\tau_{\mathrm{lo}}$ and (b) split separability threshold $\delta$, plotting clustering quality (`AMI / ARI`, left axis) alongside verification token cost (`K`, right axis).**

**Table 3a: Full-37 hyperparameter sensitivity to merge candidate cosine gate $\tau_{\mathrm{lo}}$ (fixed $\delta = 0.12$).**

| $\tau_{\mathrm{lo}}$ | `Event2012` (`AMI / NMI / ARI`) | `Event2018` (`AMI / NMI / ARI`) | `Pooled-37` (`AMI / NMI / ARI`) | Calls | Tokens |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.35 | 91.66 / 92.35 / 87.76 | 82.65 / 83.17 / 77.70 | 87.77 / 88.38 / 83.41 | 4,503 | 1,409,621 |
| 0.40 | 91.76 / 92.46 / 87.96 | 82.85 / 83.38 / 78.17 | 87.91 / 88.53 / 83.73 | 3,402 | 1,063,218 |
| 0.45 | 91.85 / 92.55 / 88.22 | 83.41 / 83.94 / 78.89 | 88.20 / 88.83 / 84.19 | 2,591 | 803,512 |
| **0.50 (Default)** | **91.96 / 92.69 / 88.60** | 83.42 / 83.96 / 78.84 | **88.27 / 88.91 / 84.38** | 2,041 | 628,306 |
| 0.55 | 91.67 / 92.43 / 87.59 | 83.50 / 84.04 / 79.12 | 88.14 / 88.81 / 83.92 | 1,718 | 522,858 |
| 0.60 | 90.28 / 91.10 / 83.61 | **83.77 / 84.33** / 79.79 | 87.46 / 88.17 / 81.96 | 1,495 | 449,502 |
| 0.65 | 90.38 / 91.20 / 84.39 | 83.48 / 84.07 / 79.13 | 87.39 / 88.12 / 82.12 | 1,345 | 401,707 |
| 0.70 | 89.39 / 90.29 / 80.94 | 83.64 / 84.23 / **80.48** | 86.90 / 87.67 / 80.74 | 1,236 | 367,258 |

**Table 3b: Full-37 hyperparameter sensitivity to split separability threshold $\delta$ (fixed $\tau_{\mathrm{lo}} = 0.50$).**

| $\delta$ | `Event2012` (`AMI / NMI / ARI`) | `Event2018` (`AMI / NMI / ARI`) | `Pooled-37` (`AMI / NMI / ARI`) | Split Calls (Acc.) | Total Calls | Tokens |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.00 | 91.88 / 92.62 / 88.52 | 83.47 / 84.01 / 78.94 | 88.25 / 88.89 / 84.38 | 1,040 (290) | 2,219 | 683,924 |
| 0.06 | 91.94 / 92.67 / 88.55 | **83.62 / 84.15 / 79.30** | **88.34 / 88.98 / 84.55** | 965 (285) | 2,140 | 660,194 |
| **0.12 (Default)** | 91.96 / 92.69 / 88.60 | 83.42 / 83.96 / 78.84 | 88.27 / 88.91 / 84.38 | 881 (277) | 2,041 | 628,306 |
| 0.18 | 91.98 / 92.70 / 88.61 | 83.41 / 83.95 / 78.85 | 88.27 / 88.91 / 84.39 | 792 (266) | 1,937 | 595,950 |
| 0.24 | 92.03 / 92.74 / 88.67 | 83.34 / 83.88 / 78.79 | 88.27 / 88.91 / 84.40 | 680 (249) | 1,808 | 555,466 |
| 0.30 | 92.04 / **92.75** / 88.65 | 83.31 / 83.84 / 78.75 | 88.27 / 88.90 / 84.37 | 577 (229) | 1,684 | 517,637 |
| 0.36 | **92.05 / 92.75 / 88.68** | 83.31 / 83.83 / 78.75 | 88.27 / 88.89 / 84.39 | 494 (209) | 1,588 | 488,560 |
| 0.42 | **92.05 / 92.75** / 88.67 | 83.35 / 83.87 / 78.83 | 88.29 / 88.91 / 84.42 | 381 (174) | 1,456 | 449,731 |
| 0.48 | 91.93 / 92.63 / 88.45 | 83.14 / 83.66 / 78.44 | 88.13 / 88.75 / 84.12 | 267 (136) | 1,330 | 414,182 |

**Sensitivity Analysis.** Across both sweeps, `FragSED` exhibits well-behaved, predictable tradeoffs:
- **Merge Gate $\tau_{\mathrm{lo}}$ (`Table 3a`, `Figure 3a`):** Accuracy follows a classic inverted-U curve peaking cleanly on `Pooled-37` at default **`0.50`** (`88.27 / 88.91 / 84.38`), with an insensitive core plateau across `[0.45, 0.55]` (`Pooled-37` AMI varies by at most `0.13` points). Lowering $\tau_{\mathrm{lo}}$ aggressively to `0.35` floods the verifier with low-similarity candidates (`2.24×` tokens, `1.41M` vs. `628K`) and introduces spurious merges (`87.77 / 83.41`), while raising $\tau_{\mathrm{lo}}$ to `0.70` over-prunes legitimate English paraphrases (`Event2012` ARI drops from `88.60` to `80.94`), though denser French blocks slightly favor stricter thresholds (`83.77 / 84.33 / 79.79` at `0.60`).
- **Split Threshold $\delta$ (`Table 3b`, `Figure 3b`):** Split calls decrease strictly monotonically from `1,040` ($\delta=0.00$) to `267` ($\delta=0.48$), lowering total tokens from `683.9K` to `414.2K` (`-39.4%`). Detection performance remains remarkably flat across the wide interval $\delta \in [0.06, 0.42]$ (`Pooled-37` AMI stays within `88.27–88.34`, range `0.07` points; `0.12` sits comfortably near the left edge of this plateau). Only when $\delta$ reaches `0.48` does aggressive split filtering discard genuine contaminated clusters (`split_accepted` falls from `277` to `136`), nudging `Pooled-37` down to `88.13 / 88.75 / 84.12`.

#### 5.4.2 Cross-Model Stability and Efficiency

Because `FRAG-SED` simplifies verification to pairwise fragment equivalence, the exact same pipeline accommodates **compact decision models** (`convaiinnovations/laya-multilingual` 322M, `Cloudflare/clef-flash` 9B, `jaredpalmer/kev-9b` 9B), **cross-encoder rerankers** (`mxbai-rerank-base-v2` 0.5B, `bge-reranker-v2-m3` 0.56B, `Qwen3-Reranker-0.6B`, `Qwen3-Reranker-8B`), and **generative 8B LLMs** (`Llama-3.1-8B`, `DeepSeek-R1-8B`, `Qwen3-8B`). Table 4 compares all **10** `FragSED` verifier models across these three model families under their optimal / locked configurations against the strongest external baselines across `Event2012`, `Event2018`, and their cross-corpus averages (`Pooled-27 HO` and `Pooled-37 Avg`), while Figure 4 and Table 5 contrast exact token usage and verified zero-cache cold runtime (`0` cache hits on every model).

**Table 4: Cross-model detection stability across all 10 `FragSED` verifiers spanning three model families (`AMI / NMI / ARI` in %). All 10 `FragSED` verifiers match or surpass `RagSEDE (32B)` on two-dataset `Pooled-27 HO` AMI and exceed `HISEvent` on both `Pooled-27 HO` AMI and ARI. Best results are bold and second-best per column are italicized.**

| Model / Baseline | Model Type / Backbone | `Event2012` Full-21 | `Event2018` Full-16 | `Pooled-27` HO Avg | `Pooled-37` Avg |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `HISEvent` [4] | Unsup. `2D-SE` Baseline | 81.67 / 82.67 / 62.90 | 80.81 / 81.50 / 62.25 | 82.56 / 83.44 / 64.52 | 81.30 / 82.16 / 62.62 |
| `RPLM_SED^d` [11] | $M_0$ PLM Baseline | 86.33 / 87.86 / 82.19 | 75.38 / 75.94 / 67.31 | 81.00 / 82.44 / 74.44 | 81.59 / 82.70 / 75.76 |
| `RagSEDE` [12] | Unsup. `32B` RAG Baseline | 88.10 / 89.00 / 77.38 | 73.25 / 74.75 / 59.94 | 82.63 / 83.89 / 70.48 | 81.68 / 82.84 / 69.84 |
| `LHG (Llama3.1-8B)†` [20] | Unsup. 100%-Post Baseline | 83.79 / — / 74.83 | 81.29 / — / 76.07 | — | — |
| `FragSED × laya-multilingual` | Compact Decision (322M FP32) | 85.89 / 87.12 / 69.28 | 75.12 / 76.10 / 53.79 | 83.29 / 84.45 / 64.64 | 81.23 / 82.35 / 62.58 |
| `FragSED × clef-flash` | Compact Decision (9B NF4) | 86.86 / 87.99 / 71.65 | 75.89 / 76.85 / 57.57 | 84.33 / 85.42 / 68.95 | 82.12 / 83.17 / 65.56 |
| `FragSED × kev-9b` | Compact Decision (9B NF4) | 86.96 / 88.08 / 71.73 | 77.93 / 78.78 / 65.03 | 84.95 / 85.99 / 71.18 | 83.06 / 84.06 / 68.83 |
| `FragSED × mxbai-rerank-base-v2` | Cross-Encoder (0.5B FP16, `thr=0.85`) | 86.91 / 87.93 / 77.15 | 74.52 / 75.27 / 65.02 | 82.63 / 83.60 / 72.40 | 81.55 / 82.46 / 71.91 |
| `FragSED × bge-reranker-v2-m3` | Cross-Encoder (0.56B FP16, `thr=0.05`) | 88.17 / 89.18 / 77.88 | 79.36 / 80.14 / 70.28 | 86.31 / 87.23 / 77.68 | 84.36 / 85.27 / 74.60 |
| `FragSED × Qwen3-Reranker-0.6B` | Cross-Encoder (0.6B FP16, `thr=0.05`) | *90.41* / *91.24* / 83.79 | 81.42 / 82.11 / 74.48 | 87.51 / 88.33 / 79.97 | 86.52 / 87.29 / 79.76 |
| `FragSED × Qwen3-Reranker-8B` | Cross-Encoder (8B NF4, `thr=0.05`) | 90.37 / 91.20 / *84.14* | *82.59* / *83.20* / *77.27* | *88.35* / *89.10* / *82.86* | *87.01* / *87.74* / *81.17* |
| `FragSED × Llama-3.1-8B` | Generative LLM (8B NF4) | 90.14 / 90.98 / 83.80 | 75.60 / 76.29 / 60.10 | 85.18 / 85.98 / 76.02 | 83.86 / 84.63 / 73.55 |
| `FragSED × DeepSeek-R1-8B` | Generative LLM (8B GGUF) | 87.37 / 88.51 / 75.02 | 80.36 / 81.14 / 71.45 | 85.73 / 86.77 / 74.79 | 84.34 / 85.32 / 73.47 |
| **`FragSED × Qwen3-8B`** | **Generative LLM (8B API)** | **91.96 / 92.69 / 88.60** | **83.42 / 83.96 / 78.84** | **89.08 / 89.76 / 85.86** | **88.27 / 88.91 / 84.38** |

![Cross-model verification token usage and zero-cache cold runtime across all 10 verifiers](figures/fig_ch5_model_efficiency.png)
**Figure 4: Cross-model verification token consumption and zero-cache cold execution time across all 10 `FragSED` verifier models spanning Compact Decision, Cross-Encoder Reranker, and Generative LLM families (`0` cache hits verified on every run).**

**Table 5: Verification calls, token consumption, raw-post exposure, and verified zero-cache cold runtime (`0` cache hits) across all 10 `FragSED` verifier models.**

| `FragSED` Verifier Model | Execution Hardware & Precision | Calls (`Full-37`) | Tokens (`EN / FR / Total`) | Raw Exposed (`Shown %`) | Verif Cold (`Full-37`, s) | E2E Cold (`Full-37`, s) | E2E Cold (`3-Largest`, s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `laya-multilingual` (`322M`) | Colab Tesla T4 (`FP32`) | 785 | 56,965 / 82,633 / 139,598 | **1.20%** | **29.75s** | **223.57s** | **43.81s** |
| `clef-flash` (`9B`) | Colab Tesla T4 (`NF4`) | 779 | 102,651 / 144,273 / 246,924 | **1.20%** | 1,842.03s | 2,035.85s | 332.39s |
| `kev-9b` (`9B`) | Colab Tesla T4 (`NF4`) | **740** | 44,426 / 61,996 / **106,422** | **1.20%** | 1,300.35s | 1,494.17s | 392.71s |
| `mxbai-rerank-base-v2` (`0.5B`) | Colab Tesla T4 (`FP16`) | 1,339 | 233,489 / 382,518 / 616,007 | 4.05% | 67.10s | 260.92s | 46.74s |
| `bge-reranker-v2-m3` (`0.56B`) | Colab Tesla T4 (`FP16`) | 1,518 | 114,579 / 241,358 / 355,937 | 3.95% | 39.61s | 233.43s | 44.30s |
| `Qwen3-Reranker-0.6B` (`0.6B`) | Colab Tesla T4 (`FP16`) | 1,436 | 253,913 / 417,305 / 671,218 | 3.96% | 341.30s | 535.12s | 77.84s |
| `Qwen3-Reranker-8B` (`8B`) | Colab Tesla T4 (`NF4`) | 1,434 | 261,954 / 405,625 / 667,579 | 3.97% | 6,133.20s | 6,327.02s | 830.02s |
| `Llama-3.1-8B` (`8B`) | Colab Tesla T4 (`NF4`) | 1,820 | 260,805 / 289,513 / 550,318 | 4.13% | 4,925.66s | 5,119.48s | 715.15s |
| `DeepSeek-R1-8B` (`8B`) | Colab Tesla T4 (`Ollama GGUF`) | 2,759 | 320,488 / 511,068 / 831,556 | 4.00% | 966.12s | 1,159.94s | 174.66s |
| `Qwen3-8B` (`8B`) | SiliconFlow API + GTX 1650 Step-0 | 2,037 | 272,806 / 353,706 / 626,512 | 4.08% | 332.46s conc. (`1,532.31s` seq.) | 924.02s conc. (`2,123.87s` seq.) | 291.76s (`201.14s` verif) |

*Hardware & provenance note: On Colab `Tesla T4`, cold Step-0 (`embed + graph + 2D-SE`, excl. model load) takes `193.82s` across all `37` blocks and `38.51s` across the `3` largest blocks (`EN M_01`, `FR M_01`, `EN M_07`); on local `NVIDIA GeForce GTX 1650`, Step-0 takes `591.56s` (`90.62s` on the `3` largest blocks). For reference, literature-reported runtime on those same `3` largest blocks is `25,560s` for `RagSEDE (deepseek-r1:32b)` on `2×RTX 6000 Ada`, `24,540s` for `HISEvent`, and `3,120s` for `RagSEDE (gpt-4o-mini)` [12]. `DeepSeek-R1-8B` executes non-thinking JSON extraction via Ollama `generate_raw_prefill` (`0` parse errors; `0` thinking chars), while `Llama-3.1-8B` (`NF4`) records `11` parse fallbacks across `1,820` calls (`0.60%`) and all reranker / compact decision models record `0` parse errors. Fresh cold runs on `Qwen3-8B` and `Qwen3-Reranker-0.6B` differ by `<0.1%` (`4` and `1` calls; `<=0.01` ARI) from canonical archived runs due to single parse fallback/FP16 boundary ties; raw exposure `%` for `Qwen3-8B` reflects canonical `all_shown` logs (`4.08%`).*

**Cross-Model Stability & Token–Runtime Tradeoffs.** Tables 4–5 and Figure 4 highlight three practical strengths:
1. **Consistent Outperformance Across All Three Model Families:** Every `FragSED` verifier architecture transfers smoothly under the exact same pairwise protocol. Across all `10` evaluated models, `9/10` strictly surpass `RagSEDE (32B)` (`82.63`) on `Pooled-27 HO` AMI—ranging from compact `laya-multilingual` (`322M`, `83.29`) and `kev-9b` (`84.95`), peer `8B` LLMs `Llama-3.1-8B` (`85.18`) and `DeepSeek-R1-8B` (`85.73`), and multilingual `bge-reranker-v2-m3` (`86.31`), up to `Qwen3-Reranker-0.6B` (`87.51`, `p_holm=0.0013` vs. `RagSEDE`), **`Qwen3-Reranker-8B` (`88.35`)**, and **`Qwen3-8B` (`89.08`)**—while `mxbai-rerank-base-v2` matches `RagSEDE` on AMI (`82.63`) and beats it on ARI (`72.40` vs. `70.48`), and all `10/10` models surpass `HISEvent` on both `Pooled-27 HO` AMI and ARI (`64.64–85.86` vs. `64.52`). Notably, using the exact same `Llama-3.1-8B` backbone as `LHG (Llama3.1-8B)` (`83.79 / 74.83` on `Event2012`), `FragSED × Llama-3.1-8B` reaches **`90.14 / 83.80`** (`+6.35` AMI / `+8.97` ARI) while exposing only `4.13%` of unique stream posts; whereas English-centric `Llama-3.1-8B` lags on French `Event2018` (`75.60`), `DeepSeek-R1-8B` delivers balanced bilingual quality (`80.36 / 71.45` French) in `966.12s` via Ollama.
2. **Clear Quality–Token–Latency Pareto Choices & Reranker Scaling:** Scaling the Qwen3 cross-encoder from `0.6B` to `8B` (`Qwen3-Reranker-8B`) yields consistent gains on `Pooled-27 HO` (**`+0.84` AMI / `+2.89` ARI**) and especially French `Event2018` (`+1.17` AMI / `+2.79` ARI) with `0` completion tokens and `29.6%` fewer calls than generative `Qwen3-8B` (`1,434` vs. `2,037`), though single-card T4 `NF4` dequantization increases verification latency (`6,133.20s` vs. `341.30s` for `0.6B` `FP16`). Meanwhile, `bge-reranker-v2-m3` establishes an attractive low-latency operating point, finishing all `37` blocks of neural verification in just **`39.61s`** (`355,937` tokens, `-43.2%` tokens vs. `Qwen3-8B`) at **`86.31 / 87.23 / 77.68`** `Pooled-27 HO`; `laya-multilingual` pushes speed further (`29.75s` verif / `223.57s` E2E), `kev-9b` minimizes tokens (**`106,422`** tokens, `-83.0%` vs. `Qwen3-8B`), and `mxbai-rerank-base-v2`'s threshold sensitivity (`32.74` French AMI at uncalibrated `thr=0.05` vs. `74.52` at leak-free `Dev-10` selected `thr=0.85`) confirms the practical value of our `Dev-10` calibration protocol across distinct score distributions.
3. **Minimal Text Exposure & Cold-Cache Speedup:** Even under unbounded operation, all `10` `FragSED` backends expose only **`1.20%–4.13%`** of unique raw stream posts to the verifier (`1.20%` on compact decision models, `3.95%–4.13%` on rerankers and 8B LLMs), and resolve all `3` largest open-set blocks (`19,356` posts total) in `43.81s–830.02s` end-to-end locally on one Colab `Tesla T4` versus `25,560s` (`RagSEDE 32B`) and `3,120s` (`RagSEDE gpt-4o-mini`) reported in prior literature [12].

---

## 6. Limitations, Ethics, Reproducibility & Conclusion

**Limitations and Future Work.** First, Step-2 unions in `CleanConstraintDSU` remain online and irreversible; while calibrated gating confines net regressions vs. Step-0 to `2/27` held-out blocks (`Event2018 M_09` peaking under `strict`), introducing bounded reversible split-back over large merged components is an important extension. Second, our pre-call budget gate (`ceil(UTF-8 bytes/2)+48+32`) is a conservative empirical guard (`0/37` recorded overshoots across all evaluated blocks) rather than a server-clamped worst-case bound since requests permit `max_tokens=384` beyond `reserve=32`; enforcing a hard ceiling in production requires bounding chat-template tokenization and clamping server `max_tokens` to remaining headroom. Third, our cross-day prototype linker operates at zero tokens as a modular baseline; integrating structural-entropy inheritance and forgetting (`RagSEDE` [12]) over `FRAG-SED` fragments naturally extends the framework to full social event evolution tracking. Fourth, Track B 4-bit NF4 transfers (`kev-9b`, `clef-flash`) omit dedicated `Dev-10` search; per-architecture prefix calibration should raise their accuracy further. Finally, Step-0 exact kNN scales quadratically in block size ($\Theta(N_t^2 d)$) on CPU/GPU; scaling cleanly to $N_t > 10^5$ requires drop-in ANN indexing (`FAISS`).

**Ethical Considerations and Reproducibility.** All experiments use standard research benchmarks (`Event2012` [13], `Event2018` [14]) without redistributing raw user tweets or API secrets. Under API deployment, only `1.70%–4.08%` of unique raw posts appear in verifier prompts while `QueryAnonymizer` supports `100.00%` redaction of surface names, hashtags, mentions, URLs, and years (`84.87` HO AMI). All local `2D-SE` hashes, `CleanConstraintDSU` replay logs, pre-call `TokenLedger` archives, and 37-block audit tables are provided for full verification.

**Conclusion.** `FRAG-SED` shows that elevating selective neural verification from individual posts to **compact medoids-only structural fragments** yields strong accuracy gains over block-wise aligned baselines (`89.08 / 89.76 / 85.86` `Pooled-27` HO; `91.93 / 92.51 / 86.60` with `BAAI/bge-m3 × Qwen3-Reranker-0.6B`), empirical zero-overshoot budget control (`88.26` HO AMI at `` `$0.012` `` calculated API cost with `0/37` recorded overshoots), low raw-text exposure (`4.08%`), broad compatibility across all `10` evaluated verifiers spanning three model families, and order-of-magnitude cold-cache acceleration (`291.76s` concurrent local+API / `43.81s–830.02s` locally on Colab T4 on the `3` largest blocks, alongside archival `470.74s` sequential-API hybrid 3-block runs vs. literature-reported `25,560s` for `RagSEDE 32B` on dual RTX 6000 Ada).

---

## References

[1] James Allan. 2002. *Topic Detection and Tracking: Event-Based Information Organization*. Springer Science & Business Media.  
[2] Farzindar Atefeh and Wael Khreich. 2015. A survey of techniques for event detection in Twitter. *Computational Intelligence* 31, 1 (2015), 132–164.  
[3] Yuwei Cao, Hao Peng, Jia Wu, Yingtong Dou, Jianxin Li, and Philip S. Yu. 2021. Knowledge-preserving incremental social event detection via heterogeneous GNNs. In *Proceedings of the Web Conference 2021 (WWW '21)*. ACM, 3383–3395.  
[4] Yuwei Cao, Hao Peng, Zhengtao Yu, and Philip S. Yu. 2024. Hierarchical and incremental structural entropy minimization for unsupervised social event detection. In *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI '24)*, Vol. 38. 8255–8264.  
[5] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. 2019. BERT: Pre-training of deep bidirectional transformers for language understanding. In *NAACL-HLT 2019*. 4171–4186.  
[6] Martin Ester, Hans-Peter Kriegel, Jörg Sander, and Xiaowei Xu. 1996. A density-based algorithm for discovering clusters in large spatial databases with noise. In *KDD '96*. 226–231.  
[7] Mateusz Fedoryszak, Brent Frederick, Vijay Rajaram, and Changtao Zhong. 2019. Real-time event detection on social data streams. In *KDD '19*. ACM, 2774–2782.  
[8] Yuanyuan Guo, Zehua Zang, Hang Gao, Xiao Xu, Rui Wang, Lixiang Liu, and Jiangmeng Li. 2024. Unsupervised social event detection via hybrid graph contrastive learning and reinforced incremental clustering. *Knowledge-Based Systems* 284 (2024), 111225.  
[9] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, et al. 2020. Retrieval-augmented generation for knowledge-intensive NLP tasks. In *NeurIPS '20*, Vol. 33. 9459–9474.  
[10] Angsheng Li and Yicheng Pan. 2016. Structural information and dynamical complexity of networks. *IEEE Transactions on Information Theory* 62, 6 (2016), 3290–3339.  
[11] Pu Li, Xiaoyan Yu, Hao Peng, Yantuan Xian, Linqin Wang, Li Sun, Jingyun Zhang, and Philip S. Yu. 2024. Relational prompt-based pre-trained language models for social event detection. *ACM Transactions on Information Systems (TOIS)* 43, 1 (2024), 1–43.  
[12] Qitong Liu, Hao Peng, Zuchen Li, Xihang Meng, Ziyu Yang, Jiting Li, Li Sun, and Philip S. Yu. 2026. Effective and unsupervised social event detection and evolution via RAG and structural entropy. In *Proceedings of the ACM Web Conference 2026 (WWW '26)*. ACM, 12 pages (`arXiv:2601.12035v1`).  
[13] Andrew J. McMinn, Yashar Moshfeghi, and Joemon M. Jose. 2013. Building a large-scale corpus for evaluating event detection on Twitter. In *CIKM '13*. ACM, 409–418.  
[14] Béatrice Mazoyer, Julia Cagé, Nicolas Hervé, and Céline Hudelot. 2020. A French corpus for event detection on Twitter. In *LREC '20*. ELRA, 6220–6227.  
[15] Bang Liu, Fred X. Han, Di Niu, Linglong Kong, Kunfeng Lai, and Yu Xu. 2020. Story forest: Extracting events and telling stories from breaking news. *ACM Transactions on Knowledge Discovery from Data (TKDD)* 14, 3, Article 31 (2020), 1–28 (`doi:10.1145/3381754`).  
[16] AI Meta Llama Team. 2024. The Llama 3 herd of models. `arXiv:2407.21783` [cs.AI].  
[17] Hao Peng, Jianxin Li, Qiran Gong, Yangqiu Song, Yuanxing Ning, Kunfeng Lai, and Philip S. Yu. 2019. Fine-grained event categorization with heterogeneous graph convolutional networks. In *IJCAI '19*. 3238–3245.  
[18] Hao Peng, Jianxin Li, Yangqiu Song, Renyu Yang, Rajiv Ranjan, Philip S. Yu, and Lifang He. 2021. Streaming social event detection and evolution discovery in heterogeneous information networks. *ACM TKDD* 15, 5 (2021), 1–33.  
[19] Hao Peng, Ruitong Zhang, Shaoning Li, Yuwei Cao, Shirui Pan, and Philip S. Yu. 2022. Reinforced, incremental and cross-lingual event detection from social messages. *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)* 45, 1 (2022), 980–998.  
[20] Zitai Qiu, Rongwei Xu, Congbo Ma, Shan Xue, Jian Yang, Guanfeng Liu, Quan Z. Sheng, Amin Beheshti, and Jia Wu. 2026. LHG: LLM-enhanced and heterogeneous graph-induced for unsupervised social event detection. In *Proceedings of the ACM Web Conference 2026 (WWW '26)*. ACM, 3612–3623 (`https://doi.org/10.1145/3774904.3792137`).  
[21] Jiaqian Ren, Lei Jiang, Hao Peng, Yuwei Cao, Jia Wu, Philip S. Yu, and Lifang He. 2022. From known to unknown: Quality-aware self-improving graph neural network for open set social event detection. In *CIKM '22*. ACM, 1696–1705.  
[22] Nils Reimers and Iryna Gurevych. 2019. Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In *EMNLP-IJCNLP '19*. 3982–3992.  
[23] Nguyen Xuan Vinh, Julien Epps, and James Bailey. 2009. Information theoretic measures for clusterings comparison: Is a correction for chance necessary? In *ICML '09*. 1073–1080.  
[24] Ziyun Xu, Chengyu Wang, Minghui Qiu, Fuli Luo, Runxin Xu, Songfang Huang, and Jun Huang. 2023. Making pre-trained language models end-to-end few-shot learners with contrastive prompt tuning. In *WSDM '23*. ACM, 438–446.  
[25] Xiaoyan Yu, Jiaqian Ren, Lei Jiang, Hao Peng, Zhifeng Hao, Li Sun, Kun Peng, Liehuang Zhu, and Philip S. Yu. 2025. PromptSED: An evolving topic-enhanced prompting framework for incremental social event detection. *Neural Networks* (2025), 107772.  
[26] Xiaoyan Yu, Yifan Wei, Shuaishuai Zhou, Zhiwei Yang, Li Sun, Hao Peng, Liehuang Zhu, and Philip S. Yu. 2025. Towards effective, efficient and unsupervised social event detection in the hyperbolic space. In *AAAI '25*, Vol. 39. 13106–13114.  
[27] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, et al. 2025. Qwen3 technical report. `arXiv:2505.09388`.  
[28] Yuwei Zhang, Zihan Wang, and Jingbo Shang. 2023. ClusterLLM: Large language models as a guide for text clustering. In *EMNLP '23*. ACL (`https://aclanthology.org/2023.emnlp-main.858/`).  
[29] Vijay Viswanathan, Kiril Gashteovski, Carolin Lawrence, Tongshuang Wu, and Graham Neubig. 2024. Large language models enable few-shot clustering. *Transactions of the Association for Computational Linguistics (TACL)* 12 (2024), `arXiv:2307.01850`.  
[30] Zitai Qiu, Congbo Ma, Jia Wu, and Jian Yang. 2025. Text is all you need: LLM-enhanced incremental social event detection. In *ACL '25 (Volume 1: Long Papers)*. 4666–4680.  
[31] Congbo Ma, Yuxia Wang, Jia Wu, Jian Yang, Jing Du, Zitai Qiu, Qing Li, Hu Wang, and Preslav Nakov. 2025. Explicit and implicit data augmentation for social event detection. In *ACL '25 (Volume 1: Long Papers)*. 8402–8415.  
[32] I-Fan Lin, Faegheh Hasibi, and Suzan Verberne. 2026. LLMs enable bag-of-texts representations for short-text clustering (`LeBoT`). In *ACL '26 (Volume 1: Long Papers)*. 6432–6447 (`https://aclanthology.org/2026.acl-long.291/`).  
[33] Zitai Qiu, Congbo Ma, Jia Wu, and Jian Yang. 2024. An efficient automatic meta-path selection for social event detection via hyperbolic space (`GraphHAM`). In *Proceedings of the ACM Web Conference 2024 (WWW '24)*. ACM, 2519–2529 (`https://doi.org/10.1145/3589334.3645526`).

---

## Appendices & Supplementary Materials

### Appendix A1: Glossary of Notations & Worked 6-Node Graph Reconstruction

| Notation | Definition |
| :--- | :--- |
| $S = \{M_1, \dots, M_T\}$ | Chronological open-set daily social message blocks ($\lvert M_t \rvert = N_t$) |
| $\mathbf{e}_i \in \mathbb{S}^{d-1}$ | L2-normalized unit sentence embedding of message $m_i$ |
| $G_t = (V_t, E_t, w)$, $\alpha$ | Multi-view directed-union top-$k$ kNN + IDF/cosine-gated attribute graph ($\alpha=0.50$) |
| $k_{\text{knn}}, \tau_{\text{knn}}$ | Per-node kNN neighbor count (`15`) and similarity cutoff (`0.50` exp. default; `0.25` fn fallback) |
| $H^{\mathcal{T}}(G_t)$, $\Pi_0$, $m_0$ | 2D Structural Entropy, Step-0 initial fragment partition, and initial fragment count |
| $m_{\text{split}}, \delta, \mathrm{sep}(R, P)$ | Minimum cluster size (`8`), separability threshold (`0.12`), and 2-means cosine separation |
| $B_{\text{total}}, \rho_s, \hat{T}_{\text{est}}, R_{\text{merge}}$ | Per-block `tokens/block` target, Step-1 ratio (`0.20`), pre-call UTF-8 token estimate, and rolled-over merge budget |
| $\theta_m, \theta_s, U(a), B_k(a), k, \tau_{\text{lo}}$ | Merge/split thresholds, anchor utility, top-$k$ candidate pack, pack width (`1`/`4`), cosine gate (`0.50`) |
| $N_{\text{CL}}[r], N_Q[r]$, `all_shown` | Transitive cannot-link / queried root sets in `CleanConstraintDSU`, and unique raw-post input mask |

**Worked 6-Node, 2-Event Graph Example (`frag_sed/graph.py` & `tests/test_frag_sed.py`).** To allow exact edge reconstruction, consider `6` chronologically ordered posts (`Event A = {0,1,2}`, `Event B = {3,4,5}`) under `knn_k=1, knn_sim_threshold=0.50, attr_alpha=0.50`:
- Embeddings: $\mathbf{e}_0=[1,0,0]$, $\mathbf{e}_1=[0.80,0.60,0]$, $\mathbf{e}_2=[0.40,0.916515,0]$, $\mathbf{e}_3=[0,0,1]$, $\mathbf{e}_4=[0,0.15,0.988686]$, $\mathbf{e}_5=[0,0.34,0.940425]$.
- Attributes: entities `([E1], [E1], [], [E2], [E2], [])`, hashtags `([T1], [T1], [T1], [], [T2], [T2])`, users `(U0, U1, U2, U0, U4, U5)`.
1. *Unilateral Top-$1$ Union `max(A, A^T)`:* $\cos(1, 2) = 0.8699 > \cos(0, 1) = 0.80$, so node `1` selects `2` as its unique neighbor; node `0` selects `1` (`0.80 >= 0.50`). Because $W_{\text{sem}} = \max(A, A^\top)$, edge `(0, 1)` receives semantic weight **`0.80`**.
2. *Cosine-Gated Attribute Suppression:* Posts `0` and `3` share user `U0` within window $h=6$, yet $\cos(0, 3) = 0.0 < s_{\min} = 0.05$, so `W_attr(0, 3) = 0.0` (blocking cross-event noise).
3. *Multi-Attribute IDF Weighting on `(0, 1)`:* `E1` occurs $m=2$ times (`w_ent=1.0 -> 1.0/log2(4) = 0.5000`); `T1` occurs $m=3$ times (`w_tag=1.2 -> 1.2/log2(5) = 0.5168`). Summing and modulating by $\cos(0, 1)=0.80$ yields $W_{\text{attr}}(0, 1) = (0.5000 + 0.5168)\times 0.80 = 0.81345$, giving combined edge weight $w(0, 1) = 0.80 + 0.50\times 0.81345 = \mathbf{1.2067}$. Solving `2D-SE` recovers `{0, 1, 2}` and `{3, 4, 5}` cleanly.

---

### Appendix A2: Master Configuration, Budget, Cost & `Dev-10` Objective Provenance Registry

**Table A1: Canonical Reproducibility Registry & `Dev-10` Objective Audit (`canonical Table 7B`).**

| Paper Label (`sys_id`) | Encoder | Verifier & Precision | `Dev-10` Obj. (Audit Status) | Budget Mode / Unit | Cost Basis (`Total Est.`) | Held-Out `P27` (`AMI/NMI/ARI`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Step0_2DSE` | MiniLM EN+FR | None (`B=0`) | Zero-Dev | `B=0` | Local CPU (`$0.000`) | 80.76 / 82.16 / 55.35 |
| `IB_cosine_best` | MiniLM EN+FR | Cosine `t=0.70` (`nosplit`) | 3-Met (`ami_nmi_ari`) | Heuristic | Local CPU (`$0.000`) | 86.56 / 87.37 / 76.28 |
| `Q_default` | MiniLM EN+FR | `Qwen3-8B` (`strict, k=4`) | **Zero-Dev** (`Dev-0`) | Unbounded API | Calc. API (`$0.051`) | 84.68 / 85.84 / 71.63 |
| `A1_reranker_def` | MiniLM EN+FR | `Qwen3-Reranker-0.6B` (FP16) | **Zero-Dev** (`Dev-0`) | Unbounded T4 | T4 Est. (`$0.016`) | 86.18 / 87.22 / 77.36 |
| `Q5_optimal` | MiniLM EN+FR | `Qwen3-8B` (`inc_story, k=1`) | **3-Met = 5-Met (`Unchanged`)** | Unbounded API | Calc. API (`$0.046`) | **89.08 / 89.76 / 85.86** |
| `R3_Q5_B5k_strict` | MiniLM EN+FR | `Qwen3-8B` (`inc_story, k=1`) | `Q5_optimal` frozen | **Pre-Call Est. Gate `5k/blk`** (`0/37` over) | Calc. API (`$0.012`) | **88.26 / 89.01 / 84.16** |
| `R3_Q5_B10k_strict` | MiniLM EN+FR | `Qwen3-8B` (`inc_story, k=1`) | `Q5_optimal` frozen | **Pre-Call Est. Gate `10k/blk`** (`0/37` over) | Calc. API (`$0.021`) | 88.97 / 89.65 / 85.73 |
| `R3_Q5_B20k_strict` | MiniLM EN+FR | `Qwen3-8B` (`inc_story, k=1`) | `Q5_optimal` frozen | **Pre-Call Est. Gate `20k/blk`** (`0/37` over) | Calc. API (`$0.028`) | 89.06 / 89.72 / 85.85 |
| `Q5_B5k` / `Q5_B10k` / `Q5_B20k_sr10` | MiniLM EN+FR | `Qwen3-8B` (`inc_story, k=1`) | `Q5_optimal` frozen | Legacy Soft `tokens/blk` (`30,18,3/37`) | Calc. API (`$0.013–$0.030`) | 88.57 / 88.96 / 89.05 |
| `E5_reranker` | MiniLM EN+FR | `Qwen3-Reranker-0.6B` (FP16) | Legacy **5-Met** (`thr=0.05`; 3-Met picks `0.01` at `87.67/88.40/82.26`) | Unbounded T4 | T4 Est. (`$0.014` on `E3`) | 87.51 / 88.33 / 79.97 |
| `L5_hyst` | MiniLM EN+FR | `laya-multilingual` (FP32) | Legacy **5-Met** (`Stage-1 0.70`, `L5_hyst`; `Stage-1 3-Met -> 0.60` `76.35`; `Stages 1–3 3-Met -> L3_tau0p70` `82.20`) | Unbounded T4 | Cached FP32 | 83.29 / 84.45 / 64.64 |
| `R2_bge_m3_cal_fragsed_e5` | `BAAI/bge-m3` | `Qwen3-Reranker-0.6B` (FP16) | `Dev-5` (`t=0.60`) + Frozen `E5` | Unbounded T4 | T4 Est. (`$0.014`) | **91.93 / 92.51 / 86.60** |
| `R2_bge_m3_cal_fragsed_q5` | `BAAI/bge-m3` | `Qwen3-8B` (`inc_story, k=1`) | `Dev-5` (`t=0.60`) + Frozen `Q5` | Unbounded API | Calc. API (`$0.122`) | 90.69 / 91.24 / 84.78 |
| `Q5_anon_pseudonym_balanced` | MiniLM EN+FR | `Qwen3-8B` (`balanced_subevent`) | **3-Met = 5-Met (`Unchanged`)** | Unbounded API | Calc. API (`$0.059`) | 84.87 / 85.79 / 75.28 |
| `Q5_anon_blind_strict` | MiniLM EN+FR | `Qwen3-8B` (`strict`) | **3-Met = 5-Met (`Unchanged`)** | Unbounded API | Calc. API (`$0.097`) | 81.51 / 82.97 / 62.67 |
| `R3_ev_{med2,med1,random,boundary}` | MiniLM EN+FR | `Qwen3-8B` (`wo_split, k=1`) | Representative-Policy Ablation | Unb / Pre-Call `10k, 5k` (`0/37`) | Calc. API (`$0.011–$0.025`) | `canonical Table 3B` (`79.33–89.03`) |
| `Ch5_peer_qwen3_reranker_8b` | MiniLM EN+FR | `Qwen3-Reranker-8B` (`nf4_bf16`, `thr=0.05`) | **3-Met (`ami_nmi_ari`)** | Unbounded T4 | Cold T4 (`0` hits, `6,327s` E2E) | **88.35 / 89.10 / 82.86** |
| `Ch5_peer_bge_reranker_v2_m3` | MiniLM EN+FR | `BAAI/bge-reranker-v2-m3` (`fp16`, `thr=0.05`) | **3-Met (`ami_nmi_ari`)** | Unbounded T4 | Cold T4 (`0` hits, `233s` E2E) | 86.31 / 87.23 / 77.68 |
| `Ch5_peer_mxbai_rerank_base_v2` | MiniLM EN+FR | `mxbai-rerank-base-v2` (`fp16`, `thr=0.85`) | **3-Met (`ami_nmi_ari`)** | Unbounded T4 | Cold T4 (`0` hits, `261s` E2E) | 82.63 / 83.60 / 72.40 |
| `Ch5_peer_deepseek_r1_8b` | MiniLM EN+FR | `deepseek-r1:8b` (`ollama_gguf`, `inc_story, k=1`) | Locked `Q5` Defaults | Unbounded T4 | Cold T4 (`0` hits, `1,160s` E2E) | 85.73 / 86.77 / 74.79 |
| `Ch5_peer_llama31_8b` | MiniLM EN+FR | `Meta-Llama-3.1-8B-Instruct` (`nf4_bf16`, `inc_story, k=1`) | Locked `Q5` Defaults | Unbounded T4 | Cold T4 (`0` hits, `5,119s` E2E) | 85.18 / 85.98 / 76.02 |

---

### Appendix B: Verbatim Verifier Prompts, Cross-Encoder Instruction & Anonymizer Rules

1. **Medoids-Only Prompt Template (`M=2, W=0, clean_empty_keywords=True`):**
   ```text
   Anchor Fragment (size=<|C_a|>):
     - <medoid_1 (<=140 chars)>
     - <medoid_2 (<=140 chars)>

   Candidate Fragments (IDs [1, ...]):
   Candidate [1] (size=<|C_1|>):
     - <medoid_1 (<=140 chars)>
     - <medoid_2 (<=140 chars)>

   <Rubric Tail>
   ```
2. **Verbatim `Qwen3-8B` System Rubrics:**
   - **`inclusive_story` (Primary `Dev-10` Winner):** `"You adjudicate whether social-media event fragments belong to the same developing real-world event or storyline.\nNote: Initial fragments are often over-split across sub-topics, reactions, retweets, or follow-up updates of one event.\nRules:\n- MATCH every candidate fragment that plausibly belongs to the same developing real-world event or storyline as the Anchor Fragment.\n- Reject ONLY clearly separate, unrelated incidents.\nOutput strictly valid JSON: {\"matches\": [<int id>, ...]} (empty list [] if none match)."`
   - **`balanced_subevent` (`Dev-10` Winner under Pseudonym Anonymization):** `"MATCH when a candidate fragment covers the same specific real-world incident, match, announcement, disaster, or developing story as the Anchor Fragment, INCLUDING different sub-angles, live updates, public reactions, quotes, or distinct hashtags about that exact event. Do NOT match genuinely different events..."`
   - **`strict` (`Dev-0 Default` & Blind Anonymization Winner):** `"MATCH ONLY when a candidate fragment covers the exact same specific incident, match, announcement, disaster, or developing story as the Anchor Fragment. Do NOT match fragments that merely share a broad topic, generic hashtag, or the same public figure on separate occasions."`
   - **Native French (`prompt_lang="fr"`):** French translation of `inclusive_story` enforcing strict JSON `{"matches": [<int id>, ...]}`.
3. **Cross-Encoder Instruction (`Qwen3-Reranker-0.6B`, `EVENT_INSTRUCT`):** `"Judge whether the Document (Candidate Fragment) describes the EXACT SAME specific real-world event (same specific incident, match, announcement, disaster, or developing story) as the Query (Anchor Fragment). Answer yes ONLY if they refer to the exact same specific event; answer no if they merely share a broad topic, generic hashtag, or the same public figure on separate occasions."`
4. **`QueryAnonymizer` Scrubbing Specification (`frag_sed/anonymizer.py`):** Extracts dataset NER entities, hashtags, inline `@mentions`, URLs, proper nouns (preserving EN/FR stopwords/boilerplate), and 4-digit years strictly within shown query medoids, then applies accent-normalized longest-match substitution (`pseudonym` $\to$ `[ENT_1], #[TAG_1], [USER_1], [URL], [YEAR]`; `blind` $\to$ `[ENTITY], [HASHTAG], [USER], [URL], [YEAR]`), verified at `100.00%` surface masking across all `37` blocks.

---

### Appendix C: Track B Zero-Shot 4-Bit Transfer & Zero-Token Cross-Day Linking (`M_06+`)

**Table A2: Track B Zero-Shot NF4 Transfer (`kev-9b`, `clef-flash`) & Zero-Token Cross-Day Linking (`canonical Table 6`).**

| Model (`sys_id`) | Track / Prec | `Event2012` Full | `Event2018` Full | **`P27` HO Macro** | `P37` (Desc.) | Calls / Tokens | Cross-Day `Event2018` (`proto_attr@0.85`) | Cross-Day `Event2012` (`proto@0.90` / `@0.85`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Step0_2DSE` | Ref (CPU) | 82.77/84.32/57.78 | 73.17/74.23/46.90 | 80.76/82.16/55.35 | 78.62/79.96/53.08 | 0 / 0 | 79.24 / 46.90 | 86.29 / 39.43 |
| `L5_unified` (`322M`) | Track A (FP32) | 85.55/86.86/69.02 | 75.12/76.14/53.96 | 83.04/84.27/64.41 | 81.04/82.22/62.51 | 788 / 139,514 | 80.50 / 49.58 | 88.12 / 49.36 |
| `K3_kev_hyst` | Track B (NF4) | 86.96/88.08/71.73 | 77.93/78.78/65.03 | **84.95/85.99/71.18** | 83.06/84.06/68.83 | 740 / 106,422 | 83.26 / 66.95 | 88.96 / 50.75 |
| `K1_kev_wo_split` | Sensitivity (NF4) | 87.00/88.08/71.74 | 77.92/78.73/65.10 | 84.98/85.99/71.24 | 83.07/84.04/68.87 | 292 / 56,919 (`$0.049` T4) | 83.31 / 67.03 | 89.05 / 50.84 |
| `C3_clef_hyst` | Track B (NF4) | 86.86/87.99/71.65 | 75.89/76.85/57.57 | 84.33/85.42/68.95 | 82.12/83.17/65.56 | 779 / 246,924 | 82.05 / 59.93 | 88.79 / 51.21 |
| `E5_reranker` (`0.6B`) | Track A (FP16) | 90.41/91.24/83.79 | 81.42/82.11/74.48 | 87.51/88.33/79.97 | 86.52/87.29/79.76 | 1,437 / 671,756 | 83.89 / 65.73 | 91.21 / 73.92 |
| `Q5_optimal` (`Qwen3-8B`) | Track A (API) | 91.96/92.69/88.60 | 83.42/83.96/78.84 | **89.08/89.76/85.86** | 88.27/88.91/84.38 | 2,041 / 628,306 | **84.78 / 68.83** | **92.34 / 84.36** |

Zero-shot `K3_kev_hyst` significantly outperforms its source recipe `L5_hyst` (`+1.65` AMI, `p_holm=0.0208`), and zero-token cross-day linking over `Q5` fragments lifts global cross-day alignment to `84.78 / 68.83` (`Event2018`) and `92.34 / 84.36` (`Event2012`).

---

### Appendix D: Extended Sensitivity Grids (`Q5` Grid, 11-Point Step-0 Grid, `M_09` & Extended Diagnostics)

**Extended Diagnostics Summary (Supplementary Studies).** Additional controlled evaluations corroborate the main Chapter 5 findings:
- **Pre-Call Budget Frontier & Representative Policy (`figures/fig3_actual_token_frontier_and_controlled.png`, `canonical Table 3B`):** Holding `2D-SE`, utility scheduling, `k=1`, and `CleanConstraintDSU` fixed, `2-Medoid Fragment` (`89.03` HO AMI) significantly outperforms `1-Random Post` (`86.55`, `p_holm=0.0330`) and `1-Boundary Post` (`79.33`, collapsing monotonically across `5k -> 10k -> Unbounded`), while pre-call token gating eliminates per-block budget overshoots (`0/37` recorded across `5k`, `10k`, and `20k`).
- **Multilingual Encoders, Calibration Polarity & `100%` Anonymization (`figures/fig4_anisotropy_bgem3_polarity.png`, `figures/fig5_runtime_exposure_anonymization.png`):** Upgrading default MiniLM to `Dev-5`-calibrated `BAAI/bge-m3` with `Qwen3-Reranker-0.6B` achieves `91.93 / 92.51 / 86.60` `Pooled-27` HO (`raw p=2.97e-03`, `AMI p_holm=0.0297` vs. `bge-m3` Cosine-Best) and rescues `multilingual-e5-large` anisotropy (`2.79 -> 89.06` Full AMI). Under `100.00%` entity, hashtag, mention, URL, and year redaction (`QueryAnonymizer`), `balanced_subevent` retains `84.87` HO AMI (`+19.93` ARI over Step-0). For archival `3`-largest-block provenance (`figures/fig5_runtime_exposure_anonymization.png`), legacy sequential-API `Q5` measured `470.74s` end-to-end (`163.49s` at soft `5k`).

**Table A3: Extended `Qwen3-8B Q5` Hyperparameter & Position-Bias Grid (`Pooled-27` HO & Descriptive `P37`, `canonical Table 7`).**

| Variant | Setting / Stress Dimension | `Event2012` Full | `Event2018` Full | **`P27` HO Macro** | `P37` (Desc.) | Calls / Tokens | Net FS / FM Red. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q5_optimal` | Anchor (`inc_story, med=2, kw=0, k=1, tau=0.50`) | 91.96/92.69/88.60 | 83.42/83.96/78.84 | 89.08/89.76/85.86 | 88.27/88.91/84.38 | 2,041 / 628,306 | +35.79M / -5.00M |
| `Q5_kw2` / `Q5_kw5` | Summary Keywords (`max_keywords=2 / 5`) | 91.75 / 91.12 | 83.57 / 83.82 | 89.43 / 89.28 (ARI 86.78 / 85.64) | 88.21 / 87.97 | 2,196 / 2,157; 722k / 751k | `p_holm=1.000` vs. `kw=0` |
| `Q5_med1` / `Q5_med3` | Full Pipeline Medoids (`max_medoids=1 / 3`) | 91.38 / 91.88 | 80.35 / 83.59 | 87.80 / 89.24 (ARI 81.80 / 86.11) | 86.61 / 88.30 | 2,007 / 2,047; 498k / 743k | `med=1` hurts FR (`-3.07`) |
| `Q5_k2` / `Q5_k4` | Pack Window (`k=2` / `k=4 sim_desc`) | 90.82 / 89.79 | 81.62 / 83.20 | 88.09 / 88.44 (ARI 82.93 / 82.96) | 86.84 / 86.94 | 1,636 / 1,391; 549k / 490k | — |
| `Q5_k4_sim_asc` / `shuffle` | Position Bias (`k=4`) | 89.52 / 89.59 | 81.60 / 82.17 | 87.68 / 87.42 (ARI 80.27 / 79.49) | 86.10 / 86.38 | 1,408 / 1,393; 499k / 494k | `-0.77` / `-1.02` vs. `k=4` |
| `Q5_rubric_balanced_k1` / `strict` | Rubric at `k=1` (`balanced` / `strict`) | 91.32 / 86.46 | 83.30 / 77.47 | 88.90 / 84.67 (ARI 84.90 / 71.86) | 87.85 / 82.57 | 2,207 / 3,463; 732k / 1.05M | +32.22M / +5.74M |
| `Q5_tau0p45` / `Q5_tau0p55` | Cosine Gate ($\tau_{\text{lo}} = 0.45 / 0.55$) | 91.85 / 91.67 | 83.41 / 83.50 | 89.06 / 88.85 (ARI 85.68 / 85.09) | 88.20 / 88.14 | 2,591 / 1,718; 804k / 523k | Broad plateau |

**Table A4: 11-Point Step-0 Graph Sensitivity Grid (`k_knn, tau_knn, alpha`: `Step-0` vs. `+ Q5` vs. `+ E5`, `canonical Table 9`).**

| `(k_knn, tau_knn, alpha)` | Step-0 `Event2012` | Step-0 `Event2018` | Step-0 `P27` HO | **`+ Q5` `P27` HO** | `+ Q5` `P37` | `Q5` Calls / Tok | **`+ E5` `P27` HO** | `+ E5` `P37` | `E5` Calls / Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(10, 0.40, 0.50)` | 78.41/80.53/45.40 | 67.60/69.27/32.29 | 76.15/78.11/42.13 | 89.00/89.63/84.86 | 88.49/89.07/84.78 | 3,093 / 956k | 88.05/88.82/82.07 | 86.35/87.11/79.78 | 2,187 / 1.12M |
| `(10, 0.50, 0.50)` | 77.91/80.27/44.46 | 67.67/69.39/32.60 | 75.79/77.94/41.63 | 89.19/89.88/86.19 | 88.23/88.88/84.98 | 3,219 / 991k | 87.78/88.63/82.44 | 86.19/87.02/79.23 | 2,292 / 1.18M |
| `(10, 0.60, 0.50)` | 76.13/79.09/42.69 | 67.26/69.42/32.17 | 74.54/77.24/40.22 | **89.26/90.03/86.52** | 88.33/89.07/85.28 | 4,383 / 1.33M | 87.35/88.38/81.64 | 85.81/86.81/79.77 | 2,913 / 1.62M |
| `(15, 0.40, 0.50)` | 82.92/84.30/57.93 | 73.52/74.50/47.88 | 81.10/82.35/56.14 | 89.06/89.68/84.71 | 88.28/88.87/83.40 | 1,958 / 605k | **88.17/88.89/82.03** | **86.75/87.43/80.18** | 1,417 / 676k |
| **`(15, 0.50, 0.50)`** | 82.77/84.32/57.78 | 73.17/74.23/46.90 | 80.76/82.16/55.35 | 89.08/89.76/85.86 | 88.27/88.91/84.38 | 2,041 / 628k | 87.51/88.33/79.97 | 86.52/87.29/79.76 | 1,437 / 672k |
| `(15, 0.60, 0.50)` | 80.22/82.45/54.02 | 72.01/73.62/44.55 | 78.55/80.62/51.62 | 88.62/89.43/85.34 | 87.88/88.66/84.17 | 3,464 / 1.05M | 87.80/88.76/82.96 | 86.40/87.33/81.31 | 2,254 / 1.25M |
| `(25, 0.40, 0.50)` | 85.13/86.17/65.84 | 75.45/76.16/55.44 | 82.83/83.77/63.86 | 87.72/88.34/83.08 | 87.03/87.62/81.62 | 1,291 / 398k | 88.00/88.66/82.95 | 86.61/87.24/80.82 | 945 / 409k |
| `(25, 0.50, 0.50)` | 85.44/86.63/66.59 | 76.08/76.87/55.60 | 83.16/84.24/64.05 | 87.78/88.48/82.48 | 87.35/88.00/81.89 | 1,461 / 449k | 87.67/88.42/81.41 | 86.64/87.35/80.41 | 1,063 / 455k |
| `(25, 0.60, 0.50)` | 83.12/84.91/63.59 | 74.32/75.76/53.48 | 81.37/83.07/61.61 | 87.94/88.78/83.68 | 87.02/87.84/82.11 | 3,219 / 977k | 87.61/88.58/82.54 | 86.29/87.24/81.20 | 2,035 / 1.16M |
| `(15, 0.50, 0.00)` | 82.68/84.29/58.42 | 73.30/74.34/48.67 | 80.70/82.14/56.63 | 88.49/89.23/85.12 | 87.77/88.45/84.13 | 1,874 / 577k | 87.85/88.67/82.86 | 86.26/87.04/80.47 | 1,326 / 614k |
| `(15, 0.50, 1.00)` | 82.35/83.96/56.50 | 73.11/74.20/45.17 | 80.52/81.96/54.05 | 88.88/89.57/84.52 | 88.04/88.70/83.25 | 2,127 / 654k | 87.79/88.59/81.25 | 86.45/87.22/79.43 | 1,544 / 751k |

**Hard-Block `Event2018 M_09` ($K^*=31$) & Uncalibrated Budget Non-Monotonicity (canonical Table 9B).** On `Event2018 M_09`: `Step0_2DSE` (`K_f=40`: `71.27 / 43.32`), `Cosine-Best` (`K_f=29`: `79.05 / 73.90`), `Q_default` (`K_f=55`: `76.24 / 64.75`), `Q5_rubric_strict_k1` (`K_f=55`: `76.22 / 61.60`), `Q5_optimal` (`K_f=34`: `70.25 / 41.34`, `17/40` merges, `-1,696,203` FM), `K3_kev_hyst` (`79.07 / 72.96`), `Oracle Upper` (`82.83 / 81.85`). Uncalibrated `A1` ($\theta_m=0.50$) budget trajectory (`Pooled-27` HO) rises `B=2k: 84.76` $\to$ `B=5k: 86.04` $\to$ `B=10k: 86.21` $\to$ `B=20k: 86.49 / 78.16` before tail over-splits drop unbounded `A1` back to `86.18 / 77.36` (`880` split calls), whereas merge-only `B=20k` hits `86.50` and calibrated `E5` ($\theta_m=0.05$) scales monotonically (`87.22 -> 87.36 -> 87.47 -> 87.51`).

---

### Appendix E: Complete 37-Block Open-Set Benchmark (`Event2012` & `Event2018`, `AMI / NMI / ARI`)

**Table A5: `Event2012` Full `21` Open-Set Blocks (`M_01..M_21`).**

| Block (`N_t`) | `HISEvent` | `RPLM_SED^d` | `RagSEDE` | `Step-0` | `Cosine-Best` | `E5` (`0.6B`) | `Q5` Soft `5k` | **`Q5_optimal`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M_01` (8,722) | 44.00/45.00/8.00 | **91.00/91.00/96.00** | 53.00/55.00/27.00 | 37.89/40.62/2.64 | 52.35/54.15/20.47 | 69.52/70.78/55.46 | 47.08/49.28/12.48 | 83.15/83.81/80.78 |
| `M_02` (1,491) | 88.00/89.00/79.00 | 91.00/91.00/91.00 | **95.00/95.00/93.00** | 91.77/92.58/88.14 | 94.47/94.98/92.81 | 94.22/94.79/92.79 | 94.31/94.84/92.65 | 94.29/94.84/92.74 |
| `M_03` (1,835) | 94.00/94.00/95.00 | 93.00/93.00/94.00 | 95.00/95.00/94.00 | 90.66/91.48/74.28 | **95.99/96.32/96.81** | 95.39/95.78/95.94 | 95.58/95.93/96.34 | 95.34/95.73/96.10 |
| `M_04` (2,010) | 84.00/85.00/50.00 | 81.00/83.00/61.00 | 89.00/90.00/68.00 | 86.58/87.95/52.44 | 86.96/88.14/57.70 | **93.04/93.71/90.22** | 91.17/91.99/69.07 | 91.04/91.85/68.76 |
| `M_05` (1,834) | 85.00/86.00/62.00 | 84.00/85.00/74.00 | 93.00/93.00/90.00 | 87.61/88.62/71.29 | 89.76/90.52/82.32 | **93.94/94.42/94.13** | 91.72/92.35/87.95 | 92.29/92.87/88.47 |
| `M_06` (1,276) | 90.00/91.00/86.00 | 91.00/92.00/93.00 | **96.00/97.00/97.00** | 90.20/91.53/73.27 | 95.07/95.69/95.96 | 94.92/95.60/96.10 | 95.08/95.71/95.96 | 95.20/95.83/96.19 |
| `M_07` (5,278) | 68.00/70.00/27.00 | 88.00/88.00/91.00 | 73.00/75.00/26.00 | 68.51/70.76/18.32 | 74.15/75.84/33.78 | 87.07/87.89/74.70 | 86.74/87.60/79.60 | **92.15/92.63/92.70** |
| `M_08` (1,560) | 89.00/90.00/74.00 | 86.00/88.00/79.00 | 95.00/96.00/92.00 | 93.96/94.82/86.22 | **95.65/96.25/93.20** | 94.68/95.45/86.66 | 94.33/95.07/87.02 | 94.44/95.18/87.25 |
| `M_09` (1,363) | 88.00/89.00/65.00 | 91.00/92.00/95.00 | 90.00/91.00/65.00 | 89.80/91.12/64.55 | 92.07/93.04/70.85 | 96.56/96.99/**98.35** | **96.83/97.18**/97.98 | 96.73/97.10/98.10 |
| `M_10` (1,096) | 90.00/91.00/87.00 | 90.00/91.00/93.00 | 96.00/96.00/**97.00** | 91.44/92.47/80.35 | 95.86/96.33/96.56 | 95.69/96.20/96.67 | **96.09/96.54**/96.73 | 95.83/96.32/96.59 |
| `M_11` (1,232) | 82.00/84.00/62.00 | 87.00/88.00/91.00 | 94.00/95.00/96.00 | 82.73/84.76/43.96 | 93.55/94.18/95.93 | 92.82/93.55/95.45 | **94.41/94.97/96.79** | 94.14/94.73/96.63 |
| `M_12` (3,237) | 90.00/90.00/82.00 | 77.00/92.00/48.00 | 91.00/91.00/83.00 | 91.34/92.03/86.43 | **92.97/93.46/90.11** | 92.13/92.72/83.08 | 90.10/90.78/81.95 | 90.34/91.01/82.30 |
| `M_13` (1,972) | 78.00/79.00/46.00 | 91.00/91.00/**97.00** | 87.00/88.00/77.00 | 78.08/80.23/34.87 | 89.25/90.22/79.58 | 88.35/89.42/78.53 | 93.30/93.88/96.08 | **93.38/93.98**/96.11 |
| `M_14` (2,956) | 88.00/88.00/85.00 | 88.00/88.00/85.00 | 92.00/93.00/92.00 | 87.63/88.56/71.25 | **93.98/94.40/96.11** | 89.49/90.22/80.19 | 93.96/94.36/95.05 | 93.74/94.16/94.81 |
| `M_15` (2,549) | 72.00/74.00/27.00 | 82.00/83.00/78.00 | 91.00/**92.00/97.00** | 72.61/75.17/24.46 | 86.08/87.13/66.14 | 83.90/85.28/64.75 | 86.94/88.01/66.60 | **91.11**/91.82/88.88 |
| `M_16` (910) | 87.00/88.00/83.00 | 93.00/93.00/95.00 | 92.00/92.00/86.00 | 84.57/86.26/67.04 | 94.48/94.97/94.77 | **95.97/96.36/96.29** | 95.74/96.14/96.17 | **95.97/96.36/96.29** |
| `M_17` (2,676) | 81.00/82.00/56.00 | 86.00/86.00/89.00 | 93.00/93.00/95.00 | 82.28/83.53/46.67 | **95.52/95.79/97.81** | 94.91/95.22/97.32 | 90.63/91.18/89.40 | 90.46/91.03/89.23 |
| `M_18` (1,887) | 80.00/80.00/70.00 | 82.00/83.00/67.00 | 86.00/87.00/69.00 | 86.12/87.29/69.91 | 90.47/91.20/85.18 | 86.13/87.24/66.95 | 91.84/92.45/90.75 | **92.11/92.72/91.48** |
| `M_19` (1,399) | 87.00/88.00/63.00 | 90.00/91.00/90.00 | 89.00/90.00/76.00 | 85.60/86.90/59.97 | 90.65/91.38/76.31 | 92.41/93.01/90.84 | **93.01/93.51**/90.83 | 92.91/93.44/**90.96** |
| `M_20` (893) | 81.00/83.00/69.00 | 80.00/82.00/75.00 | 84.00/87.00/67.00 | 83.89/87.02/62.71 | 85.36/88.06/71.06 | **87.34/89.79/75.71** | 84.89/87.73/66.40 | 84.31/87.30/65.45 |
| `M_21` (2,411) | 69.00/70.00/45.00 | 71.00/74.00/44.00 | 76.00/78.00/38.00 | 74.87/77.04/34.61 | 77.72/79.49/46.19 | 80.06/81.67/49.36 | 81.77/83.22/69.58 | **82.28/83.66/70.78** |
| **Dev-5 (`M_01..M_05`)** | 79.00/79.80/58.80 | 88.00/88.60/83.20 | 85.00/85.60/74.40 | 78.90/80.25/57.76 | 83.90/84.82/70.02 | 89.22/89.89/**85.71** | 83.97/84.88/71.70 | **91.22/91.82**/85.37 |
| **HO-16 (`M_06..M_21`)** | 82.50/83.56/64.19 | 85.81/87.62/81.88 | 89.06/90.06/78.31 | 83.98/85.59/57.79 | 90.18/91.09/80.60 | 90.78/91.66/83.19 | 91.61/92.39/87.31 | **92.19/92.96/89.61** |
| **Full-21 Macro** | 81.67/82.67/62.90 | 86.33/87.86/82.19 | 88.10/89.00/77.38 | 82.77/84.32/57.78 | 88.68/89.60/78.08 | 90.41/91.24/83.79 | 89.79/90.60/83.59 | **91.96/92.69/88.60** |
| **Full-21 Micro** | 74.93/75.93/51.37 | 86.39/87.98/82.66 | 81.81/82.92/66.40 | 75.01/76.75/46.19 | 82.28/83.34/66.27 | 86.76/87.65/77.71 | 83.13/84.13/72.42 | **90.43/91.10/87.36** |

**Table A6: `Event2018` Full `16` Open-Set Blocks (`M_01..M_16`).**

| Block (`N_t`) | `HISEvent` | `RPLM_SED^d` | `RagSEDE` | `Step-0` | `Cosine-Best` | `E5` (`0.6B`) | `Q5` Soft `5k` | **`Q5_optimal`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M_01` (5,356) | 77.00/77.00/55.00 | **89.00/89.00/94.00** | 71.00/72.00/55.00 | 61.80/62.72/24.95 | 81.54/81.87/86.18 | 76.39/76.83/65.84 | 80.32/80.76/83.99 | 81.89/82.18/84.76 |
| `M_02` (3,186) | 79.00/80.00/67.00 | **84.00/84.00/89.00** | 76.00/77.00/68.00 | 61.63/62.99/31.65 | 74.24/74.90/68.74 | 72.42/73.32/67.27 | 70.63/71.54/64.00 | 77.55/78.13/76.60 |
| `M_03` (2,644) | 74.00/75.00/47.00 | 77.00/76.00/81.00 | 70.00/71.00/49.00 | 65.54/66.40/32.95 | 74.99/75.43/64.56 | 80.93/81.38/79.08 | 76.09/76.63/66.23 | **84.65/84.95/85.57** |
| `M_04` (3,179) | 72.00/73.00/46.00 | 75.00/75.00/64.00 | 69.00/71.00/65.00 | 62.29/63.46/26.87 | 72.57/73.18/53.48 | **76.55/77.18/72.52** | 72.99/73.71/59.26 | 76.04/76.60/61.03 |
| `M_05` (2,662) | 82.00/83.00/66.00 | 67.00/67.00/49.00 | 80.00/81.00/72.00 | 82.56/83.37/64.03 | 79.19/80.06/43.07 | 86.18/86.84/**78.62** | **86.43/87.00**/73.23 | 84.57/85.22/69.10 |
| `M_06` (4,200) | 83.00/83.00/61.00 | 72.00/73.00/60.00 | 77.00/78.00/66.00 | 75.66/76.48/51.51 | 77.38/77.96/59.32 | 85.45/85.86/86.36 | 85.41/85.85/87.65 | **87.23/87.57/89.96** |
| `M_07` (3,454) | 81.00/82.00/56.00 | 87.00/88.00/**92.00** | 71.00/72.00/59.00 | 74.53/75.38/44.66 | 85.55/85.96/83.41 | 86.74/87.16/85.51 | 87.57/87.94/89.15 | **88.09**/88.41/89.98 |
| `M_08` (2,257) | **90.00/90.00**/82.00 | 76.00/77.00/67.00 | 81.00/82.00/67.00 | 83.64/84.51/68.53 | 87.05/87.61/68.06 | 88.01/88.63/**84.80** | 87.63/88.20/83.94 | 87.32/87.87/83.75 |
| `M_09` (3,669) | 73.00/74.00/65.00 | 57.00/58.00/41.00 | 63.00/65.00/32.00 | 71.27/72.54/43.32 | 79.05/79.78/73.90 | 72.51/73.67/47.90 | **80.28/81.04/77.15** | 70.25/71.32/41.34 |
| `M_10` (2,385) | 80.00/81.00/51.00 | 75.00/77.00/55.00 | 74.00/76.00/57.00 | 80.87/82.05/63.59 | **82.51/83.39/75.99** | 80.85/82.00/70.01 | 80.42/81.45/73.33 | 81.51/82.47/75.15 |
| `M_11` (2,802) | 79.00/80.00/44.00 | 68.00/68.00/63.00 | 76.00/78.00/62.00 | 75.86/77.27/41.64 | 87.39/88.00/**86.68** | 87.51/88.14/86.42 | 86.43/87.12/83.95 | **88.09/88.67**/86.59 |
| `M_12` (2,927) | 88.00/89.00/**86.00** | 77.00/77.00/48.00 | 86.00/87.00/83.00 | 83.80/84.59/72.27 | 84.40/85.12/74.39 | 88.20/88.74/85.85 | 86.94/87.52/82.67 | **88.54/88.99**/85.96 |
| `M_13` (4,884) | **89.00/89.00/83.00** | 67.00/68.00/64.00 | 65.00/67.00/51.00 | 68.02/69.22/46.49 | 59.96/61.07/22.14 | 74.53/75.31/67.46 | 73.81/74.71/70.45 | 78.90/79.42/76.35 |
| `M_14` (3,065) | **89.00/90.00/80.00** | 70.00/70.00/50.00 | 71.00/73.00/64.00 | 77.11/78.00/57.07 | 75.15/75.92/43.02 | 80.19/80.92/68.23 | 80.76/81.49/69.38 | 80.69/81.30/68.35 |
| `M_15` (2,411) | 84.00/84.00/70.00 | 71.00/73.00/63.00 | 78.00/79.00/70.00 | 78.34/79.23/53.53 | 89.83/90.15/93.42 | 88.47/88.90/91.38 | 90.22/90.55/93.68 | **91.01/91.30/94.41** |
| `M_16` (1,107) | 73.00/74.00/37.00 | **94.00/95.00/97.00** | 64.00/67.00/39.00 | 67.77/69.50/27.39 | 85.96/86.69/89.69 | 77.82/78.84/54.40 | 86.14/86.86/89.68 | 88.40/88.92/92.59 |
| **Dev-5 (`M_01..M_05`)** | 76.80/77.60/56.20 | 78.40/78.20/75.40 | 73.20/74.40/61.80 | 66.76/67.79/36.09 | 76.51/77.09/63.21 | 78.49/79.11/72.67 | 77.29/77.93/69.34 | **80.94/81.42/75.41** |
| **HO-11 (`M_06..M_16`)** | 82.64/83.27/65.00 | 74.00/74.91/63.64 | 73.27/74.91/59.09 | 76.08/77.16/51.82 | 81.29/81.97/70.00 | 82.75/83.47/75.30 | 84.15/84.79/**81.91** | **84.55/85.11**/80.40 |
| **Full-16 Macro** | 80.81/81.50/62.25 | 75.38/75.94/67.31 | 73.25/74.75/59.94 | 73.17/74.23/46.90 | 79.80/80.44/67.88 | 81.42/82.11/74.48 | 82.00/82.65/77.98 | **83.42/83.96/78.84** |
| **Full-16 Micro** | 81.03/81.65/63.45 | 74.92/75.45/67.34 | 72.88/74.32/59.75 | 72.27/73.31/45.89 | 78.58/79.22/65.84 | 80.80/81.46/74.13 | 81.32/81.96/77.60 | **82.73/83.26/78.06** |
