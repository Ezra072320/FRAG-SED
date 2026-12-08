# FRAG-SED: Fragment-Level Selective Verification over Structural Entropy for Streaming Unsupervised Social Event Detection

> **Manuscript Status**: Complete English WWW '26-Aligned Draft (`Methodology`, `Experiments RQ1–RQ6`, `Tables 1–12`, `References`, `Appendices A–F`).  
> **Single Source of Truth**: Every number, $p$-value, token count, USD cost, exposure rate, and case replay metric in this manuscript is directly verified against [`PAPER_TABLES_CANONICAL.md`](PAPER_TABLES_CANONICAL.md), [`P0_P1_AUDIT_REPORT.md`](P0_P1_AUDIT_REPORT.md), and [`results/paper_diagnostics/`](results/paper_diagnostics/).

---

## Abstract

Streaming open-world Social Event Detection (SED) requires grouping continuous, noisy social message blocks into coherent event clusters without pre-training labels ($M_0$), known event counts ($K_t^*$), or excessive exposure of user text. Existing unsupervised graph methods such as structural-entropy minimization (`2D-SE` / `HISEvent`) avoid $M_0$ supervision but suffer severe **false-split fragmentation** across sub-events, paraphrases, and hashtags, whereas recent LLM-based SED frameworks either annotate every incoming post (`LHG`) or maintain evolving knowledge bases via repeated RAG-LLM classification (`RagSEDE`), incurring hours of inference per block. Conversely, naive active post-pair LLM verification scales quadratically and fails under tight token budgets.

We propose **`FRAG-SED`**, a base-partition-agnostic, fine-tuning-free framework that performs **fragment-level selective verification** above any unsupervised step-0 partitioner. By representing each candidate fragment with medoids-only summaries (`kw=0`, eliminating disjoint-keyword false negatives) under a unified dual-threshold verification interface $\mathcal{Q}_{\theta_m, \theta_s}$, affirming a single merge between two pure fragments $(a, b)$ resolves $a \cdot b$ false splits in one call, while utility-prioritized scheduling $U(a)$ and a transitive `CleanConstraintDSU` preserve anytime budget safety. Under strict leak-free calibration (`Dev-10` $\to$ `Pooled-27 HO` across English `Event2012` and French `Event2018`, `98,775` open-set posts), zero-$M_0$ `FRAG-SED × Qwen3-8B` achieves **`89.08 / 89.76 / 85.86`** (`AMI / NMI / ARI`, `%`) on `Pooled-27 HO` and **`88.27 / 88.91 / 84.38`** across all `37` blocks at a total API cost of only `` `$0.046` `` USD (`$0.013` under a `5k` budget at `88.57` AMI), significantly outperforming unsupervised `RagSEDE` (`+6.45 AMI / +15.38 ARI`, `p_holm=3.02e-04`), `HISEvent` (`+6.52 AMI`, `p_holm=0.0013`), and $M_0$-supervised `RPLM_SED^d` (`+8.08 AMI`, `p_holm=6.88e-06`). Moreover, upgrading step-0 sentence embeddings to `BAAI/bge-m3` lifts local `0.6B` cross-encoder `E5` to a new overall peak of **`91.93 / 92.51 / 86.60`** `Pooled-27 HO` (`93.67 / 93.93 / 90.98` on French `Event2018 HO-11`, beating calibrated `bge-m3` cosine merging, `p_holm=0.0297`). Across all `98,775` posts, `FRAG-SED` exposes only **`4.08%`** micro (`2.13%` without split; `1.70%` at `5k` budget) of raw posts while net-improving **`+45,479`** unqueried posts (`+16.71` $\Delta\text{Micro-B}^3$), and accelerates 3-block cold-cache end-to-end execution by **`54.3× / 6.6×`** (`470.74s` total vs. `RagSEDE` `deepseek-r1:32b` `25,560s` / `gpt-4o-mini` `3,120s`; `156.3× / 19.1×` at `163.49s` for `Q5_B5k` and `233.8× / 28.5×` at `109.35s` for 0.6B Reranker `E3` on T4).

**CCS Concepts:** • **Information systems** $\to$ *Clustering*; *Social networks*; • **Computing methodologies** $\to$ *Artificial intelligence*.

**Keywords:** Social Event Detection, Structural Entropy, Selective Verification, Large Language Models, Cross-Encoder Reranking, Budgeted Streaming Clustering

---

## 1. Introduction

Social media platforms generate high-throughput, informal, and heterogeneous message streams around breaking real-world events [1, 14]. Streaming **Social Event Detection (SED)** aims to partition each incoming message block $M_t$ into clusters corresponding to distinct events, enabling disaster response, public-opinion monitoring, and downstream event evolution analysis [2, 12, 18]. In realistic open-world deployment, new events emerge continuously with unknown cardinality $K_t^*$, varying from dominant headline stories to small long-tail incidents, and without human-annotated historical blocks ($M_0$) [3, 4].

Recent SED research spans three paradigms, each facing critical structural or economic bottlenecks under open-world streams:

1. **Supervised & Few-Shot GNN/PLM Methods** (`KPGNN` [3], `QSGNN` [21], `FinEvent` [19], `GraphHAM` [20], `RPLM-SED` [11], `CP-Tuning` [24], `PromptSED` [25]) construct heterogeneous message graphs or prompt-tuned encoders using labeled initial blocks $M_0$. While strong when event distributions resemble $M_0$, their performance degrades sharply on unseen languages, domain shifts, or zero-label cold starts (e.g., `RPLM_SED^d` drops from `86.33` AMI on English `Event2012` to `75.38` on French `Event2018`, and `PromptSED*` reaches `61.88` on `Event2018`).
2. **Unsupervised Structural-Entropy & Hyperbolic Graph Methods** (`HISEvent` [4], `HyperSED` [26]) remove $M_0$ label dependence by clustering multi-view kNN graphs via structural entropy minimization [10] or hyperbolic geometry. However, because sparse graph neighborhoods favor local high precision over global recall, single-pass `2D-SE` produces hundreds of fractured pure clusters per block—suffering massive **false-split errors** across paraphrases, distinct hashtags (`#debate2012` vs. `#presidentialdebate`), and bilingual reactions (Step-0 `2D-SE` achieves `80.76` AMI but only `55.35` ARI on `Pooled-27 HO`). Meanwhile, exhaustive hierarchical message reconstruction in `HISEvent` requires hours on large blocks (`15,360s` on `Event2012 M_01` [12]).
3. **LLM-Enhanced Unsupervised SED (`LHG` [20], `RagSEDE` [12])** — Very recently, two concurrent WWW '26 frameworks incorporate LLMs into unsupervised SED. `LHG` [20] prompts `Llama3.1-8B` on *100% of raw posts* to generate category pseudo-labels for hyperbolic triplet learning, while `RagSEDE` [12] reduces post count via Key Message Sampling (`KMS`) and runs RAG-grounded classification (`Evaluation-LLM` + `Detection-LLM`) over an evolving keyword knowledge base. Yet per-post/per-anchor LLM generation still demands thousands of queries (`25,560s` across the three largest blocks for local `deepseek-r1:32b`, or `3,120s` via `gpt-4o-mini` in `RagSEDE` [12]; `20,736s` on $M_0$ for `LHG` [20]), exposes large fractions of stream text, and provides no budget-anytime mechanism when API allowances are tight.

Conversely, simply asking an LLM to adjudicate raw *post pairs* (`ClusterLLM` [28]) misses the geometric structure of fragments: verifying one post pair resolves only $1$ pairwise edge at a time, and naive transitive closure over noisy post-pair decisions causes catastrophic cluster collapse ("snowball false merges").

```mermaid
flowchart LR
    M["Streaming Block M_t (Unknown K_t*, Zero M_0)"] --> S0["Step 0: Pluggable Partitioner (Default 2D-SE, spherical_kmeans, hdbscan)"]
    S0 --> Gate{"Dual Budget B_total > 0?"}
    Gate -- "No (B=0)" --> Out["Output Step-0 Labels"]
    Gate -- "Yes" --> S1["Step 1: Conditional & Hysteresis Split Refinement (sep >= delta, theta_s <= theta_m)"]
    S1 -->|"Pure Cohesive Fragments + D_CL"| Roll["Unused Split Budget Rollover -> R_merge"]
    Roll --> S2["Step 2: Utility U(a) Packing (k=1) + CleanConstraintDSU Merge"]
    S2 --> Summ["Medoids-Only Summary (med=2, kw=0)"]
    Summ --> Verifier["Unified Verifier Q_{theta_m,theta_s} (Qwen3-8B / Reranker / System-1)"]
    Verifier -->|"Match (Accept Union)"| Update["O(d) Prototype Update -> Resolves a*b False Splits"]
    Verifier -->|"Reject / Error"| CL["Transitive N_CL / Parse-Error Isolation"]
    Update --> S2
    CL --> S2
    S2 --> OutF["Step 3: Compaction & Final Event Clusters + Exposure Mask all_shown"]
```
**Figure 1: Overall `FRAG-SED` closed-loop architecture.** *Rather than querying raw posts ($O(1)$ pairs per call) or full streams (100% exposure), `FRAG-SED` operates on structural-entropy fragments: affirming one merge between fragments of sizes $a$ and $b$ eliminates $a \cdot b$ false splits in a single call, exposes only `4.08%` of raw posts (`2.13%` without Step-1 splitting), and guarantees anytime consistency under arbitrary budget interruptions via `CleanConstraintDSU`.*

**Our Insight & Contributions.** We observe that unsupervised structural-entropy clustering (`2D-SE`) already isolates high-purity event cores whose residual error is overwhelmingly **over-fragmentation** rather than impure mixing. Treating fragments—not individual posts—as the atomic unit of neural verification transforms the information-theoretic efficiency of LLM/Cross-Encoder adjudication: affirming a single link between fragments of sizes $a$ and $b$ resolves $a \cdot b$ false-split pairs simultaneously, while compact **medoids-only** summaries (`kw=0`) cut prompt length by `12.9%–43.0%` and remove a subtle false-negative bias caused by disjoint surface keywords. Building on this insight, **`FRAG-SED`** makes three contributions:

- **C1 — Fragment-Level Selective Verification with Super-Linear Pairwise Leverage:** We formulate `FRAG-SED`, an open-world, fine-tuning-free pipeline coupling pluggable Step-0 clustering with medoids-only fragment summarization, conditional/hysteresis Step-1 splitting ($\theta_s \le \theta_m$), utility-prioritized scheduling $U(a)$, unused split-budget rollover, and a transitive `CleanConstraintDSU` that guarantees parse-error isolation and anytime consistency. Across `37` blocks, `Q5_optimal` eliminates `+35,793,460` net false-split pairs (`17,537` pairs/call; `32,065` without Step 1) and improves **`+45,479`** net unqueried posts (`+16.71` $\Delta\text{Micro-B}^3$).
- **C2 — Leak-Free Empirical Dominance, Efficiency & Causal Attribution:** Evaluating under strict prefix-only calibration (`Dev-10` $\to$ `Pooled-27 HO` over `98,775` posts), `FRAG-SED × Qwen3-8B` achieves **`89.08 / 89.76 / 85.86`** (`Pooled-27 HO`) and **`88.27 / 88.91 / 84.38`** (`Full-37`) at `` `$0.046` `` USD total—significantly beating `RagSEDE` (`+6.45` AMI / `+15.38` ARI, `p_holm=3.02e-04`, **`16/0/0`** French block sweep), `HISEvent` (`p_holm=0.0013`), and `RPLM_SED^d` (`p_holm=6.88e-06`) while running **`54.3×` (`470.74s` vs. `25,560s` `32B`) and `6.6×` (`vs. 3,120s gpt-4o-mini`) faster** (`156.3× / 19.1×` for `Q5_B5k`, `233.8× / 28.5×` for `E3` on T4) on the 3 largest blocks. Even zero-dev defaults (`Dev-0`: `84.68` / `86.18` AMI) beat `HISEvent` and `RagSEDE` (`A1` `p_holm <= 0.0135`), and a tight `` `$0.013` `` budget (`Q5_B5k`) retains `88.57 / 85.11` HO. A matched-budget 3-rung causal ladder across both chat (`Qwen3-8B`) and cross-encoder (`E5`) verifiers proves fragment-level verification beats post-pair graph re-solve and post-pair ClusterDSU by `+7.13..+24.88` HO AMI (`p_holm <= 2.13e-05`).
- **C3 — Semantic-vs.-Structural Decoupling, Cross-Architecture Characterization & Privacy Audit:** We decouple structural scheduling gains from true semantic discrimination against strong calibrated cosine thresholds (`86.56 / 76.28` $\to$ `89.08 / 85.86`, Micro ARI `84.12 vs 70.25`, rescuing `FR M_13`'s `4.59M`-pair cosine avalanche and resolving `me5-large` cone anisotropy `2.79 -> 89.06` AMI), upgrade Full-37 `BAAI/bge-m3 × E5` to **`91.93 / 92.51 / 86.60`** HO (**`93.67 / 93.93 / 90.98`** on French `Event2018 HO-11`), reveal opposite calibration polarities across generative LLM, Cross-Encoder, and System-1 models plus cross-verifier conditional split safety under coarse/noisy Step-0 (`+1.41` AMI `p_holm=3.67e-05` on `Q5`, `+0.82` `p_holm=0.0445` on `E5`), and establish robustness under 100% entity/hashtag/year/URL anonymization (`84.87` AMI) and 4-source variance decomposition (`0.000–0.097` std).

---

## 2. Preliminaries and Problem Formulation

### 2.1 Streaming Open-World Social Event Detection

Following the open-world formulation of `HISEvent` [4] and `RagSEDE` [12], a social message stream $S = \{M_1, M_2, \dots, M_T\}$ is partitioned chronologically into consecutive blocks (daily windows after initial closed-set period). Each block $M_t = \{m_1, \dots, m_{N_t}\}$ contains $N_t$ messages with text $x_i$, normalized unit sentence embedding $\mathbf{e}_i \in \mathbb{S}^{d-1}$, timestamp $t_i$, and sparse structural attributes (extracted named entities $\mathcal{E}_i$, hashtags $\mathcal{H}_i$, and user IDs $u_i$). Unlike $M_0$-supervised pipelines [3, 11, 19], our setting enforces three strict constraints at inference on every block $M_t$:
1. **Zero $M_0$ event supervision:** No historical message-level event labels are used to train graph encoders or fine-tune LLMs.
2. **Unknown cluster cardinality ($K_t^*$):** The true event count $K_t^*$ is never revealed; clustering must autonomously determine partition granularity.
3. **Stream isolation & dual budgets:** Each block $M_t$ is detected without future lookahead, subject to an optional total verification token cap $B_{\text{total}} \in \mathbb{Z}_{\ge 0} \cup \{\infty\}$, a split allocation ratio $\rho_s \in [0, 1]$, and an explicit raw-post exposure ledger `all_shown` $\in \{0, 1\}^{N_t}$ tracking the exact subset of messages ever sent to the neural verifier.

### 2.2 Multi-View Message Graph and 2D Structural Entropy

For any block $M_t$, we construct an undirected weighted message graph $G_t = (V_t, E_t, w)$ combining sparse semantic kNN edges and symbolic attribute co-occurrence:
$$w(i, j) = \max(0, \mathbf{e}_i^\top \mathbf{e}_j) + \alpha \cdot \mathbb{I}\!\big((\mathcal{E}_i \cup \mathcal{H}_i \cup \{u_i\}) \cap (\mathcal{E}_j \cup \mathcal{H}_j \cup \{u_j\}) \neq \emptyset\big),$$
where candidate semantic edges retain mutual top-$k_{\text{knn}}$ neighbors above similarity threshold $\tau_{\text{knn}}$ (default $k_{\text{knn}}=15, \tau_{\text{knn}}=0.50, \alpha=0.50$). Under Li and Pan's structural information theory [10], a two-level encoding tree $\mathcal{T}$ partitions $V_t$ into clusters $\Pi_0 = \{C_1, \dots, C_{m_0}\}$ minimizing the 2D Structural Entropy:
$$H^{\mathcal{T}}(G_t) = -\sum_{\gamma \in \mathcal{T},\, \gamma \neq \lambda} \frac{g_\gamma}{\mathrm{vol}(G_t)} \log_2 \frac{\mathrm{vol}(\gamma)}{\mathrm{vol}(\gamma^-)},$$
where $\lambda$ is the tree root, $\gamma^-$ denotes the parent of $\gamma$, $\mathrm{vol}(\gamma)$ is the sum of incident edge weights in $T_\gamma$, and $g_\gamma$ is the cut weight across the boundary of $T_\gamma$. Minimizing $H^{\mathcal{T}}(G_t)$ requires no $K_t^*$ prior and isolates small cohesive sub-events, leaving well-separated but over-segmented fragments $\Pi_0$.

---

## 3. Methodology: The `FRAG-SED` Framework

Given a block $M_t$, `FRAG-SED` executes four stages implemented identically across our unified engine (`frag_sed/algorithm.py`): pluggable Step-0 partitioning, medoids-only fragment summarization, conditional Step-1 split refinement, and utility-prioritized Step-2 merging with transitive cannot-link protection.

### 3.1 Step 0: Base-Partition-Agnostic Initialization

To verify generality beyond graph entropy, Step 0 accepts any unsupervised partition $\Pi_0$ produced by `build_base_partition` (`frag_sed/base_partitioners.py`):
- **`2d_se` (Default):** Builds $G_t$ ($k_{\text{knn}}=15, \tau_{\text{knn}}=0.50, \alpha=0.50$) and applies greedy 2D-SE minimization with local boundary move refinement.
- **`spherical_kmeans`:** L2-normalizes $\mathbf{e}_i$ and runs spherical $K$-means with heuristic $K_0 = \max(2, \mathrm{round}(2.5\sqrt{N_t}))$—deliberately agnostic to true $K_t^*$.
- **`hdbscan`:** Density clustering with minimum cluster size $5$; every noise point (`-1`) is isolated as an individual singleton cluster so no post is silently dropped.

To guard cross-hardware reproducibility against floating-point BLAS reductions, Step 0 computes a permutation-invariant `canonical_partition_hash`. When $B_{\text{total}} = 0$, `FRAG-SED` exits immediately after Step 0 with zero verifier tokens.

### 3.2 Medoids-Only Summaries & Unified Verifier $\mathcal{Q}_{\theta_m, \theta_s}$

Exhaustively passing all $N_t$ posts exhausts context limits and leaks stream text, whereas extracting TF-IDF cluster keywords often introduces **disjoint-keyword false negatives** when two clusters use equivalent surface tags (e.g., `#debate2012` vs. `#presidentialdebate`) or noisy conversational hashtags (quantified in Section 4.7 Case 4). We therefore construct a compact fragment summary:
$$\mathrm{Summ}(C) = \big(\lvert C \rvert,\; \mathrm{Medoids}_{M}(C),\; \mathrm{KW}_{W}(C)\big),$$
where $\mathrm{Medoids}_{M}(C)$ selects the $M$ members (default $M=2$) with highest cosine similarity to cluster centroid $\mu_C = \sum_{i \in C}\mathbf{e}_i / \lVert \sum_{i \in C}\mathbf{e}_i \rVert_2$, truncated cleanly at whitespace to 140 characters, and $\mathrm{KW}_{W}(C)$ sets **$W=0$ (`clean_empty_keywords=True`)** by default, omitting keyword fields entirely. Every member displayed in $\mathrm{Medoids}_M(C)$ flips `all_shown[m] = 1`.

**Unified Verifier Abstraction.** All decision backends expose the exact same batched/JSON contract $\mathcal{Q}_{\theta_m, \theta_s}(a, [c_1, \dots, c_k]) \mapsto \mathcal{M} \subseteq \{1,\dots,k\}$ with step-specific hysteresis thresholds $(\theta_m, \theta_s)$:
1. **Chat LLMs (`Qwen3-8B`):** Structured JSON output `{"matches": [<int>, ...]}` under `temperature=0.0`, `enable_thinking=False`, and prompt rubrics (`strict`, `balanced_subevent`, `inclusive_story`). Invalid or malformed JSON increments `parse_errors` and is placed in `failed_pairs` rather than polluting `N_CL`.
2. **Cross-Encoder Rerankers (`Qwen3-Reranker-0.6B`):** Evaluates each candidate pair `(anchor_txt, cand_txt)` in one prefill pass using `EVENT_INSTRUCT` over `yes`/`no` next-token logits ($p_{\text{yes}} = \mathrm{softmax}(z_{\text{yes}}, z_{\text{no}})_{\text{yes}}$, `completion_tokens=0`), thresholding $p_{\text{yes}} \ge \theta_m$ (merge) or $\ge \theta_s$ (split). Because raw generative logit calibration is sharper near extremes, lowering $\theta_m$ from $0.50$ to $0.05$ recovers high-recall fragment equivalence.
3. **Compact Sequence / System-1 Scorers (`laya-multilingual`, `kev-9b`, `clef-flash`):** Supports continuous similarity scoring with separate merge/split hysteresis ($\theta_m=0.70, \theta_s=0.35$) and three-way choice calibration.

### 3.3 Step 1: Conditional & Hysteresis Split Refinement

Coarse initial partitioners (`spherical_kmeans`) or dense graphs (`noisy_2dse`) occasionally lump unrelated stories sharing a broad term. Before merging, Step 1 inspects each fragment $C \in \Pi_0$ with $\lvert C \rvert \ge m_{\text{split}}$ (default $m_{\text{split}}=8$). We run **deterministic farthest-first spherical 2-means**: starting from the point $i_1$ farthest in cosine distance from $\mu_C$ and $i_2$ farthest from $\mathbf{e}_{i_1}$, alternating unit assignments yield balanced/residual sub-clusters $(R, P)$. Let $\mu_R, \mu_P$ be their unit centroids and $\bar{s}_P = \frac{1}{\lvert P \rvert}\sum_{i \in P} \mathbf{e}_i^\top \mu_P$. We compute geometric separation:
$$\mathrm{sep}(R, P) = \bar{s}_P - \mu_R^\top \mu_P.$$
Only fragments with $\mathrm{sep}(R, P) \ge \delta$ (default $\delta=0.12$) are queued, sorted descending by split suspicion $\mathrm{sep}(R, P)\cdot\ln(1 + \lvert P \rvert)$ so large, well-separated sub-clusters are audited first up to split budget $B_{\text{split}} = \lfloor \rho_s B_{\text{total}} \rfloor$ ($\rho_s=0.20$). The verifier checks whether $(R, P)$ represent the same event under split threshold $\theta_s \le \theta_m$. If rejected (`1 not in matches`), $C$ is cleaved into $R$ and $P$ and $(R, P)$ is added as a hard cannot-link constraint; otherwise $C$ remains intact. **Budget Rollover:** any unused portion of $B_{\text{split}}$ automatically rolls over into the Step-2 merge budget $R_{\text{merge}}$. Importantly, when Step 0 already guarantees high purity (clean `2D-SE`), Step 1 is conditionally optional (`wo_split` cuts tokens by `45.6%` at parity), whereas on coarse/noisy backends it acts as an essential safety guard (Section 4.3).

### 3.4 Step 2: Utility-Prioritized Fragment Merge & `CleanConstraintDSU`

In Step 2, remaining fragments are indexed in `CleanConstraintDSU` storing for each active root $r \in \mathcal{R}$: its post list, centroid vector sum $\mathbf{v}_r = \sum_{i \in C_r} \mathbf{e}_i$, size $n_r = \lvert C_r \rvert$, and symmetric sets $N_{\text{CL}}[r]$ (hard cannot-link roots) and $N_Q[r]$ (already-queried roots). Candidate adjacency enforces a unit-prototype cosine gate $s_{ac} = \mu_a^\top \mu_c \ge \tau_{\text{lo}}$ (default $\tau_{\text{lo}}=0.50$) and excludes any pair already in $N_{\text{CL}}[a] \cup N_Q[a] \cup \mathrm{failed\_pairs}$.

**Utility-Prioritized Anchor Packing.** Let $B_k(a)$ contain the top-$k$ unconstrained candidates for anchor $a$ ($n_a \ge 2$) sorted descending by $s_{ac}$. We select anchor $a^*$ maximizing the **fragment-size-leveraged merge utility**:
$$U(a) = \sum_{c \in B_k(a)} \max(0, s_{ac}) \cdot \ln\!\big(1 + \min(n_a, n_c)\big),$$
breaking ties by $\sum_{c \in B_k(a)} s_{ac}$. The factor $\ln(1 + \min(n_a, n_c))$ prioritizes merges between substantial event cores while damping unbalanced giant-component domination via $\min$ and $\ln(1+\cdot)$. Setting packing width $k=1$ for dialogue LLMs (`Qwen3-8B`) completely removes intra-prompt candidate position bias (Section 4.3). Whenever `can_merge(ra, rc)` passes ($r_c \notin N_{\text{CL}}[r_a]$ and $r_a \neq r_c$), `CleanConstraintDSU.union(ra, rc)` executes union-by-size: all $N_{\text{CL}}$ and $N_Q$ adjacency pointers of $r_{\text{old}}$ transfer symmetrically to $r_{\text{new}}$, the vector sum updates incrementally in $O(d)$ via $\mathbf{v}_{r_{\text{new}}} \leftarrow \mathbf{v}_{r_a} + \mathbf{v}_{r_c}$, only row/column $r_{\text{new}}$ of `sim_mat` is recomputed, and $\mathrm{Summ}(r_{\text{new}})$ refreshes. Step 3 compacts surviving roots into contiguous cluster labels $0 \dots K_f - 1$.

---

```text
Algorithm 1: FRAG-SED Streaming Fragment-Level Selective Verification
Input: Message block M_t = {x_i, e_i}, Step-0 partitioner P_0, verifier Q_{theta_m, theta_s},
       budget B_total in Z>=0 U {inf}, split_ratio rho_s, params (m_split, delta, tau_lo, k)
Output: Cluster labels L_t, raw-post exposure mask all_shown in {0,1}^{|M_t|}, audit stats

1.  L_init <- P_0(M_t); init frag_to_members, all_shown <- 0
2.  if B_total == 0 then return L_init, all_shown               // Zero-token fast path
3.  R_total <- B_total; R_split <- floor(rho_s * B_total); init D_CL <- [], D_Q <- []
4.  // --- Step 1: Conditional & Hysteresis Split Refinement ---
5.  if enable_split then
6.      S <- { (sep(R,P)*ln(1+|P|), C, R, P) : |C|>=m_split, (R,P)<-2Means(C), sep>=delta }
7.      for each (_, C, R, P) in SortDescending(S) do
8.          if R_split <= 0 or R_total <= 0 then break
9.          resp, toks <- Q_{theta_s}(Summ(R), [Summ(P)])       // updates all_shown, R_split, R_total
10.         if resp is valid and 1 not in resp.matches then
11.             replace C with R, P; if use_cannot_link then D_CL.append((R, P))
12. // --- Step 2: Utility-Prioritized Merge Verification & Rollover ---
13. R_merge <- (inf if B_total is inf else max(0, R_total))     // unused split budget rolls over
14. dsu <- CleanConstraintDSU(frag_to_members, emb, D_CL, D_Q); precompute sim_mat
15. while R_merge > 0 and |dsu.active_roots| >= 2 do
16.     pick a* maximizing U(a) = sum_{c in B_k(a)} max(0,s_ac)*ln(1+min(|C_a|,|C_c|))
17.         over c with s_ac >= tau_lo and c not in N_CL[a] U N_Q[a] U failed_pairs
18.     if no valid (a*, B_k(a*)) exists then break
19.     resp, toks <- Q_{theta_m}(Summ(a*), [Summ(c) : c in B_k(a*)]) // marks all_shown; R_merge -= toks
20.     if resp is invalid then mark (a*, c) in failed_pairs; continue
21.     for each (idx, c) in enumerate(B_k(a*), 1) do
22.         dsu.add_queried(a*, c)
23.         if idx not in resp.matches and use_cannot_link then dsu.add_cannot_link(a*, c)
24.     for each c in accepted(resp.matches) do
25.         ra, rc <- dsu.find(a*), dsu.find(c)
26.         if ra != rc and dsu.can_merge(ra, rc) then
27.             r_new <- dsu.union(ra, rc)                     // O(d) vector sum + N_CL remap
28.             refresh Summ(r_new) and row/col r_new of sim_mat
29. return CompactLabels(dsu), all_shown
```

### 3.5 Leak-Free Calibration & Theoretical Properties

**Strict `Dev-10` Prefix Calibration Protocol.** To eliminate held-out hyperparameter leakage, we partition the 37 open-set blocks chronologically into two disjoint sets: a fixed tuning prefix **`Dev-10`** comprising `Event2012 M_01..M_05` + `Event2018 M_01..M_05` (`10` blocks), and a blind held-out evaluation benchmark **`Pooled-27 HO`** comprising all remaining blocks `Event2012 M_06..M_21` + `Event2018 M_06..M_16` (`27` blocks). All tuned hyperparameters (rubric style, $k$, $\theta_m$, $\theta_s$, $M$) are frozen solely by maximizing balanced clustering score $\frac{1}{3}(\mathrm{AMI} + \mathrm{NMI} + \mathrm{ARI})$ on `Dev-10` (`ami_nmi_ari`), after which models run once untouched on `Pooled-27 HO`. We additionally report uncalibrated **`Dev-0 Default`** runs requiring zero tuning blocks.

**Proposition 1 (Super-Linear Pairwise Leverage & Sub-Quadratic Verification Scaling).** *Let $\Pi_0$ contain $m_0 \ll N_t$ high-purity fragments of mean size $\bar{s} = N_t / m_0$. Whereas post-pair active querying operates over $\binom{N_t}{2}$ pairs and gains at most $O(1)$ resolved intra-event pairs per affirmative query, affirming one union between fragments $C_a$ and $C_c$ in `FRAG-SED` resolves $\lvert C_a \rvert \cdot \lvert C_c \rvert = \Omega(\bar{s}^2)$ false-split pairs in a single query, while $\tau_{\text{lo}}$-gated candidate enumeration bounds similarity updates to $O(m_0^2)$ vector operations ($O(N_t d)$ step-0 encoding and $O(d)$ per merge).*

**Proposition 2 (Anytime Safety, Transitive Consistency & Honest Reversibility Bound).** *At any iteration $t$—including immediate preemption when $R_{\text{merge}} \le 0$ or upon LLM parse failures—`CleanConstraintDSU` preserves (i) a valid total partition of $M_t$, (ii) isolation of transient parse errors from $N_{\text{CL}}$, and (iii) transitive non-contradiction: no two fragments connected by an accepted union path can ever merge with any third fragment previously placed in $N_{\text{CL}}$ of either endpoint (`for any u, w in C_r, (u, w) not in D_CL`).*  
*Remark on greedy DSU:* Because accepted Step-2 merges are irreversible online unions, a single false positive on a high-degree pair (e.g., in high-topic-overlap blocks like `Event2018 M_09`) cannot be undone later in Step 2; this explicitly motivates conservative frontend gating ($\tau_{\text{lo}} \ge 0.50$) or conditional Step-1 split / balanced rubrics when high precision is prioritized over recall.

---

## 4. Experiments

We organize our empirical study around six research questions:
- **RQ1 (Effectiveness & Decoupling):** How does zero-$M_0$ `FRAG-SED` compare against open-world and supervised SOTA (including WWW '26 `RagSEDE` and `LHG`), and how much gain comes from semantic verification beyond pure structural scheduling?
- **RQ2 (Component, Scheduling & Conditional Safety):** What is the contribution of Step-1 splitting, Step-2 merging, `CleanConstraintDSU`, utility ordering, list-position bias removal, and opposite calibration polarities across 3 verifier families?
- **RQ3 (Budget Frontier & Causal Granularity):** How gracefully does `FRAG-SED` scale under `$0.013`–`$0.046` caps, and does fragment-level selection strictly dominate matched-budget post-pair verification?
- **RQ4 (Partitioner & Encoder Generality):** Does `FRAG-SED` generalize across Step-0 partitioners (`2D-SE`, `spherical_kmeans`, `hdbscan`) and modern multilingual encoders (`bge-m3`, `me5-large`)?
- **RQ5 (Efficiency, Post Exposure & Propagation):** How fast does cold-cache `FRAG-SED` run against `RagSEDE` Fig. 5, how few raw posts are exposed, and how far do merges propagate to unqueried posts?
- **RQ6 (Robustness, Privacy & Error Analysis):** Is `FRAG-SED` stable across random seeds, paraphrases, stochastic decoding, Step-0 graph grids, 100% entity/hashtag/URL/year anonymization, and challenging real failure/success cases?

### 4.1 Experimental Setup

**Datasets & Open-World Splits.** Following `HISEvent` [4] and `RagSEDE` [12], we evaluate on all `37` open-set blocks across two real-world multilingual Twitter benchmarks totaling **`98,775` posts**:
- **`Event2012` [13] (English):** `21` open-set blocks (`M_01..M_21`, **`50,152` posts**, `27–57` true events/block), encoded by frozen `sentence-transformers/all-MiniLM-L6-v2` (384-d). *(Note: the SocialED `.npy` distribution contains `2,411` posts in `M_21` vs. `2,410` in [4, 20]; blocks `M_01..M_20` are 100% identical.)*
- **`Event2018` [14] (French):** `16` open-set blocks (`M_01..M_16`, **`48,623` posts**, `14–32` true events/block), encoded by frozen `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-d) by default, and upgraded to `BAAI/bge-m3` / `intfloat/multilingual-e5-large` (1024-d) in `RQ4`.

Consistent with `RagSEDE` and `HISEvent`, we evaluate purely in the open-world regime without using closed-set `M_0` training blocks.

**Baselines.** We compare against `14` external literature baselines spanning GNNs (`KPGNN*` [3], `PP-GCN*` [17], `QSGNN*` [21], `FinEvent^k/d` [19], `GraphHAM*` [20]), PLMs/Prompts (`BERT*`, `SBERT*`, `CP-Tuning*` [24], `PromptSED*` [25], `RPLM_SED^k/d` [11]), structural entropy & hyperbolic clustering (`EventX`, `HISEvent` [4], `HyperSED` [26]), and WWW '26 LLM frameworks (`RagSEDE` [12] with `deepseek-r1:32b`, `LHG` [20] with `Llama3.1-8B` & `Qwen3-8B`, and `LLM_pseudo`). Five key open-world competitors with full 37-block public tables (`HISEvent`, `RPLM_SED^d`, `RagSEDE`, `PromptSED*`, `CP-Tuning*`) are reconstructed block-by-block in `published_external_per_block.json` to enable exact paired significance testing across all `27` held-out blocks. Because `LHG`, `HyperSED`, `GraphHAM*`, and `LLM_pseudo` report averaged `(ARI | AMI)` without `NMI` or per-block scores in Qiu et al. [20] (mixed with closed-set `M_0` conventions), we report them verbatim in **Table 1B** with their `(ARI | AMI)` order mapped to `AMI / — / ARI`. We also build two strong internal baselines using exact Step-0 fragments (`IB_cosine_best`: pure cosine threshold `t=0.70` calibrated on `Dev-10`; and non-deployable `IB_oracle_upper`: ground-truth edge oracle over Step-0 graph neighborhoods).

**Metrics, Tracks & Statistical Protocol.** We measure clustering quality via **AMI / NMI / ARI** (`%`, macro-averaged across blocks plus post-weighted **Micro-Weighted** averages for sensitivity to dense multi-event blocks), plus unqueried **$\Delta\text{Micro-B}^3$**, raw-post exposure (`all_shown`), and actual **USD costs** (`$0.07/$0.28` per 1M input/output SiliconFlow tokens; `$0.35/hr` T4 GPU). Every pairwise comparison on `Pooled-27 HO` uses two-sided **paired Wilcoxon signed-rank tests**, **Holm-Bonferroni** family-wise correction (`p_holm`, Families `F1–F8`), **`10,000`-resample bootstrap 95% CIs**, and rank-biserial $r$ / Cohen's $d_z$. We enforce two tracks: **Track A** (leak-free `Dev-10` selection + native precision: `Qwen3-8B` JSON API, `Qwen3-Reranker-0.6B` FP16, `laya-multilingual` FP32) and **Track B** (Appendix E zero-shot T4 4-bit NF4 transfers `kev-9b` & `clef-flash`).

---

### 4.2 Main Effectiveness & Semantic-vs.-Structural Decoupling (RQ1)

#### 4.2.1 Main Open-World Benchmark (`Tables 1 & 1B`)

Table 1 summarizes performance across `Event2012` Full-21, `Event2018` Full-16, primary held-out `Pooled-27 HO` (`M_06+`, Macro & Micro-Weighted), and `Pooled-37 Full`.

**Table 1: Main Open-Set Benchmark Comparison (`AMI / NMI / ARI` in %, except `-` where omitted in source). `*` indicates methods using `M_0` ground-truth labels or known $K_t^*$.**

| System | Supervision / Calibration | Known $K_t^*$? | `Event2012` Full-21 | `Event2018` Full-16 | **`Pooled-27 HO` Macro** | `P27 HO` Micro-Wt | `Pooled-37` Full | Total USD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EventX` (`TKDD '20`) | Unsupervised | No | 17.33 / 60.24 / 9.33 | 16.38 / 44.94 / 6.31 | 17.33 / 55.37 / 7.67 | — | 16.92 / 53.62 / 8.03 | — |
| `PP-GCN` (`IJCAI '19`) | $M_0$ supervised | Yes | 44.19 / 47.71 / 34.71 | 53.56 / 55.12 / 33.94 | 48.70 / 51.74 / 34.96 | — | 48.24 / 50.92 / 34.38 | — |
| `BERT*` (`NAACL '19`) | Pretrained + K-means | Yes | 61.00 / 64.52 / 29.86 | 47.06 / 48.69 / 22.31 | 55.52 / 58.48 / 26.26 | — | 54.97 / 57.68 / 26.59 | — |
| `KPGNN*` (`WWW '21`) | $M_0$ GNN | Yes | 67.10 / 69.76 / 44.76 | 55.94 / 56.69 / 20.56 | 63.11 / 65.30 / 35.70 | — | 62.27 / 64.11 / 34.30 | — |
| `QSGNN*` (`CIKM '22`) | $M_0$ GNN | Yes | 68.52 / 71.05 / 45.05 | 57.50 / 59.12 / 21.75 | 64.30 / 66.63 / 36.26 | — | 63.76 / 65.89 / 34.97 | — |
| `FinEvent^d` (`TPAMI '22`) | $M_0$ RL-GNN + DBSCAN | No | 77.67 / 78.76 / 64.52 | 63.25 / 67.94 / 50.31 | 70.22 / 73.56 / 56.81 | — | 71.43 / 74.08 / 58.38 | — |
| `SBERT*` (`EMNLP '19`) | Pretrained + K-means | Yes | 77.29 / 79.24 / 44.62 | 67.69 / 68.69 / 35.12 | 74.48 / 76.19 / 40.93 | — | 73.14 / 74.68 / 40.51 | — |
| `CP-Tuning*` (`WSDM '23`) | $M_0$ Prompt Tuning | Yes* | 75.81 / 77.81 / 48.62 | 57.44 / 58.75 / 29.50 | 67.67 / 69.56 / 41.48 | 64.74 / 66.47 / 37.53 | 67.86 / 69.57 / 40.35 | — |
| `PromptSED*` (`NN '25`) | $M_0$ Topic Prompt | Yes* | 78.81 / 80.57 / 52.95 | 61.88 / 63.25 / 33.19 | 71.59 / 73.37 / 45.19 | 68.70 / 70.42 / 41.06 | 71.49 / 73.08 / 44.41 | — |
| `RPLM_SED^k` (`TOIS '24`) | $M_0$ Pairwise LM | Yes | 79.57 / 81.29 / 53.52 | 72.94 / 73.88 / 60.44 | 77.15 / 78.63 / 54.67 | — | 76.70 / 78.08 / 56.51 | — |
| `RPLM_SED^d` (`TOIS '24`) | $M_0$ Pairwise LM + DBSCAN | No | 86.33 / 87.86 / 82.19 | 75.38 / 75.94 / 67.31 | 81.00 / 82.44 / 74.44 | 78.59 / 80.12 / 70.72 | 81.59 / 82.70 / 75.76 | — |
| `HISEvent` (`AAAI '24`) | Unsupervised `2D-SE` | No | 81.67 / 82.67 / 62.90 | 80.81 / 81.50 / 62.25 | 82.56 / 83.44 / 64.52 | 81.82 / 82.64 / 63.02 | 81.30 / 82.16 / 62.62 | — |
| `RagSEDE` (`WWW '26`) | Unsup. KMS + `deepseek-r1:32b` | No | 88.10 / 89.00 / 77.38 | 73.25 / 74.75 / 59.94 | 82.63 / 83.89 / 70.48 | 79.95 / 81.26 / 65.86 | 81.68 / 82.84 / 69.84 | — |
| `FRAG-SED` Step-0 Only (`2D-SE`, $B=0$) | Zero-Label / Zero-Dev | No | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 78.73 / 80.07 / 52.28 | 78.62 / 79.96 / 53.08 | `` `$0.000` `` |
| `IB_cosine_nosplit_t0p70` (Internal) | Zero-$M_0$ + `Dev-10` ($\tau=0.70$) | No | 88.68 / 89.60 / 78.08 | 79.80 / 80.44 / 67.88 | 86.56 / 87.37 / 76.28 | 83.75 / 84.57 / 70.25 | 84.84 / 85.64 / 73.67 | `` `$0.000` `` |
| `FRAG-SED × Qwen3-8B` (`Q_default`) | **Zero-Label / Zero-Dev** | No | 86.36 / 87.63 / 72.49 | 78.38 / 79.29 / 66.67 | 84.68 / 85.84 / 71.63 | 82.92 / 84.03 / 69.25 | 82.91 / 84.02 / 69.97 | `` `$0.051` `` |
| `FRAG-SED × E5 Reranker` (`A1 Def`) | **Zero-Label / Zero-Dev** | No | 87.49 / 88.64 / 76.35 | 79.33 / 80.18 / 69.86 | 86.18 / 87.22 / 77.36 | 84.07 / 85.09 / 73.69 | 83.96 / 84.98 / 73.54 | `` `$0.016` `` (T4) |
| `FRAG-SED × Laya` (`L5_hyst`, 322M) | Zero-$M_0$ + `Dev-10` (FP32) | No | 85.89 / 87.12 / 69.28 | 75.12 / 76.10 / 53.79 | 83.29 / 84.45 / 64.64 | 81.04 / 82.17 / 60.31 | 81.23 / 82.35 / 62.58 | — (cached) |
| **`FRAG-SED × E5` (`E5`, 0.6B FP16)** | Zero-$M_0$ + `Dev-10` | No | 90.41 / 91.24 / 83.79 | 81.42 / 82.11 / 74.48 | 87.51 / 88.33 / 79.97 | 85.99 / 86.77 / 77.87 | 86.52 / 87.29 / 79.76 | `` `$0.014` `` (`E3`) |
| **`FRAG-SED × Qwen3-8B` (`Q5_B5k`, $B=5\text{k}$)** | Zero-$M_0$ + `Dev-10` | No | 89.79 / 90.60 / 83.59 | 82.00 / 82.65 / 77.98 | 88.57 / 89.30 / 85.11 | 86.91 / 87.62 / 83.17 | 86.42 / 87.16 / 81.17 | `` `$0.013` `` |
| `FRAG-SED × Qwen3-8B` (`Q5_B20k`, $B=20\text{k}$) | Zero-$M_0$ + `Dev-10` | No | 91.90 / 92.60 / 88.39 | 83.13 / 83.66 / 78.41 | 89.05 / 89.71 / 85.83 | 87.62 / 88.24 / 84.03 | 88.11 / 88.74 / 84.07 | `` `$0.030` `` |
| **`FRAG-SED × Qwen3-8B` (`Q5_optimal`)** | Zero-$M_0$ + `Dev-10` | No | **91.96 / 92.69 / 88.60** | **83.42 / 83.96 / 78.84** | **89.08 / 89.76 / 85.86** | **87.72 / 88.34 / 84.12** | **88.27 / 88.91 / 84.38** | `` `$0.046` `` |
| *`IB_oracle_upper` (Non-Deployable)* | *Oracle over Step-0 Edges* | *No* | *94.35 / 94.84 / 94.89* | *85.99 / 86.44 / 85.71* | *91.62 / 92.12 / 91.99* | *90.45 / 90.92 / 90.71* | *90.73 / 91.21 / 90.92* | *—* |

**Table 1B: Protocol-Separated Literature Baselines Quoted Verbatim from `LHG` (`WWW '26` [20], Tables 2, 3, 10, 11).** *Original `(ARI | AMI)` values are mapped to `AMI / — / ARI` (`—` denotes NMI not reported). Per [20], only dataset averages are public, `M_21 = 2,410`, and supervised rows (`*`) reflect Qiu et al.'s reproduction.*

| Method & Source | Setting | `Event2012` Avg (`AMI / — / ARI`) | `Event2018` Avg (`AMI / — / ARI`) |
| :--- | :--- | :---: | :---: |
| `GraphHAM*` (`WWW '24`, via [20] Table 2) | $M_0$ Hyperbolic GNN | 62.00 / — / 51.00 | 73.00 / — / 77.00 |
| `HyperSED` (`AAAI '25`, via [20] Table 2) | Unsupervised Hyperbolic | 82.00 / — / 80.00 | 74.00 / — / 73.00 |
| `LLM_pseudo` (`LHG` Table 11 [20], `Llama3.1-8B`) | Unsup. 100%-Post Pseudo-Labels | 80.00 / — / 68.00 | 75.00 / — / 67.00 |
| `LHG (Qwen3-8B)` (`WWW '26`, Table 10 [20]) | Unsup. 100%-Post LLM + HGCN | 79.35 / — / 69.26 | — |
| `LHG (Llama3.1-8B)` (`WWW '26`, Tables 2–3 [20]) | Unsup. 100%-Post LLM + HGCN | 83.79 / — / 74.83 | 81.29 / — / 76.07 |

**Key Findings.** Across `Pooled-27 HO`:
1. **`Q5_optimal` establishes SOTA across every metric with strong statistical significance (`F1_Main_External`):** It gains **`+8.32` AMI / `+30.50` ARI** over Step-0 `2D-SE` (`p_holm=6.88e-06 / 2.92e-06`, `25/0/2`), **`+6.52` AMI / `+21.34` ARI** over `HISEvent` (`p_holm=0.0013 / 4.50e-04`, `23/0/4` AMI), **`+8.08` AMI / `+11.41` ARI** over $M_0$-supervised `RPLM_SED^d` (`p_holm=6.88e-06 / 6.33e-04`, `26/0/1` AMI), and **`+6.45` AMI / `+5.87` NMI / `+15.38` ARI** over WWW '26 `RagSEDE` (`p=3.02e-05 / 2.21e-05 / 1.84e-04`, `p_holm=3.02e-04 / 2.21e-04 / 0.0017`, `22/0/5` AMI). Crucially, whereas `RagSEDE` drops to `73.25 / 59.94` on French `Event2018` due to its `deepseek-r1:32b` French bottleneck [12], `Q5_optimal` sweeps all **`16/0/0`** French blocks (`+10.17` Full AMI, `+18.90` Full ARI, `p=3.05e-05`). Even against `LHG` [20], `Q5_optimal` surpasses `LHG (Llama3.1-8B)` by `+8.17` AMI / `+13.77` ARI on `Event2012` and `LHG (Qwen3-8B)` by `+12.61` AMI / `+19.34` ARI using the exact same `Qwen3-8B` backbone—while needing zero HGCN training.
2. **Even local 0.6B Reranker (`E5`) and `` `$0.013` `` tight-budget (`Q5_B5k`) beat `32B RagSEDE`:** On a single T4/local GPU without external API calls, `E5_reranker` (`0.6B`) reaches `87.51 / 88.33 / 79.97` HO, surpassing `RagSEDE` (`32B`) by `+4.88 AMI / +9.49 ARI` (`p_holm=0.0013 / 0.0101`, `15/0/1` on French); `Q5_B5k` (`$0.013`) hits `88.57 / 89.30 / 85.11` (`p_holm=5.07e-04` vs `RagSEDE`).
3. **Zero-Dev defaults (`Dev-0`) win AMI/NMI before any calibration (`F2_ZeroDev_Defaults`):** Without peeking at a single tuning block, `A1_reranker_def` (`86.18 / 87.22 / 77.36` HO, `` `$0.016` ``) already significantly beats `HISEvent` (`p_holm=0.0123`), `RPLM_SED^d` (`p_holm=0.0107`), and `RagSEDE` (`p_holm=0.0135 / 0.0328` ARI); `Q_default` (`84.68 / 85.84 / 71.63`) significantly outperforms `HISEvent` and `RPLM_SED^d` on NMI (`p_holm=0.0415`) while `Dev-10` calibration supplies `+14.23` ARI (`p_holm=0.0024`) to reach `85.86` HO ARI.

#### 4.2.2 Decoupling Structural Scheduling Gains from Neural Semantic Gains

A critical reviewer question is: *Given that a zero-model cosine baseline on Step-0 fragments (`IB_cosine_nosplit_t0p70`) reaches `86.56 / 87.37 / 76.28` HO Macro, how much of `FRAG-SED`'s accuracy truly requires neural semantic verification rather than pure graph scaffolding?* Four convergent findings decouple both contributions quantitatively:

1. **Macro Paired Superiority & Closing the Oracle Gap:** Over `Pooled-27 HO`, `Q5_optimal` significantly improves over `IB_cosine_best` by **`+2.52` AMI / `+2.39` NMI / `+9.58` ARI** (`19/0/8`, raw paired Wilcoxon `p=0.0174 / 0.0151 / 0.0151`; `p_holm=0.0522 / 0.0452 / 0.0570` on 27 blocks; Full-37 `+3.43` AMI / `+10.71` ARI, `p_holm=0.0023 / 0.0053`), reaching `91.62` oracle AMI within `-2.54` points.
2. **Dense Multi-Event Micro-Weighted Gap Widens to `+13.87` ARI:** Because cosine merging collapses dense topic-heavy streams, weighing by block size (`P27 HO Micro`) amplifies the gap between `IB_cosine_best` (`83.75 / 70.25`) and **`Q5_optimal` (`87.72 / 84.12`, `+13.87` ARI)**—and even rescues `E5_reranker` (`85.99 / 77.87`, `+7.62` Micro ARI over cosine) despite a non-significant macro average diff (`+0.95`, `p=0.5460`).
3. **Preventing Avalanche False Merges on Multi-Topic Blocks (`Event2018 M_13`, $K^*=28$):** On dense French block `M_13` (`4,884` posts), `IB_cosine_best` commits **`-4,585,336`** net false-merge pairs, collapsing ARI from Step-0 `46.49` down to **`22.14`** (`59.96` AMI), whereas `Q5_optimal` lifts ARI to **`76.35`** (`78.90` AMI, `net_fm=-257,959`) and `E5_reranker` lifts ARI to **`67.46`** (`74.53` AMI).
4. **Additive Semantic Lift on `BAAI/bge-m3` & Cone Anisotropy Immunity (`me5-large`):** In `Table 4B`, even after replacing MiniLM with calibrated `BAAI/bge-m3` ($\tau_{\text{knn}}^*=0.60$), `FRAG-SED × E5` still beats calibrated `bge-m3 Cosine Best` on `Event2018 HO-11` by **`+2.86` AMI / `+9.08` ARI** (`93.67 / 90.98` vs `90.81 / 81.90`, `p=9.77e-04 / 0.0049`). Worse, under anisotropic `intfloat/multilingual-e5-large` (`rand_pair_cos` median `0.8232`), `Cosine Best` catastrophically collapses to **`2.79` Full / `3.67` HO-11 AMI**, whereas `FRAG-SED × E5` climbs cleanly to **`89.06` Full / `90.25` HO-11 AMI** (`p=9.77e-04`).

---

### 4.3 Component Ablations, Calibration Polarities & Conditional Safety (RQ2)

**Table 2: Component & Orthogonal Scheduling Ablations Across Three Verifier Families (`P27 HO` & `Full-37`).**

| Family | Variant (`sys_id`) | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P27 HO` Micro | `P37` Full | Calls | Tokens | $\Delta$AMI vs Anc (`HO p_holm`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-8B` | `Q5_optimal` (Anchor) | 91.96/92.69/88.60 | 83.42/83.96/78.84 | 89.08/89.76/85.86 | 87.72/88.34/84.12 | 88.27/88.91/84.38 | 2,041 | 628,306 | Anchor |
| `Qwen3-8B` | `Q5_wo_split` | 91.86/92.55/88.27 | 83.10/83.60/78.39 | 89.03/89.67/85.90 | 87.69/88.28/84.23 | 88.07/88.68/84.00 | 1,064 | 341,661 | -0.05 (`1.0000`) |
| `Qwen3-8B` | `Q5_wo_cannot_link` | 91.97/92.69/88.60 | 83.42/83.96/78.84 | 89.08/89.76/85.86 | 87.72/88.34/84.12 | 88.27/88.91/84.38 | 2,041 | 628,570 | +0.00 (`1.0000`) |
| `Qwen3-8B` | `Q5_wo_merge` | 82.72/84.33/57.51 | 73.30/74.42/46.93 | 80.85/82.30/55.38 | 78.80/80.19/52.28 | 78.65/80.05/52.93 | 881 | 255,616 | **-8.23 (`1.22e-05`)** |
| `Qwen3-8B` ($B=5\text{k}$) | `Q5_B5k` (Utility) | 89.79/90.60/83.59 | 82.00/82.65/77.98 | 88.57/89.30/85.11 | 86.91/87.62/83.17 | 86.42/87.16/81.17 | 609 | 182,871 | Anchor ($B=5\text{k}$) |
| `Qwen3-8B` ($B=5\text{k}$) | `Q5_B5k_cosine` | 89.76/90.56/84.59 | 81.46/82.10/75.34 | 88.61/89.33/84.50 | 86.36/87.08/80.19 | 86.17/86.90/80.59 | 604 | 181,547 | +0.04 (`1.0000`) |
| `Qwen3-8B` ($B=5\text{k}$) | `Q5_B5k_size_only` | 89.49/90.33/82.54 | 81.21/81.91/76.28 | 88.03/88.80/83.62 | 85.99/86.76/80.50 | 85.91/86.69/79.83 | 610 | 183,682 | -0.54 (`1.0000`) |
| `Qwen3-8B` ($B=5\text{k}$) | `Q5_B5k_random` (`seed=42`) | 86.87/87.91/73.87 | 74.39/75.35/50.97 | 83.97/84.98/67.67 | 81.22/82.26/61.71 | 81.47/82.48/63.97 | 610 | 183,449 | **-4.60 / -17.43 (`8.54e-04`)** |
| `Reranker E5` | `E5_optimal_combined` | 90.41/91.24/83.79 | 81.42/82.11/74.48 | 87.51/88.33/79.97 | 85.99/86.77/77.87 | 86.52/87.29/79.76 | 1,437 | 671,756 | T4 Archive |
| `Reranker E5` | `E4_opt_wo_split` | 90.23/ — /82.83 | 81.04/ — /73.57 | 87.66/88.40/80.03 | — | 86.26/86.96/78.83 | 489 | 395,718 | +0.15 (-41.1% tok) |
| `Reranker E5` | `E4_opt_wo_merge` | 82.58/ — /57.62 | 73.18/ — /46.87 | 80.63/82.14/55.22 | — | 78.51/79.96/52.97 | 880 | 226,993 | -6.88 (-24.75 ARI) |
| `Laya L5` | `L5_optimal_hysteresis` | 85.89/87.12/69.28 | 75.12/76.10/53.79 | 83.29/84.45/64.64 | 81.04/82.17/60.31 | 81.23/82.35/62.58 | 785 | 139,598 | FP32 Archive |
| `Laya L5` | `L4_opt_wo_split` | 86.01/87.20/69.48 | 75.27/76.20/54.35 | 83.38/84.50/64.80 | 81.12/82.21/60.43 | 81.36/82.44/62.94 | 335 | 79,831 | +0.09 (-42.8% tok) |

**Table 2B: 5-Seed Random Scheduling (`seed 42..46`) vs. Deterministic Utility Order (`Pooled-27 HO`).**

| Budget | Schedule | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro (AMI / NMI / ARI)** | `P37` Full |
| :---: | :--- | :---: | :---: | :---: | :---: |
| $B=10\text{k}$ | Random 5-Seed (`mean ± std`) | 89.04±0.18 / 81.88±0.88 | 76.12±0.28 / 57.29±1.74 | **86.17±0.25 / 86.98±0.24 / 76.25±0.92** (`vs 88.96/85.71`) | 83.46±0.04 / 71.25±0.31 |
| $B=5\text{k}$ | Random 5-Seed (`mean ± std`) | 86.67±0.40 / 73.01±1.66 | 74.49±0.27 / 51.59±1.19 | **83.82±0.35 / 84.83±0.32 / 67.44±1.24** (`vs 88.57/85.11`) | 81.40±0.25 / 63.74±0.93 |

**Merge Dominance & Priority Scheduling.** Removing Step-2 merging (`Q5_wo_merge` / `E4_opt_wo_merge`) collapses `Pooled-27 HO` to Step-0 levels (`-8.23` AMI / `-30.48` ARI, `p_holm=1.22e-05`), proving that Step 2 drives essentially all gains above `2D-SE`. Under tight budgets ($B=5\text{k}$), replacing structured utility priority with random candidate ordering drops **`-4.60` HO AMI / `-17.43` HO ARI** (`p_holm=8.54e-04`), replicated robustly across 5 random seeds (`83.82±0.35 / 67.44±1.24`). Notably, at any fixed budget, `utility`, `cosine`, and `size_only` remain statistically tied (`p_holm=1.000`), confirming that **priority sorting along either cosine confidence or cluster leverage—not random sampling—explains scheduling gains**.

**Opposite Calibration Polarities & Position Bias.** Our `Dev-10` audits expose a striking **architectural polarity inversion**:
- *Chat LLMs (`Qwen3-8B`)* act overly conservative under `strict` prompting (`84.68` HO AMI), so relaxing the rubric to `inclusive_story` and reducing packing window from `k=4` (`88.44 / 82.96`) to **`k=1` (`89.08 / 85.86`)** adds `+4.40` AMI / `+14.23` ARI (`p_holm=8.78e-04`). At `k=4`, reordering candidates from `sim_desc` to `sim_asc` or `shuffle` degrades HO AMI by `-0.77` / `-1.02` (raw `p=0.0386 / 0.0364`, `p_holm=0.6186`); **`k=1` structurally eradicates list-position bias**.
- *Cross-Encoder (`Qwen3-Reranker-0.6B`)* outputs sharp bimodal `yes/no` logits: raising recall requires *lowering* $\theta_m$ from $0.50$ to **$0.05$** alongside `kw=0`, boosting HO from `86.18 / 77.36` (`A1`) to **`87.51 / 79.97` (`E5`)**.
- *System-1 NLI (`laya-multilingual`)* over-predicts similarity, requiring the *opposite* direction—raising thresholds (`0.50 -> 0.70`) with wider hysteresis ($\theta_s=0.35, m_{\text{split}}=32, \delta=0.18$) to jump from `71.89` to **`83.29` HO AMI**.

**Conditional Safety of Step 1 Split & `CleanConstraintDSU` (`Table 8`).** On default high-purity `2D-SE`, Step-1 splits rarely fire productively, so `wo_split` matches full `FRAG-SED` within `±0.15` AMI (`p_holm=1.0000`) while cutting tokens by `41%–46%` (`628k -> 342k` on `Q5`, `` `$0.046` -> `$0.025` ``). However, **Table 8 evaluates cross-verifier conditional safety** (`Q5`, `E5`, and uncalibrated `A1`) whenever Step 0 is contaminated by coarse partitioning (`coarse_kmeans`: 3x coarser clusters, $k \approx 0.5\sqrt{N_t}$) or dense noisy edges (`noisy_2dse`: $k=25, \tau=0.38, \alpha=1.50$).

**Table 8: Conditional Utility of Step-1 Split & `CleanConstraintDSU` Under Coarse / Noisy Step-0 (`P27 HO` / `Full-37`, Family `F5`).**

| Step-0 Stress Base | Variant (`sys_id`) | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37` Full | Calls (`Sp_acc, blk_cl`) | Tokens | Diff vs Full / Base (`HO` `p_holm`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `coarse_kmeans` | `step0` ($B=0$) | 79.34/80.57/56.18 | 65.19/66.41/31.44 | 75.39/76.65/47.53 | 73.22/74.45/45.48 | 0 (0, 0) | 0 | Base |
| `coarse_kmeans` | `q5_full` | 88.63/89.33/87.30 | 78.32/78.90/73.23 | **84.91/85.61/82.48** | 84.18/84.82/81.22 | 1,419 (263, 0) | 440,860 | Anchor (`+9.52` vs step0, `9.80e-07`) |
| `coarse_kmeans` | `q5_wo_split` | 87.17/87.85/86.02 | 76.88/77.39/71.73 | 83.50/84.16/81.24 | 82.72/83.33/79.84 | 762 (0, 0) | 247,178 | **-1.41 / -1.24 (`3.67e-05`)** |
| `coarse_kmeans` | `q5bal_full` | 87.55/88.32/83.05 | 76.64/77.34/70.29 | 83.93/84.71/79.34 | 82.83/83.57/77.53 | 1,520 (354, 0) | 507,780 | Anchor (`+8.54` vs step0, `7.20e-07`) |
| `coarse_kmeans` | `q5bal_wo_split` | 86.25/86.99/81.67 | 76.62/77.18/71.63 | 83.23/83.94/79.40 | 82.09/82.75/77.33 | 814 (0, 0) | 282,759 | -0.70 / +0.06 (`0.0592`) |
| `coarse_kmeans` | `e5_full` | 86.46/87.28/80.22 | 76.32/77.04/68.75 | **83.53/84.34/77.35** | 82.08/82.85/75.26 | 1,000 (376, 5) | 459,001 | Anchor (`+8.14` vs step0, `3.90e-07`) |
| `coarse_kmeans` | `e5_wo_split` | 85.52/86.28/79.93 | 75.76/76.37/68.14 | 82.71/83.45/76.94 | 81.30/81.99/74.83 | 333 (0, 5) | 271,377 | **-0.82 / -0.40 (`0.0445`)** |
| `coarse_kmeans` | `e5_wo_cl` / `e5_hyst` | 86.70 / 86.31 | 76.57 / 76.15 | 83.75 / 83.35 | 82.32 / 81.92 | 997 / 1,004 | 455k / 464k | `wo_cl +0.22` (`0.9793`); `hyst +0.63` vs `ws` (`0.3589`) |
| `coarse_kmeans` | `a1_full` / `a1_wo_split` | 84.71 / 83.78 | 74.01 / 73.87 | 82.07 / 81.46 | 80.08 / 79.49 | 1,115 / 427 | 642k / 408k | `+6.68` vs step0 (`3.90e-07`); `ws -0.61` (`0.3589`) |
| `noisy_2dse` | `step0` ($B=0$) | 84.84/85.90/64.13 | 75.95/76.70/54.24 | 83.05/84.01/62.70 | 80.99/81.92/59.85 | 0 (0, 0) | 0 | Base |
| `noisy_2dse` | `q5_full` | 91.64/92.26/88.17 | 84.06/84.52/79.68 | **89.23/89.80/86.72** | 88.36/88.91/84.50 | 1,486 (324, 0) | 459,327 | Anchor (`+6.18` vs step0, `1.56e-05`) |
| `noisy_2dse` | `q5_wo_split` | 91.12/91.72/87.50 | 83.23/83.66/78.77 | 88.62/89.18/85.78 | 87.71/88.24/83.72 | 735 (0, 0) | 240,585 | **-0.61 / -0.94 (`0.0029`)** |
| `noisy_2dse` | `e5_full` | 90.43/91.12/84.75 | 83.23/83.76/78.54 | 88.59/89.24/83.55 | 87.32/87.94/82.07 | 1,057 (435, 2) | 473,608 | Anchor (`+5.54` vs step0, `7.20e-07`) |
| `noisy_2dse` | `e5_wo_split` | 90.66/91.26/85.97 | 82.94/83.42/78.86 | 88.51/89.08/84.24 | 87.32/87.87/82.89 | 320 (0, 2) | 260,067 | -0.08 / +0.69 (`0.9803`) |
| `noisy_2dse` | `e5_wo_cl` / `e5_hyst` | 90.44 / 90.43 | 83.33 / 83.19 | 88.65 / 88.57 | 87.36 / 87.30 | 1,057 / 1,066 | 474k / 481k | `wo_cl +0.07` (`1.0000`); `hyst +0.05` vs `ws` (`1.0000`) |
| `noisy_2dse` | `a1_full` / `a1_wo_split` | 88.18 / 88.36 | 81.89 / 81.45 | 87.08 / 86.94 | 85.46 / 85.37 | 1,149 / 394 | 622k / 370k | `+4.03` vs step0 (`7.82e-06`); `ws -0.14` (`1.0000`) |

Table 8 reveals an instructive **cross-verifier boundary on Step-1 split precision**: (i) under severe `coarse_kmeans` contamination, Step-1 splitting benefits **all three verifier regimes**—`Q5` (`+1.41 AMI / +1.24 ARI`, `p_holm=3.67e-05`), `E5` (`+0.82 AMI`, `p_holm=0.0445`), and uncalibrated `A1` (`+0.61 AMI`); (ii) under milder `noisy_2dse` contamination, strong generative `Q5` still captures clean Step-1 gains (`+0.61 AMI / +0.94 ARI`, `p_holm=0.0029`, `24/0/3`), whereas applying `E5`'s permissive merge threshold ($\theta_s=\theta_m=0.05$) symmetrically to splitting yields only `+0.08` NS AMI (`p_holm=0.9803`) and slight English over-splitting (`-0.69` HO ARI; `e5_hyst` with $\theta_s=0.25$ softens ARI to `83.64`). Meanwhile, `wo_cl` differs negligibly from `full` on fragment queries (`p_holm >= 0.9793`), confirming `CleanConstraintDSU` cannot-links serve as a zero-penalty safeguard on fragments whose decisive collapse-prevention impact surfaces under noisier post-pair Cluster-DSU (`Table 3`).

---

### 4.4 Token-Budget Frontier & 3-Rung Post-Pair Causal Ladder (RQ3)

To isolate the causal effect of **fragment-level** vs. **post-pair** verification under identical token caps ($B \in \{5\text{k}, 10\text{k}, 20\text{k}\}$ tokens/dataset), we evaluate a 3-rung causal ladder:
- **Rung 1 (`Post-Pair Graph Re-solve`):** Queries high-uncertainty individual post pairs in Step-0 neighborhoods, sets similarity weights $\to 1.0/0.0$, and re-runs `2D-SE`.
- **Rung 2a/2b (`Post-Pair + ClusterDSU noCL/CL`):** Translates the same post-pair queries directly into cluster-level DSU unions without (`2a`) or with (`2b`) transitive `CleanConstraintDSU` cannot-links.
- **Rung 3 (`Native FRAG-SED`):** Queries medoids-only fragment pairs with utility scheduling and `CleanConstraintDSU`.

**Table 3: Token-Budget Frontier & 3-Rung Matched-Budget Post-Pair Causal Ladder (`P27 HO` & `Full-37`).**

| Backend & Rung (`sys_id`) | Budget $B$ | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P27 HO` Micro | `P37` Full | Calls (`blk_cl`) | Tokens | Frag vs Rung (`HO`, `p_holm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q5` Rung 3 Frag (`Q5_B20k_sr10`) | 20,000 | 91.90/92.60/88.39 | 83.13/83.66/78.41 | **89.05/89.71/85.83** | 87.62/88.24/84.03 | 88.11/88.74/84.07 | 1,320 (0) | 414,593 | `+9.43` / `+34.54` (`8.90e-07`) |
| `Q5` Rung 2b Post-Pair+ClusterDSU (CL) | 20,000 | 82.59/83.80/67.96 | 37.81/38.71/19.57 | 64.18/65.36/46.63 | 56.99/58.14/37.50 | 63.22/64.30/47.03 | 1,202 (10,679) | 298,886 | **`+24.88` / `+39.20` (`8.90e-07`)** |
| `Q5` Rung 2a Post-Pair+ClusterDSU (noCL) | 20,000 | 78.73/80.15/60.68 | 4.33/4.94/0.73 | 47.62/48.81/34.86 | 38.91/40.01/26.16 | 46.56/47.62/34.75 | 1,919 (0) | 480,513 | Collapse (`CL +16.55`, `2.97e-04`) |
| `Q5` Rung 1 Post-Pair Graph | 20,000 | 81.73/83.43/54.37 | 72.04/73.19/42.66 | 79.62/81.14/51.29 | 77.60/79.04/47.95 | 77.54/79.00/49.30 | 3,086 (0) | 744,174 | vs `Q5_opt`: `+9.46` (`6.90e-07`) |
| `Q5` Rung 3 Frag (`Q5_B10k`) | 10,000 | 91.38/92.11/87.60 | 82.72/83.30/77.95 | **88.96/89.65/85.71** | 87.47/88.11/83.84 | 87.63/88.30/83.43 | 1,026 (0) | 313,303 | **`+8.76` / `+31.95` (`6.90e-07`)** |
| `Q5` Rung 2b Post-Pair+ClusterDSU (CL) | 10,000 | 82.85/84.06/68.14 | 38.26/39.20/19.69 | 64.73/65.92/47.17 | 57.98/59.14/38.59 | 63.57/64.66/47.19 | 1,114 (8,442) | 277,174 | `+24.24` / `+38.55` (`8.90e-07`) |
| `Q5` Rung 1 Post-Pair Graph | 10,000 | 82.26/83.88/56.13 | 72.53/73.65/45.09 | 80.20/81.67/53.76 | 78.05/79.44/50.25 | 78.05/79.46/51.36 | 1,554 (0) | 374,746 | — |
| `Q5` Rung 3 Frag (`Q5_B5k`) | 5,000 | 89.79/90.60/83.59 | 82.00/82.65/77.98 | **88.57/89.30/85.11** | 86.91/87.62/83.17 | 86.42/87.16/81.17 | 609 (0) | 182,871 | **`+8.05` / `+30.32` (`1.27e-06`)** |
| `Q5` Rung 2b Post-Pair+ClusterDSU (CL) | 5,000 | 83.38/84.58/69.45 | 61.74/62.85/36.09 | 75.10/76.32/55.43 | 72.10/73.27/49.71 | 74.03/75.18/55.02 | 726 (858) | 177,917 | `+13.47` / `+29.68` (`3.34e-06`) |
| `Q5` Rung 1 Post-Pair Graph | 5,000 | 82.47/84.05/56.86 | 73.05/74.13/46.21 | 80.52/81.94/54.79 | 78.34/79.71/51.20 | 78.39/79.76/52.26 | 788 (0) | 190,002 | — |
| `E5` Rung 3 Frag (`E5_reranker` / `E4_5k..20k`) | 5k–20k / $\infty$ | 89.32–90.41 / 83.79 | 80.38–81.42 / 74.48 | **87.22–87.51 / 79.47–79.97** | 85.99 / 77.87 | 85.45–86.52 | 345–1,437 | 191k–672k | **vs Rung 1: `+7.13..+8.01` (`<=6.90e-07`)** |
| `E5` Rung 2b ClusterDSU+CL (`B=20k/10k/5k`) | 5k–20k | 81.13–81.88 / 65.4–66.2 | 46.48–60.81 / 25.9–37.2 | 68.63–74.53 / 49.84–55.55 | 62.10–71.60 | 66.14–72.77 | 792–1,256 (1.9k–15.3k) | 171k–277k | **E5 `+12.98..+18.88` (`<=2.13e-05`)** |
| `E5` Rung 2a ClusterDSU noCL (`B=20k/10k/5k`) | 5k–20k | 77.79–81.04 / 59.1–64.9 | 9.71–57.20 / 1.86–29.3 | 50.35–72.51 / 34.47–50.99 | 42.30–69.23 | 48.35–70.73 | 857–1,990 (0) | 185k–443k | Collapse (`CL +18.28` @ 20k, `2.48e-04`) |
| `E5` Rung 1 Post-Pair Graph (`P0-4b`) | 5k–20k | 81.70–82.43 / 54.3–56.9 | 71.83–72.84 / 42.9–45.6 | 79.50–80.37 / 51.28–54.37 | 77.43–78.18 | 77.44–78.29 | 893–3,533 (0) | 188k–744k | Exact `27/0/0` loss @ `B=5k,20k` |

Three decisive conclusions emerge from Table 3:
1. **Smooth Pareto Budget Scaling:** Just `182,871` tokens (`` `$0.013` `` USD, `29.1%` of unbounded `Q5`) achieves `88.57 / 85.11` HO (`99.4%` of peak AMI); `B=20k, sr=0.10` touches **`89.05 / 85.83`** (`99.97%` of unbounded peak at `66.0%` tokens, `` `$0.030` ``). Disabling split rollover (`no_rollover`) on `Q5` gives identical scores (`p=1.000`, because cumulative token buckets already re-absorb unused headroom cleanly across blocks).
2. **Post-Pair Querying Fails Under Both Graph Re-solve and Cluster-DSU:** Re-solving `2D-SE` on post-pair queries (`Rung 1`) stagnates near `79.62–80.52` AMI—*actually degrading slightly as $B$ increases*—trailing `FRAG-SED` by **`+8.05..+9.46` AMI / `+30.32..+34.57` ARI** (`p_holm <= 1.27e-06`, `26/0/1`). Applying post-pair queries to DSU without CL (`Rung 2a`) causes total cluster collapse (`4.33` French AMI at `B=20k`), and even adding `CleanConstraintDSU` (`Rung 2b`, intercepting `10,679` transitive conflicts) stops at `64.18` (`-24.88` AMI / `-39.20` ARI below `FRAG-SED`).
3. **Complete 3-Rung Replication Across Cross-Encoders (`P0-4b` & `R2_GPU_PairDSU_E5`):** Local `0.6B E5` mirrors `Q5` across every single rung: `E5 Rung 2a (noCL)` collapses to `9.71` French AMI (`B=20k`), `E5 Rung 2b (+CL)` intercepts `15,327` transitive conflicts (`+18.28 AMI`, `p_holm=2.48e-04`) yet stalls at `68.63–74.53` HO AMI (`E5_reranker` beats `Rung 2b` by `+12.98..+18.88` AMI / `+24.43..+30.13` ARI, `p_holm <= 2.13e-05`), and `E5` beats `Rung 1` (`P0-4b`) by `+7.13..+8.01` HO AMI (`p_holm <= 6.90e-07`, `27/0/0` at `5k/20k`).

---

### 4.5 Pluggable Step-0 Bases & Multilingual Embeddings (`RQ4`)

**Table 4: Pluggable Step-0 Partitioners (`P0-2b`, Full-37 with `E5`) & Strong Multilingual Encoders (`P1-2`, `Event2018`).**

| Sub-Study / Step-0 or Encoder | Setting (`sys_id`) | `Event2012` Full | `Event2018` Full | **`P27 HO` (or `2018 HO-11`)** | Micro Wt | Calls / Tokens | Wall(s) / Delta |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **4A. `2d_se`** (`Step-0`) | `P0_2b_step0_2d_se` | 82.77/84.32/57.78 | 73.17/74.23/46.90 | 80.76/82.16/55.35 | 78.73/52.28 | 0 / 0 | 4.8s |
| **4A. `2d_se`** (`+ FRAG-SED × E5`) | `P0_2b_fragsed_e5_2d_se` | 90.41/91.24/83.79 | 81.42/82.11/74.48 | **87.51/88.33/79.97** | 85.99/77.87 | 1,437 / 671,756 | **27/27 vs S0 (`1.80e-07`)** |
| **4A. `spherical_kmeans`** (`Step-0`) | `P0_2b_step0_skm` | 65.53/70.97/22.58 | 52.27/57.13/9.21 | 61.94/67.32/17.22 | 59.28/13.92 | 0 / 0 | 4.3s |
| **4A. `spherical_kmeans`** (`+ E5`) | `P0_2b_fragsed_e5_skm` | 88.86/89.83/82.59 | 75.66/76.87/66.45 | **85.24/86.33/79.34** | 83.27/77.58 | 5,521 / 2,847,472 | **+23.31 / +62.12 (`1.00e-07`)** |
| **4A. `hdbscan`** (`Step-0`) | `P0_2b_step0_hdbscan` | 54.76/68.08/47.84 | 26.68/49.42/18.16 | 45.23/63.28/37.33 | 37.90/28.37 | 0 / 0 | 8.8s |
| **4A. `hdbscan`** (`+ E5`) | `P0_2b_fragsed_e5_hdb` | 83.86/85.98/77.57 | 63.78/68.79/57.16 | **79.48/82.72/74.34** | 76.46/69.79 | 16,563 / 16.31M | **+34.25 / +37.02 (`1.00e-07`)** |
| **4B. `bge_m3`** ($\tau=0.60$, `Step-0`) | `P1_2_bge_m3_cal_step0` | — | 81.30/82.05/54.36 | `18 HO`: 84.13/84.87/59.46 | 83.99/59.34 | 0 / 0 | 1.8s |
| **4B. `bge_m3`** ($\tau=0.60$, `Cosine`) | `P1_2_bge_m3_cal_cos` | — | 90.40/90.75/83.26 | `18 HO`: 90.81/91.18/81.90 | 90.61/81.45 | 750 / 0 | 78.9s |
| **4B. `bge_m3`** ($\tau=0.60$, **`+ E5`**) | `P1_2_bge_m3_cal_e5` | — | **91.71/92.01/87.99** | `18 HO`: **93.67/93.93/90.98** | **93.24/90.22** | 1,207 / 1.10M | **`+2.86 / +9.08` vs Cos (`9.77e-04`)** |
| **4B. `me5_large`** ($\tau=0.50$, `Cosine`) | `P1_2_me5_def_cos` | — | 2.79/3.30/0.50 | `18 HO`: 3.67/4.22/0.67 | 4.48/0.83 | 235 / 0 | **Cone Collapse** (`p50=0.8232`) |
| **4B. `me5_large`** ($\tau=0.50$, **`+ E5`**) | `P1_2_me5_def_e5` | — | **89.06/89.38/83.88** | `18 HO`: **90.25/90.60/85.74** | **90.18/85.02** | 1,454 / 1.53M | **`+86.58` vs Cos (`9.77e-04`)** |

**Table 4C: Full-37 Strong Multilingual Encoder Upgrade (`BAAI/bge-m3`: `Step-0` / `Cosine-Best` / `FRAG-SED × E5` / `FRAG-SED × Q5`, Family `F8`).**

| Regime | Stage (`sys_id`) | $\tau_{\text{knn}}$ | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P27 HO` Micro | `P37` Full | Calls / Tokens | Net FM (`EN` / `FR`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `def` | `Step-0` (`R2_bge_m3_def_step0`) | 0.50 | 82.91/84.11/60.95 | 81.61/82.24/55.49 | 84.38/85.37/61.45 | 83.32/84.25/58.52 | 82.35/83.30/58.59 | 0 / 0 | +0 / +0 |
| `def` | `Cosine-Best` | 0.50 | 89.70/90.46/85.47 | 89.93/90.22/80.74 | 90.24/90.83/83.94 | 89.13/89.67/80.68 | 89.80/90.35/83.42 | 3,731 / 0 | -556k / -5.38M |
| `def` | `FRAG-SED × E5` | 0.50 | 89.20/89.92/80.42 | 91.53/91.80/87.68 | **91.10/91.67/85.07** | 90.84/91.33/84.28 | 90.21/90.73/83.56 | 4,471 / 3.96M | -445k / -362k |
| `def` | `FRAG-SED × Q5` | 0.50 | 90.39/91.02/86.91 | 90.78/91.03/85.26 | 90.12/90.64/84.67 | 89.29/89.75/82.50 | 90.56/91.03/86.19 | 10,268 / 3.14M | -1.31M / -4.07M |
| `cal` | `Step-0` (`Dev-5 cal`) | 0.60 | 83.44/84.77/60.09 | 81.30/82.05/54.36 | 84.55/85.67/60.04 | 83.33/84.37/57.13 | 82.51/83.59/57.61 | 0 / 0 | +0 / +0 |
| `cal` | `Cosine-Best` (`Dev-5 cal`) | 0.60 | 89.32/90.21/83.38 | 90.40/90.75/83.26 | 90.40/91.10/83.27 | 89.55/90.19/80.73 | 89.79/90.45/83.33 | 2,165 / 0 | -756k / -1.99M |
| **`cal`** | **`FRAG-SED × E5` (`T4` `` `$0.014` ``)** | **0.60** | 89.89/90.66/82.91 | **91.71/92.01/87.99** | **91.93/92.51/86.60** | **91.42/91.93/85.18** | **90.68/91.24/85.11** | **2,624 / 2.01M** | **-305k / -346k** |
| `cal` | `FRAG-SED × Q5` (`` `$0.122` `` API) | 0.60 | 90.79/91.45/86.47 | 89.67/90.00/81.31 | 90.69/91.24/84.78 | 89.78/90.28/82.42 | 90.30/90.82/84.24 | 5,360 / 1.66M | -980k / **`-5.23M`** |

Three critical insights arise from Table 4:
1. **Architecture Independence & `4.2x–24.3x` Token Leverage:** `FRAG-SED` rescues even poor base partitioners across **all `27/27` held-out blocks** (`spherical_kmeans`: `17.22 -> 79.34` ARI; `hdbscan`: `45.23 -> 79.48` AMI; `p_holm=1.00e-07`), while `2D-SE` cuts Step-2 token load by `4.2x` vs. `spherical_kmeans` (`2.85M -> 672k`) and `24.3x` vs. `hdbscan` (`16.31M -> 672k`) by producing clean structural fragments upfront.
2. **Solving Cross-Lingual Gaps & Embedding Cone Anisotropy (`Table 4B`):** Replacing MiniLM on French `Event2018` with `Dev-5`-calibrated `BAAI/bge-m3` ($\tau_{\text{knn}}^*=0.60$) lifts `FRAG-SED × E5` to **`91.71 / 92.01 / 87.99`** Full-16 (**`93.67 / 93.93 / 90.98`** HO-11), beating `MiniLM × E5` by `+10.92` HO-11 AMI (`p_holm=0.0049`) and erasing the 8–9 point EN–FR gap. Meanwhile, auditing random intra-block cosine distributions on `Event2018 M_06` reveals why `intfloat/multilingual-e5-large` breaks threshold heuristics: its random pair cosine (`p10/p50/p95 = 0.7910 / 0.8232 / 0.8858`) sits in a narrow anisotropic cone (vs. `bge-m3`: `0.3563 / 0.4411 / 0.6496`), causing `Cosine Best` to collapse to `2.79` AMI while `FRAG-SED × E5` remains resilient at `89.06` Full / `90.25` HO-11 AMI.
3. **Full-37 Cross-Verifier Transfer on `BAAI/bge-m3` (`Table 4C`, Family `F8`):** Evaluating zero-recalibration transfer of both verifiers onto Full-37 `BAAI/bge-m3` reveals a sharp verifier asymmetry. Lightweight local `0.6B` `E5` (`cal`, GPU eq. `` `$0.014` ``) achieves the **highest overall accuracy in the repository (`91.93 / 92.51 / 86.60` `Pooled-27 HO`; `91.42 / 91.93 / 85.18` Micro; `90.68 / 91.24 / 85.11` `P37 Full`)**, significantly surpassing calibrated `bge-m3 Step-0` (`+7.37 AMI / +26.56 ARI`, `p_holm=1.97e-05 / 3.40e-06`), `bge-m3 Cosine-Best` (`+1.52 AMI`, `22/0/5` wins, `p_holm=0.0297`), and lifting over MiniLM `E5_reranker` (`+4.42 AMI / +6.62 ARI`, raw `p=0.0070`, `p_holm=0.0630`) and MiniLM `Q5_optimal` (`+2.85 AMI`, 95% CI `[+0.52, +5.31]`, raw `p=0.0619`) while preserving low false merges (`-304,838` EN / `-346,256` FR). By contrast, transferring `MiniLM`-tuned `inclusive_story` `Q5` zero-shot onto `bge-m3` (`cal`) still lifts overall `P27 HO` to `90.69 / 91.24 / 84.78` (`+1.61` over MiniLM `Q5_optimal`; `+6.13` over `bge-m3 Step-0`, `p_holm=0.0012`), yet trails `bge-m3 × E5` (`-1.24` AMI / `-1.81` ARI) because `inclusive_story` over-merges denser `bge-m3` French neighborhoods (`-5,228,587` French FM, concentrated in `M_09 -1.55M`, `M_13 -1.63M`, `M_14 -446k`, vs `E5`'s `-346k`—dropping FR HO to `89.47 / 79.08` even below `bge-m3 Cosine-Best` `90.81 / 81.90` and `def Q5` `90.19 / 82.30`), while on English tweets `all-MiniLM-L6-v2` remains slightly stronger than multilingual `bge-m3` (`91.96` vs `90.79` on `Q5`). Overall, `bge-m3 × E5` demonstrates that pairing a strong dense multilingual encoder with an ultra-light calibrated cross-encoder avoids prompt over-merging and sets a new non-oracle benchmark ceiling.

---

### 4.6 Cold-Cache Efficiency, Exposure & Error-Taxonomy Audit (RQ5)

Following the exact cold-cache runtime protocol of `RagSEDE` Fig. 5 [12], Table 11 measures uncached end-to-end execution (including Step-0 embedding, graph construction, `2D-SE`, and Step 1–2 verification with zero score-cache hits) on the three largest benchmark blocks (`Event2012 M_01` with 8,722 posts, `Event2018 M_01` with 5,356, and `Event2012 M_07` with 5,278), while Table 12 presents a Full-37 (`98,775` posts) exposure, propagation, and parse-error audit.

**Table 11: Cold-Cache End-to-End Runtime & Speedup on 3 Largest Open-Set Blocks (`RagSEDE` Fig. 5 Protocol).** *Includes embedding + graph + `2D-SE` Step-0 (`29.07s / 49.90s / 14.29s`, total `93.26s` on local GTX 1650 + CPU) plus cold verification (`0` cache hits, `0` parse errors).*

| System & Hardware | `EN M_01` (8,722) | `FR M_01` (5,356) | `EN M_07` (5,278) | Total 3-Block | Speedup vs `RagSEDE` (`32B` / `4o-mini`) | Calls (`M01/FR01/M07`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `RagSEDE w/o KMS` (`32B`, [12] Fig. 5) | >108ks (`>30h`) | 92,640s (25h 44m) | 86,040s (23h 54m) | 286,680s | — | — |
| `HISEvent` (`AAAI '24`, [12] Fig. 5) | 15,360s (4h 16m) | 6,000s (1h 40m) | 3,180s (53m) | 24,540s | 1.0× / 0.1× | 0 / 0 / 0 |
| `RagSEDE` (`deepseek-r1:32b`, 2×6000 Ada) | 13,680s (3h 48m) | 5,880s (1h 38m) | 6,000s (1h 40m) | 25,560s | 1.0× / 0.12× | KMS + RAG |
| `RagSEDE` (`gpt-4o-mini` API, [12] Fig. 5) | 1,320s (22m) | 960s (16m) | 840s (14m) | 3,120s | 8.2× / 1.0× | KMS + RAG |
| `FRAG-SED` Step-0 Only (GTX1650 + CPU) | 29.07s | 49.90s | 14.29s | 93.26s | 274.1× / 33.5× | 0 / 0 / 0 |
| `FRAG-SED × E5` (0.6B cold @ GTX1650 4GB) | 207.09s | 198.74s | 142.52s | 548.35s | 46.6× / 5.7× | 84 / 41 / 58 |
| **`FRAG-SED × E3`** (0.6B T4 + Step-0) | **35.27s** | **55.08s** | **19.00s** | **109.35s** | **233.8× / 28.5×** | 84 / 43 / 59 |
| `FRAG-SED × A1` (0.6B T4 + Step-0) | 38.98s | 56.64s | 21.14s | 116.75s | 218.9× / 26.7× | 110 / 56 / 79 |
| **`FRAG-SED × Q5_optimal`** (`Qwen3-8B` API) | 186.29s | 155.29s | 129.15s | **470.74s** | **54.3× / 6.6×** | 114 / 63 / 79 |
| **`FRAG-SED × Q5_B5k`** (`Qwen3-8B` API) | **56.14s** | **68.75s** | **38.60s** | **163.49s** | **156.3× / 19.1×** | 20 / 15 / 19 |

Even running on a single entry-level laptop GPU (4GB GTX 1650) or via synchronous SiliconFlow HTTPS API calls, `FRAG-SED` completes all three largest blocks end-to-end in **1.8–9.1 minutes** (`109.35s–548.35s`) compared to **7.1 hours** (`25,560s`) for local 32B `RagSEDE` on dual 48GB RTX 6000 Ada GPUs and **52 minutes** (`3,120s`) for `RagSEDE (gpt-4o-mini)`, while surpassing both in clustering accuracy (`p_holm=3.02e-04`).

**Table 12: Full-37 Post Exposure (`all_shown`), Unqueried Propagation ($\Delta\text{Micro-B}^3$) & Parse-Error Audit (`98,775` Posts).**

| System (`sys_id`) | Shown / Total | Micro % (`EN` / `FR`) | Macro % (`Min–Max`) | Unqueried Net Imp (`Imp / Deg`) | Mean Unq $\Delta\text{Micro-B}^3$ | Calls (`Sp_acc/cal`, `Mg_ops/cal`) | Parse Err (%) | Net FS Red. (`FS/Call`) | Net FM Red. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Step0_2DSE` | 0 / 98,775 | 0.00% (0.00% / 0.00%) | 0.00% | +0 (0 / 0) | +0.00 | 0 (0/0, 0/0) | 0 (0.000%) | +0 (0) | +0 |
| **`Q5_optimal`** | **4,028 / 98,775** | **4.08%** (4.88% / 3.30%) | 4.82% (2.11%–10.86%) | **+45,479** (57,762 / 12,283) | **+16.71** | 2,041 (277/881, 508/1,160) | **1 (0.049%)** | +35,793,460 (17,537) | -4,996,935 |
| `Q5_wo_split` | **2,103 / 98,775** | **2.13%** (2.24% / 2.02%) | 2.37% (1.42%–4.48%) | +43,444 (53,720 / 10,276) | +16.32 | 1,064 (0/0, 474/1,064) | 0 (0.000%) | +34,116,863 (**32,065**) | -5,077,615 |
| `Q5_B20k_sr10` | 2,701 / 98,775 | 2.73% (3.08% / 2.40%) | 3.22% (1.68%–6.61%) | +44,181 (55,781 / 11,600) | +16.48 | 1,320 (138/277, 471/1,043) | 1 (0.076%) | +34,743,092 (26,321) | -4,998,962 |
| `Q5_B10k` | 2,426 / 98,775 | 2.46% (2.90% / 2.02%) | 3.03% (1.10%–6.61%) | +43,469 (54,436 / 10,967) | +16.17 | 1,026 (138/277, 396/749) | 0 (0.000%) | +30,813,581 (30,033) | -4,686,945 |
| **`Q5_B5k`** | **1,681 / 98,775** | **1.70%** (2.09% / 1.33%) | 2.18% (0.60%–4.73%) | +41,099 (49,162 / 8,063) | +14.17 | 609 (80/144, 289/465) | 0 (0.000%) | +15,634,609 (25,673) | -2,081,807 |
| `Q5_anon_pseudonym_bal` | 4,052 / 98,775 | 4.10% (4.90% / 3.33%) | 4.83% (2.13%–10.53%) | +28,641 (52,264 / 23,623) | +10.18 | 2,109 (432/881, 533/1,228) | 2 (0.095%) | +15,934,245 (7,555) | -7,058,557 |
| `E5_reranker` | 3,915 / 98,775 | 3.96% (4.73% / 3.22%) | 4.68% (2.09%–10.64%) | +40,282 (55,613 / 15,331) | +14.44 | 1,437 (418/880, 411/557) | 0 (0.000%) | +26,145,468 (18,194) | -2,833,672 |
| `L5_hyst` | 1,188 / 98,775 | **1.20%** (1.40% / 1.02%) | 1.37% (0.67%–2.60%) | +22,968 (30,251 / 7,283) | +4.91 | 785 (137/447, 115/338) | 0 (0.000%) | +3,461,061 (4,409) | -322,115 |
| `K3_kev_hyst` | 1,190 / 98,775 | **1.20%** (1.40% / 1.01%) | 1.37% (0.65%–2.60%) | +32,560 (39,834 / 7,274) | +8.25 | 740 (191/447, 179/293) | 0 (0.000%) | +8,623,751 (11,654) | -618,812 |

Across `98,775` posts (`Table 12`), `Q5_optimal` sends only **`4,028` posts (`4.08%` micro; `4.82%` macro)** to `Qwen3-8B`, yet resolves **`+35,793,460`** false-split pairs (`17,537` pairs/call) and yields a **`+45,479`** net gain (`57,762` improved minus `12,283` degraded) in individual B³ F1 on *never-queried* posts (`+16.71` mean $\Delta\text{Micro-B}^3$), with just **`1` parse error across `2,041` API calls (`0.049%`)** at `` `$0.046` `` total USD (`0.12` cents/block). Dropping optional Step-1 splits (`Q5_wo_split`) halves exposure to **`2.13%`** (`32,065` FS/call) and `Q5_B5k` cuts exposure to **`1.70%`** (`$0.013` USD) while still improving `+41,099` unqueried posts. Even System-1 models (`L5/K3/C3`) expose just **`1.20%`** (`~1,190` posts). For cross-block evolution (Appendix E), `zero-token` prototype attraction linking reaches `84.78` G-AMI / `68.83` G-ARI on `Event2018` (`+5.54 / +21.93` vs Step-0) and `92.34 / 84.36` on `Event2012`.

---

### 4.7 Sensitivity, Privacy Anonymization, Variance & Qualitative Cases (RQ6)

**Step-0 Graph Grid & Failure Diagnostics (`Tables 9 & 9B`, Appendix F).** Across an 11-point Step-0 sensitivity grid (`Table 9` in Appendix F), intentionally over-fragmented Step-0 graphs ($k_{\text{knn}}=10, \tau_{\text{knn}}=0.60$, Step-0 `74.54 / 40.22`) are repaired cleanly by `Q5` to **`89.26 / 90.03 / 86.52`** HO, whereas over-merged coarse graphs ($k_{\text{knn}}=25, \tau_{\text{knn}}=0.50$, Step-0 `83.16 / 64.05`) cap out at `87.78 / 82.48` because irreversible Step-0 false merges bound Step-2 recall. Attribute weight $\alpha \in \{0.00, 0.50, 1.00\}$ remains stable (`88.49 / 89.08 / 88.88` HO AMI). Table 9B further diagnoses why `Q5_optimal` trails `Step0_2DSE` on only `2/27` held-out blocks—most visibly `Event2018 M_09` (`K^*=31`, `70.25 / 41.34` vs `Step-0 71.27 / 43.32`), where `inclusive_story` accepts `17/40` merges producing `-1,696,203` FM pairs, whereas `strict` raises `M_09` to `76.22 / 61.60`—and explains why uncalibrated `A1` ($\theta_m=0.50$) exhibits budget *non-monotonicity* (peaking at `B=20k: 86.49` before tail over-splits pull unbounded `A1` down to `86.18`), whereas calibrated `E5` ($\theta_m=0.05$) scales *monotonically* (`87.22 -> 87.36 -> 87.47 -> 87.51`).

**Multi-Source Variance & Native Language Equivalence (`Table 5D`).** Across 4 sources of variance on `Pooled-27 HO`: (1) **3-Run Repeat Stability (`temp=0.0`)**: **`89.08 ± 0.000 / 89.76 ± 0.000 / 85.86 ± 0.000`**; (2) **Stochastic Decoding (`temp=0.3, top_p=0.95`, 3 seeds)**: **`89.07 ± 0.012 / 89.76 ± 0.006 / 85.86 ± 0.023`**; (3) **Prompt Paraphrase Framing** (Default vs. Newsroom `para1` vs. Timeline `para2`, `temp=0.0`): **`89.06 ± 0.097 / 89.73 ± 0.074 / 85.50 ± 0.529`**; (4) **Native French Prompts (`Q5_fr_prompt`)** on `Event2018` Full-16 yield `83.68 / 84.23 / 79.70` vs. English rubric `83.42 / 83.96 / 78.84` (`+0.26` AMI, `p=0.3225`, statistically indistinguishable).

**100% Entity/Hashtag/Year/URL Anonymization (`Table 5A–5C`).** To rule out LLM memorization of `2012`/`2018` news facts and validate privacy-preserving deployment, `QueryAnonymizer` scrubs `100.00%` of NER entities, hashtags, `@mentions`, URLs, and 4-digit years using either query-consistent pseudonyms (`[ENT_k]`, `#[TAG_k]`) or blind redaction (`[ENTITY]`, `[HASHTAG]`), and runs strict `Dev-10` rubric selection:

**Table 5C: Leak-Free `Dev-10` Selection Under 100.00% Anonymization (`Qwen3-8B`, Full-37).**

| Mode | Rubric (`sys_id`) | Dev-10 (3-Met) | Selected? | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37` Full | Calls / Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pseudonym` | `strict` (`Q5_anon_pseu_str`) | 68.248 | No | 84.21/85.76/66.98 | 75.12/76.22/54.79 | 82.37/83.80/64.45 | 80.28/81.64/61.71 | 4,166 / 1.50M |
| **`pseudonym`** | **`balanced_subevent`** | **72.944** | **Yes (`Dev-10`)** | **87.85/88.85/77.47** | **76.19/76.95/65.06** | **84.87/85.79/75.28** | **82.81/83.70/72.11** | 2,109 / 812k |
| `pseudonym` | `inclusive_story` | 68.405 | No | 88.81/89.70/81.56 | 68.20/69.01/50.02 | 82.68/83.56/70.98 | 79.89/80.75/67.92 | 1,787 / 641k |
| **`blind`** | **`strict`** | **65.994** | **Yes (`Dev-10`)** | **83.44/85.04/64.63** | **73.73/74.90/52.46** | **81.51/82.97/62.67** | **79.24/80.66/59.37** | 4,208 / 1.32M |
| `blind` | `inclusive_story` | 62.805 | No | 87.46/88.42/78.03 | 60.47/61.38/40.05 | 78.76/79.75/65.14 | 75.79/76.73/61.61 | 1,735 / 544k |

Crucially, *zero-peeking* `Dev-10` automatically selects `balanced_subevent` for `pseudonym` (**`84.87 / 85.79 / 75.28`** HO, significantly outperforming Step-0 `2D-SE` by `+4.11 AMI / +19.93 ARI`, `p_holm=0.0055 / 1.02e-04`, and recovering `+15.04` French Full ARI (`+14.75` HO-11 ARI) over uncalibrated `inclusive_story`) and `strict` for `blind` (**`81.51 / 82.97 / 62.67`** HO, `+7.31 ARI` over Step-0, `p_holm=0.0013`)—proving relational event structure alone supports strong disambiguation without raw proper names or memorized timeline knowledge.

**Qualitative Case Studies (`qualitative_cases.json`).** Zero-cache-miss replay audits isolate four mechanistic behaviors using anonymized/redacted excerpts:
- **Case 1 (Super-Linear Size Leverage — `Event2012 M_01`):** `Step-0` achieves only `37.89 / 2.64` (`-22.1M` false splits). `Q5_optimal` (`83.15 / 80.78`, `114` calls) stitches core cluster `c10` (`size=6,598`, `#debate2012`) to small isolated fragment `c111` (`size=4`, `0` shared hashtags, $\cos=0.5494$) in **one** API call (`26,392` false splits resolved cleanly; `49` such clean same-event merges occur in `M_01`, resolving `20,753,064` net false-split pairs).
- **Case 2 (Defeating Cosine Avalanche False Merges — `Event2018 M_13`):** `IB_cosine_best` (`59.96 / 22.14`) merges French football match `#RCLRED` (`c12`, `size=233`) with viral herbal-tea meme `"J'en ai marre de la tisane"` (`c23`, `size=303`) at high embedding similarity ($\cos=0.8755$), injecting **`70,599` false-merge pairs** in one union (`-4,585,336` net FM across `M_13`). `Q5_optimal` (`78.90 / 76.35`) rejects that exact pair alongside `0.8539`-cosine football cross-match `#AFCBOM` vs. `#PSGASM` (`758,810` FM pairs prevented).
- **Case 3 (Over-Merge Boundary Diagnosis — `Event2018 M_09`):** `Q5_optimal` (`70.25 / 41.34`, `-1.70M` FM) over-merges `#Toulouse #vigilanceOrange` heatwave fragment `c0` (`size=76`) into `c23` (`#80kmh` speed-limit protests, `size=186`, $\cos=0.5875$, `14,136` FM pairs) because `inclusive_story` associates national French news keywords. `strict` (`76.22 / 61.60`) cleanly rejects this pair.
- **Case 4 (Disjoint-Keyword Reranker Bias):** Evaluating `25` genuine same-event pairs with disjoint auto-keywords on `Qwen3-Reranker-0.6B` confirms that removing keywords (`kw=5 -> kw=0`) lifts mean $p_{\text{yes}}$ from **`0.0528` to `0.3539`** while trimming prompt length `252.0 -> 222.7` tokens; on headline `#debate2012` vs. `#presidentialdebate` (`365` vs. `408` posts, $\cos=0.6481$), $p_{\text{yes}}$ jumps from **`0.01049` (`247` tok, rejected) to `0.97631` (`207` tok, accepted)**.

---

## 5. Related Work

**Graph- and PLM-Based Social Event Detection.** Supervised incremental GNNs such as `PP-GCN` [17], `KPGNN` [3], `FinEvent` [19], `QSGNN` [21], and `GraphHAM` [20], alongside prompt-tuned PLM approaches `CP-Tuning` [24], `RPLM-SED` [11], and `PromptSED` [25], learn event classifiers or contrastive edges on labeled closed-set block $M_0$. While effective near known event manifolds, they require annotated $M_0$ blocks and suffer transfer drops across languages and unseen event topologies. Unsupervised alternatives such as `EventX` [16], `HISEvent` [4] (hierarchical 2D structural entropy [10]), and `HyperSED` [26] eliminate labeled $M_0$ blocks, yet pure structural clustering leaves severe fragmentation under short ambiguous posts. `FRAG-SED` preserves `HISEvent`'s zero-$M_0$, unknown-$K_t^*$ foundations while healing fragment splits selectively in sub-quadratic calls.

**LLMs for Clustering and Social Event Detection.** General-purpose LLM clustering frameworks—`ClusterLLM` [28] (post-pair triplet feedback into fine-tuned encoders) and `Few-Shot LLM Clustering` [29] (pairwise constraint querying and summarization)—establish that LLMs excel at semantic equivalence judgments. In SED, supervised `LSED` [30] and `SED-Aug` [31] enrich training text with LLMs, while WWW '26 unsupervised frameworks `LHG` [20] and `RagSEDE` [12] apply LLMs directly to social streams via pseudo-labeling (`100%` of posts) or KMS+RAG+KB classification. `FRAG-SED` differs fundamentally in unit of verification, architecture independence, and cost: we verify compact medoids-only *structural fragments* (`4.08%` post exposure) rather than individual posts or anchors, support drop-in 0.6B cross-encoders and System-1 models alongside chat LLMs, eliminate retraining (`$0.013`–`$0.046` USD total), and establish a matched-budget 3-rung causal proof over post-pair querying.

---

## 6. Limitations, Ethics, Reproducibility & Conclusion

**Limitations & Future Work.** First, while `CleanConstraintDSU` guarantees transitive cannot-link consistency, Step-2 unions remain online and irreversible; though calibrated gating confines net degradation to `2/27` held-out blocks, adding bounded reversible split-back or multi-step entity verification (combining `Q5`'s recall with `strict`'s `M_09` precision) is a promising direction. Second, our cross-day prototype linker operates at zero tokens as a modular baseline; integrating structural-entropy inheritance/forgetting (`RagSEDE` [12]) over `FRAG-SED` fragments naturally extends `FRAG-SED` to continuous event evolution tracking (`SEE`). Third, Track B 4-bit models (`kev-9b`, `clef-flash`) were evaluated via direct zero-shot Laya recipe transfer; dedicated NF4 `Dev-10` calibration would raise their ceiling further.

**Ethical Considerations & Reproducibility.** Experiments follow Twitter dataset sharing protocols (`Event2012`, `Event2018`): no raw user tweets or API credentials are redistributed in public artifacts, only cluster predictions, anonymized diagnostic excerpts, and post IDs. Crucially, `FRAG-SED` exposes only **`1.20%–4.08%`** of raw stream text to external APIs and retains competitive clustering under **`100%`** entity/hashtag/year/URL masking. All local graph construction, Step-0 hashes, DSU merges, `PairScoreCache`, and immutable `TokenLedger` JSONL transcripts are released for full verification.

**Conclusion.** We introduced `FRAG-SED`, demonstrating that performing medoids-only, utility-prioritized selective verification at the structural *fragment* level—rather than the post, post-pair, or full-stream level—simultaneously resolves unsupervised over-fragmentation, achieves state-of-the-art open-world SED without $M_0$ training or $K_t^*$ priors (`89.08 / 89.76 / 85.86` HO at `` `$0.046` ``), shrinks raw-post exposure to `4.08%` (`1.70%` at `` `$0.013` ``), and improves cold-cache speed by orders of magnitude over contemporary LLM-based SED systems.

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
[15] Bang Liu, Fred X. Han, Di Niu, Linglong Kong, Kunfeng Lai, and Yu Xu. 2020. Story forest: Extracting events and telling stories from breaking news. *ACM Transactions on Knowledge Discovery from Data (TKDD)* 14, 3 (2020), 1–28.  
[16] AI Meta Llama Team. 2024. The Llama 3 herd of models. `arXiv:2407.21783` [cs.AI].  
[17] Hao Peng, Jianxin Li, Qiran Gong, Yangqiu Song, Yuanxing Ning, Kunfeng Lai, and Philip S. Yu. 2019. Fine-grained event categorization with heterogeneous graph convolutional networks. In *IJCAI '19*. 3238–3245.  
[18] Hao Peng, Jianxin Li, Yangqiu Song, Renyu Yang, Rajiv Ranjan, Philip S. Yu, and Lifang He. 2021. Streaming social event detection and evolution discovery in heterogeneous information networks. *ACM TKDD* 15, 5 (2021), 1–33.  
[19] Hao Peng, Ruitong Zhang, Shaoning Li, Yuwei Cao, Shirui Pan, and Philip S. Yu. 2022. Reinforced, incremental and cross-lingual event detection from social messages. *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)* 45, 1 (2022), 980–998.  
[20] Zitai Qiu, Rongwei Xu, Congbo Ma, Shan Xue, Jian Yang, Guanfeng Liu, Quan Z. Sheng, Amin Beheshti, and Jia Wu. 2026. LHG: LLM-enhanced and heterogeneous graph-induced for unsupervised social event detection. In *Proceedings of the ACM Web Conference 2026 (WWW '26)*. ACM, 3612–3623. `https://doi.org/10.1145/3774904.3792137`.  
[21] Jiaqian Ren, Lei Jiang, Hao Peng, Yuwei Cao, Jia Wu, Philip S. Yu, and Lifang He. 2022. From known to unknown: Quality-aware self-improving graph neural network for open set social event detection. In *CIKM '22*. ACM, 1696–1705.  
[22] Nils Reimers and Iryna Gurevych. 2019. Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In *EMNLP-IJCNLP '19*. 3982–3992.  
[23] Nguyen Xuan Vinh, Julien Epps, and James Bailey. 2009. Information theoretic measures for clusterings comparison: Is a correction for chance necessary? In *ICML '09*. 1073–1080.  
[24] Ziyun Xu, Chengyu Wang, Minghui Qiu, Fuli Luo, Runxin Xu, Songfang Huang, and Jun Huang. 2023. Making pre-trained language models end-to-end few-shot learners with contrastive prompt tuning. In *WSDM '23*. ACM, 438–446.  
[25] Xiaoyan Yu, Jiaqian Ren, Lei Jiang, Hao Peng, Zhifeng Hao, Li Sun, Kun Peng, Liehuang Zhu, and Philip S. Yu. 2025. PromptSED: An evolving topic-enhanced prompting framework for incremental social event detection. *Neural Networks* (2025), 107772.  
[26] Xiaoyan Yu, Yifan Wei, Shuaishuai Zhou, Zhiwei Yang, Li Sun, Hao Peng, Liehuang Zhu, and Philip S. Yu. 2025. Towards effective, efficient and unsupervised social event detection in the hyperbolic space. In *AAAI '25*, Vol. 39. 13106–13114.  
[27] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, et al. 2025. Qwen3 technical report. `arXiv:2505.09388`.  
[28] Yuwei Zhang, Zihan Wang, and Jingbo Shang. 2023. ClusterLLM: Large language models as a guide for text clustering. In *EMNLP '23*. ACL.  
[29] Vijay Viswanathan, Kiril Gashteovski, Carolin Lawrence, Tongshuang Wu, and Graham Neubig. 2024. Large language models enable few-shot clustering. *Transactions of the Association for Computational Linguistics (TACL)* 12 (2024), `arXiv:2307.01850`.  
[30] Zitai Qiu, Congbo Ma, Jia Wu, and Jian Yang. 2025. Text is all you need: LLM-enhanced incremental social event detection. In *ACL '25 (Volume 1: Long Papers)*. 4666–4680.  
[31] Congbo Ma, Yuxia Wang, Jia Wu, Jian Yang, Jing Du, Zitai Qiu, Qing Li, Hu Wang, and Preslav Nakov. 2025. Explicit and implicit data augmentation for social event detection. In *ACL '25 (Volume 1: Long Papers)*. 8402–8415.

---

## Appendices

### Appendix A: Glossary of Notations

| Notation | Definition |
| :--- | :--- |
| $S = \{M_1, \dots, M_T\}$ | Streaming sequence of open-set social message blocks (`N_t = |M_t|`) |
| $\mathbf{e}_i \in \mathbb{S}^{d-1}$ | L2-normalized sentence embedding of message $m_i$ |
| $G_t = (V_t, E_t, w)$, $\alpha$ | Multi-view kNN + attribute message graph with attribute boost $\alpha$ (`0.50`) |
| $k_{\text{knn}}, \tau_{\text{knn}}$ | Mutual sparse kNN graph neighborhood size (`15`) and similarity cutoff (`0.50`) |
| $H^{\mathcal{T}}(G_t)$ | 2D Structural Entropy under 2-level encoding tree $\mathcal{T}$ |
| $\Pi_0$, $m_0$ | Step-0 initial fragment partition and fragment count ($m_0 \ll N_t$) |
| $m_{\text{split}}, \delta$ | Minimum cluster size (`8`) and geometric separation cutoff (`0.12`) for Step-1 splitting |
| $\mathrm{sep}(R, P)$ | $\bar{s}_P - \mu_R^\top \mu_P$, cosine separability between farthest-first 2-means sub-clusters |
| $B_{\text{total}}, \rho_s, R_{\text{merge}}$ | Total token cap, Step-1 split budget ratio (`0.20`), and rolled-over merge budget |
| $\theta_m, \theta_s$ | Hysteresis match thresholds for Step-2 merging ($\theta_m$) and Step-1 keeping ($\theta_s \le \theta_m$) |
| $U(a), B_k(a), k, \tau_{\text{lo}}$ | Fragment merge utility, top-$k$ unconstrained candidate pack, width (`1` or `4`), and cosine gate (`0.50`) |
| $N_{\text{CL}}[r], N_Q[r]$ | Symmetric cannot-link and already-queried root sets in `CleanConstraintDSU` |
| `all_shown` | Exact boolean mask tracking the `4.08%` (`2.13%` w/o split) of raw posts sent to the verifier |

---

### Appendix B: Verbatim Verifier Prompts, Cross-Encoder Instruction & Anonymizer Rules

1. **Medoids-Only Input Format (`kw=0, clean_empty_keywords=True, med=2`):**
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
2. **Calibrated `Qwen3-8B` Optimal System Rubric (`inclusive_story`, English & Native French):**
   - *English:* `"You adjudicate whether social-media event fragments belong to the same developing real-world event or storyline.\nNote: Initial fragments are often over-split across sub-topics, reactions, retweets, or follow-up updates of one event.\nRules:\n- MATCH every candidate fragment that plausibly belongs to the same developing real-world event or storyline as the Anchor Fragment.\n- Reject ONLY clearly separate, unrelated incidents.\nOutput strictly valid JSON: {\"matches\": [<int id>, ...]} (empty list [] if none match)."`
   - *Balanced Subevent (Dev-10 Winner for Pseudonym Anonymization):* `"MATCH when a candidate fragment covers the same specific real-world incident, match, announcement, disaster, or developing story as the Anchor Fragment, INCLUDING different sub-angles, live updates, public reactions, quotes, or distinct hashtags about that exact event. Do NOT match genuinely different events..."`
   - *Strict Default (`Dev-0` & Blind Anonymization Winner):* `"MATCH ONLY when a candidate fragment covers the exact same specific incident, match, announcement, disaster, or developing story as the Anchor Fragment. Do NOT match fragments that merely share a broad topic, generic hashtag, or the same public figure on separate occasions."`
   - *Native French `inclusive_story` (`prompt_lang="fr"`):* Uses exact French rubric phrasing (`"Vous jugez si des fragments de messages sociaux appartiennent au meme evenement reel ou fil d'actualite en cours..."`) outputting strict JSON `{"matches": [<int id>, ...]}`.
3. **Cross-Encoder Instruction (`Qwen3-Reranker-0.6B`, `EVENT_INSTRUCT`):**
   - `"Judge whether the Document (Candidate Fragment) describes the EXACT SAME specific real-world event (same specific incident, match, announcement, disaster, or developing story) as the Query (Anchor Fragment). Answer yes ONLY if they refer to the exact same specific event; answer no if they merely share a broad topic, generic hashtag, or the same public figure on separate occasions."`
4. **`QueryAnonymizer` Scrubbing Specification (`frag_sed/anonymizer.py`):**
   - Collects dataset NER entities, hashtags, inline `@mentions`, URLs, proper nouns (excluding EN/FR function words and headline boilerplate), and 4-digit years strictly within the shown medoids of each query (preventing unshown cluster leakage), then applies longest-match accent-normalized substitution: **`pseudonym`** replaces unique entities/hashtags with query-local indexed tokens (`[ENT_1]`, `#[TAG_1]`, `[USER_1]`, `[URL]`, `[YEAR]`); **`blind`** strips all identity indices (`[ENTITY]`, `[HASHTAG]`, `[USER]`, `[URL]`, `[YEAR]`); timestamps default to `[DATE]`. Verification logs confirm `100.00%` surface redaction across all `37` blocks.

---

### Appendix C: Complete Per-Block Dataset Statistics & Step-0 Cross-Environment Parity

The evaluation suite spans **`98,775` open-set posts**: `Event2012` (`21` blocks, `50,152` posts) and `Event2018` (`16` blocks, `48,623` posts). Exact per-block message/event counts (`M_01..M_21` and `M_01..M_16`) are listed alongside per-block performance in Tables 10A–10B.
- **Cross-Environment Step-0 Parity (`run_p0_statistical_audit.py`):** Comparing local CPU `Step0` fingerprints against Google Colab T4 `Step0` across all `37` blocks shows **`35 / 37` exact bit-identical `K_0` matches** (`0 / 27` differences on held-out `Pooled-27 HO`; only 1-cluster BLAS rounding boundary differences on `Dev-10` prefixes `Event2012 M_05` (`61` vs `62`) and `Event2018 M_01` (`45` vs `46`), AMI difference $\le 0.08$ on `M_01`).

---

### Appendix D: Full 37-Block Open-Set Benchmark Comparison (`Tables 10A & 10B`)

Metrics follow `RagSEDE` [12] block-by-block format reported unifiedly as **`AMI / NMI / ARI`** (`%`). `Dev-5` (`M_01..M_05`) is prefix calibration; **`HO` (`M_06+`)** is the blind held-out primary benchmark.

**Table 10A: `Event2012` Full 21 Open-Set Blocks (`M_01..M_21`).**

| Block (`N_t`) | `HISEvent` | `RPLM_SED^d` | `RagSEDE` | `Step-0` | `Cosine` | `E5 (0.6B)` | `Q5_B5k` | **`Q5_optimal`** |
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
| `M_15` (2,549) | 72.00/74.00/27.00 | 82.00/83.00/78.00 | 91.00/92.00/**97.00** | 72.61/75.17/24.46 | 86.08/87.13/66.14 | 83.90/85.28/64.75 | 86.94/88.01/66.60 | **91.11**/91.82/88.88 |
| `M_16` (910) | 87.00/88.00/83.00 | 93.00/93.00/95.00 | 92.00/92.00/86.00 | 84.57/86.26/67.04 | 94.48/94.97/94.77 | **95.97/96.36/96.29** | 95.74/96.14/96.17 | **95.97/96.36/96.29** |
| `M_17` (2,676) | 81.00/82.00/56.00 | 86.00/86.00/89.00 | 93.00/93.00/95.00 | 82.28/83.53/46.67 | **95.52/95.79/97.81** | 94.91/95.22/97.32 | 90.63/91.18/89.40 | 90.46/91.03/89.23 |
| `M_18` (1,887) | 80.00/80.00/70.00 | 82.00/83.00/67.00 | 86.00/87.00/69.00 | 86.12/87.29/69.91 | 90.47/91.20/85.18 | 86.13/87.24/66.95 | 91.84/92.45/90.75 | **92.11/92.72/91.48** |
| `M_19` (1,399) | 87.00/88.00/63.00 | 90.00/91.00/90.00 | 89.00/90.00/76.00 | 85.60/86.90/59.97 | 90.65/91.38/76.31 | 92.41/93.01/90.84 | **93.01/93.51**/90.83 | 92.91/93.44/**90.96** |
| `M_20` (893) | 81.00/83.00/69.00 | 80.00/82.00/75.00 | 84.00/87.00/67.00 | 83.89/87.02/62.71 | 85.36/88.06/71.06 | **87.34/89.79/75.71** | 84.89/87.73/66.40 | 84.31/87.30/65.45 |
| `M_21` (2,411) | 69.00/70.00/45.00 | 71.00/74.00/44.00 | 76.00/78.00/38.00 | 74.87/77.04/34.61 | 77.72/79.49/46.19 | 80.06/81.67/49.36 | 81.77/83.22/69.58 | **82.28/83.66/70.78** |
| **Dev-5 Macro (`M_01..M_05`)** | 79.00/79.80/58.80 | 88.00/88.60/83.20 | 85.00/85.60/74.40 | 78.90/80.25/57.76 | 83.90/84.82/70.02 | 89.22/89.89/**85.71** | 83.97/84.88/71.70 | **91.22/91.82**/85.37 |
| **HO-16 Macro (`M_06..M_21`)** | 82.50/83.56/64.19 | 85.81/87.62/81.88 | 89.06/90.06/78.31 | 83.98/85.59/57.79 | 90.18/91.09/80.60 | 90.78/91.66/83.19 | 91.61/92.39/87.31 | **92.19/92.96/89.61** |
| **Full-21 Macro (`M_01..M_21`)** | 81.67/82.67/62.90 | 86.33/87.86/82.19 | 88.10/89.00/77.38 | 82.77/84.32/57.78 | 88.68/89.60/78.08 | 90.41/91.24/83.79 | 89.79/90.60/83.59 | **91.96/92.69/88.60** |
| **Full-21 Micro-Weighted** | 74.93/75.93/51.37 | 86.39/87.98/82.66 | 81.81/82.92/66.40 | 75.01/76.75/46.19 | 82.28/83.34/66.27 | 86.76/87.65/77.71 | 83.13/84.13/72.42 | **90.43/91.10/87.36** |

**Table 10B: `Event2018` Full 16 Open-Set Blocks (`M_01..M_16`).**

| Block (`N_t`) | `HISEvent` | `RPLM_SED^d` | `RagSEDE` | `Step-0` | `Cosine` | `E5 (0.6B)` | `Q5_B5k` | **`Q5_optimal`** |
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
| **Dev-5 Macro (`M_01..M_05`)** | 76.80/77.60/56.20 | 78.40/78.20/75.40 | 73.20/74.40/61.80 | 66.76/67.79/36.09 | 76.51/77.09/63.21 | 78.49/79.11/72.67 | 77.29/77.93/69.34 | **80.94/81.42/75.41** |
| **HO-11 Macro (`M_06..M_16`)** | 82.64/83.27/65.00 | 74.00/74.91/63.64 | 73.27/74.91/59.09 | 76.08/77.16/51.82 | 81.29/81.97/70.00 | 82.75/83.47/75.30 | 84.15/84.79/**81.91** | **84.55/85.11**/80.40 |
| **Full-16 Macro (`M_01..M_16`)** | 80.81/81.50/62.25 | 75.38/75.94/67.31 | 73.25/74.75/59.94 | 73.17/74.23/46.90 | 79.80/80.44/67.88 | 81.42/82.11/74.48 | 82.00/82.65/77.98 | **83.42/83.96/78.84** |
| **Full-16 Micro-Weighted** | 81.03/81.65/63.45 | 74.92/75.45/67.34 | 72.88/74.32/59.75 | 72.27/73.31/45.89 | 78.58/79.22/65.84 | 80.80/81.46/74.13 | 81.32/81.96/77.60 | **82.73/83.26/78.06** |

---

### Appendix E: Track B 4-Bit Transfer, Cross-Day Linking (`Table 6`) & `Dev-10` Objective Audit (`Table 7B`)

**Table 6: Track B Zero-Shot 4-Bit Transfer (`nf4_bf16`) & Zero-Token Cross-Day Linking (`M_06+`).**

| Model (`sys_id`) | Track / Prec | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37` Full | Calls / Tokens | Cross-Day `Event2018` (`proto_attr@0.85`) | Cross-Day `Event2012` (`proto@0.90` / `@0.85`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Step0_2DSE` | Ref (CPU) | 82.77/84.32/57.78 | 73.17/74.23/46.90 | 80.76/82.16/55.35 | 78.62/79.96/53.08 | 0 / 0 | 79.24 / 46.90 | 86.29 / 39.43 |
| `L5_unified` (`322M`) | Track A (FP32) | 85.55/86.86/69.02 | 75.12/76.14/53.96 | 83.04/84.27/64.41 | 81.04/82.22/62.51 | 788 / 139,514 | 80.50 / 49.58 | 88.12 / 49.36 |
| `K3_kev_hyst` | Track B (NF4) | 86.96/88.08/71.73 | 77.93/78.78/65.03 | **84.95/85.99/71.18** | 83.06/84.06/68.83 | 740 / 106,422 | 83.26 / 66.95 | 88.96 / 50.75 |
| `K1_kev_wo_split` | Sensitivity (NF4) | 87.00/88.08/71.74 | 77.92/78.73/65.10 | 84.98/85.99/71.24 | 83.07/84.04/68.87 | 292 / 56,919 (`$0.049`) | 83.31 / 67.03 | 89.05 / 50.84 |
| `C3_clef_hyst` | Track B (NF4) | 86.86/87.99/71.65 | 75.89/76.85/57.57 | 84.33/85.42/68.95 | 82.12/83.17/65.56 | 779 / 246,924 | 82.05 / 59.93 | 88.79 / 51.21 |
| `E5_reranker` (`0.6B`) | Track A (FP16) | 90.41/91.24/83.79 | 81.42/82.11/74.48 | 87.51/88.33/79.97 | 86.52/87.29/79.76 | 1,437 / 671,756 | 83.89 / 65.73 | 91.21 / 73.92 |
| `Q5_optimal` (`Qwen3-8B`) | Track A (API) | 91.96/92.69/88.60 | 83.42/83.96/78.84 | **89.08/89.76/85.86** | 88.27/88.91/84.38 | 2,041 / 628,306 | **84.78 / 68.83** | **92.34 / 84.36** |

Notice that zero-shot `K3_kev_hyst` significantly outperforms its source recipe `L5_hyst` (`+1.65 AMI`, `p_holm=0.0208`) and `K1_kev_wo_split` halves NF4 tokens (`56,919`, `499.0s`, `` `$0.049` ``).  
**Table 7B (`Dev-10` Objective Audit):** Switching the `Dev-10` selection objective from legacy 5-metric mean to the aligned 3-metric `ami_nmi_ari` mean leaves the winners of `Qwen3-8B` (`Q2_k1`: `89.08 / 89.76 / 85.86`), `Pseudonym Anon` (`balanced_subevent`: `84.87 / 85.79 / 75.28`), and `Blind Anon` (`strict`: `81.51 / 82.97 / 62.67`) **100% unchanged**; on `Reranker`, aligned 3-metric would pick `E2_nokw_thr_0p01` (`87.67 / 88.40 / 82.26` HO).

---

### Appendix F: Extended Sensitivity Grids (`Tables 7, 9, 9B`), Variance Decomposition, Holm-Bonferroni Families & Figure Specifications

**Table 7: Complete `Qwen3-8B Q5` Hyperparameter & Stress Grid (`Pooled-27 HO` / `Full-37`).**

| Variant (`sys_id`) | Setting / Stress Dimension | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37` Full | Calls | Tokens | Net FS / FM Red. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q5_optimal` | Anchor (`inc_story, med=2, kw=0, k=1, tau=0.50`) | 91.96/92.69/88.60 | 83.42/83.96/78.84 | 89.08/89.76/85.86 | 88.27/88.91/84.38 | 2,041 | 628,306 | +35.79M / -5.00M |
| `Q5_kw2` / `Q5_kw5` | Summary Keywords (`max_keywords=2 / 5`) | 91.75 / 91.12 | 83.57 / 83.82 | 89.43 / 89.28 (ARI 86.78 / 85.64) | 88.21 / 87.97 | 2,196 / 2,157 | 722k / 751k | `p_holm=1.000` vs `kw=0` |
| `Q5_med1` / `Q5_med3` | Medoid Count (`max_medoids=1 / 3`) | 91.38 / 91.88 | 80.35 / 83.59 | 87.80 / 89.24 (ARI 81.80 / 86.11) | 86.61 / 88.30 | 2,007 / 2,047 | 498k / 743k | `med=1` hurts FR (`-3.07`) |
| `Q5_k2` / `Q5_k4` | Pack Window (`k=2 / k=4 sim_desc`) | 90.82 / 89.79 | 81.62 / 83.20 | 88.09 / 88.44 (ARI 82.93 / 82.96) | 86.84 / 86.94 | 1,636 / 1,391 | 549k / 490k | — |
| `Q5_k4_sim_asc` / `shuffle` | Position Bias (`k=4`) | 89.52 / 89.59 | 81.60 / 82.17 | 87.68 / 87.42 (ARI 80.27 / 79.49) | 86.10 / 86.38 | 1,408 / 1,393 | 499k / 494k | `-0.77 / -1.02` vs `k=4` |
| `Q5_rubric_balanced_k1` | Rubric at `k=1` (`balanced_subevent`) | 91.32/92.11/86.47 | 83.30/83.89/79.35 | 88.90/89.63/84.90 | 87.85/88.55/83.39 | 2,207 | 731,735 | +32.22M / -3.33M |
| `Q5_rubric_strict_k1` | Rubric at `k=1` (`strict`) | 86.46/87.72/72.92 | 77.47/78.45/63.20 | 84.67/85.84/71.86 | 82.57/83.71/68.72 | 3,463 | 1,052,270 | +5.74M / -0.47M |
| `Q5_tau0p45` / `Q5_tau0p55` | Cosine Gate ($\tau_{\text{lo}} = 0.45 / 0.55$) | 91.85 / 91.67 | 83.41 / 83.50 | 89.06 / 88.85 (ARI 85.68 / 85.09) | 88.20 / 88.14 | 2,591 / 1,718 | 804k / 523k | Broad plateau |
| `Q5_B10k` / `Q5_B10k_sr0` | $B=10\text{k}$ (`sr=0.20` vs `sr=0.00`) | 91.38 / 91.62 | 82.72 / 82.81 | 88.96 / 88.93 (ARI 85.71 / 85.82) | 87.63 / 87.81 | 1,026 / 841 | 313k / 264k | `p=1.000` (`sr0`) |

**Table 9: 11-Point Step-0 Graph Sensitivity Grid (`k_knn, tau_knn, alpha`, `Step-0` vs `+ Q5` vs `+ E5`).**

| `(k_knn, tau_knn, alpha)` | Step-0 `Event2012` | Step-0 `Event2018` | Step-0 `P27 HO` | **`+ Q5` `P27 HO`** | `+ Q5` `P37` | `Q5` Calls / Tok | **`+ E5` `P27 HO`** | `+ E5` `P37` | `E5` Calls / Tok |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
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

Notice that across all 11 Step-0 configurations (`Step-0 P27 HO` spanning `8.62` AMI from `74.54` to `83.16`), `E5` remains remarkably invariant inside an **`87.35–88.17` AMI band (`0.82` spread)**—tighter still than `Q5`'s `87.72–89.26` (`1.54` spread)—confirming strong cross-verifier robustness to moderate Step-0 graph shifts.

**Table 9B: Hard-Block Failure Diagnosis (`Event2018 M_09`, $K^*=31$) & Budget Non-Monotonicity (`A1` vs `E5`).**  
- On `Event2018 M_09`: `Step0_2DSE` (`K_f=40`: `71.27 / 43.32`), `IB_cosine_best` (`K_f=29`: `79.05 / 73.90`), `Q_default` (`K_f=55`: `76.24 / 64.75`), `Q5_rubric_strict_k1` (`K_f=55`: `76.22 / 61.60`), `Q5_optimal` (`K_f=34`: `70.25 / 41.34`, `17/40` merges, `-1,696,203` net FM), `K3_kev_hyst` (`79.07 / 72.96`), `IB_oracle_upper` (`82.83 / 81.85`).  
- Uncalibrated `A1` ($\theta_m=0.50$) budget trajectory (`HO`): `B=2k` `84.76` $\to$ `B=5k` `86.04` $\to$ `B=10k` `86.21` $\to$ `B=20k` `86.49 / 78.16` (peak) $\to$ Unbounded `86.18 / 77.36` (`880` split calls), whereas merge-only `C2_B20k_sr0` reaches `86.50`; calibrated `E5` ($\theta_m=0.05$) scales monotonically (`87.22 -> 87.36 -> 87.47 -> 87.51`).

**Multi-Source Variance Decomposition (`Table 5D`, `Pooled-27 HO`):** (1) Repeat greedy (`temp=0.0`, `n=3`): `89.08±0.000 / 89.76±0.000 / 85.86±0.000`; (2) Sampling (`temp=0.3, top_p=0.95`, `n=3`): `89.07±0.012 / 89.76±0.006 / 85.86±0.023`; (3) Prompt Paraphrase Framing (`n=3`): `89.06±0.097 / 89.73±0.074 / 85.50±0.529`; (4) Random Order $B=10\text{k}$ (`n=5`): `86.17±0.248 / 86.98±0.243 / 76.25±0.923` ($B=5\text{k}$ `83.82±0.348 / 67.44±1.237`). Complete Holm-Bonferroni tables (`732` rows across `155` systems spanning Families `F1_Main_External` through `F8_BGEM3_Full37`) are archived verbatim in [`P0_P1_AUDIT_REPORT.md`](P0_P1_AUDIT_REPORT.md).

**Publication Figure Specifications (`Figs. 1–5` Plotting Matrix):**
- **Fig. 1 (Full-Width Architecture & $a\cdot b$ Leverage, §1):** Dual-panel schematic generated from [`frag_sed/algorithm.py`](../frag_sed/algorithm.py) showing `Step 0 -> Step 1 -> U(a) k=1 Step 2 -> CleanConstraintDSU` alongside post-pair ($O(1)$/call) vs. fragment union ($a\cdot b$/call, `M_01`: `+20.75M` FS resolved).
- **Fig. 2 (Token-Budget Pareto & 3-Rung Causal Ladder, §4.4):** Two-panel line plot ($B \in \{0, 5\text{k}, 10\text{k}, 20\text{k}, \infty\}$) plotting `HO AMI` & `HO ARI` from Table 3 across Rung 1 (`Post-Pair Graph`), Rung 2a/2b (`Cluster-DSU noCL/CL` for both `Q5` and `E5`), Rung 3 (`Q5` & `E5`), and `Random 5-Seed` error bands (`mean ± std`).
- **Fig. 3 (Cosine Anisotropy & Full-37 `bge-m3` Lift, §4.5):** Violin/ECDF of random pair cosine similarity (`me5-large` `p50=0.8232` vs `bge-m3` `p50=0.4411`) paired with grouped bars across `Event2018 HO-11` (`Table 4B`) and Full-37 `P27 HO` (`Table 4C`: `Step-0`, `Cosine-Best`, `FRAG-SED × E5` `91.93`, `FRAG-SED × Q5` `90.69`).
- **Fig. 4 (Cold Runtime vs. `RagSEDE` Fig. 5 & Exposure/Propagation, §4.6):** Log-scale grouped bar chart on `M_01` (EN), `M_01` (FR), `M_07` (EN) comparing `RagSEDE w/o KMS`, `HISEvent`, `RagSEDE (32B & 4o-mini)`, `FRAG-SED × E5` (GTX 1650 & T4 `E3`), `Q5_optimal`, and `Q5_B5k`, paired with Full-37 exposure (`1.70%–4.08%`) vs. net improved unqueried posts (`+41k–+45.5k`) from Table 12.
- **Fig. 5 (Opposite Calibration Polarity & `100%` Anonymization Interaction, §4.3 / §4.7):** Two-panel plot of (a) threshold/rubric shift across `Qwen3-8B`, `Reranker`, and `Laya` plus `k=4` position bias vs. `k=1`, and (b) `strict` vs. `balanced` vs. `inclusive` across `Unmasked`, `Pseudonym`, and `Blind` on `P27 HO` (`Dev-10` selection highlighted).
