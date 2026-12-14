# FRAG-SED P0 / P1 / R2 统计显著性、多重检验校正、加权均分、成本与消融诊断审计报告

> 自动生成自仓库真实逐块归档（[run_p0_statistical_audit.py](../scripts/run_p0_statistical_audit.py)）。

## 1. 配对 Wilcoxon 检验、Holm-Bonferroni 校正与效应量（`Pooled-27 HO`）

| Family | 对比组合 (`A vs B`) | 指标 | Mean A | Mean B | Diff | 95% CI | Raw `p` | **`p_holm`** | Rank-Biserial `r` | Cohen `dz` | W/T/L |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `F1_Main_External` | `Q5_optimal vs Step0_2DSE` | AMI | 89.08 | 80.76 | +8.32 | `[+5.95, +10.82]` | 4.92e-07 | **6.88e-06** | +0.952 | +1.284 | 25/0/2 |
| `F1_Main_External` | `Q5_optimal vs Step0_2DSE` | NMI | 89.76 | 82.16 | +7.60 | `[+5.40, +9.93]` | 4.92e-07 | **6.88e-06** | +0.952 | +1.256 | 25/0/2 |
| `F1_Main_External` | `Q5_optimal vs Step0_2DSE` | ARI | 85.86 | 55.35 | +30.50 | `[+22.55, +38.65]` | 2.09e-07 | **2.92e-06** | +0.968 | +1.418 | 25/0/2 |
| `F1_Main_External` | `Q5_optimal vs HISEvent` | AMI | 89.08 | 82.56 | +6.52 | `[+3.69, +9.41]` | 2.09e-04 | **0.0013** | +0.767 | +0.846 | 23/0/4 |
| `F1_Main_External` | `Q5_optimal vs HISEvent` | NMI | 89.76 | 83.44 | +6.32 | `[+3.58, +9.05]` | 3.39e-04 | **0.0020** | +0.746 | +0.855 | 22/0/5 |
| `F1_Main_External` | `Q5_optimal vs HISEvent` | ARI | 85.86 | 64.52 | +21.34 | `[+13.08, +29.86]` | 4.09e-05 | **4.50e-04** | +0.831 | +0.949 | 22/0/5 |
| `F1_Main_External` | `Q5_optimal vs RPLM_SED_d` | AMI | 89.08 | 81.00 | +8.08 | `[+5.96, +10.19]` | 4.92e-07 | **6.88e-06** | +0.952 | +1.413 | 26/0/1 |
| `F1_Main_External` | `Q5_optimal vs RPLM_SED_d` | NMI | 89.76 | 82.44 | +7.32 | `[+5.17, +9.44]` | 2.04e-06 | **2.45e-05** | +0.921 | +1.268 | 25/0/2 |
| `F1_Main_External` | `Q5_optimal vs RPLM_SED_d` | ARI | 85.86 | 74.44 | +11.41 | `[+6.62, +16.23]` | 6.33e-05 | **6.33e-04** | +0.815 | +0.868 | 23/0/4 |
| `F1_Main_External` | `Q5_optimal vs RagSEDE` | AMI | 89.08 | 82.63 | +6.45 | `[+4.07, +9.07]` | 3.02e-05 | **3.02e-04** | +0.841 | +0.950 | 22/0/5 |
| `F1_Main_External` | `Q5_optimal vs RagSEDE` | NMI | 89.76 | 83.89 | +5.87 | `[+3.70, +8.30]` | 2.21e-05 | **2.21e-04** | +0.852 | +0.944 | 22/0/5 |
| `F1_Main_External` | `Q5_optimal vs RagSEDE` | ARI | 85.86 | 70.48 | +15.38 | `[+9.07, +22.30]` | 1.84e-04 | **0.0017** | +0.772 | +0.848 | 20/0/7 |
| `F1_Main_External` | `Q5_optimal vs IB_cosine_best` | AMI | 89.08 | 86.56 | +2.52 | `[+0.48, +4.74]` | 0.0174 | **0.0522** | +0.518 | +0.433 | 19/0/8 |
| `F1_Main_External` | `Q5_optimal vs IB_cosine_best` | NMI | 89.76 | 87.37 | +2.39 | `[+0.45, +4.50]` | 0.0151 | **0.0452** | +0.529 | +0.431 | 19/0/8 |
| `F1_Main_External` | `Q5_optimal vs IB_cosine_best` | ARI | 85.86 | 76.28 | +9.58 | `[+2.60, +16.62]` | 0.0151 | **0.0570** | +0.529 | +0.498 | 19/0/8 |
| `F1_Main_External` | `Q5_optimal vs E5_reranker` | AMI | 89.08 | 87.51 | +1.57 | `[+0.41, +2.81]` | 0.0176 | **0.0522** | +0.533 | +0.480 | 20/1/6 |
| `F1_Main_External` | `Q5_optimal vs E5_reranker` | NMI | 89.76 | 88.33 | +1.43 | `[+0.36, +2.60]` | 0.0188 | **0.0452** | +0.527 | +0.468 | 20/1/6 |
| `F1_Main_External` | `Q5_optimal vs E5_reranker` | ARI | 85.86 | 79.97 | +5.88 | `[+1.87, +10.19]` | 0.0142 | **0.0570** | +0.550 | +0.516 | 19/1/7 |
| `F1_Main_External` | `Q5_B5k vs HISEvent` | AMI | 88.57 | 82.56 | +6.01 | `[+3.26, +8.66]` | 3.39e-04 | **0.0017** | +0.746 | +0.822 | 23/0/4 |
| `F1_Main_External` | `Q5_B5k vs HISEvent` | NMI | 89.30 | 83.44 | +5.85 | `[+3.21, +8.37]` | 4.27e-04 | **0.0021** | +0.735 | +0.836 | 23/0/4 |
| `F1_Main_External` | `Q5_B5k vs HISEvent` | ARI | 85.11 | 64.52 | +20.59 | `[+13.86, +27.53]` | 1.59e-05 | **1.91e-04** | +0.862 | +1.111 | 22/0/5 |
| `F1_Main_External` | `Q5_B5k vs RPLM_SED_d` | AMI | 88.57 | 81.00 | +7.57 | `[+5.19, +9.97]` | 3.77e-06 | **4.15e-05** | +0.905 | +1.164 | 25/0/2 |
| `F1_Main_External` | `Q5_B5k vs RPLM_SED_d` | NMI | 89.30 | 82.44 | +6.85 | `[+4.51, +9.30]` | 1.14e-05 | **1.25e-04** | +0.873 | +1.056 | 23/0/4 |
| `F1_Main_External` | `Q5_B5k vs RPLM_SED_d` | ARI | 85.11 | 74.44 | +10.66 | `[+5.31, +16.07]` | 0.0017 | **0.0101** | +0.667 | +0.725 | 21/0/6 |
| `F1_Main_External` | `Q5_B5k vs RagSEDE` | AMI | 88.57 | 82.63 | +5.94 | `[+3.64, +8.45]` | 6.33e-05 | **5.07e-04** | +0.815 | +0.912 | 22/0/5 |
| `F1_Main_External` | `Q5_B5k vs RagSEDE` | NMI | 89.30 | 83.89 | +5.41 | `[+3.30, +7.73]` | 7.29e-05 | **5.83e-04** | +0.809 | +0.901 | 21/0/6 |
| `F1_Main_External` | `Q5_B5k vs RagSEDE` | ARI | 85.11 | 70.48 | +14.63 | `[+7.66, +21.67]` | 9.20e-04 | **0.0064** | +0.698 | +0.772 | 19/0/8 |
| `F1_Main_External` | `E5_reranker vs Step0_2DSE` | AMI | 87.51 | 80.76 | +6.75 | `[+4.99, +8.59]` | 4.47e-08 | **6.70e-07** | +0.989 | +1.415 | 26/0/1 |
| `F1_Main_External` | `E5_reranker vs Step0_2DSE` | NMI | 88.33 | 82.16 | +6.17 | `[+4.53, +7.88]` | 7.45e-08 | **1.12e-06** | +0.984 | +1.391 | 25/0/2 |
| `F1_Main_External` | `E5_reranker vs Step0_2DSE` | ARI | 79.97 | 55.35 | +24.62 | `[+18.17, +31.23]` | 1.49e-07 | **2.24e-06** | +0.974 | +1.411 | 25/0/2 |
| `F1_Main_External` | `E5_reranker vs HISEvent` | AMI | 87.51 | 82.56 | +4.95 | `[+2.43, +7.43]` | 5.36e-04 | **0.0021** | +0.725 | +0.733 | 23/0/4 |
| `F1_Main_External` | `E5_reranker vs HISEvent` | NMI | 88.33 | 83.44 | +4.88 | `[+2.46, +7.25]` | 5.98e-04 | **0.0024** | +0.720 | +0.756 | 22/0/5 |
| `F1_Main_External` | `E5_reranker vs HISEvent` | ARI | 79.97 | 64.52 | +15.46 | `[+8.59, +22.41]` | 3.39e-04 | **0.0027** | +0.746 | +0.842 | 21/0/6 |
| `F1_Main_External` | `E5_reranker vs RPLM_SED_d` | AMI | 87.51 | 81.00 | +6.51 | `[+3.73, +9.08]` | 5.49e-05 | **4.94e-04** | +0.820 | +0.897 | 23/0/4 |
| `F1_Main_External` | `E5_reranker vs RPLM_SED_d` | NMI | 88.33 | 82.44 | +5.88 | `[+3.22, +8.43]` | 5.49e-05 | **4.94e-04** | +0.820 | +0.841 | 23/0/4 |
| `F1_Main_External` | `E5_reranker vs RPLM_SED_d` | ARI | 79.97 | 74.44 | +5.53 | `[-0.96, +11.67]` | 0.0436 | **0.0871** | +0.444 | +0.321 | 20/0/7 |
| `F1_Main_External` | `E5_reranker vs RagSEDE` | AMI | 87.51 | 82.63 | +4.88 | `[+2.81, +7.03]` | 1.84e-04 | **0.0013** | +0.772 | +0.859 | 21/0/6 |
| `F1_Main_External` | `E5_reranker vs RagSEDE` | NMI | 88.33 | 83.89 | +4.44 | `[+2.51, +6.43]` | 1.43e-04 | **9.99e-04** | +0.783 | +0.849 | 22/0/5 |
| `F1_Main_External` | `E5_reranker vs RagSEDE` | ARI | 79.97 | 70.48 | +9.49 | `[+3.71, +15.20]` | 0.0019 | **0.0101** | +0.661 | +0.612 | 20/0/7 |
| `F1_Main_External` | `E5_reranker vs IB_cosine_best` | AMI | 87.51 | 86.56 | +0.95 | `[-0.82, +2.85]` | 0.5460 | **0.5460** | +0.138 | +0.189 | 13/0/14 |
| `F1_Main_External` | `E5_reranker vs IB_cosine_best` | NMI | 88.33 | 87.37 | +0.95 | `[-0.73, +2.76]` | 0.5149 | **0.5149** | +0.148 | +0.199 | 13/0/14 |
| `F1_Main_External` | `E5_reranker vs IB_cosine_best` | ARI | 79.97 | 76.28 | +3.69 | `[-2.98, +10.44]` | 0.5149 | **0.5149** | +0.148 | +0.201 | 14/0/13 |
| `F1_Main_External` | `L5_hyst vs Step0_2DSE` | AMI | 83.29 | 80.76 | +2.53 | `[+1.59, +3.62]` | 2.52e-06 | **3.02e-05** | +0.915 | +0.912 | 23/0/4 |
| `F1_Main_External` | `L5_hyst vs Step0_2DSE` | NMI | 84.45 | 82.16 | +2.29 | `[+1.45, +3.26]` | 1.64e-06 | **2.13e-05** | +0.926 | +0.929 | 23/0/4 |
| `F1_Main_External` | `L5_hyst vs Step0_2DSE` | ARI | 64.64 | 55.35 | +9.29 | `[+5.33, +14.00]` | 1.04e-06 | **1.36e-05** | +0.936 | +0.771 | 24/0/3 |
| `F1_Main_External` | `IB_oracle_upper vs Q5_optimal` | AMI | 91.62 | 89.08 | +2.54 | `[+1.59, +3.68]` | 2.98e-08 | **4.80e-07** | +0.995 | +0.891 | 26/0/1 |
| `F1_Main_External` | `IB_oracle_upper vs Q5_optimal` | NMI | 92.12 | 89.76 | +2.36 | `[+1.47, +3.45]` | 2.98e-08 | **4.80e-07** | +0.995 | +0.880 | 26/0/1 |
| `F1_Main_External` | `IB_oracle_upper vs Q5_optimal` | ARI | 91.99 | 85.86 | +6.13 | `[+3.16, +9.86]` | 2.98e-08 | **4.80e-07** | +0.995 | +0.669 | 26/0/1 |
| `F2_ZeroDev_Defaults` | `Q_default vs HISEvent` | AMI | 84.68 | 82.56 | +2.12 | `[-0.13, +4.13]` | 0.0162 | **0.0560** | +0.524 | +0.368 | 21/0/6 |
| `F2_ZeroDev_Defaults` | `Q_default vs HISEvent` | NMI | 85.84 | 83.44 | +2.40 | `[+0.17, +4.38]` | 0.0121 | **0.0415** | +0.545 | +0.424 | 21/0/6 |
| `F2_ZeroDev_Defaults` | `Q_default vs HISEvent` | ARI | 71.63 | 64.52 | +7.11 | `[+2.15, +12.30]` | 0.0151 | **0.0753** | +0.529 | +0.523 | 19/0/8 |
| `F2_ZeroDev_Defaults` | `Q_default vs RPLM_SED_d` | AMI | 84.68 | 81.00 | +3.68 | `[+0.14, +6.93]` | 0.0140 | **0.0560** | +0.534 | +0.399 | 20/0/7 |
| `F2_ZeroDev_Defaults` | `Q_default vs RPLM_SED_d` | NMI | 85.84 | 82.44 | +3.40 | `[+0.11, +6.42]` | 0.0104 | **0.0415** | +0.556 | +0.400 | 20/0/7 |
| `F2_ZeroDev_Defaults` | `Q_default vs RPLM_SED_d` | ARI | 71.63 | 74.44 | -2.82 | `[-12.51, +6.37]` | 0.9529 | **1.0000** | -0.016 | -0.110 | 16/0/11 |
| `F2_ZeroDev_Defaults` | `Q_default vs RagSEDE` | AMI | 84.68 | 82.63 | +2.05 | `[+0.06, +4.05]` | 0.0906 | **0.0906** | +0.376 | +0.379 | 15/0/12 |
| `F2_ZeroDev_Defaults` | `Q_default vs RagSEDE` | NMI | 85.84 | 83.89 | +1.95 | `[+0.15, +3.77]` | 0.0731 | **0.0982** | +0.397 | +0.399 | 16/0/11 |
| `F2_ZeroDev_Defaults` | `Q_default vs RagSEDE` | ARI | 71.63 | 70.48 | +1.15 | `[-4.22, +6.34]` | 0.3483 | **1.0000** | +0.212 | +0.080 | 16/0/11 |
| `F2_ZeroDev_Defaults` | `A1_reranker_def vs HISEvent` | AMI | 86.18 | 82.56 | +3.63 | `[+1.21, +5.86]` | 0.0020 | **0.0123** | +0.656 | +0.575 | 22/0/5 |
| `F2_ZeroDev_Defaults` | `A1_reranker_def vs HISEvent` | NMI | 87.22 | 83.44 | +3.78 | `[+1.42, +5.96]` | 0.0010 | **0.0071** | +0.693 | +0.618 | 22/0/5 |
| `F2_ZeroDev_Defaults` | `A1_reranker_def vs HISEvent` | ARI | 77.36 | 64.52 | +12.84 | `[+7.42, +18.80]` | 6.33e-05 | **5.07e-04** | +0.815 | +0.837 | 23/0/4 |
| `F2_ZeroDev_Defaults` | `A1_reranker_def vs RPLM_SED_d` | AMI | 86.18 | 81.00 | +5.18 | `[+2.11, +8.09]` | 0.0015 | **0.0107** | +0.672 | +0.636 | 22/0/5 |
| `F2_ZeroDev_Defaults` | `A1_reranker_def vs RPLM_SED_d` | NMI | 87.22 | 82.44 | +4.78 | `[+1.87, +7.59]` | 0.0014 | **0.0083** | +0.677 | +0.624 | 22/0/5 |
| `F2_ZeroDev_Defaults` | `A1_reranker_def vs RPLM_SED_d` | ARI | 77.36 | 74.44 | +2.91 | `[-5.47, +10.65]` | 0.2687 | **1.0000** | +0.249 | +0.134 | 18/0/9 |
| `F2_ZeroDev_Defaults` | `A1_reranker_def vs RagSEDE` | AMI | 86.18 | 82.63 | +3.55 | `[+1.46, +5.78]` | 0.0027 | **0.0135** | +0.640 | +0.609 | 20/0/7 |
| `F2_ZeroDev_Defaults` | `A1_reranker_def vs RagSEDE` | NMI | 87.22 | 83.89 | +3.33 | `[+1.41, +5.38]` | 0.0025 | **0.0123** | +0.645 | +0.623 | 20/0/7 |
| `F2_ZeroDev_Defaults` | `A1_reranker_def vs RagSEDE` | ARI | 77.36 | 70.48 | +6.88 | `[+1.59, +11.85]` | 0.0055 | **0.0328** | +0.598 | +0.492 | 19/0/8 |
| `F2_ZeroDev_Defaults` | `Q5_optimal vs Q_default` | AMI | 89.08 | 84.68 | +4.40 | `[+2.43, +6.58]` | 1.10e-04 | **8.78e-04** | +0.794 | +0.788 | 24/0/3 |
| `F2_ZeroDev_Defaults` | `Q5_optimal vs Q_default` | NMI | 89.76 | 85.84 | +3.92 | `[+2.06, +5.95]` | 2.36e-04 | **0.0019** | +0.762 | +0.750 | 23/0/4 |
| `F2_ZeroDev_Defaults` | `Q5_optimal vs Q_default` | ARI | 85.86 | 71.63 | +14.23 | `[+7.35, +21.76]` | 3.39e-04 | **0.0024** | +0.746 | +0.737 | 23/0/4 |
| `F2_ZeroDev_Defaults` | `E5_reranker vs A1_reranker_def` | AMI | 87.51 | 86.18 | +1.32 | `[+0.09, +2.78]` | 0.0362 | **0.0724** | +0.460 | +0.367 | 19/0/8 |
| `F2_ZeroDev_Defaults` | `E5_reranker vs A1_reranker_def` | NMI | 88.33 | 87.22 | +1.10 | `[-0.04, +2.45]` | 0.0491 | **0.0982** | +0.434 | +0.330 | 19/0/8 |
| `F2_ZeroDev_Defaults` | `E5_reranker vs A1_reranker_def` | ARI | 79.97 | 77.36 | +2.62 | `[-1.98, +7.76]` | 0.3361 | **1.0000** | +0.217 | +0.199 | 17/0/10 |
| `F3_PostPair_CausalLadder` | `Q5_optimal vs Q5_post_pair_B20000` | AMI | 89.08 | 79.62 | +9.46 | `[+7.04, +12.01]` | 2.98e-08 | **6.90e-07** | +0.995 | +1.403 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_optimal vs Q5_post_pair_B20000` | NMI | 89.76 | 81.14 | +8.61 | `[+6.37, +11.00]` | 2.98e-08 | **7.20e-07** | +0.995 | +1.369 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_optimal vs Q5_post_pair_B20000` | ARI | 85.86 | 51.29 | +34.57 | `[+26.77, +42.50]` | 2.98e-08 | **7.50e-07** | +0.995 | +1.630 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_B20k_sr10 vs Q5_post_pair_B20000` | AMI | 89.05 | 79.62 | +9.43 | `[+7.02, +11.99]` | 4.47e-08 | **8.90e-07** | +0.989 | +1.401 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_B20k_sr10 vs Q5_post_pair_B20000` | NMI | 89.71 | 81.14 | +8.57 | `[+6.32, +10.98]` | 7.45e-08 | **1.42e-06** | +0.984 | +1.363 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_B20k_sr10 vs Q5_post_pair_B20000` | ARI | 85.83 | 51.29 | +34.54 | `[+26.76, +42.45]` | 4.47e-08 | **1.03e-06** | +0.989 | +1.625 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_B10k vs Q5_post_pair_B10000` | AMI | 88.96 | 80.20 | +8.76 | `[+6.39, +11.34]` | 2.98e-08 | **6.90e-07** | +0.995 | +1.320 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_B10k vs Q5_post_pair_B10000` | NMI | 89.65 | 81.67 | +7.98 | `[+5.78, +10.37]` | 1.04e-07 | **1.88e-06** | +0.979 | +1.293 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_B10k vs Q5_post_pair_B10000` | ARI | 85.71 | 53.76 | +31.95 | `[+24.27, +39.87]` | 7.45e-08 | **1.49e-06** | +0.984 | +1.530 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_B5k vs Q5_post_pair_B5000` | AMI | 88.57 | 80.52 | +8.05 | `[+6.06, +10.16]` | 7.45e-08 | **1.27e-06** | +0.984 | +1.461 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_B5k vs Q5_post_pair_B5000` | NMI | 89.30 | 81.94 | +7.36 | `[+5.50, +9.32]` | 1.04e-07 | **1.88e-06** | +0.979 | +1.436 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_B5k vs Q5_post_pair_B5000` | ARI | 85.11 | 54.79 | +30.32 | `[+23.55, +37.12]` | 1.04e-07 | **1.88e-06** | +0.979 | +1.656 | 25/0/2 |
| `F3_PostPair_CausalLadder` | `Q5_B20k_sr10 vs Q5_post_pair_dsu_B20000` | AMI | 89.05 | 64.18 | +24.88 | `[+17.59, +32.27]` | 4.47e-08 | **8.90e-07** | +0.989 | +1.251 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_B20k_sr10 vs Q5_post_pair_dsu_B20000` | NMI | 89.71 | 65.36 | +24.35 | `[+17.09, +31.75]` | 4.47e-08 | **9.40e-07** | +0.989 | +1.229 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_B20k_sr10 vs Q5_post_pair_dsu_B20000` | ARI | 85.83 | 46.63 | +39.20 | `[+29.48, +48.86]` | 4.47e-08 | **1.03e-06** | +0.989 | +1.490 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_B10k vs Q5_post_pair_dsu_B10000` | AMI | 88.96 | 64.73 | +24.24 | `[+17.14, +31.49]` | 4.47e-08 | **8.90e-07** | +0.989 | +1.246 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_B10k vs Q5_post_pair_dsu_B10000` | NMI | 89.65 | 65.92 | +23.72 | `[+16.68, +30.97]` | 4.47e-08 | **9.40e-07** | +0.989 | +1.224 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_B10k vs Q5_post_pair_dsu_B10000` | ARI | 85.71 | 47.17 | +38.55 | `[+28.91, +48.08]` | 4.47e-08 | **1.03e-06** | +0.989 | +1.473 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `Q5_B5k vs Q5_post_pair_dsu_B5000` | AMI | 88.57 | 75.10 | +13.47 | `[+9.36, +17.87]` | 2.09e-07 | **3.34e-06** | +0.968 | +1.168 | 25/0/2 |
| `F3_PostPair_CausalLadder` | `Q5_B5k vs Q5_post_pair_dsu_B5000` | NMI | 89.30 | 76.32 | +12.98 | `[+9.01, +17.25]` | 1.49e-07 | **2.38e-06** | +0.974 | +1.165 | 25/0/2 |
| `F3_PostPair_CausalLadder` | `Q5_B5k vs Q5_post_pair_dsu_B5000` | ARI | 85.11 | 55.43 | +29.68 | `[+20.33, +39.12]` | 2.04e-06 | **3.27e-05** | +0.921 | +1.164 | 24/0/3 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B20000 vs Q5_post_pair_B20000` | AMI | 64.18 | 79.62 | -15.44 | `[-23.38, -7.74]` | 0.0032 | **0.0227** | -0.630 | -0.724 | 10/0/17 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B20000 vs Q5_post_pair_B20000` | NMI | 65.36 | 81.14 | -15.78 | `[-23.57, -8.23]` | 0.0015 | **0.0138** | -0.672 | -0.755 | 9/0/18 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B20000 vs Q5_post_pair_B20000` | ARI | 46.63 | 51.29 | -4.66 | `[-17.58, +8.85]` | 0.4410 | **1.0000** | -0.175 | -0.130 | 13/0/14 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B10000 vs Q5_post_pair_B10000` | AMI | 64.73 | 80.20 | -15.48 | `[-23.34, -7.78]` | 0.0027 | **0.0217** | -0.640 | -0.732 | 9/0/18 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B10000 vs Q5_post_pair_B10000` | NMI | 65.92 | 81.67 | -15.74 | `[-23.45, -8.20]` | 0.0020 | **0.0164** | -0.656 | -0.761 | 9/0/18 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B10000 vs Q5_post_pair_B10000` | ARI | 47.17 | 53.76 | -6.60 | `[-19.68, +7.29]` | 0.2687 | **1.0000** | -0.249 | -0.180 | 11/0/16 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B5000 vs Q5_post_pair_B5000` | AMI | 75.10 | 80.52 | -5.42 | `[-10.43, -0.46]` | 0.0859 | **0.2578** | -0.381 | -0.401 | 11/0/16 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B5000 vs Q5_post_pair_B5000` | NMI | 76.32 | 81.94 | -5.63 | `[-10.38, -0.98]` | 0.0585 | **0.1473** | -0.418 | -0.441 | 11/0/16 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B5000 vs Q5_post_pair_B5000` | ARI | 55.43 | 54.79 | +0.64 | `[-12.09, +13.74]` | 0.8779 | **1.0000** | -0.037 | +0.018 | 14/0/13 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B20000 vs Q5_post_pair_dsu_nocl_B20000` | AMI | 64.18 | 47.62 | +16.55 | `[+9.99, +23.88]` | 2.70e-05 | **2.97e-04** | +1.000 | +0.871 | 23/4/0 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B20000 vs Q5_post_pair_dsu_nocl_B20000` | NMI | 65.36 | 48.81 | +16.55 | `[+9.92, +23.91]` | 2.70e-05 | **2.97e-04** | +1.000 | +0.865 | 23/4/0 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B20000 vs Q5_post_pair_dsu_nocl_B20000` | ARI | 46.63 | 34.86 | +11.78 | `[+7.02, +17.44]` | 2.70e-05 | **3.24e-04** | +1.000 | +0.831 | 23/4/0 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B10000 vs Q5_post_pair_dsu_nocl_B10000` | AMI | 64.73 | 57.56 | +7.17 | `[+2.30, +12.40]` | 0.0024 | **0.0216** | +0.739 | +0.522 | 20/5/2 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B10000 vs Q5_post_pair_dsu_nocl_B10000` | NMI | 65.92 | 58.96 | +6.96 | `[+2.13, +12.12]` | 0.0027 | **0.0187** | +0.731 | +0.513 | 20/5/2 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B10000 vs Q5_post_pair_dsu_nocl_B10000` | ARI | 47.17 | 40.03 | +7.13 | `[+1.95, +12.65]` | 0.0050 | **0.0448** | +0.684 | +0.495 | 19/5/3 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B5000 vs Q5_post_pair_dsu_nocl_B5000` | AMI | 75.10 | 74.38 | +0.72 | `[-0.88, +2.43]` | 0.2322 | **0.2578** | +0.305 | +0.163 | 13/7/7 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B5000 vs Q5_post_pair_dsu_nocl_B5000` | NMI | 76.32 | 75.67 | +0.65 | `[-0.91, +2.29]` | 0.2180 | **0.2180** | +0.314 | +0.152 | 13/7/7 |
| `F3_PostPair_CausalLadder` | `Q5_post_pair_dsu_B5000 vs Q5_post_pair_dsu_nocl_B5000` | ARI | 55.43 | 53.51 | +1.92 | `[-0.44, +4.55]` | 0.1259 | **0.8810** | +0.391 | +0.283 | 13/7/7 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs P0_4b_post_pair_e5_B20000` | AMI | 87.51 | 79.50 | +8.01 | `[+6.20, +9.91]` | 1.49e-08 | **3.70e-07** | +1.000 | +1.613 | 27/0/0 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs P0_4b_post_pair_e5_B20000` | NMI | 88.33 | 81.04 | +7.28 | `[+5.61, +9.05]` | 1.49e-08 | **3.70e-07** | +1.000 | +1.578 | 27/0/0 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs P0_4b_post_pair_e5_B20000` | ARI | 79.97 | 51.28 | +28.69 | `[+22.30, +35.04]` | 2.98e-08 | **7.50e-07** | +0.995 | +1.680 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs P0_4b_post_pair_e5_B10000` | AMI | 87.51 | 80.11 | +7.40 | `[+5.66, +9.25]` | 2.98e-08 | **6.90e-07** | +0.995 | +1.544 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs P0_4b_post_pair_e5_B10000` | NMI | 88.33 | 81.58 | +6.74 | `[+5.13, +8.46]` | 2.98e-08 | **7.20e-07** | +0.995 | +1.517 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs P0_4b_post_pair_e5_B10000` | ARI | 79.97 | 53.35 | +26.63 | `[+20.53, +32.75]` | 7.45e-08 | **1.49e-06** | +0.984 | +1.639 | 25/0/2 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs P0_4b_post_pair_e5_B5000` | AMI | 87.51 | 80.37 | +7.13 | `[+5.35, +9.05]` | 1.49e-08 | **3.70e-07** | +1.000 | +1.452 | 27/0/0 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs P0_4b_post_pair_e5_B5000` | NMI | 88.33 | 81.81 | +6.51 | `[+4.86, +8.29]` | 2.98e-08 | **7.20e-07** | +0.995 | +1.431 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs P0_4b_post_pair_e5_B5000` | ARI | 79.97 | 54.37 | +25.60 | `[+19.34, +31.90]` | 2.09e-07 | **3.55e-06** | +0.968 | +1.536 | 24/0/3 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs R2_pair_dsu_e5_B20000` | AMI | 87.51 | 68.63 | +18.88 | `[+13.05, +24.94]` | 2.83e-07 | **4.25e-06** | +0.963 | +1.184 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs R2_pair_dsu_e5_B20000` | NMI | 88.33 | 69.84 | +18.49 | `[+12.77, +24.47]` | 2.83e-07 | **4.25e-06** | +0.963 | +1.175 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs R2_pair_dsu_e5_B20000` | ARI | 79.97 | 49.84 | +30.13 | `[+19.16, +40.48]` | 2.21e-05 | **3.09e-04** | +0.852 | +1.052 | 23/0/4 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs R2_pair_dsu_e5_B10000` | AMI | 87.51 | 68.77 | +18.74 | `[+12.94, +24.77]` | 2.83e-07 | **4.25e-06** | +0.963 | +1.183 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs R2_pair_dsu_e5_B10000` | NMI | 88.33 | 70.00 | +18.33 | `[+12.65, +24.28]` | 2.83e-07 | **4.25e-06** | +0.963 | +1.174 | 26/0/1 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs R2_pair_dsu_e5_B10000` | ARI | 79.97 | 49.87 | +30.11 | `[+19.14, +40.44]` | 2.21e-05 | **3.09e-04** | +0.852 | +1.052 | 23/0/4 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs R2_pair_dsu_e5_B5000` | AMI | 87.51 | 74.53 | +12.98 | `[+8.61, +17.73]` | 1.64e-06 | **2.13e-05** | +0.926 | +1.040 | 25/0/2 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs R2_pair_dsu_e5_B5000` | NMI | 88.33 | 75.76 | +12.57 | `[+8.35, +17.18]` | 1.31e-06 | **1.71e-05** | +0.931 | +1.043 | 25/0/2 |
| `F3_PostPair_CausalLadder` | `E5_reranker vs R2_pair_dsu_e5_B5000` | ARI | 79.97 | 55.55 | +24.43 | `[+14.13, +34.61]` | 1.62e-04 | **0.0018** | +0.778 | +0.876 | 22/0/5 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B20000 vs P0_4b_post_pair_e5_B20000` | AMI | 68.63 | 79.50 | -10.87 | `[-17.23, -4.62]` | 0.0059 | **0.0297** | -0.593 | -0.634 | 9/0/18 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B20000 vs P0_4b_post_pair_e5_B20000` | NMI | 69.84 | 81.04 | -11.20 | `[-17.37, -5.19]` | 0.0032 | **0.0195** | -0.630 | -0.676 | 9/0/18 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B20000 vs P0_4b_post_pair_e5_B20000` | ARI | 49.84 | 51.28 | -1.44 | `[-14.54, +12.22]` | 0.7676 | **1.0000** | -0.069 | -0.040 | 13/0/14 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B10000 vs P0_4b_post_pair_e5_B10000` | AMI | 68.77 | 80.11 | -11.34 | `[-17.62, -5.18]` | 0.0042 | **0.0254** | -0.614 | -0.671 | 9/0/18 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B10000 vs P0_4b_post_pair_e5_B10000` | NMI | 70.00 | 81.58 | -11.59 | `[-17.69, -5.65]` | 0.0032 | **0.0195** | -0.630 | -0.709 | 9/0/18 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B10000 vs P0_4b_post_pair_e5_B10000` | ARI | 49.87 | 53.35 | -3.48 | `[-16.32, +10.04]` | 0.5460 | **1.0000** | -0.138 | -0.099 | 12/0/15 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B5000 vs P0_4b_post_pair_e5_B5000` | AMI | 74.53 | 80.37 | -5.84 | `[-11.22, -0.58]` | 0.0906 | **0.2578** | -0.376 | -0.404 | 12/0/15 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B5000 vs P0_4b_post_pair_e5_B5000` | NMI | 75.76 | 81.81 | -6.06 | `[-11.14, -1.10]` | 0.0491 | **0.1473** | -0.434 | -0.442 | 10/0/17 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B5000 vs P0_4b_post_pair_e5_B5000` | ARI | 55.55 | 54.37 | +1.17 | `[-11.78, +14.86]` | 0.9341 | **1.0000** | -0.021 | +0.033 | 15/0/12 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B20000 vs R2_pair_dsu_nocl_e5_B20000` | AMI | 68.63 | 50.35 | +18.28 | `[+10.86, +26.34]` | 2.07e-05 | **2.48e-04** | +0.993 | +0.874 | 23/3/1 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B20000 vs R2_pair_dsu_nocl_e5_B20000` | NMI | 69.84 | 51.69 | +18.15 | `[+10.73, +26.24]` | 2.07e-05 | **2.48e-04** | +0.993 | +0.866 | 23/3/1 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B20000 vs R2_pair_dsu_nocl_e5_B20000` | ARI | 49.84 | 34.47 | +15.37 | `[+9.53, +22.35]` | 1.82e-05 | **2.73e-04** | +1.000 | +0.891 | 24/3/0 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B10000 vs R2_pair_dsu_nocl_e5_B10000` | AMI | 68.77 | 55.99 | +12.78 | `[+6.99, +19.13]` | 2.55e-04 | **0.0026** | +0.853 | +0.781 | 21/3/3 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B10000 vs R2_pair_dsu_nocl_e5_B10000` | NMI | 70.00 | 57.52 | +12.48 | `[+6.78, +18.75]` | 2.55e-04 | **0.0026** | +0.853 | +0.776 | 21/3/3 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B10000 vs R2_pair_dsu_nocl_e5_B10000` | ARI | 49.87 | 37.02 | +12.85 | `[+6.97, +19.27]` | 2.85e-04 | **0.0028** | +0.847 | +0.774 | 21/3/3 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B5000 vs R2_pair_dsu_nocl_e5_B5000` | AMI | 74.53 | 72.51 | +2.02 | `[+0.18, +3.79]` | 0.0099 | **0.0394** | +0.628 | +0.414 | 19/5/3 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B5000 vs R2_pair_dsu_nocl_e5_B5000` | NMI | 75.76 | 73.85 | +1.91 | `[+0.13, +3.61]` | 0.0108 | **0.0433** | +0.621 | +0.406 | 19/5/3 |
| `F3_PostPair_CausalLadder` | `R2_pair_dsu_e5_B5000 vs R2_pair_dsu_nocl_e5_B5000` | ARI | 55.55 | 50.99 | +4.56 | `[+1.71, +7.62]` | 0.0061 | **0.0487** | +0.668 | +0.567 | 18/5/4 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_wo_split` | AMI | 89.08 | 89.03 | +0.05 | `[-0.10, +0.20]` | 0.3608 | **1.0000** | +0.206 | +0.131 | 15/0/12 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_wo_split` | NMI | 89.76 | 89.67 | +0.09 | `[-0.06, +0.23]` | 0.1937 | **1.0000** | +0.291 | +0.232 | 17/0/10 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_wo_split` | ARI | 85.86 | 85.90 | -0.04 | `[-0.23, +0.12]` | 0.2584 | **1.0000** | +0.254 | -0.086 | 18/0/9 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_wo_cannot_link` | AMI | 89.08 | 89.08 | -0.00 | `[-0.01, +0.00]` | 0.3173 | **1.0000** | -1.000 | -0.193 | 0/26/1 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_wo_cannot_link` | NMI | 89.76 | 89.76 | -0.00 | `[-0.01, +0.00]` | 0.3173 | **1.0000** | -1.000 | -0.193 | 0/26/1 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_wo_cannot_link` | ARI | 85.86 | 85.86 | -0.00 | `[-0.00, +0.00]` | 0.3173 | **1.0000** | -1.000 | -0.193 | 0/26/1 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_wo_merge` | AMI | 89.08 | 80.85 | +8.23 | `[+5.85, +10.76]` | 6.41e-07 | **1.22e-05** | +0.947 | +1.265 | 24/0/3 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_wo_merge` | NMI | 89.76 | 82.30 | +7.46 | `[+5.24, +9.80]` | 1.04e-06 | **1.98e-05** | +0.936 | +1.228 | 24/0/3 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_wo_merge` | ARI | 85.86 | 55.38 | +30.48 | `[+22.52, +38.64]` | 2.09e-07 | **3.96e-06** | +0.968 | +1.414 | 25/0/2 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_kw5` | AMI | 89.08 | 89.28 | -0.20 | `[-1.32, +1.04]` | 0.2209 | **1.0000** | -0.280 | -0.062 | 10/2/15 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_kw5` | NMI | 89.76 | 89.95 | -0.19 | `[-1.27, +0.98]` | 0.2209 | **1.0000** | -0.280 | -0.064 | 10/2/15 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_kw5` | ARI | 85.86 | 85.64 | +0.22 | `[-3.53, +4.56]` | 0.5449 | **1.0000** | -0.139 | +0.020 | 11/2/14 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_kw2` | AMI | 89.08 | 89.43 | -0.36 | `[-1.12, +0.53]` | 0.0954 | **1.0000** | -0.370 | -0.160 | 10/0/17 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_kw2` | NMI | 89.76 | 90.11 | -0.35 | `[-1.06, +0.48]` | 0.0906 | **1.0000** | -0.376 | -0.167 | 10/0/17 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_kw2` | ARI | 85.86 | 86.78 | -0.93 | `[-3.19, +1.79]` | 0.0410 | **0.6557** | -0.450 | -0.138 | 8/0/19 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_med1` | AMI | 89.08 | 87.80 | +1.28 | `[+0.46, +2.21]` | 0.0875 | **1.0000** | +0.391 | +0.539 | 13/2/12 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_med1` | NMI | 89.76 | 88.52 | +1.24 | `[+0.44, +2.13]` | 0.0875 | **1.0000** | +0.391 | +0.540 | 13/2/12 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_med1` | ARI | 85.86 | 81.80 | +4.06 | `[+1.37, +7.19]` | 0.0186 | **0.3154** | +0.538 | +0.508 | 17/2/8 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_med3` | AMI | 89.08 | 89.24 | -0.16 | `[-0.48, +0.15]` | 0.5781 | **1.0000** | -0.127 | -0.184 | 15/0/12 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_med3` | NMI | 89.76 | 89.91 | -0.15 | `[-0.45, +0.15]` | 0.5619 | **1.0000** | -0.132 | -0.182 | 15/0/12 |
| `F4_Component_Scheduling` | `Q5_optimal vs Q5_med3` | ARI | 85.86 | 86.11 | -0.26 | `[-1.06, +0.42]` | 0.8593 | **1.0000** | -0.042 | -0.128 | 15/0/12 |
| `F4_Component_Scheduling` | `Q5_B5k vs Q5_B5k_random` | AMI | 88.57 | 83.97 | +4.60 | `[+2.73, +6.57]` | 4.75e-05 | **8.54e-04** | +0.825 | +0.883 | 23/0/4 |
| `F4_Component_Scheduling` | `Q5_B5k vs Q5_B5k_random` | NMI | 89.30 | 84.98 | +4.32 | `[+2.57, +6.17]` | 3.52e-05 | **6.34e-04** | +0.836 | +0.881 | 23/0/4 |
| `F4_Component_Scheduling` | `Q5_B5k vs Q5_B5k_random` | ARI | 85.11 | 67.67 | +17.43 | `[+10.46, +24.75]` | 4.75e-05 | **8.54e-04** | +0.825 | +0.892 | 23/0/4 |
| `F4_Component_Scheduling` | `Q5_B5k vs Q5_B5k_cosine` | AMI | 88.57 | 88.61 | -0.04 | `[-1.09, +1.07]` | 0.4553 | **1.0000** | -0.191 | -0.015 | 7/7/13 |
| `F4_Component_Scheduling` | `Q5_B5k vs Q5_B5k_cosine` | NMI | 89.30 | 89.33 | -0.03 | `[-1.01, +1.02]` | 0.4781 | **1.0000** | -0.181 | -0.010 | 8/7/12 |
| `F4_Component_Scheduling` | `Q5_B5k vs Q5_B5k_cosine` | ARI | 85.11 | 84.50 | +0.61 | `[-3.69, +4.99]` | 0.7938 | **1.0000** | -0.067 | +0.052 | 8/7/12 |
| `F4_Component_Scheduling` | `Q5_B5k vs Q5_B5k_size_only` | AMI | 88.57 | 88.03 | +0.54 | `[-0.00, +1.13]` | 0.0747 | **1.0000** | +0.560 | +0.356 | 11/14/2 |
| `F4_Component_Scheduling` | `Q5_B5k vs Q5_B5k_size_only` | NMI | 89.30 | 88.80 | +0.50 | `[-0.01, +1.05]` | 0.0747 | **1.0000** | +0.560 | +0.352 | 11/14/2 |
| `F4_Component_Scheduling` | `Q5_B5k vs Q5_B5k_size_only` | ARI | 85.11 | 83.62 | +1.49 | `[-0.04, +3.35]` | 0.0869 | **1.0000** | +0.538 | +0.331 | 11/14/2 |
| `F4_Component_Scheduling` | `Q5_B5k vs Q5_B5k_sr0` | AMI | 88.57 | 88.64 | -0.07 | `[-0.65, +0.63]` | 0.2291 | **1.0000** | -0.270 | -0.043 | 12/0/15 |
| `F4_Component_Scheduling` | `Q5_B5k vs Q5_B5k_sr0` | NMI | 89.30 | 89.34 | -0.04 | `[-0.59, +0.63]` | 0.3735 | **1.0000** | -0.201 | -0.027 | 12/0/15 |
| `F4_Component_Scheduling` | `Q5_B5k vs Q5_B5k_sr0` | ARI | 85.11 | 84.81 | +0.29 | `[-1.54, +2.94]` | 0.3361 | **1.0000** | -0.217 | +0.048 | 13/0/14 |
| `F4_Component_Scheduling` | `Q5_B5k vs Q5_B5k_no_rollover` | AMI | 88.57 | 88.57 | +0.00 | `[+0.00, +0.00]` | 1.0000 | **1.0000** | +0.000 | +0.000 | 0/27/0 |
| `F4_Component_Scheduling` | `Q5_B5k vs Q5_B5k_no_rollover` | NMI | 89.30 | 89.30 | +0.00 | `[+0.00, +0.00]` | 1.0000 | **1.0000** | +0.000 | +0.000 | 0/27/0 |
| `F4_Component_Scheduling` | `Q5_B5k vs Q5_B5k_no_rollover` | ARI | 85.11 | 85.11 | +0.00 | `[+0.00, +0.00]` | 1.0000 | **1.0000** | +0.000 | +0.000 | 0/27/0 |
| `F4_Component_Scheduling` | `Q5_B10k vs Q5_B10k_random` | AMI | 88.96 | 86.43 | +2.54 | `[+0.83, +4.65]` | 0.0655 | **0.9822** | +0.407 | +0.493 | 15/0/12 |
| `F4_Component_Scheduling` | `Q5_B10k vs Q5_B10k_random` | NMI | 89.65 | 87.24 | +2.41 | `[+0.80, +4.41]` | 0.0410 | **0.6147** | +0.450 | +0.497 | 17/0/10 |
| `F4_Component_Scheduling` | `Q5_B10k vs Q5_B10k_random` | ARI | 85.71 | 76.66 | +9.06 | `[+2.83, +16.68]` | 0.1004 | **1.0000** | +0.365 | +0.487 | 16/0/11 |
| `F4_Component_Scheduling` | `Q5_B10k vs Q5_B10k_cosine` | AMI | 88.96 | 88.86 | +0.10 | `[-0.66, +1.18]` | 0.3109 | **1.0000** | -0.319 | +0.040 | 4/14/9 |
| `F4_Component_Scheduling` | `Q5_B10k vs Q5_B10k_cosine` | NMI | 89.65 | 89.54 | +0.11 | `[-0.61, +1.12]` | 0.3454 | **1.0000** | -0.297 | +0.046 | 4/14/9 |
| `F4_Component_Scheduling` | `Q5_B10k vs Q5_B10k_cosine` | ARI | 85.71 | 84.95 | +0.76 | `[-1.70, +4.35]` | 0.4216 | **1.0000** | -0.253 | +0.089 | 4/14/9 |
| `F4_Component_Scheduling` | `Q5_B10k vs Q5_B10k_size_only` | AMI | 88.96 | 89.10 | -0.13 | `[-1.14, +0.84]` | 0.9375 | **1.0000** | -0.026 | -0.051 | 7/15/5 |
| `F4_Component_Scheduling` | `Q5_B10k vs Q5_B10k_size_only` | NMI | 89.65 | 89.78 | -0.13 | `[-1.09, +0.78]` | 0.9375 | **1.0000** | -0.026 | -0.054 | 7/15/5 |
| `F4_Component_Scheduling` | `Q5_B10k vs Q5_B10k_size_only` | ARI | 85.71 | 86.44 | -0.73 | `[-4.32, +2.48]` | 0.9375 | **1.0000** | -0.026 | -0.081 | 7/15/5 |
| `F4_Component_Scheduling` | `Q5_B10k vs Q5_B10k_sr0` | AMI | 88.96 | 88.93 | +0.04 | `[-0.09, +0.17]` | 0.5619 | **1.0000** | +0.132 | +0.105 | 15/0/12 |
| `F4_Component_Scheduling` | `Q5_B10k vs Q5_B10k_sr0` | NMI | 89.65 | 89.58 | +0.06 | `[-0.06, +0.19]` | 0.3608 | **1.0000** | +0.206 | +0.181 | 16/0/11 |
| `F4_Component_Scheduling` | `Q5_B10k vs Q5_B10k_sr0` | ARI | 85.71 | 85.82 | -0.10 | `[-0.33, +0.09]` | 0.3865 | **1.0000** | +0.196 | -0.181 | 17/0/10 |
| `F4_Component_Scheduling` | `Q5_B10k vs Q5_B10k_no_rollover` | AMI | 88.96 | 88.96 | +0.00 | `[+0.00, +0.00]` | 1.0000 | **1.0000** | +0.000 | +0.000 | 0/27/0 |
| `F4_Component_Scheduling` | `Q5_B10k vs Q5_B10k_no_rollover` | NMI | 89.65 | 89.65 | +0.00 | `[+0.00, +0.00]` | 1.0000 | **1.0000** | +0.000 | +0.000 | 0/27/0 |
| `F4_Component_Scheduling` | `Q5_B10k vs Q5_B10k_no_rollover` | ARI | 85.71 | 85.71 | +0.00 | `[+0.00, +0.00]` | 1.0000 | **1.0000** | +0.000 | +0.000 | 0/27/0 |
| `F4_Component_Scheduling` | `Q5_k4 vs Q5_k4_sim_asc` | AMI | 88.44 | 87.68 | +0.77 | `[+0.18, +1.42]` | 0.0386 | **0.6186** | +0.493 | +0.456 | 14/4/9 |
| `F4_Component_Scheduling` | `Q5_k4 vs Q5_k4_sim_asc` | NMI | 89.20 | 88.47 | +0.73 | `[+0.18, +1.34]` | 0.0358 | **0.6094** | +0.500 | +0.459 | 14/4/9 |
| `F4_Component_Scheduling` | `Q5_k4 vs Q5_k4_sim_asc` | ARI | 82.96 | 80.27 | +2.69 | `[+0.54, +5.19]` | 0.0727 | **1.0000** | +0.427 | +0.425 | 13/4/10 |
| `F4_Component_Scheduling` | `Q5_k4 vs Q5_k4_shuffle` | AMI | 88.44 | 87.42 | +1.02 | `[+0.06, +2.08]` | 0.0364 | **0.6186** | +0.547 | +0.367 | 14/8/5 |
| `F4_Component_Scheduling` | `Q5_k4 vs Q5_k4_shuffle` | NMI | 89.20 | 88.24 | +0.96 | `[+0.06, +1.97]` | 0.0364 | **0.6094** | +0.547 | +0.365 | 14/8/5 |
| `F4_Component_Scheduling` | `Q5_k4 vs Q5_k4_shuffle` | ARI | 82.96 | 79.49 | +3.47 | `[+0.02, +7.27]` | 0.0910 | **1.0000** | +0.442 | +0.352 | 11/8/8 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5_full vs R2_stress_coarse_kmeans_q5_wo_split` | AMI | 84.91 | 83.50 | +1.41 | `[+0.90, +1.98]` | 2.04e-06 | **3.67e-05** | +0.921 | +0.966 | 24/0/3 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5_full vs R2_stress_coarse_kmeans_q5_wo_split` | NMI | 85.61 | 84.16 | +1.45 | `[+0.94, +2.02]` | 8.20e-07 | **1.56e-05** | +0.942 | +0.999 | 24/0/3 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5_full vs R2_stress_coarse_kmeans_q5_wo_split` | ARI | 82.48 | 81.24 | +1.24 | `[+0.63, +1.97]` | 7.29e-05 | **0.0012** | +0.809 | +0.683 | 23/0/4 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5_full vs R2_stress_coarse_kmeans_q5_wo_cl` | AMI | 84.91 | 84.91 | +0.00 | `[+0.00, +0.00]` | 1.0000 | **1.0000** | +0.000 | +0.000 | 0/27/0 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5_full vs R2_stress_coarse_kmeans_q5_wo_cl` | NMI | 85.61 | 85.61 | +0.00 | `[+0.00, +0.00]` | 1.0000 | **1.0000** | +0.000 | +0.000 | 0/27/0 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5_full vs R2_stress_coarse_kmeans_q5_wo_cl` | ARI | 82.48 | 82.48 | +0.00 | `[+0.00, +0.00]` | 1.0000 | **1.0000** | +0.000 | +0.000 | 0/27/0 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5_full vs R2_stress_coarse_kmeans_step0` | AMI | 84.91 | 75.39 | +9.52 | `[+7.25, +11.90]` | 4.47e-08 | **9.80e-07** | +0.989 | +1.518 | 26/0/1 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5_full vs R2_stress_coarse_kmeans_step0` | NMI | 85.61 | 76.65 | +8.95 | `[+6.80, +11.21]` | 4.47e-08 | **1.03e-06** | +0.989 | +1.508 | 26/0/1 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5_full vs R2_stress_coarse_kmeans_step0` | ARI | 82.48 | 47.53 | +34.95 | `[+26.77, +42.99]` | 2.98e-08 | **6.90e-07** | +0.995 | +1.608 | 26/0/1 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5bal_full vs R2_stress_coarse_kmeans_q5bal_wo_split` | AMI | 83.93 | 83.23 | +0.70 | `[-0.23, +1.41]` | 0.0042 | **0.0592** | +0.614 | +0.307 | 23/0/4 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5bal_full vs R2_stress_coarse_kmeans_q5bal_wo_split` | NMI | 84.71 | 83.94 | +0.77 | `[-0.12, +1.46]` | 0.0020 | **0.0266** | +0.656 | +0.354 | 23/0/4 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5bal_full vs R2_stress_coarse_kmeans_q5bal_wo_split` | ARI | 79.34 | 79.40 | -0.06 | `[-2.56, +1.60]` | 0.0200 | **0.3000** | +0.508 | -0.010 | 22/0/5 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5bal_full vs R2_stress_coarse_kmeans_q5bal_wo_cl` | AMI | 83.93 | 83.93 | +0.00 | `[+0.00, +0.00]` | 1.0000 | **1.0000** | +0.000 | +0.000 | 0/27/0 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5bal_full vs R2_stress_coarse_kmeans_q5bal_wo_cl` | NMI | 84.71 | 84.71 | +0.00 | `[+0.00, +0.00]` | 1.0000 | **1.0000** | +0.000 | +0.000 | 0/27/0 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5bal_full vs R2_stress_coarse_kmeans_q5bal_wo_cl` | ARI | 79.34 | 79.34 | +0.00 | `[+0.00, +0.00]` | 1.0000 | **1.0000** | +0.000 | +0.000 | 0/27/0 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5bal_full vs R2_stress_coarse_kmeans_step0` | AMI | 83.93 | 75.39 | +8.54 | `[+6.46, +10.66]` | 2.98e-08 | **7.20e-07** | +0.995 | +1.511 | 26/0/1 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5bal_full vs R2_stress_coarse_kmeans_step0` | NMI | 84.71 | 76.65 | +8.06 | `[+6.10, +10.05]` | 4.47e-08 | **1.03e-06** | +0.989 | +1.513 | 26/0/1 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_q5bal_full vs R2_stress_coarse_kmeans_step0` | ARI | 79.34 | 47.53 | +31.81 | `[+24.20, +39.35]` | 1.49e-08 | **3.90e-07** | +1.000 | +1.570 | 27/0/0 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5_full vs R2_stress_noisy_2dse_q5_wo_split` | AMI | 89.23 | 88.62 | +0.61 | `[+0.30, +0.95]` | 1.84e-04 | **0.0029** | +0.772 | +0.699 | 24/0/3 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5_full vs R2_stress_noisy_2dse_q5_wo_split` | NMI | 89.80 | 89.18 | +0.63 | `[+0.33, +0.95]` | 1.25e-04 | **0.0020** | +0.788 | +0.742 | 24/0/3 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5_full vs R2_stress_noisy_2dse_q5_wo_split` | ARI | 86.72 | 85.78 | +0.94 | `[+0.04, +2.13]` | 0.0042 | **0.0677** | +0.614 | +0.329 | 22/0/5 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5_full vs R2_stress_noisy_2dse_q5_wo_cl` | AMI | 89.23 | 89.24 | -0.01 | `[-0.03, +0.00]` | 0.3173 | **1.0000** | -1.000 | -0.193 | 0/26/1 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5_full vs R2_stress_noisy_2dse_q5_wo_cl` | NMI | 89.80 | 89.81 | -0.01 | `[-0.03, +0.00]` | 0.3173 | **1.0000** | -1.000 | -0.193 | 0/26/1 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5_full vs R2_stress_noisy_2dse_q5_wo_cl` | ARI | 86.72 | 86.73 | -0.00 | `[-0.01, +0.00]` | 0.3173 | **1.0000** | -1.000 | -0.193 | 0/26/1 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5_full vs R2_stress_noisy_2dse_step0` | AMI | 89.23 | 83.05 | +6.18 | `[+4.15, +8.37]` | 8.20e-07 | **1.56e-05** | +0.942 | +1.081 | 25/0/2 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5_full vs R2_stress_noisy_2dse_step0` | NMI | 89.80 | 84.01 | +5.79 | `[+3.87, +7.86]` | 1.04e-06 | **1.88e-05** | +0.936 | +1.071 | 25/0/2 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5_full vs R2_stress_noisy_2dse_step0` | ARI | 86.72 | 62.70 | +24.03 | `[+16.85, +31.61]` | 6.41e-07 | **1.22e-05** | +0.947 | +1.198 | 24/0/3 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5bal_full vs R2_stress_noisy_2dse_q5bal_wo_split` | AMI | 89.65 | 89.22 | +0.43 | `[+0.15, +0.74]` | 0.0070 | **0.0910** | +0.582 | +0.536 | 20/0/7 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5bal_full vs R2_stress_noisy_2dse_q5bal_wo_split` | NMI | 90.25 | 89.77 | +0.48 | `[+0.21, +0.77]` | 7.44e-04 | **0.0112** | +0.709 | +0.622 | 22/0/5 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5bal_full vs R2_stress_noisy_2dse_q5bal_wo_split` | ARI | 87.60 | 87.53 | +0.07 | `[-0.54, +0.64]` | 0.3361 | **1.0000** | +0.217 | +0.043 | 17/0/10 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5bal_full vs R2_stress_noisy_2dse_q5bal_wo_cl` | AMI | 89.65 | 89.65 | +0.00 | `[+0.00, +0.00]` | 1.0000 | **1.0000** | +0.000 | +0.000 | 0/27/0 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5bal_full vs R2_stress_noisy_2dse_q5bal_wo_cl` | NMI | 90.25 | 90.25 | +0.00 | `[+0.00, +0.00]` | 1.0000 | **1.0000** | +0.000 | +0.000 | 0/27/0 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5bal_full vs R2_stress_noisy_2dse_q5bal_wo_cl` | ARI | 87.60 | 87.60 | +0.00 | `[+0.00, +0.00]` | 1.0000 | **1.0000** | +0.000 | +0.000 | 0/27/0 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5bal_full vs R2_stress_noisy_2dse_step0` | AMI | 89.65 | 83.05 | +6.59 | `[+4.64, +8.73]` | 4.92e-07 | **9.83e-06** | +0.952 | +1.191 | 24/0/3 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5bal_full vs R2_stress_noisy_2dse_step0` | NMI | 90.25 | 84.01 | +6.23 | `[+4.41, +8.24]` | 4.92e-07 | **9.83e-06** | +0.952 | +1.197 | 24/0/3 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_q5bal_full vs R2_stress_noisy_2dse_step0` | ARI | 87.60 | 62.70 | +24.90 | `[+17.90, +32.38]` | 4.92e-07 | **9.83e-06** | +0.952 | +1.270 | 24/0/3 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_e5_full vs R2_stress_coarse_kmeans_e5_wo_split` | AMI | 83.53 | 82.71 | +0.82 | `[+0.32, +1.35]` | 0.0030 | **0.0445** | +0.635 | +0.582 | 20/0/7 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_e5_full vs R2_stress_coarse_kmeans_e5_wo_split` | NMI | 84.34 | 83.45 | +0.89 | `[+0.42, +1.40]` | 0.0010 | **0.0143** | +0.693 | +0.669 | 21/0/6 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_e5_full vs R2_stress_coarse_kmeans_e5_wo_split` | ARI | 77.35 | 76.94 | +0.40 | `[-0.93, +1.75]` | 0.3735 | **1.0000** | +0.201 | +0.112 | 14/0/13 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_e5_full vs R2_stress_coarse_kmeans_e5_wo_cl` | AMI | 83.53 | 83.75 | -0.22 | `[-0.58, +0.00]` | 0.1088 | **0.9793** | -1.000 | -0.272 | 0/24/3 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_e5_full vs R2_stress_coarse_kmeans_e5_wo_cl` | NMI | 84.34 | 84.55 | -0.21 | `[-0.56, +0.00]` | 0.1088 | **0.8705** | -1.000 | -0.269 | 0/24/3 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_e5_full vs R2_stress_coarse_kmeans_e5_wo_cl` | ARI | 77.35 | 77.98 | -0.64 | `[-1.57, +0.00]` | 0.1088 | **1.0000** | -1.000 | -0.286 | 0/24/3 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_e5_full vs R2_stress_coarse_kmeans_step0` | AMI | 83.53 | 75.39 | +8.14 | `[+6.57, +9.71]` | 1.49e-08 | **3.90e-07** | +1.000 | +1.943 | 27/0/0 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_e5_full vs R2_stress_coarse_kmeans_step0` | NMI | 84.34 | 76.65 | +7.69 | `[+6.21, +9.16]` | 1.49e-08 | **3.90e-07** | +1.000 | +1.950 | 27/0/0 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_e5_full vs R2_stress_coarse_kmeans_step0` | ARI | 77.35 | 47.53 | +29.82 | `[+23.63, +36.23]` | 1.49e-08 | **3.90e-07** | +1.000 | +1.761 | 27/0/0 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_e5_hyst vs R2_stress_coarse_kmeans_e5_wo_split` | AMI | 83.35 | 82.71 | +0.63 | `[+0.11, +1.18]` | 0.0299 | **0.3589** | +0.476 | +0.429 | 19/0/8 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_e5_hyst vs R2_stress_coarse_kmeans_e5_wo_split` | NMI | 84.18 | 83.45 | +0.74 | `[+0.24, +1.26]` | 0.0065 | **0.0710** | +0.587 | +0.529 | 20/0/7 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_e5_hyst vs R2_stress_coarse_kmeans_e5_wo_split` | ARI | 77.16 | 76.94 | +0.21 | `[-1.13, +1.57]` | 0.7496 | **1.0000** | +0.074 | +0.059 | 13/0/14 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_e5_hyst vs R2_stress_coarse_kmeans_e5_full` | AMI | 83.35 | 83.53 | -0.18 | `[-0.27, -0.12]` | 2.70e-05 | **4.59e-04** | -1.000 | -0.902 | 0/4/23 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_e5_hyst vs R2_stress_coarse_kmeans_e5_full` | NMI | 84.18 | 84.34 | -0.15 | `[-0.23, -0.10]` | 2.70e-05 | **4.59e-04** | -1.000 | -0.896 | 0/4/23 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_e5_hyst vs R2_stress_coarse_kmeans_e5_full` | ARI | 77.16 | 77.35 | -0.19 | `[-0.30, -0.11]` | 2.70e-05 | **4.86e-04** | -1.000 | -0.753 | 0/4/23 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_a1_full vs R2_stress_coarse_kmeans_a1_wo_split` | AMI | 82.07 | 81.46 | +0.61 | `[+0.06, +1.16]` | 0.0299 | **0.3589** | +0.476 | +0.413 | 17/0/10 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_a1_full vs R2_stress_coarse_kmeans_a1_wo_split` | NMI | 83.04 | 82.30 | +0.74 | `[+0.22, +1.28]` | 0.0055 | **0.0656** | +0.598 | +0.526 | 19/0/8 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_a1_full vs R2_stress_coarse_kmeans_a1_wo_split` | ARI | 72.55 | 72.30 | +0.25 | `[-1.32, +1.75]` | 0.3608 | **1.0000** | +0.206 | +0.060 | 17/0/10 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_a1_full vs R2_stress_coarse_kmeans_step0` | AMI | 82.07 | 75.39 | +6.68 | `[+5.05, +8.44]` | 1.49e-08 | **3.90e-07** | +1.000 | +1.451 | 27/0/0 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_a1_full vs R2_stress_coarse_kmeans_step0` | NMI | 83.04 | 76.65 | +6.39 | `[+4.86, +8.05]` | 1.49e-08 | **3.90e-07** | +1.000 | +1.479 | 27/0/0 |
| `F5_CoarseStress_Safety` | `R2_stress_coarse_kmeans_a1_full vs R2_stress_coarse_kmeans_step0` | ARI | 72.55 | 47.53 | +25.02 | `[+18.39, +32.00]` | 1.49e-08 | **3.90e-07** | +1.000 | +1.353 | 27/0/0 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_e5_full vs R2_stress_noisy_2dse_e5_wo_split` | AMI | 88.59 | 88.51 | +0.08 | `[-0.44, +0.51]` | 0.1225 | **0.9803** | +0.344 | +0.058 | 18/0/9 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_e5_full vs R2_stress_noisy_2dse_e5_wo_split` | NMI | 89.24 | 89.08 | +0.16 | `[-0.32, +0.57]` | 0.0463 | **0.4626** | +0.439 | +0.129 | 19/0/8 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_e5_full vs R2_stress_noisy_2dse_e5_wo_split` | ARI | 83.55 | 84.24 | -0.69 | `[-2.38, +0.54]` | 0.1551 | **1.0000** | +0.318 | -0.169 | 17/0/10 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_e5_full vs R2_stress_noisy_2dse_e5_wo_cl` | AMI | 88.59 | 88.65 | -0.07 | `[-0.19, +0.00]` | 0.1797 | **1.0000** | -1.000 | -0.220 | 0/25/2 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_e5_full vs R2_stress_noisy_2dse_e5_wo_cl` | NMI | 89.24 | 89.30 | -0.06 | `[-0.18, +0.00]` | 0.1797 | **0.8986** | -1.000 | -0.217 | 0/25/2 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_e5_full vs R2_stress_noisy_2dse_e5_wo_cl` | ARI | 83.55 | 83.70 | -0.15 | `[-0.43, +0.00]` | 0.1797 | **1.0000** | -1.000 | -0.213 | 0/25/2 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_e5_full vs R2_stress_noisy_2dse_step0` | AMI | 88.59 | 83.05 | +5.54 | `[+4.19, +6.94]` | 2.98e-08 | **7.20e-07** | +0.995 | +1.514 | 26/0/1 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_e5_full vs R2_stress_noisy_2dse_step0` | NMI | 89.24 | 84.01 | +5.23 | `[+3.97, +6.53]` | 2.98e-08 | **7.20e-07** | +0.995 | +1.529 | 26/0/1 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_e5_full vs R2_stress_noisy_2dse_step0` | ARI | 83.55 | 62.70 | +20.85 | `[+15.76, +26.45]` | 4.47e-08 | **9.80e-07** | +0.989 | +1.467 | 26/0/1 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_e5_hyst vs R2_stress_noisy_2dse_e5_wo_split` | AMI | 88.57 | 88.51 | +0.05 | `[-0.51, +0.52]` | 0.1482 | **1.0000** | +0.323 | +0.037 | 17/0/10 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_e5_hyst vs R2_stress_noisy_2dse_e5_wo_split` | NMI | 89.23 | 89.08 | +0.15 | `[-0.37, +0.58]` | 0.0619 | **0.5571** | +0.413 | +0.112 | 18/0/9 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_e5_hyst vs R2_stress_noisy_2dse_e5_wo_split` | ARI | 83.64 | 84.24 | -0.60 | `[-2.38, +0.73]` | 0.2021 | **1.0000** | +0.286 | -0.140 | 17/0/10 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_e5_hyst vs R2_stress_noisy_2dse_e5_full` | AMI | 88.57 | 88.59 | -0.02 | `[-0.15, +0.16]` | 0.0582 | **0.5819** | -0.472 | -0.057 | 6/6/15 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_e5_hyst vs R2_stress_noisy_2dse_e5_full` | NMI | 89.23 | 89.24 | -0.01 | `[-0.12, +0.15]` | 0.1219 | **0.8705** | -0.385 | -0.027 | 6/6/15 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_e5_hyst vs R2_stress_noisy_2dse_e5_full` | ARI | 83.64 | 83.55 | +0.09 | `[-0.13, +0.45]` | 0.0680 | **0.9525** | -0.455 | +0.104 | 6/6/15 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_a1_full vs R2_stress_noisy_2dse_a1_wo_split` | AMI | 87.08 | 86.94 | +0.14 | `[-0.14, +0.43]` | 0.5149 | **1.0000** | +0.148 | +0.180 | 16/0/11 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_a1_full vs R2_stress_noisy_2dse_a1_wo_split` | NMI | 87.89 | 87.64 | +0.26 | `[+0.01, +0.53]` | 0.1349 | **0.8705** | +0.333 | +0.359 | 17/0/10 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_a1_full vs R2_stress_noisy_2dse_a1_wo_split` | ARI | 78.44 | 78.11 | +0.33 | `[-0.27, +1.22]` | 0.9341 | **1.0000** | -0.021 | +0.156 | 14/0/13 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_a1_full vs R2_stress_noisy_2dse_step0` | AMI | 87.08 | 83.05 | +4.03 | `[+2.79, +5.31]` | 3.73e-07 | **7.82e-06** | +0.958 | +1.180 | 25/0/2 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_a1_full vs R2_stress_noisy_2dse_step0` | NMI | 87.89 | 84.01 | +3.88 | `[+2.72, +5.07]` | 2.09e-07 | **4.38e-06** | +0.968 | +1.218 | 25/0/2 |
| `F5_CoarseStress_Safety` | `R2_stress_noisy_2dse_a1_full vs R2_stress_noisy_2dse_step0` | ARI | 78.44 | 62.70 | +15.74 | `[+11.03, +20.69]` | 2.83e-07 | **5.95e-06** | +0.963 | +1.207 | 25/0/2 |
| `F6_Step0Plug_Transfer` | `P0_2b_fragsed_e5_2d_se vs P0_2b_step0_2d_se` | AMI | 87.51 | 80.76 | +6.75 | `[+4.99, +8.59]` | 4.47e-08 | **1.80e-07** | +0.989 | +1.415 | 26/0/1 |
| `F6_Step0Plug_Transfer` | `P0_2b_fragsed_e5_2d_se vs P0_2b_step0_2d_se` | NMI | 88.33 | 82.16 | +6.17 | `[+4.53, +7.88]` | 7.45e-08 | **3.00e-07** | +0.984 | +1.391 | 25/0/2 |
| `F6_Step0Plug_Transfer` | `P0_2b_fragsed_e5_2d_se vs P0_2b_step0_2d_se` | ARI | 79.97 | 55.35 | +24.62 | `[+18.17, +31.23]` | 1.49e-07 | **7.50e-07** | +0.974 | +1.411 | 25/0/2 |
| `F6_Step0Plug_Transfer` | `P0_2b_fragsed_e5_spherical_kmeans vs P0_2b_step0_spherical_kmeans` | AMI | 85.24 | 61.94 | +23.31 | `[+21.35, +25.35]` | 1.49e-08 | **1.00e-07** | +1.000 | +4.337 | 27/0/0 |
| `F6_Step0Plug_Transfer` | `P0_2b_fragsed_e5_spherical_kmeans vs P0_2b_step0_spherical_kmeans` | NMI | 86.33 | 67.32 | +19.01 | `[+17.15, +20.92]` | 1.49e-08 | **1.00e-07** | +1.000 | +3.761 | 27/0/0 |
| `F6_Step0Plug_Transfer` | `P0_2b_fragsed_e5_spherical_kmeans vs P0_2b_step0_spherical_kmeans` | ARI | 79.34 | 17.22 | +62.12 | `[+57.76, +66.42]` | 1.49e-08 | **1.00e-07** | +1.000 | +5.263 | 27/0/0 |
| `F6_Step0Plug_Transfer` | `P0_2b_fragsed_e5_hdbscan vs P0_2b_step0_hdbscan` | AMI | 79.48 | 45.23 | +34.25 | `[+29.04, +39.48]` | 1.49e-08 | **1.00e-07** | +1.000 | +2.451 | 27/0/0 |
| `F6_Step0Plug_Transfer` | `P0_2b_fragsed_e5_hdbscan vs P0_2b_step0_hdbscan` | NMI | 82.72 | 63.28 | +19.44 | `[+16.67, +22.28]` | 1.49e-08 | **1.00e-07** | +1.000 | +2.588 | 27/0/0 |
| `F6_Step0Plug_Transfer` | `P0_2b_fragsed_e5_hdbscan vs P0_2b_step0_hdbscan` | ARI | 74.34 | 37.33 | +37.02 | `[+29.31, +45.32]` | 1.49e-08 | **1.00e-07** | +1.000 | +1.752 | 27/0/0 |
| `F6_Step0Plug_Transfer` | `P0_2b_fragsed_e5_2d_se vs P0_2b_fragsed_e5_spherical_kmeans` | AMI | 87.51 | 85.24 | +2.27 | `[+1.23, +3.25]` | 2.59e-05 | **7.76e-05** | +0.847 | +0.831 | 24/0/3 |
| `F6_Step0Plug_Transfer` | `P0_2b_fragsed_e5_2d_se vs P0_2b_fragsed_e5_spherical_kmeans` | NMI | 88.33 | 86.33 | +1.99 | `[+1.03, +2.91]` | 5.49e-05 | **1.65e-04** | +0.820 | +0.788 | 24/0/3 |
| `F6_Step0Plug_Transfer` | `P0_2b_fragsed_e5_2d_se vs P0_2b_fragsed_e5_spherical_kmeans` | ARI | 79.97 | 79.34 | +0.63 | `[-2.78, +3.68]` | 0.4270 | **0.4270** | +0.180 | +0.073 | 17/0/10 |
| `F6_Step0Plug_Transfer` | `P0_2b_fragsed_e5_2d_se vs P0_2b_fragsed_e5_hdbscan` | AMI | 87.51 | 79.48 | +8.03 | `[+6.11, +10.02]` | 1.49e-08 | **1.00e-07** | +1.000 | +1.544 | 27/0/0 |
| `F6_Step0Plug_Transfer` | `P0_2b_fragsed_e5_2d_se vs P0_2b_fragsed_e5_hdbscan` | NMI | 88.33 | 82.72 | +5.61 | `[+4.17, +7.21]` | 1.49e-08 | **1.00e-07** | +1.000 | +1.393 | 27/0/0 |
| `F6_Step0Plug_Transfer` | `P0_2b_fragsed_e5_2d_se vs P0_2b_fragsed_e5_hdbscan` | ARI | 79.97 | 74.34 | +5.63 | `[+1.28, +10.06]` | 0.0089 | **0.0356** | +0.566 | +0.481 | 21/0/6 |
| `F6_Step0Plug_Transfer` | `K3_kev_hyst vs L5_hyst` | AMI | 84.95 | 83.29 | +1.65 | `[+0.65, +2.74]` | 0.0104 | **0.0208** | +0.556 | +0.586 | 18/0/9 |
| `F6_Step0Plug_Transfer` | `K3_kev_hyst vs L5_hyst` | NMI | 85.99 | 84.45 | +1.54 | `[+0.61, +2.55]` | 0.0089 | **0.0178** | +0.566 | +0.590 | 18/0/9 |
| `F6_Step0Plug_Transfer` | `K3_kev_hyst vs L5_hyst` | ARI | 71.18 | 64.64 | +6.53 | `[+2.02, +11.17]` | 0.0200 | **0.0600** | +0.508 | +0.528 | 19/0/8 |
| `F6_Step0Plug_Transfer` | `C3_clef_hyst vs L5_hyst` | AMI | 84.33 | 83.29 | +1.04 | `[+0.28, +1.89]` | 0.0319 | **0.0319** | +0.471 | +0.476 | 18/0/9 |
| `F6_Step0Plug_Transfer` | `C3_clef_hyst vs L5_hyst` | NMI | 85.42 | 84.45 | +0.96 | `[+0.26, +1.75]` | 0.0362 | **0.0362** | +0.460 | +0.479 | 18/0/9 |
| `F6_Step0Plug_Transfer` | `C3_clef_hyst vs L5_hyst` | ARI | 68.95 | 64.64 | +4.30 | `[+1.14, +7.83]` | 0.0385 | **0.0771** | +0.455 | +0.475 | 17/0/10 |
| `F7_Robustness_Anon` | `Q5_optimal vs Q5_anon_pseudonym` | AMI | 89.08 | 82.68 | +6.40 | `[+3.86, +9.22]` | 1.59e-05 | **1.27e-04** | +0.862 | +0.879 | 24/0/3 |
| `F7_Robustness_Anon` | `Q5_optimal vs Q5_anon_pseudonym` | NMI | 89.76 | 83.56 | +6.20 | `[+3.73, +8.94]` | 1.35e-05 | **1.08e-04** | +0.868 | +0.875 | 24/0/3 |
| `F7_Robustness_Anon` | `Q5_optimal vs Q5_anon_pseudonym` | ARI | 85.86 | 70.98 | +14.88 | `[+8.18, +22.05]` | 1.43e-04 | **9.99e-04** | +0.783 | +0.789 | 24/0/3 |
| `F7_Robustness_Anon` | `Q5_optimal vs Q5_anon_blind` | AMI | 89.08 | 78.76 | +10.31 | `[+6.39, +15.07]` | 8.20e-07 | **7.38e-06** | +0.942 | +0.866 | 26/0/1 |
| `F7_Robustness_Anon` | `Q5_optimal vs Q5_anon_blind` | NMI | 89.76 | 79.75 | +10.01 | `[+6.16, +14.69]` | 8.20e-07 | **7.38e-06** | +0.942 | +0.855 | 26/0/1 |
| `F7_Robustness_Anon` | `Q5_optimal vs Q5_anon_blind` | ARI | 85.86 | 65.14 | +20.72 | `[+13.15, +28.62]` | 1.14e-05 | **1.02e-04** | +0.873 | +0.969 | 23/0/4 |
| `F7_Robustness_Anon` | `Q5_anon_pseudonym_balanced vs Q5_anon_pseudonym` | AMI | 84.87 | 82.68 | +2.19 | `[-0.11, +4.65]` | 0.1698 | **0.5094** | +0.307 | +0.342 | 15/0/12 |
| `F7_Robustness_Anon` | `Q5_anon_pseudonym_balanced vs Q5_anon_pseudonym` | NMI | 85.79 | 83.56 | +2.23 | `[+0.01, +4.63]` | 0.1225 | **0.3676** | +0.344 | +0.360 | 16/0/11 |
| `F7_Robustness_Anon` | `Q5_anon_pseudonym_balanced vs Q5_anon_pseudonym` | ARI | 75.28 | 70.98 | +4.30 | `[-2.48, +11.18]` | 0.2109 | **0.4217** | +0.280 | +0.234 | 18/0/9 |
| `F7_Robustness_Anon` | `Q5_anon_pseudonym_balanced vs Step0_2DSE` | AMI | 84.87 | 80.76 | +4.11 | `[+1.94, +6.38]` | 9.20e-04 | **0.0055** | +0.698 | +0.686 | 22/0/5 |
| `F7_Robustness_Anon` | `Q5_anon_pseudonym_balanced vs Step0_2DSE` | NMI | 85.79 | 82.16 | +3.63 | `[+1.60, +5.72]` | 0.0013 | **0.0075** | +0.682 | +0.654 | 22/0/5 |
| `F7_Robustness_Anon` | `Q5_anon_pseudonym_balanced vs Step0_2DSE` | ARI | 75.28 | 55.35 | +19.93 | `[+12.60, +27.71]` | 1.14e-05 | **1.02e-04** | +0.873 | +0.982 | 23/0/4 |
| `F7_Robustness_Anon` | `Q5_anon_pseudonym_strict vs Step0_2DSE` | AMI | 82.37 | 80.76 | +1.61 | `[+0.64, +2.64]` | 0.0065 | **0.0323** | +0.587 | +0.596 | 20/0/7 |
| `F7_Robustness_Anon` | `Q5_anon_pseudonym_strict vs Step0_2DSE` | NMI | 83.80 | 82.16 | +1.64 | `[+0.78, +2.55]` | 0.0019 | **0.0093** | +0.661 | +0.687 | 21/0/6 |
| `F7_Robustness_Anon` | `Q5_anon_pseudonym_strict vs Step0_2DSE` | ARI | 64.45 | 55.35 | +9.09 | `[+4.87, +13.50]` | 4.27e-04 | **0.0021** | +0.735 | +0.777 | 21/0/6 |
| `F7_Robustness_Anon` | `Q5_anon_blind_strict vs Q5_anon_blind` | AMI | 81.51 | 78.76 | +2.74 | `[-1.67, +7.59]` | 0.4996 | **0.5094** | +0.153 | +0.219 | 13/0/14 |
| `F7_Robustness_Anon` | `Q5_anon_blind_strict vs Q5_anon_blind` | NMI | 82.97 | 79.75 | +3.22 | `[-1.05, +7.95]` | 0.3126 | **0.6251** | +0.228 | +0.265 | 15/0/12 |
| `F7_Robustness_Anon` | `Q5_anon_blind_strict vs Q5_anon_blind` | ARI | 62.67 | 65.14 | -2.47 | `[-12.81, +7.57]` | 0.7317 | **0.7317** | -0.079 | -0.091 | 14/0/13 |
| `F7_Robustness_Anon` | `Q5_anon_blind_strict vs Step0_2DSE` | AMI | 81.51 | 80.76 | +0.75 | `[-0.15, +1.69]` | 0.1111 | **0.4442** | +0.354 | +0.299 | 17/0/10 |
| `F7_Robustness_Anon` | `Q5_anon_blind_strict vs Step0_2DSE` | NMI | 82.97 | 82.16 | +0.81 | `[-0.01, +1.66]` | 0.0319 | **0.1276** | +0.471 | +0.358 | 18/0/9 |
| `F7_Robustness_Anon` | `Q5_anon_blind_strict vs Step0_2DSE` | ARI | 62.67 | 55.35 | +7.31 | `[+3.61, +11.31]` | 2.09e-04 | **0.0013** | +0.767 | +0.694 | 22/0/5 |
| `F7_Robustness_Anon` | `Q5_anon_blind_balanced vs Q5_anon_blind` | AMI | 82.34 | 78.76 | +3.58 | `[+1.62, +5.83]` | 2.67e-04 | **0.0019** | +0.757 | +0.624 | 22/0/5 |
| `F7_Robustness_Anon` | `Q5_anon_blind_balanced vs Q5_anon_blind` | NMI | 83.30 | 79.75 | +3.55 | `[+1.64, +5.80]` | 1.84e-04 | **0.0013** | +0.772 | +0.628 | 22/0/5 |
| `F7_Robustness_Anon` | `Q5_anon_blind_balanced vs Q5_anon_blind` | ARI | 71.45 | 65.14 | +6.31 | `[+2.67, +10.13]` | 0.0014 | **0.0055** | +0.677 | +0.628 | 20/0/7 |
| `F7_Robustness_Anon` | `Q5_anon_blind_balanced vs Step0_2DSE` | AMI | 82.34 | 80.76 | +1.58 | `[-1.58, +4.61]` | 0.2109 | **0.5094** | +0.280 | +0.187 | 16/0/11 |
| `F7_Robustness_Anon` | `Q5_anon_blind_balanced vs Step0_2DSE` | NMI | 83.30 | 82.16 | +1.14 | `[-1.85, +4.01]` | 0.3126 | **0.6251** | +0.228 | +0.143 | 16/0/11 |
| `F7_Robustness_Anon` | `Q5_anon_blind_balanced vs Step0_2DSE` | ARI | 71.45 | 55.35 | +16.10 | `[+6.81, +25.61]` | 0.0030 | **0.0089** | +0.635 | +0.639 | 21/0/6 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_q5 vs Q5_optimal` | AMI | 90.69 | 89.08 | +1.61 | `[+0.12, +3.08]` | 0.0772 | **0.3095** | +0.392 | +0.401 | 17/0/10 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_q5 vs Q5_optimal` | NMI | 91.24 | 89.76 | +1.48 | `[+0.06, +2.90]` | 0.1056 | **0.4225** | +0.360 | +0.381 | 17/0/10 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_q5 vs Q5_optimal` | ARI | 84.78 | 85.86 | -1.07 | `[-4.52, +2.10]` | 0.7676 | **1.0000** | -0.069 | -0.119 | 13/0/14 |
| `F8_BGEM3_Full37` | `R2_bge_m3_def_fragsed_q5 vs Q5_optimal` | AMI | 90.12 | 89.08 | +1.04 | `[-0.78, +2.84]` | 0.3997 | **0.8702** | +0.191 | +0.216 | 13/0/14 |
| `F8_BGEM3_Full37` | `R2_bge_m3_def_fragsed_q5 vs Q5_optimal` | NMI | 90.64 | 89.76 | +0.88 | `[-0.86, +2.63]` | 0.5303 | **1.0000** | +0.143 | +0.189 | 12/0/15 |
| `F8_BGEM3_Full37` | `R2_bge_m3_def_fragsed_q5 vs Q5_optimal` | ARI | 84.67 | 85.86 | -1.19 | `[-4.88, +2.15]` | 0.8040 | **1.0000** | -0.058 | -0.124 | 11/0/16 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_step0` | AMI | 90.69 | 84.55 | +6.13 | `[+3.29, +9.10]` | 1.10e-04 | **0.0012** | +0.794 | +0.784 | 23/0/4 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_step0` | NMI | 91.24 | 85.67 | +5.57 | `[+2.89, +8.36]` | 1.43e-04 | **0.0016** | +0.783 | +0.754 | 23/0/4 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_step0` | ARI | 84.78 | 60.04 | +24.75 | `[+15.84, +34.02]` | 1.35e-05 | **1.48e-04** | +0.868 | +1.007 | 23/0/4 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_cosine_best` | AMI | 90.69 | 90.40 | +0.28 | `[-1.72, +2.25]` | 0.7857 | **0.8702** | +0.064 | +0.053 | 16/0/11 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_cosine_best` | NMI | 91.24 | 91.10 | +0.14 | `[-1.77, +2.01]` | 0.8779 | **1.0000** | +0.037 | +0.027 | 16/0/11 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_cosine_best` | ARI | 84.78 | 83.27 | +1.51 | `[-4.20, +7.37]` | 0.5619 | **1.0000** | +0.132 | +0.097 | 17/0/10 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_fragsed_e5` | AMI | 90.69 | 91.93 | -1.24 | `[-3.28, +0.70]` | 0.2901 | **0.8702** | -0.238 | -0.234 | 10/0/17 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_fragsed_e5` | NMI | 91.24 | 92.51 | -1.28 | `[-3.23, +0.58]` | 0.2386 | **0.7157** | -0.265 | -0.251 | 10/0/17 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_fragsed_e5` | ARI | 84.78 | 86.60 | -1.81 | `[-8.56, +5.03]` | 0.5303 | **1.0000** | -0.143 | -0.100 | 12/0/15 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_def_fragsed_q5` | AMI | 90.69 | 90.12 | +0.56 | `[-0.46, +1.57]` | 0.0436 | **0.3049** | +0.444 | +0.205 | 20/0/7 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_def_fragsed_q5` | NMI | 91.24 | 90.64 | +0.59 | `[-0.41, +1.58]` | 0.0340 | **0.2380** | +0.466 | +0.221 | 20/0/7 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_def_fragsed_q5` | ARI | 84.78 | 84.67 | +0.11 | `[-2.36, +1.99]` | 0.1225 | **0.8577** | +0.344 | +0.019 | 20/0/7 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_e5 vs E5_reranker` | AMI | 91.93 | 87.51 | +4.42 | `[+1.90, +7.09]` | 0.0070 | **0.0630** | +0.582 | +0.640 | 18/0/9 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_e5 vs E5_reranker` | NMI | 92.51 | 88.33 | +4.19 | `[+1.78, +6.75]` | 0.0070 | **0.0560** | +0.582 | +0.633 | 18/0/9 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_e5 vs E5_reranker` | ARI | 86.60 | 79.97 | +6.62 | `[+0.48, +12.74]` | 0.0463 | **0.4164** | +0.439 | +0.400 | 17/0/10 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_e5 vs Q5_optimal` | AMI | 91.93 | 89.08 | +2.85 | `[+0.52, +5.31]` | 0.0619 | **0.3095** | +0.413 | +0.439 | 16/0/11 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_e5 vs Q5_optimal` | NMI | 92.51 | 89.76 | +2.75 | `[+0.51, +5.12]` | 0.0731 | **0.3657** | +0.397 | +0.441 | 16/0/11 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_e5 vs Q5_optimal` | ARI | 86.60 | 85.86 | +0.74 | `[-5.27, +6.52]` | 0.2901 | **1.0000** | +0.238 | +0.047 | 17/0/10 |
| `F8_BGEM3_Full37` | `R2_bge_m3_def_fragsed_e5 vs E5_reranker` | AMI | 91.10 | 87.51 | +3.59 | `[+1.07, +6.25]` | 0.0491 | **0.3049** | +0.434 | +0.515 | 16/0/11 |
| `F8_BGEM3_Full37` | `R2_bge_m3_def_fragsed_e5 vs E5_reranker` | NMI | 91.67 | 88.33 | +3.34 | `[+0.90, +5.90]` | 0.0521 | **0.3125** | +0.429 | +0.497 | 16/0/11 |
| `F8_BGEM3_Full37` | `R2_bge_m3_def_fragsed_e5 vs E5_reranker` | ARI | 85.07 | 79.97 | +5.10 | `[-1.16, +11.25]` | 0.1004 | **0.8033** | +0.365 | +0.306 | 17/0/10 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_step0` | AMI | 91.93 | 84.55 | +7.37 | `[+5.23, +9.62]` | 1.64e-06 | **1.97e-05** | +0.926 | +1.248 | 24/0/3 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_step0` | NMI | 92.51 | 85.67 | +6.85 | `[+4.83, +8.96]` | 1.64e-06 | **1.97e-05** | +0.926 | +1.238 | 24/0/3 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_step0` | ARI | 86.60 | 60.04 | +26.56 | `[+19.33, +34.21]` | 2.83e-07 | **3.40e-06** | +0.963 | +1.320 | 25/0/2 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | AMI | 91.93 | 90.40 | +1.52 | `[+0.16, +2.79]` | 0.0030 | **0.0297** | +0.635 | +0.431 | 22/0/5 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | NMI | 92.51 | 91.10 | +1.41 | `[+0.13, +2.61]` | 0.0030 | **0.0297** | +0.635 | +0.423 | 22/0/5 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | ARI | 86.60 | 83.27 | +3.33 | `[-1.88, +8.14]` | 0.0262 | **0.2623** | +0.487 | +0.247 | 19/0/8 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_def_fragsed_e5` | AMI | 91.93 | 91.10 | +0.82 | `[+0.24, +1.47]` | 0.0130 | **0.1041** | +0.540 | +0.497 | 19/0/8 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_def_fragsed_e5` | NMI | 92.51 | 91.67 | +0.85 | `[+0.31, +1.45]` | 0.0059 | **0.0535** | +0.593 | +0.549 | 20/0/7 |
| `F8_BGEM3_Full37` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_def_fragsed_e5` | ARI | 86.60 | 85.07 | +1.52 | `[-0.20, +3.62]` | 0.2901 | **1.0000** | +0.238 | +0.292 | 17/0/10 |
| `F9_Journal_Controlled` | `R3_Q5_B5k_strict vs RagSEDE` | AMI | 88.26 | 82.63 | +5.64 | `[+3.33, +8.12]` | 1.62e-04 | **0.0026** | +0.778 | +0.865 | 22/0/5 |
| `F9_Journal_Controlled` | `R3_Q5_B5k_strict vs RagSEDE` | NMI | 89.01 | 83.89 | +5.12 | `[+2.99, +7.42]` | 1.84e-04 | **0.0029** | +0.772 | +0.852 | 21/0/6 |
| `F9_Journal_Controlled` | `R3_Q5_B5k_strict vs RagSEDE` | ARI | 84.16 | 70.48 | +13.67 | `[+6.94, +20.26]` | 0.0013 | **0.0199** | +0.682 | +0.763 | 19/0/8 |
| `F9_Journal_Controlled` | `R3_Q5_B5k_strict vs Step0_2DSE` | AMI | 88.26 | 80.76 | +7.51 | `[+5.68, +9.38]` | 2.09e-07 | **4.59e-06** | +0.968 | +1.523 | 25/0/2 |
| `F9_Journal_Controlled` | `R3_Q5_B5k_strict vs Step0_2DSE` | NMI | 89.01 | 82.16 | +6.85 | `[+5.14, +8.62]` | 2.83e-07 | **6.23e-06** | +0.963 | +1.486 | 25/0/2 |
| `F9_Journal_Controlled` | `R3_Q5_B5k_strict vs Step0_2DSE` | ARI | 84.16 | 55.35 | +28.80 | `[+22.34, +35.33]` | 7.45e-08 | **1.64e-06** | +0.984 | +1.659 | 26/0/1 |
| `F9_Journal_Controlled` | `R3_Q5_B10k_strict vs RagSEDE` | AMI | 88.97 | 82.63 | +6.34 | `[+4.02, +8.90]` | 1.35e-05 | **2.83e-04** | +0.868 | +0.961 | 22/0/5 |
| `F9_Journal_Controlled` | `R3_Q5_B10k_strict vs RagSEDE` | NMI | 89.65 | 83.89 | +5.76 | `[+3.63, +8.12]` | 1.14e-05 | **2.38e-04** | +0.873 | +0.950 | 23/0/4 |
| `F9_Journal_Controlled` | `R3_Q5_B10k_strict vs RagSEDE` | ARI | 85.73 | 70.48 | +15.25 | `[+8.97, +22.13]` | 1.43e-04 | **0.0028** | +0.783 | +0.848 | 20/0/7 |
| `F9_Journal_Controlled` | `R3_Q5_B20k_strict vs RagSEDE` | AMI | 89.06 | 82.63 | +6.43 | `[+4.09, +9.01]` | 1.35e-05 | **2.83e-04** | +0.868 | +0.963 | 22/0/5 |
| `F9_Journal_Controlled` | `R3_Q5_B20k_strict vs RagSEDE` | NMI | 89.72 | 83.89 | +5.83 | `[+3.68, +8.21]` | 1.14e-05 | **2.38e-04** | +0.873 | +0.951 | 23/0/4 |
| `F9_Journal_Controlled` | `R3_Q5_B20k_strict vs RagSEDE` | ARI | 85.85 | 70.48 | +15.37 | `[+9.09, +22.27]` | 1.43e-04 | **0.0028** | +0.783 | +0.851 | 20/0/7 |
| `F9_Journal_Controlled` | `R3_Q5_B5k_strict vs Q5_B5k` | AMI | 88.26 | 88.57 | -0.30 | `[-0.76, -0.01]` | 0.0329 | **0.1318** | -0.558 | -0.282 | 6/8/13 |
| `F9_Journal_Controlled` | `R3_Q5_B5k_strict vs Q5_B5k` | NMI | 89.01 | 89.30 | -0.29 | `[-0.72, -0.01]` | 0.0176 | **0.0879** | -0.621 | -0.288 | 6/8/13 |
| `F9_Journal_Controlled` | `R3_Q5_B5k_strict vs Q5_B5k` | ARI | 84.16 | 85.11 | -0.95 | `[-2.71, -0.01]` | 0.0141 | **0.0910** | -0.642 | -0.222 | 6/8/13 |
| `F9_Journal_Controlled` | `R3_Q5_B10k_strict vs Q5_B10k` | AMI | 88.97 | 88.96 | +0.00 | `[-0.04, +0.05]` | 0.6475 | **1.0000** | -0.123 | +0.026 | 7/9/11 |
| `F9_Journal_Controlled` | `R3_Q5_B10k_strict vs Q5_B10k` | NMI | 89.65 | 89.65 | -0.00 | `[-0.04, +0.05]` | 0.3491 | **0.6982** | -0.252 | -0.008 | 7/9/11 |
| `F9_Journal_Controlled` | `R3_Q5_B10k_strict vs Q5_B10k` | ARI | 85.73 | 85.71 | +0.02 | `[-0.06, +0.12]` | 0.1701 | **0.3402** | -0.368 | +0.066 | 5/9/13 |
| `F9_Journal_Controlled` | `R3_Q5_B20k_strict vs Q5_B20k_sr10` | AMI | 89.06 | 89.05 | +0.01 | `[-0.03, +0.06]` | 0.9133 | **1.0000** | -0.029 | +0.055 | 8/9/10 |
| `F9_Journal_Controlled` | `R3_Q5_B20k_strict vs Q5_B20k_sr10` | NMI | 89.72 | 89.71 | +0.00 | `[-0.04, +0.05]` | 0.5277 | **0.6982** | -0.170 | +0.015 | 8/9/10 |
| `F9_Journal_Controlled` | `R3_Q5_B20k_strict vs Q5_B20k_sr10` | ARI | 85.85 | 85.83 | +0.02 | `[-0.06, +0.13]` | 0.1841 | **0.3402** | -0.357 | +0.072 | 5/9/13 |
| `F9_Journal_Controlled` | `R3_ev_med2_unb vs R3_ev_med1_unb` | AMI | 89.03 | 87.63 | +1.40 | `[+0.56, +2.34]` | 0.0090 | **0.0562** | +0.667 | +0.577 | 13/7/7 |
| `F9_Journal_Controlled` | `R3_ev_med2_unb vs R3_ev_med1_unb` | NMI | 89.67 | 88.33 | +1.34 | `[+0.53, +2.27]` | 0.0090 | **0.0562** | +0.667 | +0.569 | 13/7/7 |
| `F9_Journal_Controlled` | `R3_ev_med2_unb vs R3_ev_med1_unb` | ARI | 85.90 | 82.20 | +3.70 | `[+1.41, +6.34]` | 0.0072 | **0.0578** | +0.686 | +0.553 | 14/7/6 |
| `F9_Journal_Controlled` | `R3_ev_med2_unb vs R3_ev_boundary_unb` | AMI | 89.03 | 79.33 | +9.70 | `[+5.52, +14.33]` | 2.35e-05 | **4.46e-04** | +0.949 | +0.805 | 23/1/3 |
| `F9_Journal_Controlled` | `R3_ev_med2_unb vs R3_ev_boundary_unb` | NMI | 89.67 | 80.25 | +9.42 | `[+5.35, +13.95]` | 2.35e-05 | **4.46e-04** | +0.949 | +0.801 | 23/1/3 |
| `F9_Journal_Controlled` | `R3_ev_med2_unb vs R3_ev_boundary_unb` | ARI | 85.90 | 65.43 | +20.47 | `[+11.78, +29.52]` | 1.32e-04 | **0.0028** | +0.858 | +0.856 | 21/1/5 |
| `F9_Journal_Controlled` | `R3_ev_med2_unb vs R3_ev_random_unb` | AMI | 89.03 | 86.55 | +2.48 | `[+1.04, +3.95]` | 0.0033 | **0.0330** | +0.715 | +0.628 | 19/5/3 |
| `F9_Journal_Controlled` | `R3_ev_med2_unb vs R3_ev_random_unb` | NMI | 89.67 | 87.28 | +2.39 | `[+1.02, +3.80]` | 0.0030 | **0.0297** | +0.723 | +0.633 | 19/5/3 |
| `F9_Journal_Controlled` | `R3_ev_med2_unb vs R3_ev_random_unb` | ARI | 85.90 | 79.86 | +6.04 | `[+1.47, +10.74]` | 0.0130 | **0.0910** | +0.605 | +0.478 | 18/5/4 |
| `F9_Journal_Controlled` | `R3_ev_med1_unb vs R3_ev_boundary_unb` | AMI | 87.63 | 79.33 | +8.30 | `[+4.28, +12.78]` | 2.85e-04 | **0.0043** | +0.847 | +0.717 | 20/3/4 |
| `F9_Journal_Controlled` | `R3_ev_med1_unb vs R3_ev_boundary_unb` | NMI | 88.33 | 80.25 | +8.08 | `[+4.17, +12.44]` | 2.28e-04 | **0.0034** | +0.860 | +0.717 | 20/3/4 |
| `F9_Journal_Controlled` | `R3_ev_med1_unb vs R3_ev_boundary_unb` | ARI | 82.20 | 65.43 | +16.76 | `[+8.28, +25.64]` | 0.0012 | **0.0199** | +0.753 | +0.715 | 18/3/6 |
| `F9_Journal_Controlled` | `R3_ev_boundary_unb vs R3_ev_random_unb` | AMI | 79.33 | 86.55 | -7.22 | `[-11.29, -3.38]` | 5.98e-04 | **0.0072** | -0.720 | -0.672 | 6/0/21 |
| `F9_Journal_Controlled` | `R3_ev_boundary_unb vs R3_ev_random_unb` | NMI | 80.25 | 87.28 | -7.03 | `[-11.01, -3.31]` | 5.98e-04 | **0.0072** | -0.720 | -0.673 | 6/0/21 |
| `F9_Journal_Controlled` | `R3_ev_boundary_unb vs R3_ev_random_unb` | ARI | 65.43 | 79.86 | -14.43 | `[-22.60, -5.81]` | 0.0017 | **0.0219** | -0.667 | -0.639 | 6/0/21 |
| `F9_Journal_Controlled` | `R3_ev_med2_B10k vs R3_ev_med1_B10k` | AMI | 88.96 | 87.59 | +1.37 | `[+0.57, +2.27]` | 0.0080 | **0.0562** | +0.676 | +0.594 | 13/7/7 |
| `F9_Journal_Controlled` | `R3_ev_med2_B10k vs R3_ev_med1_B10k` | NMI | 89.62 | 88.30 | +1.32 | `[+0.54, +2.20]` | 0.0080 | **0.0562** | +0.676 | +0.588 | 13/7/7 |
| `F9_Journal_Controlled` | `R3_ev_med2_B10k vs R3_ev_med1_B10k` | ARI | 85.85 | 82.17 | +3.67 | `[+1.42, +6.28]` | 0.0064 | **0.0578** | +0.695 | +0.557 | 14/7/6 |
| `F9_Journal_Controlled` | `R3_ev_med2_B10k vs R3_ev_boundary_B10k` | AMI | 88.96 | 80.02 | +8.95 | `[+5.29, +12.99]` | 2.35e-05 | **4.46e-04** | +0.949 | +0.858 | 23/1/3 |
| `F9_Journal_Controlled` | `R3_ev_med2_B10k vs R3_ev_boundary_B10k` | NMI | 89.62 | 80.93 | +8.69 | `[+5.13, +12.61]` | 2.35e-05 | **4.46e-04** | +0.949 | +0.856 | 23/1/3 |
| `F9_Journal_Controlled` | `R3_ev_med2_B10k vs R3_ev_boundary_B10k` | ARI | 85.85 | 66.07 | +19.78 | `[+11.49, +28.28]` | 1.32e-04 | **0.0028** | +0.858 | +0.871 | 21/1/5 |
| `F9_Journal_Controlled` | `R3_ev_med2_B10k vs R3_ev_random_B10k` | AMI | 88.96 | 86.56 | +2.40 | `[+1.00, +3.81]` | 0.0033 | **0.0330** | +0.715 | +0.625 | 19/5/3 |
| `F9_Journal_Controlled` | `R3_ev_med2_B10k vs R3_ev_random_B10k` | NMI | 89.62 | 87.30 | +2.31 | `[+0.97, +3.67]` | 0.0033 | **0.0297** | +0.715 | +0.629 | 19/5/3 |
| `F9_Journal_Controlled` | `R3_ev_med2_B10k vs R3_ev_random_B10k` | ARI | 85.85 | 79.87 | +5.98 | `[+1.44, +10.64]` | 0.0130 | **0.0910** | +0.605 | +0.477 | 18/5/4 |
| `F9_Journal_Controlled` | `R3_ev_med1_B10k vs R3_ev_boundary_B10k` | AMI | 87.59 | 80.02 | +7.57 | `[+4.00, +11.62]` | 2.85e-04 | **0.0043** | +0.847 | +0.732 | 20/3/4 |
| `F9_Journal_Controlled` | `R3_ev_med1_B10k vs R3_ev_boundary_B10k` | NMI | 88.30 | 80.93 | +7.37 | `[+3.91, +11.30]` | 2.28e-04 | **0.0034** | +0.860 | +0.734 | 20/3/4 |
| `F9_Journal_Controlled` | `R3_ev_med1_B10k vs R3_ev_boundary_B10k` | ARI | 82.17 | 66.07 | +16.11 | `[+7.87, +24.59]` | 0.0012 | **0.0199** | +0.753 | +0.712 | 18/3/6 |
| `F9_Journal_Controlled` | `R3_ev_boundary_B10k vs R3_ev_random_B10k` | AMI | 80.02 | 86.56 | -6.55 | `[-10.17, -3.13]` | 5.98e-04 | **0.0072** | -0.720 | -0.683 | 6/0/21 |
| `F9_Journal_Controlled` | `R3_ev_boundary_B10k vs R3_ev_random_B10k` | NMI | 80.93 | 87.30 | -6.38 | `[-9.90, -3.06]` | 5.98e-04 | **0.0072** | -0.720 | -0.688 | 6/0/21 |
| `F9_Journal_Controlled` | `R3_ev_boundary_B10k vs R3_ev_random_B10k` | ARI | 66.07 | 79.87 | -13.80 | `[-21.75, -5.45]` | 0.0017 | **0.0219** | -0.667 | -0.628 | 6/0/21 |
| `F9_Journal_Controlled` | `R3_ev_med2_B5k vs R3_ev_med1_B5k` | AMI | 88.73 | 87.47 | +1.26 | `[+0.26, +2.58]` | 0.0429 | **0.1318** | +0.544 | +0.397 | 11/9/7 |
| `F9_Journal_Controlled` | `R3_ev_med2_B5k vs R3_ev_med1_B5k` | NMI | 89.44 | 88.23 | +1.21 | `[+0.26, +2.49]` | 0.0475 | **0.1426** | +0.532 | +0.397 | 11/9/7 |
| `F9_Journal_Controlled` | `R3_ev_med2_B5k vs R3_ev_med1_B5k` | ARI | 85.62 | 81.42 | +4.20 | `[+0.95, +8.39]` | 0.0854 | **0.2562** | +0.462 | +0.415 | 11/9/7 |
| `F9_Journal_Controlled` | `R3_ev_med2_B5k vs R3_ev_boundary_B5k` | AMI | 88.73 | 83.76 | +4.98 | `[+3.09, +6.94]` | 7.84e-05 | **0.0013** | +0.886 | +0.954 | 22/1/4 |
| `F9_Journal_Controlled` | `R3_ev_med2_B5k vs R3_ev_boundary_B5k` | NMI | 89.44 | 84.63 | +4.81 | `[+3.00, +6.71]` | 7.84e-05 | **0.0013** | +0.886 | +0.957 | 22/1/4 |
| `F9_Journal_Controlled` | `R3_ev_med2_B5k vs R3_ev_boundary_B5k` | ARI | 85.62 | 72.35 | +13.27 | `[+7.75, +18.95]` | 3.26e-04 | **0.0055** | +0.806 | +0.870 | 21/1/5 |
| `F9_Journal_Controlled` | `R3_ev_med2_B5k vs R3_ev_random_B5k` | AMI | 88.73 | 87.11 | +1.63 | `[+0.21, +3.11]` | 0.0262 | **0.1308** | +0.541 | +0.419 | 17/5/5 |
| `F9_Journal_Controlled` | `R3_ev_med2_B5k vs R3_ev_random_B5k` | NMI | 89.44 | 87.87 | +1.58 | `[+0.23, +2.99]` | 0.0262 | **0.1046** | +0.541 | +0.428 | 17/5/5 |
| `F9_Journal_Controlled` | `R3_ev_med2_B5k vs R3_ev_random_B5k` | ARI | 85.62 | 81.11 | +4.51 | `[-0.14, +9.37]` | 0.0459 | **0.1835** | +0.486 | +0.354 | 16/5/6 |
| `F9_Journal_Controlled` | `R3_ev_med1_B5k vs R3_ev_boundary_B5k` | AMI | 87.47 | 83.76 | +3.72 | `[+1.86, +5.72]` | 5.46e-04 | **0.0071** | +0.807 | +0.716 | 20/3/4 |
| `F9_Journal_Controlled` | `R3_ev_med1_B5k vs R3_ev_boundary_B5k` | NMI | 88.23 | 84.63 | +3.60 | `[+1.81, +5.52]` | 4.91e-04 | **0.0064** | +0.813 | +0.721 | 20/3/4 |
| `F9_Journal_Controlled` | `R3_ev_med1_B5k vs R3_ev_boundary_B5k` | ARI | 81.42 | 72.35 | +9.07 | `[+3.38, +14.83]` | 0.0030 | **0.0326** | +0.693 | +0.584 | 18/3/6 |
| `F9_Journal_Controlled` | `R3_ev_boundary_B5k vs R3_ev_random_B5k` | AMI | 83.76 | 87.11 | -3.35 | `[-5.73, -1.04]` | 0.0046 | **0.0369** | -0.609 | -0.533 | 7/0/20 |
| `F9_Journal_Controlled` | `R3_ev_boundary_B5k vs R3_ev_random_B5k` | NMI | 84.63 | 87.87 | -3.24 | `[-5.51, -1.04]` | 0.0046 | **0.0369** | -0.609 | -0.541 | 7/0/20 |
| `F9_Journal_Controlled` | `R3_ev_boundary_B5k vs R3_ev_random_B5k` | ARI | 72.35 | 81.11 | -8.77 | `[-15.32, -1.86]` | 0.0042 | **0.0423** | -0.614 | -0.485 | 6/0/21 |

## 2. 按帖子数加权 Micro 平均 vs 按块等权 Macro 平均（`Pooled-27 HO` / `Pooled-37 Full`）

| 模型 (`sys_id`) | 轨道 | `P27 HO` Macro (AMI/NMI/ARI) | `P27 HO` Micro-Weighted (AMI/NMI/ARI) | `P37 Full` Macro (AMI/ARI) | `P37 Full` Micro-Weighted (AMI/ARI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Step0_2DSE` | Ref | 80.76/82.16/55.35 | 78.73/80.07/52.28 | 78.62/53.08 | 73.62/46.04 |
| `Q5_optimal` | Track_A | 89.08/89.76/85.86 | 87.72/88.34/84.12 | 88.27/84.38 | 86.52/82.63 |
| `Q5_B20k_sr10` | Track_A | 89.05/89.71/85.83 | 87.62/88.24/84.03 | 88.11/84.07 | 86.12/81.95 |
| `Q5_B10k` | Track_A | 88.96/89.65/85.71 | 87.47/88.11/83.84 | 87.63/83.43 | 84.90/80.23 |
| `Q5_B5k` | Track_A | 88.57/89.30/85.11 | 86.91/87.62/83.17 | 86.42/81.17 | 82.21/75.05 |
| `Q_default` | Track_A | 84.68/85.84/71.63 | 82.92/84.03/69.25 | 82.91/69.97 | 78.52/63.78 |
| `E5_reranker` | Track_A | 87.51/88.33/79.97 | 85.99/86.77/77.87 | 86.52/79.76 | 83.73/75.89 |
| `E3_reranker_med3` | Sensitivity | 88.08/88.87/83.13 | 86.56/87.31/81.19 | 86.94/81.87 | 84.53/78.79 |
| `A1_reranker_def` | Track_A | 86.18/87.22/77.36 | 84.07/85.09/73.69 | 83.96/73.54 | 79.24/65.50 |
| `L5_hyst` | Track_A | 83.29/84.45/64.64 | 81.04/82.17/60.31 | 81.23/62.58 | 76.24/54.36 |
| `L5_unified` | Track_A | 83.04/84.27/64.41 | 80.80/82.00/60.11 | 81.04/62.51 | 76.08/54.37 |
| `L4_wo_split` | Sensitivity | 83.38/84.50/64.80 | 81.12/82.21/60.43 | 81.36/62.94 | 76.42/54.91 |
| `K3_kev_hyst` | Track_B | 84.95/85.99/71.18 | 82.99/84.00/68.70 | 83.06/68.83 | 78.65/62.58 |
| `K1_kev_wo_split` | Track_B | 84.98/85.99/71.24 | 83.04/84.01/68.81 | 83.07/68.87 | 78.66/62.65 |
| `C3_clef_hyst` | Track_B | 84.33/85.42/68.95 | 82.17/83.24/65.41 | 82.12/65.56 | 77.33/57.91 |
| `C1_clef_wo_split` | Track_B | 84.32/85.37/68.92 | 82.16/83.20/65.40 | 82.08/65.47 | 77.23/57.66 |
| `HISEvent` | External | 82.56/83.44/64.52 | 81.82/82.64/63.02 | 81.30/62.62 | 78.03/57.51 |
| `RPLM_SED_d` | External | 81.00/82.44/74.44 | 78.59/80.12/70.72 | 81.59/75.76 | 80.56/74.88 |
| `CP_Tuning` | External | 67.67/69.56/41.48 | 64.74/66.47/37.53 | 67.86/40.35 | 64.24/34.54 |
| `PromptSED` | External | 71.59/73.37/45.19 | 68.70/70.42/41.06 | 71.49/44.41 | 67.72/38.63 |
| `RagSEDE` | External | 82.63/83.89/70.48 | 79.95/81.26/65.86 | 81.68/69.84 | 77.27/63.02 |
| `IB_cosine_best` | Internal_Baseline | 86.56/87.37/76.28 | 83.75/84.57/70.25 | 84.84/73.67 | 80.40/66.05 |
| `IB_oracle_upper` | Internal_Baseline | 91.62/92.12/91.99 | 90.45/90.92/90.71 | 90.73/90.92 | 89.04/89.02 |
| `IB_step0_2d_se` | Internal_Baseline | 80.76/82.16/55.35 | 78.73/80.07/52.28 | 78.59/52.93 | 73.60/45.93 |
| `IB_step0_spherical_kmeans` | Internal_Baseline | 61.94/67.32/17.22 | 59.28/64.52/13.92 | 59.80/16.80 | 54.81/12.47 |
| `IB_step0_hdbscan` | Internal_Baseline | 45.51/63.40/37.59 | 38.27/59.01/28.73 | 42.83/35.20 | 33.43/24.84 |
| `Q5_wo_split` | P0_P1_API | 89.03/89.67/85.90 | 87.69/88.28/84.23 | 88.07/84.00 | 86.10/81.72 |
| `Q5_wo_cannot_link` | P0_P1_API | 89.08/89.76/85.86 | 87.72/88.34/84.12 | 88.27/84.38 | 86.52/82.63 |
| `Q5_B10k_random` | P0_P1_API | 86.43/87.24/76.66 | 83.63/84.47/70.48 | 83.51/71.21 | 77.81/60.58 |
| `Q5_B5k_random` | P0_P1_API | 83.97/84.98/67.67 | 81.22/82.26/61.71 | 81.47/63.97 | 75.78/53.86 |
| `Q5_anon_pseudonym` | P0_P1_API | 82.68/83.56/70.98 | 79.48/80.33/64.76 | 79.89/67.92 | 75.38/60.88 |
| `Q5_anon_blind` | P0_P1_API | 78.76/79.75/65.14 | 74.12/75.07/57.75 | 75.79/61.61 | 70.23/53.33 |
| `Q5_post_pair_B20000` | P0_P1_API | 79.62/81.14/51.29 | 77.60/79.04/47.95 | 77.54/49.30 | 72.66/42.45 |
| `Q5_post_pair_B10000` | P0_P1_API | 80.20/81.67/53.76 | 78.05/79.44/50.25 | 78.05/51.36 | 73.06/44.26 |
| `Q5_post_pair_B5000` | P0_P1_API | 80.52/81.94/54.79 | 78.34/79.71/51.20 | 78.39/52.26 | 73.39/45.09 |
| `P0_2b_step0_2d_se` | P0_P1_GPU | 80.76/82.16/55.35 | 78.73/80.07/52.28 | 78.62/53.08 | 73.62/46.04 |
| `P0_2b_fragsed_e5_2d_se` | P0_P1_GPU | 87.51/88.33/79.97 | 85.99/86.77/77.87 | 86.52/79.76 | 83.73/75.89 |
| `P0_2b_step0_spherical_kmeans` | P0_P1_GPU | 61.94/67.32/17.22 | 59.28/64.52/13.92 | 59.80/16.80 | 54.81/12.47 |
| `P0_2b_fragsed_e5_spherical_kmeans` | P0_P1_GPU | 85.24/86.33/79.34 | 83.27/84.36/77.58 | 83.15/75.61 | 79.60/70.76 |
| `P0_2b_step0_hdbscan` | P0_P1_GPU | 45.23/63.28/37.33 | 37.90/58.86/28.37 | 42.61/35.01 | 33.17/24.59 |
| `P0_2b_fragsed_e5_hdbscan` | P0_P1_GPU | 79.48/82.72/74.34 | 76.46/80.12/69.79 | 75.17/68.74 | 68.24/59.31 |
| `P0_4b_post_pair_e5_B20000` | P0_P1_GPU | 79.50/81.04/51.28 | 77.43/78.88/47.92 | 77.44/49.38 | 72.52/42.48 |
| `P0_4b_post_pair_e5_B10000` | P0_P1_GPU | 80.11/81.58/53.35 | 77.99/79.39/49.94 | 78.02/51.11 | 73.06/44.07 |
| `P0_4b_post_pair_e5_B5000` | P0_P1_GPU | 80.37/81.81/54.37 | 78.18/79.56/50.60 | 78.29/51.99 | 73.28/44.71 |
| `Q5_B10k_cosine` | R2_API | 88.86/89.54/84.95 | 86.76/87.43/80.94 | 87.17/82.41 | 83.07/75.48 |
| `Q5_B10k_no_rollover` | R2_API | 88.96/89.65/85.71 | 87.47/88.11/83.84 | 87.63/83.43 | 84.90/80.23 |
| `Q5_B10k_random_s43` | R2_API | 86.33/87.14/76.48 | 83.66/84.48/70.44 | 83.46/71.07 | 77.88/60.38 |
| `Q5_B10k_random_s44` | R2_API | 85.92/86.73/74.72 | 83.07/83.91/68.03 | 83.42/70.84 | 77.82/60.48 |
| `Q5_B10k_random_s45` | R2_API | 86.28/87.09/77.17 | 83.37/84.22/70.69 | 83.46/71.58 | 77.81/60.79 |
| `Q5_B10k_random_s46` | R2_API | 85.89/86.72/76.22 | 83.00/83.85/69.53 | 83.43/71.53 | 77.80/60.58 |
| `Q5_B10k_size_only` | R2_API | 89.10/89.78/86.44 | 87.36/88.02/84.02 | 87.39/82.84 | 83.92/77.25 |
| `Q5_B10k_sr0` | R2_API | 88.93/89.58/85.82 | 87.52/88.12/84.09 | 87.81/83.69 | 85.46/80.91 |
| `Q5_B5k_cosine` | R2_API | 88.61/89.33/84.50 | 86.36/87.08/80.19 | 86.17/80.59 | 81.04/71.74 |
| `Q5_B5k_no_rollover` | R2_API | 88.57/89.30/85.11 | 86.91/87.62/83.17 | 86.42/81.17 | 82.21/75.05 |
| `Q5_B5k_random_s43` | R2_API | 83.82/84.84/67.77 | 80.87/81.92/61.09 | 81.38/63.97 | 75.62/53.49 |
| `Q5_B5k_random_s44` | R2_API | 84.22/85.19/68.79 | 81.32/82.34/62.02 | 81.72/64.52 | 75.97/54.01 |
| `Q5_B5k_random_s45` | R2_API | 83.83/84.84/67.58 | 80.94/81.98/61.21 | 81.42/64.13 | 75.71/53.83 |
| `Q5_B5k_random_s46` | R2_API | 83.27/84.32/65.41 | 80.62/81.69/59.98 | 81.03/62.13 | 75.52/52.68 |
| `Q5_B5k_size_only` | R2_API | 88.03/88.80/83.62 | 85.99/86.76/80.50 | 85.91/79.83 | 81.44/72.93 |
| `Q5_B5k_sr0` | R2_API | 88.64/89.34/84.81 | 87.19/87.85/83.02 | 86.74/81.32 | 82.92/75.60 |
| `Q5_anon_blind_balanced` | R2_API | 82.34/83.30/71.45 | 78.77/79.73/64.96 | 78.94/66.50 | 73.05/56.71 |
| `Q5_anon_blind_strict` | R2_API | 81.51/82.97/62.67 | 79.37/80.77/58.85 | 79.24/59.37 | 74.21/51.58 |
| `Q5_anon_pseudonym_balanced` | R2_API | 84.87/85.79/75.28 | 82.35/83.23/70.92 | 82.81/72.11 | 78.67/65.19 |
| `Q5_anon_pseudonym_strict` | R2_API | 82.37/83.80/64.45 | 80.39/81.74/60.90 | 80.28/61.71 | 75.44/54.06 |
| `Q5_k2` | R2_API | 88.09/88.83/82.93 | 86.11/86.82/79.53 | 86.84/81.68 | 83.88/77.09 |
| `Q5_k4` | R2_API | 88.44/89.20/82.96 | 86.88/87.58/80.35 | 86.94/80.65 | 83.63/75.02 |
| `Q5_k4_shuffle` | R2_API | 87.42/88.24/79.49 | 85.52/86.30/75.77 | 86.38/78.87 | 83.44/74.64 |
| `Q5_k4_sim_asc` | R2_API | 87.68/88.47/80.27 | 86.15/86.89/77.96 | 86.10/78.19 | 82.60/72.32 |
| `Q5_kw2` | R2_API | 89.43/90.11/86.78 | 87.83/88.47/84.24 | 88.21/84.33 | 85.76/80.64 |
| `Q5_kw5` | R2_API | 89.28/89.95/85.64 | 87.46/88.11/82.21 | 87.97/83.57 | 84.99/79.03 |
| `Q5_med1` | R2_API | 87.80/88.52/81.80 | 85.59/86.29/77.32 | 86.61/79.72 | 84.58/76.77 |
| `Q5_med3` | R2_API | 89.24/89.91/86.11 | 87.82/88.44/84.17 | 88.30/84.33 | 86.56/82.56 |
| `Q5_post_pair_dsu_B10000` | R2_API | 64.73/65.92/47.17 | 57.98/59.14/38.59 | 63.57/47.19 | 57.52/40.46 |
| `Q5_post_pair_dsu_B20000` | R2_API | 64.18/65.36/46.63 | 56.99/58.14/37.50 | 63.22/47.03 | 57.04/40.50 |
| `Q5_post_pair_dsu_B5000` | R2_API | 75.10/76.32/55.43 | 72.10/73.27/49.71 | 74.03/55.02 | 69.46/47.91 |
| `Q5_post_pair_dsu_nocl_B10000` | R2_API | 57.56/58.96/40.03 | 51.23/52.59/32.60 | 55.83/39.54 | 50.02/33.84 |
| `Q5_post_pair_dsu_nocl_B20000` | R2_API | 47.62/48.81/34.86 | 38.91/40.01/26.16 | 46.56/34.75 | 39.72/29.17 |
| `Q5_post_pair_dsu_nocl_B5000` | R2_API | 74.38/75.67/53.51 | 71.74/72.96/48.50 | 73.37/53.59 | 69.01/46.78 |
| `Q5_rubric_balanced_k1` | R2_API | 88.90/89.63/84.90 | 87.16/87.87/81.72 | 87.85/83.39 | 85.69/80.45 |
| `Q5_rubric_strict_k1` | R2_API | 84.67/85.84/71.86 | 82.66/83.79/68.38 | 82.57/68.72 | 77.91/61.26 |
| `Q5_tau0p45` | R2_API | 89.06/89.72/85.68 | 87.59/88.20/83.80 | 88.20/84.19 | 86.23/82.18 |
| `Q5_tau0p55` | R2_API | 88.85/89.57/85.09 | 87.43/88.09/83.28 | 88.14/83.92 | 86.35/82.16 |
| `Q5_wo_merge` | R2_API | 80.85/82.30/55.38 | 78.80/80.19/52.28 | 78.65/52.93 | 73.66/45.93 |
| `R2_bge_m3_cal_fragsed_q5` | R2_API | 90.69/91.24/84.78 | 89.78/90.28/82.42 | 90.30/84.24 | 88.53/79.86 |
| `R2_bge_m3_def_fragsed_q5` | R2_API | 90.12/90.64/84.67 | 89.29/89.75/82.50 | 90.56/86.19 | 89.91/85.12 |
| `R2_s0grid_k10_t0p40_a0p50_q5` | R2_API | 89.00/89.63/84.86 | 87.09/87.70/81.91 | 88.49/84.78 | 86.21/81.76 |
| `R2_s0grid_k10_t0p40_a0p50_step0` | R2_CPU | 76.15/78.11/42.13 | 73.85/75.75/38.61 | 73.74/39.73 | 68.75/33.55 |
| `R2_s0grid_k10_t0p50_a0p50_q5` | R2_API | 89.19/89.88/86.19 | 87.56/88.21/83.57 | 88.23/84.98 | 85.32/80.44 |
| `R2_s0grid_k10_t0p50_a0p50_step0` | R2_CPU | 75.79/77.94/41.63 | 73.62/75.67/38.36 | 73.48/39.33 | 68.57/33.33 |
| `R2_s0grid_k10_t0p60_a0p50_q5` | R2_API | 89.26/90.03/86.52 | 87.51/88.27/83.32 | 88.33/85.28 | 86.08/82.25 |
| `R2_s0grid_k10_t0p60_a0p50_step0` | R2_CPU | 74.54/77.24/40.22 | 72.53/75.08/37.18 | 72.30/38.14 | 67.43/32.37 |
| `R2_s0grid_k15_t0p40_a0p50_q5` | R2_API | 89.06/89.68/84.71 | 87.96/88.53/83.97 | 88.28/83.40 | 86.63/81.94 |
| `R2_s0grid_k15_t0p40_a0p50_step0` | R2_CPU | 81.10/82.35/56.14 | 78.94/80.15/52.91 | 78.85/53.58 | 73.88/46.56 |
| `R2_s0grid_k15_t0p50_a0p00_q5` | R2_API | 88.49/89.23/85.12 | 87.03/87.70/82.99 | 87.77/84.13 | 85.91/81.94 |
| `R2_s0grid_k15_t0p50_a0p00_step0` | R2_CPU | 80.70/82.14/56.63 | 78.60/79.96/53.48 | 78.62/54.20 | 73.71/47.20 |
| `R2_s0grid_k15_t0p50_a1p00_q5` | R2_API | 88.88/89.57/84.52 | 87.05/87.71/81.23 | 88.04/83.25 | 85.76/80.14 |
| `R2_s0grid_k15_t0p50_a1p00_step0` | R2_CPU | 80.52/81.96/54.05 | 78.42/79.80/50.67 | 78.35/51.60 | 73.34/44.49 |
| `R2_s0grid_k15_t0p60_a0p50_q5` | R2_API | 88.62/89.43/85.34 | 87.01/87.78/82.86 | 87.88/84.17 | 85.64/81.48 |
| `R2_s0grid_k15_t0p60_a0p50_step0` | R2_CPU | 78.55/80.62/51.62 | 76.64/78.60/48.66 | 76.67/49.92 | 71.76/43.24 |
| `R2_s0grid_k25_t0p40_a0p50_q5` | R2_API | 87.72/88.34/83.08 | 85.63/86.21/79.04 | 87.03/81.62 | 84.53/77.51 |
| `R2_s0grid_k25_t0p40_a0p50_step0` | R2_CPU | 82.83/83.77/63.86 | 80.77/81.67/60.63 | 80.94/61.34 | 76.23/54.09 |
| `R2_s0grid_k25_t0p50_a0p50_q5` | R2_API | 87.78/88.48/82.48 | 85.85/86.51/79.26 | 87.35/81.89 | 85.41/79.47 |
| `R2_s0grid_k25_t0p50_a0p50_step0` | R2_CPU | 83.16/84.24/64.05 | 81.07/82.10/60.63 | 81.39/61.84 | 76.60/54.28 |
| `R2_s0grid_k25_t0p60_a0p50_q5` | R2_API | 87.94/88.78/83.68 | 86.14/86.93/80.59 | 87.02/82.11 | 84.38/78.27 |
| `R2_s0grid_k25_t0p60_a0p50_step0` | R2_CPU | 81.37/83.07/61.61 | 79.53/81.15/58.65 | 79.32/59.22 | 74.48/52.01 |
| `R2_stress_coarse_kmeans_q5_full` | R2_API | 84.91/85.61/82.48 | 83.19/83.83/80.10 | 84.18/81.22 | 82.21/78.72 |
| `R2_stress_coarse_kmeans_q5_wo_cl` | R2_API | 84.91/85.61/82.48 | 83.19/83.83/80.10 | 84.18/81.22 | 82.21/78.72 |
| `R2_stress_coarse_kmeans_q5_wo_split` | R2_API | 83.50/84.16/81.24 | 81.88/82.48/78.98 | 82.72/79.84 | 80.77/77.27 |
| `R2_stress_coarse_kmeans_q5bal_full` | R2_API | 83.93/84.71/79.34 | 82.35/83.08/77.78 | 82.83/77.53 | 80.17/74.50 |
| `R2_stress_coarse_kmeans_q5bal_wo_cl` | R2_API | 83.93/84.71/79.34 | 82.35/83.08/77.78 | 82.83/77.53 | 80.17/74.50 |
| `R2_stress_coarse_kmeans_q5bal_wo_split` | R2_API | 83.23/83.94/79.40 | 81.70/82.35/77.55 | 82.09/77.33 | 79.53/74.12 |
| `R2_stress_coarse_kmeans_step0` | R2_CPU | 75.39/76.65/47.53 | 72.72/73.99/41.71 | 73.22/45.48 | 67.93/36.72 |
| `R2_stress_noisy_2dse_q5_full` | R2_API | 89.23/89.80/86.72 | 87.86/88.40/84.80 | 88.36/84.50 | 86.43/81.87 |
| `R2_stress_noisy_2dse_q5_wo_cl` | R2_API | 89.24/89.81/86.73 | 87.86/88.40/84.80 | 88.37/84.50 | 86.44/81.87 |
| `R2_stress_noisy_2dse_q5_wo_split` | R2_API | 88.62/89.18/85.78 | 87.31/87.82/84.15 | 87.71/83.72 | 85.46/80.74 |
| `R2_stress_noisy_2dse_q5bal_full` | R2_API | 89.65/90.25/87.60 | 88.42/88.97/86.08 | 88.39/85.17 | 86.14/82.10 |
| `R2_stress_noisy_2dse_q5bal_wo_cl` | R2_API | 89.65/90.25/87.60 | 88.42/88.97/86.08 | 88.39/85.17 | 86.14/82.10 |
| `R2_stress_noisy_2dse_q5bal_wo_split` | R2_API | 89.22/89.77/87.53 | 87.91/88.42/85.90 | 88.04/84.89 | 85.89/81.79 |
| `R2_stress_noisy_2dse_step0` | R2_CPU | 83.05/84.01/62.70 | 81.20/82.13/59.53 | 80.99/59.85 | 76.37/52.65 |
| `R2_bge_m3_cal_cosine_best` | R2_GPU | 90.40/91.10/83.27 | 89.55/90.19/80.73 | 89.79/83.33 | 87.60/79.54 |
| `R2_bge_m3_cal_fragsed_e5` | R2_GPU | 91.93/92.51/86.60 | 91.42/91.93/85.18 | 90.68/85.11 | 88.26/80.32 |
| `R2_bge_m3_cal_step0` | R2_GPU | 84.55/85.67/60.04 | 83.33/84.37/57.13 | 82.51/57.61 | 78.35/50.75 |
| `R2_bge_m3_def_cosine_best` | R2_GPU | 90.24/90.83/83.94 | 89.13/89.67/80.68 | 89.80/83.42 | 87.66/79.22 |
| `R2_bge_m3_def_fragsed_e5` | R2_GPU | 91.10/91.67/85.07 | 90.84/91.33/84.28 | 90.21/83.56 | 88.37/79.31 |
| `R2_bge_m3_def_step0` | R2_GPU | 84.38/85.37/61.45 | 83.32/84.25/58.52 | 82.35/58.59 | 78.30/51.58 |
| `R2_pair_dsu_e5_B10000` | R2_GPU | 68.77/70.00/49.87 | 62.32/63.52/40.94 | 66.54/48.66 | 60.93/42.91 |
| `R2_pair_dsu_e5_B20000` | R2_GPU | 68.63/69.84/49.84 | 62.10/63.27/40.90 | 66.14/48.31 | 59.92/41.79 |
| `R2_pair_dsu_e5_B5000` | R2_GPU | 74.53/75.76/55.55 | 71.60/72.75/50.48 | 72.77/53.62 | 68.68/47.89 |
| `R2_pair_dsu_nocl_e5_B10000` | R2_GPU | 55.99/57.52/37.02 | 49.63/51.08/29.92 | 54.24/36.92 | 49.19/33.09 |
| `R2_pair_dsu_nocl_e5_B20000` | R2_GPU | 50.35/51.69/34.47 | 42.30/43.56/26.30 | 48.35/34.34 | 41.73/29.13 |
| `R2_pair_dsu_nocl_e5_B5000` | R2_GPU | 72.51/73.85/50.99 | 69.23/70.50/45.40 | 70.73/49.49 | 66.49/43.62 |
| `R2_s0grid_k10_t0p40_a0p50_e5` | R2_GPU | 88.05/88.82/82.07 | 86.45/87.20/79.70 | 86.35/79.78 | 83.18/74.77 |
| `R2_s0grid_k10_t0p50_a0p50_e5` | R2_GPU | 87.78/88.63/82.44 | 86.13/86.96/79.78 | 86.19/79.23 | 83.20/74.04 |
| `R2_s0grid_k10_t0p60_a0p50_e5` | R2_GPU | 87.35/88.38/81.64 | 86.06/87.03/80.16 | 85.81/79.77 | 82.38/74.76 |
| `R2_s0grid_k15_t0p40_a0p50_e5` | R2_GPU | 88.17/88.89/82.03 | 86.56/87.26/79.81 | 86.75/80.18 | 83.58/75.21 |
| `R2_s0grid_k15_t0p50_a0p00_e5` | R2_GPU | 87.85/88.67/82.86 | 86.41/87.17/81.01 | 86.26/80.47 | 82.85/74.58 |
| `R2_s0grid_k15_t0p50_a0p50_e5` | R2_GPU | 87.51/88.33/79.97 | 85.99/86.77/77.87 | 86.52/79.76 | 83.73/75.89 |
| `R2_s0grid_k15_t0p50_a0p50_step0` | R2_GPU | 80.76/82.16/55.35 | 78.73/80.07/52.28 | 78.62/53.08 | 73.62/46.04 |
| `R2_s0grid_k15_t0p50_a1p00_e5` | R2_GPU | 87.79/88.59/81.25 | 86.06/86.85/78.33 | 86.45/79.43 | 83.30/74.47 |
| `R2_s0grid_k15_t0p60_a0p50_e5` | R2_GPU | 87.80/88.76/82.96 | 86.32/87.25/80.73 | 86.40/81.31 | 83.06/76.06 |
| `R2_s0grid_k25_t0p40_a0p50_e5` | R2_GPU | 88.00/88.66/82.95 | 86.34/86.96/80.34 | 86.61/80.82 | 83.07/74.75 |
| `R2_s0grid_k25_t0p50_a0p50_e5` | R2_GPU | 87.67/88.42/81.41 | 85.63/86.36/77.49 | 86.64/80.41 | 83.14/74.42 |
| `R2_s0grid_k25_t0p60_a0p50_e5` | R2_GPU | 87.61/88.58/82.54 | 85.91/86.84/79.63 | 86.29/81.20 | 83.14/76.41 |
| `R2_stress_coarse_kmeans_a1_full` | R2_GPU | 82.07/83.04/72.55 | 79.47/80.44/67.69 | 80.08/69.63 | 75.22/61.58 |
| `R2_stress_coarse_kmeans_a1_wo_split` | R2_GPU | 81.46/82.30/72.30 | 79.02/79.85/67.56 | 79.49/69.20 | 74.93/61.47 |
| `R2_stress_coarse_kmeans_e5_full` | R2_GPU | 83.53/84.34/77.35 | 81.70/82.47/74.33 | 82.08/75.26 | 78.65/70.15 |
| `R2_stress_coarse_kmeans_e5_hyst` | R2_GPU | 83.35/84.18/77.16 | 81.52/82.32/74.14 | 81.92/75.10 | 78.50/70.01 |
| `R2_stress_coarse_kmeans_e5_wo_cl` | R2_GPU | 83.75/84.55/77.98 | 81.99/82.75/75.11 | 82.32/76.22 | 78.91/71.05 |
| `R2_stress_coarse_kmeans_e5_wo_split` | R2_GPU | 82.71/83.45/76.94 | 81.17/81.85/74.48 | 81.30/74.83 | 78.22/70.35 |
| `R2_stress_noisy_2dse_a1_full` | R2_GPU | 87.08/87.89/78.44 | 85.24/86.04/75.21 | 85.46/76.34 | 81.43/69.74 |
| `R2_stress_noisy_2dse_a1_wo_split` | R2_GPU | 86.94/87.64/78.11 | 84.96/85.66/74.53 | 85.37/76.03 | 81.35/69.32 |
| `R2_stress_noisy_2dse_e5_full` | R2_GPU | 88.59/89.24/83.55 | 87.10/87.73/80.97 | 87.32/82.07 | 84.01/76.53 |
| `R2_stress_noisy_2dse_e5_hyst` | R2_GPU | 88.57/89.23/83.64 | 87.09/87.72/81.07 | 87.30/82.20 | 84.07/76.86 |
| `R2_stress_noisy_2dse_e5_wo_cl` | R2_GPU | 88.65/89.30/83.70 | 87.21/87.83/81.21 | 87.36/82.17 | 84.08/76.69 |
| `R2_stress_noisy_2dse_e5_wo_split` | R2_GPU | 88.51/89.08/84.24 | 87.06/87.60/81.83 | 87.32/82.89 | 84.11/77.60 |
| `R3_ev_boundary_B10k` | R3_API | 80.02/80.93/66.07 | 76.79/77.65/60.21 | 77.54/64.25 | 73.45/58.88 |
| `R3_ev_boundary_B5k` | R3_API | 83.76/84.63/72.35 | 81.66/82.49/68.30 | 81.66/69.53 | 77.34/62.24 |
| `R3_ev_boundary_unb` | R3_API | 79.33/80.25/65.43 | 75.42/76.29/58.94 | 77.06/63.85 | 72.59/58.26 |
| `R3_ev_med1_B10k` | R3_API | 87.59/88.30/82.17 | 85.42/86.10/78.33 | 86.47/80.41 | 84.08/77.24 |
| `R3_ev_med1_B5k` | R3_API | 87.47/88.23/81.42 | 85.27/86.01/77.41 | 85.77/78.54 | 81.59/71.69 |
| `R3_ev_med1_unb` | R3_API | 87.63/88.33/82.20 | 85.49/86.15/78.35 | 86.61/80.56 | 84.43/77.68 |
| `R3_ev_med2_B10k` | R3_API | 88.96/89.62/85.85 | 87.56/88.16/84.12 | 87.73/83.55 | 85.15/80.42 |
| `R3_ev_med2_B5k` | R3_API | 88.73/89.44/85.62 | 87.33/88.00/84.22 | 86.66/81.69 | 82.70/75.98 |
| `R3_ev_med2_unb` | R3_API | 89.03/89.67/85.90 | 87.69/88.28/84.23 | 88.07/84.00 | 86.10/81.72 |
| `R3_ev_random_B10k` | R3_API | 86.56/87.30/79.87 | 84.40/85.12/76.09 | 84.79/77.38 | 81.11/71.64 |
| `R3_ev_random_B5k` | R3_API | 87.11/87.87/81.11 | 84.88/85.63/77.27 | 85.41/78.55 | 81.06/71.41 |
| `R3_ev_random_unb` | R3_API | 86.55/87.28/79.86 | 84.37/85.07/76.07 | 84.74/77.38 | 81.10/71.67 |
| `R3_Q5_B10k_strict` | R3_API | 88.97/89.65/85.73 | 87.48/88.12/83.88 | 87.64/83.43 | 84.90/80.24 |
| `R3_Q5_B20k_strict` | R3_API | 89.06/89.72/85.85 | 87.64/88.25/84.07 | 88.19/84.21 | 86.39/82.40 |
| `R3_Q5_B5k_strict` | R3_API | 88.26/89.01/84.16 | 86.40/87.13/81.26 | 86.29/80.62 | 82.01/73.99 |

## 3. 统一货币成本与冷缓存实测耗时核算（参考 SiliconFlow `$0.07/$0.28 per 1M`；T4 GPU `$0.35/hr`）

> 说明：不同 Tokenizer 词表不可直接横向比绝对 Token 数；`is_cached_replay=True` 时屏蔽重放墙钟时间以避免误导。

| 模型 (`sys_id`) | Precision | Tokenizer | Prompt+Comp Tokens | API USD | Cold Wall(s) | GPU Hours / USD | Total Est USD | Cached Replay? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Step0_2DSE` | CPU | `none` | 0 | `$0.000` | 7.4 | — / `$0.000` | `$0.000` | False (Local CPU (0 USD API fee)) |
| `Q5_optimal` | API | `qwen3_bpe` | 628,306 | `$0.046` | 529.7 | — / `$0.000` | `$0.046` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_wo_split` | API | `qwen3_bpe` | 341,661 | `$0.025` | 216.2 | — / `$0.000` | `$0.025` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_wo_cannot_link` | API | `qwen3_bpe` | 628,570 | `$0.046` | — | — / `$0.000` | `$0.046` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_wo_merge` | API | `qwen3_bpe` | 255,616 | `$0.019` | — | — / `$0.000` | `$0.019` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_B20k_sr10` | API | `qwen3_bpe` | 414,593 | `$0.030` | — | — / `$0.000` | `$0.030` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_B10k` | API | `qwen3_bpe` | 313,303 | `$0.023` | — | — / `$0.000` | `$0.023` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_B10k_random` | API | `qwen3_bpe` | 313,536 | `$0.023` | 412.6 | — / `$0.000` | `$0.023` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_B10k_cosine` | API | `qwen3_bpe` | 312,406 | `$0.023` | 125.1 | — / `$0.000` | `$0.023` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_B10k_size_only` | API | `qwen3_bpe` | 312,298 | `$0.023` | 64.1 | — / `$0.000` | `$0.023` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_B5k` | API | `qwen3_bpe` | 182,871 | `$0.013` | — | — / `$0.000` | `$0.013` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_B5k_random` | API | `qwen3_bpe` | 183,449 | `$0.013` | 27.8 | — / `$0.000` | `$0.013` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_B5k_cosine` | API | `qwen3_bpe` | 181,547 | `$0.013` | 92.5 | — / `$0.000` | `$0.013` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_B5k_size_only` | API | `qwen3_bpe` | 183,682 | `$0.014` | 59.6 | — / `$0.000` | `$0.014` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q_default` | API | `qwen3_bpe` | 731,895 | `$0.051` | 2544.5 | — / `$0.000` | `$0.051` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_anon_pseudonym` | API | `qwen3_bpe` | 641,255 | `$0.047` | 1356.9 | — / `$0.000` | `$0.047` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_anon_pseudonym_balanced` | API | `qwen3_bpe` | 811,992 | `$0.059` | 1497.8 | — / `$0.000` | `$0.059` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_anon_pseudonym_strict` | API | `qwen3_bpe` | 1,496,679 | `$0.109` | 4189.5 | — / `$0.000` | `$0.109` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_anon_blind` | API | `qwen3_bpe` | 543,605 | `$0.040` | 1145.1 | — / `$0.000` | `$0.040` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_anon_blind_balanced` | API | `qwen3_bpe` | 680,063 | `$0.050` | 1575.3 | — / `$0.000` | `$0.050` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_anon_blind_strict` | API | `qwen3_bpe` | 1,321,725 | `$0.097` | 3027.5 | — / `$0.000` | `$0.097` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_post_pair_B20000` | API | `qwen3_bpe` | 744,174 | `$0.056` | 1914.2 | — / `$0.000` | `$0.056` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_post_pair_B10000` | API | `qwen3_bpe` | 374,746 | `$0.028` | — | — / `$0.000` | `$0.028` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_post_pair_B5000` | API | `qwen3_bpe` | 190,002 | `$0.014` | — | — / `$0.000` | `$0.014` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_post_pair_dsu_B20000` | API | `qwen3_bpe` | 298,886 | `$0.022` | 654.6 | — / `$0.000` | `$0.022` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_post_pair_dsu_B10000` | API | `qwen3_bpe` | 277,174 | `$0.021` | — | — / `$0.000` | `$0.021` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `Q5_post_pair_dsu_B5000` | API | `qwen3_bpe` | 177,917 | `$0.013` | — | — / `$0.000` | `$0.013` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R2_stress_coarse_kmeans_q5_full` | API | `qwen3_bpe` | 440,860 | `$0.033` | 546.8 | — / `$0.000` | `$0.033` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R2_stress_noisy_2dse_q5_full` | API | `qwen3_bpe` | 459,327 | `$0.034` | 817.6 | — / `$0.000` | `$0.034` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R2_bge_m3_cal_fragsed_q5` | API | `qwen3_bpe` | 1,661,024 | `$0.122` | 865.1 | — / `$0.000` | `$0.122` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R2_bge_m3_def_fragsed_q5` | API | `qwen3_bpe` | 3,141,831 | `$0.231` | 2006.0 | — / `$0.000` | `$0.231` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R2_bge_m3_cal_fragsed_e5` | T4_FP16 | `qwen3_bpe` | 2,014,295 | `$0.000` | 143.3 | 0.0398h / `$0.014` | `$0.014` | False (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `R2_bge_m3_def_fragsed_e5` | T4_FP16 | `qwen3_bpe` | 3,961,229 | `$0.000` | 341.5 | 0.0949h / `$0.033` | `$0.033` | False (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `E5_reranker` | T4_FP16 | `qwen3_bpe` | 671,756 | `$0.000` | — | — (cached) | — (cached) | True (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `E3_reranker_med3` | T4_FP16 | `qwen3_bpe` | 832,907 | `$0.000` | 140.8 | 0.0391h / `$0.014` | `$0.014` | False (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `A1_reranker_def` | T4_FP16 | `qwen3_bpe` | 1,018,829 | `$0.000` | 165.4 | 0.0459h / `$0.016` | `$0.016` | False (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `P0_2b_fragsed_e5_spherical_kmeans` | T4_FP16 | `qwen3_bpe` | 2,847,472 | `$0.000` | 474.9 | 0.1319h / `$0.046` | `$0.046` | False (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `P0_2b_fragsed_e5_hdbscan` | T4_FP16 | `qwen3_bpe` | 16,309,549 | `$0.000` | 2642.6 | 0.7340h / `$0.257` | `$0.257` | False (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `P0_4b_post_pair_e5_B20000` | T4_FP16 | `qwen3_bpe` | 744,051 | `$0.000` | 273.1 | 0.0759h / `$0.026` | `$0.026` | False (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `P0_4b_post_pair_e5_B10000` | T4_FP16 | `qwen3_bpe` | 374,120 | `$0.000` | — | — (cached) | — (cached) | True (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `P0_4b_post_pair_e5_B5000` | T4_FP16 | `qwen3_bpe` | 188,281 | `$0.000` | — | — (cached) | — (cached) | True (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `L5_hyst` | T4_FP32 | `mmbert_wp` | 139,598 | `$0.000` | — | — (cached) | — (cached) | True (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `L5_unified` | T4_FP32 | `mmbert_wp` | 139,514 | `$0.000` | — | — (cached) | — (cached) | True (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `L4_wo_split` | T4_FP32 | `mmbert_wp` | 79,831 | `$0.000` | — | — (cached) | — (cached) | True (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `K3_kev_hyst` | T4_NF4 | `qwen3_5_bpe` | 106,422 | `$0.000` | — | — (cached) | — (cached) | True (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `K1_kev_wo_split` | T4_NF4 | `qwen3_5_bpe` | 56,919 | `$0.000` | 499.0 | 0.1386h / `$0.049` | `$0.049` | False (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `C3_clef_hyst` | T4_NF4 | `qwen3_5_bpe` | 246,924 | `$0.000` | — | — (cached) | — (cached) | True (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `C1_clef_wo_split` | T4_NF4 | `qwen3_5_bpe` | 142,666 | `$0.000` | 1090.1 | 0.3028h / `$0.106` | `$0.106` | False (Cloud T4 GPU rental estimate (0.35 USD/hr eq.; local 0 USD API)) |
| `R3_Q5_B5k_strict` | API | `qwen3_bpe` | 158,720 | `$0.012` | 44.4 | — / `$0.000` | `$0.012` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R3_Q5_B10k_strict` | API | `qwen3_bpe` | 288,152 | `$0.021` | 71.9 | — / `$0.000` | `$0.021` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R3_Q5_B20k_strict` | API | `qwen3_bpe` | 386,008 | `$0.028` | 232.7 | — / `$0.000` | `$0.028` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R3_ev_med2_unb` | API | `qwen3_bpe` | 341,661 | `$0.025` | — | — / `$0.000` | `$0.025` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R3_ev_med2_B10k` | API | `qwen3_bpe` | 253,879 | `$0.019` | — | — / `$0.000` | `$0.019` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R3_ev_med2_B5k` | API | `qwen3_bpe` | 154,532 | `$0.011` | — | — / `$0.000` | `$0.011` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R3_ev_med1_unb` | API | `qwen3_bpe` | 260,235 | `$0.019` | 527.7 | — / `$0.000` | `$0.019` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R3_ev_med1_B10k` | API | `qwen3_bpe` | 231,886 | `$0.017` | — | — / `$0.000` | `$0.017` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R3_ev_med1_B5k` | API | `qwen3_bpe` | 148,703 | `$0.011` | — | — / `$0.000` | `$0.011` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R3_ev_boundary_unb` | API | `qwen3_bpe` | 215,512 | `$0.016` | 361.5 | — / `$0.000` | `$0.016` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R3_ev_boundary_B10k` | API | `qwen3_bpe` | 207,428 | `$0.015` | 7.8 | — / `$0.000` | `$0.015` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R3_ev_boundary_B5k` | API | `qwen3_bpe` | 146,078 | `$0.011` | — | — / `$0.000` | `$0.011` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R3_ev_random_unb` | API | `qwen3_bpe` | 265,911 | `$0.020` | 329.2 | — / `$0.000` | `$0.020` | False (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R3_ev_random_B10k` | API | `qwen3_bpe` | 230,842 | `$0.017` | — | — / `$0.000` | `$0.017` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |
| `R3_ev_random_B5k` | API | `qwen3_bpe` | 148,738 | `$0.011` | — | — / `$0.000` | `$0.011` | True (API token-rate calculated (0.07/0.28 USD per 1M in/out)) |

## 4. `dev_objective = 'ami_nmi_ari'` 对齐重核与 Step-0 缓存一致性审计

```json
{
  "dev_objective_audit": {
    "Qwen3_8B_Dev10": {
      "legacy_5metric_top3": [
        [
          "Q2_k1",
          83.709
        ],
        [
          "Q2_k2",
          81.807
        ],
        [
          "Q3_opt_combined_dev",
          81.369
        ]
      ],
      "aligned_3metric_top3": [
        [
          "Q2_k1",
          84.363
        ],
        [
          "Q2_k2",
          81.93
        ],
        [
          "Q2_med1",
          81.747
        ]
      ],
      "winner_unchanged": true,
      "legacy_winner_ho27": {
        "ami": 89.08,
        "nmi": 89.76,
        "ari": 85.86
      },
      "aligned_winner_ho27": {
        "ami": 89.08,
        "nmi": 89.76,
        "ari": 85.86
      }
    },
    "Laya_Stages1_3": {
      "stage1_legacy_winner": "L2_top1_t0p70",
      "stage1_aligned_winner": "L2_top1_t0p60",
      "stage1_legacy_ho27": {
        "ami": 79.37,
        "nmi": 80.83,
        "ari": 59.22
      },
      "stage1_aligned_ho27": {
        "ami": 76.35,
        "nmi": 77.71,
        "ari": 55.81
      },
      "overall_legacy_top3": [
        [
          "L4_opt_B5000",
          71.645
        ],
        [
          "L3_tau0p70",
          71.599
        ],
        [
          "L4_opt_wo_cannot_link",
          71.58
        ]
      ],
      "overall_aligned_top3": [
        [
          "L3_tau0p70",
          70.323
        ],
        [
          "L4_opt_B5000",
          70.293
        ],
        [
          "L4_opt_wo_split",
          70.237
        ]
      ],
      "overall_legacy_ho27": {
        "ami": 83.13,
        "nmi": 84.34,
        "ari": 64.48
      },
      "overall_aligned_ho27": {
        "ami": 82.2,
        "nmi": 83.62,
        "ari": 63.85
      },
      "stage1_winner_unchanged": false
    },
    "Qwen3_Reranker_Dev10": {
      "stage1_legacy_winner": [
        "E2_nokw_thr_0p05",
        82.542
      ],
      "stage1_aligned_winner": [
        "E2_nokw_thr_0p01",
        82.597
      ],
      "stage1_legacy_ho27": {
        "ami": 87.51,
        "nmi": 88.33,
        "ari": 79.97
      },
      "stage1_aligned_ho27": {
        "ami": 87.67,
        "nmi": 88.4,
        "ari": 82.26
      },
      "overall_legacy_top5": [
        [
          "E2_nokw_thr_0p05",
          82.542,
          83.86,
          84.5,
          79.19
        ],
        [
          "E5_optimal_combined",
          82.542,
          83.86,
          84.5,
          79.19
        ],
        [
          "E3_nokw_t0p05_ms4",
          82.534,
          83.85,
          84.5,
          79.24
        ],
        [
          "E4_opt_wo_cannot_link",
          82.532,
          83.75,
          84.4,
          79.27
        ],
        [
          "E3_nokw_t0p05_tau0p40",
          82.468,
          83.88,
          84.49,
          79.1
        ]
      ],
      "overall_aligned_top5": [
        [
          "E2_nokw_thr_0p01",
          82.597,
          83.9,
          84.51,
          79.38
        ],
        [
          "E3_nokw_t0p05_ms4",
          82.53,
          83.85,
          84.5,
          79.24
        ],
        [
          "E2_nokw_thr_0p05",
          82.517,
          83.86,
          84.5,
          79.19
        ],
        [
          "E5_optimal_combined",
          82.517,
          83.86,
          84.5,
          79.19
        ],
        [
          "E3_nokw_t0p05_tau0p40",
          82.49,
          83.88,
          84.49,
          79.1
        ]
      ],
      "note": "Reconstructed Dev-10 NMI cleanly via 5*dev10_score - (ari+ami+micro_b3+macro_b3); zero M_06+ peeking."
    },
    "R2_Anon_Dev10": {
      "pseudonym": {
        "winner_unchanged": true,
        "winner_5metric": "balanced_subevent",
        "winner_3metric": "balanced_subevent",
        "winner_ho27": {
          "ami": 84.87,
          "nmi": 85.79,
          "ari": 75.28
        }
      },
      "blind": {
        "winner_unchanged": true,
        "winner_5metric": "strict",
        "winner_3metric": "strict",
        "winner_ho27": {
          "ami": 81.51,
          "nmi": 82.97,
          "ari": 62.67
        }
      }
    }
  },
  "step0_parity_audit": {
    "n_blocks_compared": 37,
    "n_exact_match": 35,
    "n_ho_diffs": 0,
    "diffs": [
      {
        "dataset": "Event2012",
        "block": "M_05",
        "colab_k0": 61,
        "local_k0": 62,
        "colab_ami": 87.61,
        "local_ami": 86.52,
        "colab_ari": 71.29,
        "local_ari": 65.82
      },
      {
        "dataset": "Event2018",
        "block": "M_01",
        "colab_k0": 45,
        "local_k0": 46,
        "colab_ami": 61.8,
        "local_ami": 61.72,
        "colab_ari": 24.95,
        "local_ari": 24.92
      }
    ],
    "canonical_hash_check": true
  }
}
```

## 5. 困难混杂区块误差分解（`Event2012 M_01/M_07/M_21` & `Event2018 M_09/M_13/M_16`）

| Dataset | Block | $K^*$ | 模型 | $K_f$ | AMI | ARI | Net FS Red. | Net FM Red. | Calls | Shown % |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Event2012 | `M_01` | 41 | `Step0_2DSE` | 182 | 37.89 | 2.64 | +0 | +0 | 0 | 0.00% |
| Event2012 | `M_01` | 41 | `IB_cosine_best` | 153 | 52.35 | 20.47 | +5,886,420 | -16,617 | 27 | 1.57% |
| Event2012 | `M_01` | 41 | `Q_default` | 206 | 42.68 | 5.71 | +1,079,337 | -2,966 | 141 | 2.73% |
| Event2012 | `M_01` | 41 | `Q5_optimal` | 151 | 83.15 | 80.78 | +20,753,064 | -213,739 | 114 | 2.83% |
| Event2012 | `M_01` | 41 | `E5_reranker` | 167 | 69.52 | 55.46 | +15,175,855 | -22,874 | 84 | 2.74% |
| Event2012 | `M_01` | 41 | `L5_hyst` | 181 | 41.91 | 5.92 | +1,151,909 | -3,580 | 61 | 0.95% |
| Event2012 | `M_01` | 41 | `K3_kev_hyst` | 177 | 46.69 | 12.21 | +3,266,978 | -5,174 | 54 | 0.97% |
| Event2012 | `M_01` | 41 | `C3_clef_hyst` | 178 | 45.57 | 10.38 | +2,663,281 | -4,436 | 54 | 0.96% |
| Event2012 | `M_01` | 41 | `IB_oracle_upper` | 142 | 83.47 | 79.67 | +20,366,137 | -61,776 | 75 | 2.71% |
| Event2012 | `M_07` | 57 | `Step0_2DSE` | 106 | 68.51 | 18.32 | +0 | +0 | 0 | 0.00% |
| Event2012 | `M_07` | 57 | `IB_cosine_best` | 96 | 74.15 | 33.78 | +566,714 | -9,576 | 23 | 1.48% |
| Event2012 | `M_07` | 57 | `Q_default` | 129 | 72.28 | 27.17 | +314,074 | +1,259 | 84 | 3.39% |
| Event2012 | `M_07` | 57 | `Q5_optimal` | 92 | 92.15 | 92.70 | +3,314,924 | -27,846 | 79 | 3.41% |
| Event2012 | `M_07` | 57 | `E5_reranker` | 99 | 87.07 | 74.70 | +2,348,759 | -14,203 | 58 | 3.39% |
| Event2012 | `M_07` | 57 | `L5_hyst` | 106 | 71.60 | 27.29 | +320,390 | -2,338 | 28 | 1.04% |
| Event2012 | `M_07` | 57 | `K3_kev_hyst` | 111 | 70.85 | 24.30 | +210,714 | +741 | 28 | 1.02% |
| Event2012 | `M_07` | 57 | `C3_clef_hyst` | 107 | 72.10 | 28.62 | +369,432 | -2,168 | 28 | 1.04% |
| Event2012 | `M_07` | 57 | `IB_oracle_upper` | 88 | 94.38 | 95.47 | +3,470,983 | -25,317 | 57 | 3.41% |
| Event2012 | `M_21` | 33 | `Step0_2DSE` | 86 | 74.87 | 34.61 | +0 | +0 | 0 | 0.00% |
| Event2012 | `M_21` | 33 | `IB_cosine_best` | 80 | 77.72 | 46.19 | +63,191 | -14,807 | 19 | 2.90% |
| Event2012 | `M_21` | 33 | `Q_default` | 98 | 77.62 | 44.36 | +47,661 | -2,161 | 48 | 5.02% |
| Event2012 | `M_21` | 33 | `Q5_optimal` | 76 | 82.28 | 70.78 | +274,186 | -111,565 | 54 | 5.27% |
| Event2012 | `M_21` | 33 | `E5_reranker` | 85 | 80.06 | 49.36 | +73,900 | -3,371 | 42 | 5.06% |
| Event2012 | `M_21` | 33 | `L5_hyst` | 91 | 74.66 | 34.52 | -555 | +349 | 17 | 1.29% |
| Event2012 | `M_21` | 33 | `K3_kev_hyst` | 84 | 78.14 | 45.93 | +55,760 | -2,528 | 17 | 1.33% |
| Event2012 | `M_21` | 33 | `C3_clef_hyst` | 89 | 75.76 | 36.66 | +9,389 | +213 | 17 | 1.29% |
| Event2012 | `M_21` | 33 | `IB_oracle_upper` | 70 | 89.74 | 91.01 | +356,678 | -14,676 | 41 | 5.27% |
| Event2018 | `M_09` | 31 | `Step0_2DSE` | 40 | 71.27 | 43.32 | +0 | +0 | 0 | 0.00% |
| Event2018 | `M_09` | 31 | `IB_cosine_best` | 29 | 79.05 | 73.90 | +541,640 | -210,148 | 18 | 2.02% |
| Event2018 | `M_09` | 31 | `Q_default` | 55 | 76.24 | 64.75 | +288,791 | -43,435 | 57 | 3.08% |
| Event2018 | `M_09` | 31 | `Q5_optimal` | 34 | 70.25 | 41.34 | +746,813 | -1,696,203 | 62 | 3.27% |
| Event2018 | `M_09` | 31 | `E5_reranker` | 41 | 72.51 | 47.90 | +504,161 | -907,710 | 45 | 3.19% |
| Event2018 | `M_09` | 31 | `L5_hyst` | 45 | 71.21 | 43.61 | +7,322 | -8,749 | 30 | 1.12% |
| Event2018 | `M_09` | 31 | `K3_kev_hyst` | 42 | 79.07 | 72.96 | +433,297 | -78,791 | 24 | 1.09% |
| Event2018 | `M_09` | 31 | `C3_clef_hyst` | 49 | 71.75 | 43.47 | +1,012 | +1,399 | 32 | 1.14% |
| Event2018 | `M_09` | 31 | `IB_oracle_upper` | 38 | 82.83 | 81.85 | +629,020 | -142,627 | 40 | 3.16% |
| Event2018 | `M_13` | 28 | `Step0_2DSE` | 51 | 68.02 | 46.49 | +0 | +0 | 0 | 0.00% |
| Event2018 | `M_13` | 28 | `IB_cosine_best` | 29 | 59.96 | 22.14 | +933,783 | -4,585,336 | 18 | 1.90% |
| Event2018 | `M_13` | 28 | `Q_default` | 63 | 73.15 | 66.37 | +402,389 | -95,852 | 92 | 2.87% |
| Event2018 | `M_13` | 28 | `Q5_optimal` | 32 | 78.90 | 76.35 | +731,122 | -257,959 | 125 | 3.07% |
| Event2018 | `M_13` | 28 | `E5_reranker` | 48 | 74.53 | 67.46 | +565,246 | -323,736 | 68 | 2.78% |
| Event2018 | `M_13` | 28 | `L5_hyst` | 50 | 68.91 | 48.44 | +45,508 | -33,193 | 50 | 0.86% |
| Event2018 | `M_13` | 28 | `K3_kev_hyst` | 50 | 72.24 | 67.82 | +396,243 | -38,445 | 52 | 0.82% |
| Event2018 | `M_13` | 28 | `C3_clef_hyst` | 52 | 72.28 | 68.17 | +400,062 | -33,361 | 53 | 0.82% |
| Event2018 | `M_13` | 28 | `IB_oracle_upper` | 34 | 79.65 | 77.67 | +762,356 | -256,030 | 65 | 3.05% |
| Event2018 | `M_16` | 14 | `Step0_2DSE` | 26 | 67.77 | 27.39 | +0 | +0 | 0 | 0.00% |
| Event2018 | `M_16` | 14 | `IB_cosine_best` | 22 | 85.96 | 89.69 | +141,683 | -3,406 | 9 | 3.79% |
| Event2018 | `M_16` | 14 | `Q_default` | 33 | 70.75 | 34.08 | +12,763 | +51 | 29 | 6.14% |
| Event2018 | `M_16` | 14 | `Q5_optimal` | 19 | 88.40 | 92.59 | +149,869 | -3,882 | 36 | 6.23% |
| Event2018 | `M_16` | 14 | `E5_reranker` | 22 | 77.82 | 54.40 | +58,769 | -5,742 | 23 | 5.96% |
| Event2018 | `M_16` | 14 | `L5_hyst` | 27 | 67.51 | 27.16 | -417 | +3 | 11 | 1.45% |
| Event2018 | `M_16` | 14 | `K3_kev_hyst` | 31 | 67.31 | 27.03 | -749 | +139 | 11 | 1.45% |
| Event2018 | `M_16` | 14 | `C3_clef_hyst` | 31 | 67.31 | 27.03 | -749 | +139 | 11 | 1.45% |
| Event2018 | `M_16` | 14 | `IB_oracle_upper` | 20 | 89.83 | 93.03 | +152,376 | -5,261 | 25 | 6.05% |

## 6. Qwen3-8B API P0 / P1 补充验证结果（重复稳定性 / 匿名化 / 法语提示 / 帖子对基线）

### 6.1 三次独立重复稳定性（`HO-27 M_06+`, `Q5` vs `rep2` vs `rep3`）

| Metric | 3-Run Mean | Std |
| :--- | :---: | :---: |
| `en_ho_ami` | 92.20 | 0.006 |
| `en_ho_ari` | 89.61 | 0.000 |
| `fr_ho_ami` | 84.55 | 0.000 |
| `fr_ho_ari` | 80.41 | 0.006 |
| `p27_ami` | 89.08 | 0.000 |
| `p27_nmi` | 89.76 | 0.000 |
| `p27_ari` | 85.86 | 0.000 |

### 6.2 抗记忆匿名化验证（`Q5_anon_pseudonym` / `Q5_anon_blind`）

| Run (`exp_id`) | Dataset | Full AMI / ARI | HO AMI | Entity Mask % | Hashtag Mask % | Year Mask % | URL Mask % | Queries |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q5_anon_pseudonym` | Event2012 | 88.81 / 81.56 | 89.68 | 100.00% | 100.00% | 100.00% | 100.00% | 958 |
| `Q5_anon_pseudonym` | Event2018 | 68.20 / 50.02 | 72.49 | 100.00% | 100.00% | 100.00% | 100.00% | 829 |
| `Q5_anon_blind` | Event2012 | 87.46 / 78.03 | 88.17 | 100.00% | 100.00% | 100.00% | 100.00% | 963 |
| `Q5_anon_blind` | Event2018 | 60.47 / 40.05 | 65.09 | 100.00% | 100.00% | 100.00% | 100.00% | 772 |

### 6.3 法语提示消融（`Q5_fr_prompt` vs English `Q5` on `Event2018`）

- **Full-16**: AMI=83.68, NMI=84.23, ARI=79.70 | **HO-11**: AMI=84.75, ARI=80.48 (`calls=1094`, `tokens=451,458`)

| Scope / Metric | FR Prompt | EN Prompt | Diff (FR-EN) | 95% CI | Wilcoxon `p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Event2018_Full16_ami` | 83.68 | 83.42 | +0.26 | `[-0.42, +0.89]` | 0.3225 |
| `Event2018_Full16_nmi` | 84.23 | 83.96 | +0.27 | `[-0.40, +0.90]` | 0.2979 |
| `Event2018_Full16_ari` | 79.70 | 78.84 | +0.86 | `[-0.73, +2.95]` | 0.2744 |
| `Event2018_HO11_ami` | 84.75 | 84.55 | +0.20 | `[-0.33, +0.72]` | 0.4131 |
| `Event2018_HO11_nmi` | 85.33 | 85.11 | +0.22 | `[-0.29, +0.75]` | 0.3652 |
| `Event2018_HO11_ari` | 80.48 | 80.40 | +0.08 | `[-0.63, +0.74]` | 0.5771 |

### 6.4 `Q5` 主模型核心部件/随机调度消融与 `Event2018` 匿名化提示词诊断

| Run (`sys_id`) | `Event2012` Full | `Event2018` Full | `P27 HO` Macro (AMI/NMI/ARI) | `P27 HO` Micro-Weighted | `P37 Full` Macro | Calls (`Sp/Mg`) | Tokens | Net FS / FM Red. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q5_optimal` | 91.96/92.69/88.60 | 83.42/83.96/78.84 | 89.08/89.76/85.86 | 87.72/88.34/84.12 | 88.27/88.91/84.38 | 2,041 (277/508) | 628,306 | +35,793,460 / -4,996,935 |
| `Q5_wo_split` | 91.86/92.55/88.27 | 83.10/83.60/78.39 | 89.03/89.67/85.90 | 87.69/88.28/84.23 | 88.07/88.68/84.00 | 1,064 (0/474) | 341,661 | +34,116,863 / -5,077,615 |
| `Q5_wo_cannot_link` | 91.97/92.69/88.60 | 83.42/83.96/78.84 | 89.08/89.76/85.86 | 87.72/88.34/84.12 | 88.27/88.91/84.38 | 2,041 (278/508) | 628,570 | +35,793,460 / -4,996,906 |
| `Q5_B10k` | 91.38/92.11/87.60 | 82.72/83.30/77.95 | 88.96/89.65/85.71 | 87.47/88.11/83.84 | 87.63/88.30/83.43 | 1,026 (138/396) | 313,303 | +30,813,581 / -4,686,945 |
| `Q5_B10k_random` | 88.96/89.80/81.61 | 76.35/77.18/57.57 | 86.43/87.24/76.66 | 83.63/84.47/70.48 | 83.51/84.34/71.21 | 1,028 (82/320) | 313,536 | +4,605,827 / -946,633 |
| `Q5_B5k` | 89.79/90.60/83.59 | 82.00/82.65/77.98 | 88.57/89.30/85.11 | 86.91/87.62/83.17 | 86.42/87.16/81.17 | 609 (80/289) | 182,871 | +15,634,609 / -2,081,807 |
| `Q5_B5k_random` | 86.87/87.91/73.87 | 74.39/75.35/50.97 | 83.97/84.98/67.67 | 81.22/82.26/61.71 | 81.47/82.48/63.97 | 610 (51/212) | 183,449 | +1,826,735 / -475,600 |

| Run (`exp_id`) | Rubric / Mode | `Event2018` Full-16 | `Event2018` HO-11 | HO-11 Micro AMI/ARI | Split (`acc/cal`) | Merge (`ops/cal`) | Net FS / FM Red. | Mask % | Tokens (`err`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Step0_2DSE` | none (B=0) | 73.17/74.23/46.90 | 76.08/77.16/51.82 | 75.65/52.03 | 0/0 | 0/0 | +0 / +0 | — | 0 (`0`) |
| `Q5_anon_pseudonym_strict` | strict (pseudonym) | 75.12/76.22/54.79 | 78.02/79.14/60.04 | 77.59/60.18 | 305/322 | 50/2166 | +1,530,775 / -154,327 | 100.00% | 948,405 (`1`) |
| `Q5_anon_pseudonym_balanced` | balanced_subevent (pseudonym) | 76.19/76.95/65.06 | 79.04/79.80/68.38 | 77.62/66.83 | 179/322 | 268/752 | +7,825,527 / -6,295,151 | 100.00% | 441,096 (`0`) |
| `Q5_anon_pseudonym` | inclusive_story (pseudonym) | 68.20/69.01/50.02 | 72.49/73.34/53.63 | 70.22/49.18 | 97/322 | 329/507 | +9,674,035 / -21,308,802 | 100.00% | 319,011 (`1`) |
| `Q5_anon_blind` | inclusive_story (blind) | 60.47/61.38/40.05 | 65.09/66.05/43.56 | 61.18/38.55 | 82/322 | 356/450 | +9,728,890 / -28,835,353 | 100.00% | 262,414 (`0`) |
| `Q5_optimal` | inclusive_story (unmasked) | 83.42/83.96/78.84 | 84.55/85.11/80.40 | 83.71/78.86 | 110/322 | 250/713 | +9,428,070 / -4,288,442 | — | 355,502 (`0`) |

| Scope | `Event2018` 对比 (`A vs B`) | Metric | Mean A | Mean B | Diff | 95% CI | Wilcoxon `p` | 胜出块 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Event2018_HO11` | `Q5_anon_pseudonym_balanced vs Q5_anon_pseudonym` | AMI | 79.04 | 72.49 | +6.55 | `[+2.34, +10.82]` | 0.0244 | 9/11 |
| `Event2018_HO11` | `Q5_anon_pseudonym_balanced vs Q5_anon_pseudonym` | NMI | 79.80 | 73.34 | +6.47 | `[+2.37, +10.62]` | 0.0186 | 9/11 |
| `Event2018_HO11` | `Q5_anon_pseudonym_balanced vs Q5_anon_pseudonym` | ARI | 68.38 | 53.63 | +14.75 | `[+0.96, +27.03]` | 0.0674 | 9/11 |
| `Event2018_Full16` | `Q5_anon_pseudonym_balanced vs Q5_anon_pseudonym` | AMI | 76.19 | 68.20 | +7.99 | `[+3.86, +12.54]` | 0.0021 | 14/16 |
| `Event2018_Full16` | `Q5_anon_pseudonym_balanced vs Q5_anon_pseudonym` | NMI | 76.95 | 69.01 | +7.94 | `[+3.86, +12.43]` | 0.0017 | 14/16 |
| `Event2018_Full16` | `Q5_anon_pseudonym_balanced vs Q5_anon_pseudonym` | ARI | 65.06 | 50.02 | +15.04 | `[+4.75, +25.37]` | 0.0110 | 14/16 |
| `Event2018_HO11` | `Q5_anon_pseudonym_balanced vs Step0_2DSE` | AMI | 79.04 | 76.08 | +2.96 | `[-0.65, +6.27]` | 0.1016 | 9/11 |
| `Event2018_HO11` | `Q5_anon_pseudonym_balanced vs Step0_2DSE` | NMI | 79.80 | 77.16 | +2.64 | `[-0.84, +5.83]` | 0.1016 | 9/11 |
| `Event2018_HO11` | `Q5_anon_pseudonym_balanced vs Step0_2DSE` | ARI | 68.38 | 51.82 | +16.56 | `[+8.29, +24.91]` | 0.0029 | 10/11 |
| `Event2018_Full16` | `Q5_anon_pseudonym_balanced vs Step0_2DSE` | AMI | 76.19 | 73.17 | +3.02 | `[-0.55, +6.59]` | 0.0833 | 13/16 |
| `Event2018_Full16` | `Q5_anon_pseudonym_balanced vs Step0_2DSE` | NMI | 76.95 | 74.23 | +2.71 | `[-0.76, +6.16]` | 0.0833 | 13/16 |
| `Event2018_Full16` | `Q5_anon_pseudonym_balanced vs Step0_2DSE` | ARI | 65.06 | 46.90 | +18.15 | `[+10.29, +26.71]` | 3.05e-04 | 14/16 |
| `Event2018_HO11` | `Q5_anon_pseudonym_strict vs Q5_anon_pseudonym` | AMI | 78.02 | 72.49 | +5.53 | `[-0.70, +10.48]` | 0.0830 | 9/11 |
| `Event2018_HO11` | `Q5_anon_pseudonym_strict vs Q5_anon_pseudonym` | NMI | 79.14 | 73.34 | +5.80 | `[-0.16, +10.60]` | 0.0830 | 9/11 |
| `Event2018_HO11` | `Q5_anon_pseudonym_strict vs Q5_anon_pseudonym` | ARI | 60.04 | 53.63 | +6.41 | `[-11.03, +19.69]` | 0.1475 | 8/11 |
| `Event2018_Full16` | `Q5_anon_pseudonym_strict vs Q5_anon_pseudonym` | AMI | 75.12 | 68.20 | +6.92 | `[+1.64, +11.84]` | 0.0131 | 13/16 |
| `Event2018_Full16` | `Q5_anon_pseudonym_strict vs Q5_anon_pseudonym` | NMI | 76.22 | 69.01 | +7.22 | `[+2.06, +12.07]` | 0.0110 | 13/16 |
| `Event2018_Full16` | `Q5_anon_pseudonym_strict vs Q5_anon_pseudonym` | ARI | 54.79 | 50.02 | +4.77 | `[-7.65, +15.11]` | 0.1928 | 11/16 |
| `Event2018_HO11` | `Q5_anon_pseudonym_strict vs Step0_2DSE` | AMI | 78.02 | 76.08 | +1.94 | `[+0.94, +3.05]` | 0.0068 | 10/11 |
| `Event2018_HO11` | `Q5_anon_pseudonym_strict vs Step0_2DSE` | NMI | 79.14 | 77.16 | +1.98 | `[+1.06, +2.98]` | 0.0020 | 10/11 |
| `Event2018_HO11` | `Q5_anon_pseudonym_strict vs Step0_2DSE` | ARI | 60.04 | 51.82 | +8.22 | `[+4.12, +12.71]` | 0.0049 | 10/11 |
| `Event2018_Full16` | `Q5_anon_pseudonym_strict vs Step0_2DSE` | AMI | 75.12 | 73.17 | +1.95 | `[+1.09, +2.89]` | 3.05e-04 | 15/16 |
| `Event2018_Full16` | `Q5_anon_pseudonym_strict vs Step0_2DSE` | NMI | 76.22 | 74.23 | +1.99 | `[+1.20, +2.87]` | 6.10e-05 | 15/16 |
| `Event2018_Full16` | `Q5_anon_pseudonym_strict vs Step0_2DSE` | ARI | 54.79 | 46.90 | +7.89 | `[+4.60, +11.35]` | 1.53e-04 | 15/16 |
| `Event2018_HO11` | `Q5_anon_pseudonym_balanced vs Q5_anon_pseudonym_strict` | AMI | 79.04 | 78.02 | +1.02 | `[-2.23, +4.28]` | 0.5771 | 6/11 |
| `Event2018_HO11` | `Q5_anon_pseudonym_balanced vs Q5_anon_pseudonym_strict` | NMI | 79.80 | 79.14 | +0.66 | `[-2.49, +3.77]` | 0.5771 | 6/11 |
| `Event2018_HO11` | `Q5_anon_pseudonym_balanced vs Q5_anon_pseudonym_strict` | ARI | 68.38 | 60.04 | +8.34 | `[+1.44, +15.58]` | 0.0830 | 9/11 |
| `Event2018_Full16` | `Q5_anon_pseudonym_balanced vs Q5_anon_pseudonym_strict` | AMI | 76.19 | 75.12 | +1.07 | `[-2.13, +4.20]` | 0.3755 | 10/16 |
| `Event2018_Full16` | `Q5_anon_pseudonym_balanced vs Q5_anon_pseudonym_strict` | NMI | 76.95 | 76.22 | +0.72 | `[-2.38, +3.76]` | 0.4637 | 9/16 |
| `Event2018_Full16` | `Q5_anon_pseudonym_balanced vs Q5_anon_pseudonym_strict` | ARI | 65.06 | 54.79 | +10.27 | `[+3.69, +17.46]` | 0.0290 | 12/16 |


## 7. Colab GPU P0 / P1 实验审计结果（可插拔 Step-0 / 帖对 Reranker / 强多语言嵌入）

### 7.1 可插拔 Step-0 + `FRAG-SED x Qwen3-Reranker-0.6B (E5)`（`P0-2b`, Full-37）

| Step-0 Base | Stage (`sys_id`) | `Event2012` Full | `Event2018` Full | `P27 HO` Macro (AMI/NMI/ARI) | `P27 HO` Micro-Weighted | `P37 Full` Macro | Calls / Tokens | Wall(s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2d_se` | `P0_2b_step0_2d_se` | 82.77/84.32/57.78 | 73.17/74.23/46.90 | 80.76/82.16/55.35 | 78.73/80.07/52.28 | 78.62/79.96/53.08 | 0 / 0 | 4.8 |
| `2d_se` | `P0_2b_fragsed_e5_2d_se` | 90.41/91.24/83.79 | 81.42/82.11/74.48 | 87.51/88.33/79.97 | 85.99/86.77/77.87 | 86.52/87.29/79.76 | 1,437 / 671,756 | 17.6 |
| `spherical_kmeans` | `P0_2b_step0_spherical_kmeans` | 65.53/70.97/22.58 | 52.27/57.13/9.21 | 61.94/67.32/17.22 | 59.28/64.52/13.92 | 59.80/64.99/16.80 | 0 / 0 | 4.3 |
| `spherical_kmeans` | `P0_2b_fragsed_e5_spherical_kmeans` | 88.86/89.83/82.59 | 75.66/76.87/66.45 | 85.24/86.33/79.34 | 83.27/84.36/77.58 | 83.15/84.23/75.61 | 5,521 / 2,847,472 | 474.9 |
| `hdbscan` | `P0_2b_step0_hdbscan` | 54.76/68.08/47.84 | 26.68/49.42/18.16 | 45.23/63.28/37.33 | 37.90/58.86/28.37 | 42.61/60.01/35.01 | 0 / 0 | 8.8 |
| `hdbscan` | `P0_2b_fragsed_e5_hdbscan` | 83.86/85.98/77.57 | 63.78/68.79/57.16 | 79.48/82.72/74.34 | 76.46/80.12/69.79 | 75.17/78.55/68.74 | 16,563 / 16,309,549 | 2642.6 |

### 7.2 匹配预算帖对基线 vs. 碎片级验证（`Qwen3-Reranker-0.6B E5`, `P0-4b`）

| Run (`exp_id`) | Type | `Event2012` Full | `Event2018` Full | `P27 HO` Macro (AMI/NMI/ARI) | `P37 Full` Macro (AMI/ARI) | Calls (`ML/CL`) | Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E5_optimal_combined` | Fragment-Level | 90.41/—/83.79 | 81.42/—/74.48 | 87.51/88.33/79.97 | 86.52/79.76 | 1,437 | 671,756 |
| `E4_opt_B20000` | Fragment-Level | 90.31/—/83.51 | 81.23/—/74.27 | 87.47/88.28/79.88 | 86.38/79.51 | 1,021 | 501,387 |
| `E4_opt_B10000` | Fragment-Level | 90.02/—/82.62 | 80.61/—/72.57 | 87.36/88.16/79.43 | 85.95/78.27 | 593 | 314,695 |
| `E4_opt_B5000` | Fragment-Level | 89.32/—/81.12 | 80.38/—/73.06 | 87.22/88.04/79.47 | 85.45/77.63 | 345 | 190,627 |
| `P0_4b_post_pair_e5_B20000` | Post-Pair Active | 81.70/83.41/54.33 | 71.83/73.00/42.89 | 79.50/81.04/51.28 | 77.44/49.38 | 3,533 (3513/20) | 744,051 |
| `P0_4b_post_pair_e5_B10000` | Post-Pair Active | 82.15/83.79/55.77 | 72.61/73.71/45.00 | 80.11/81.58/53.35 | 78.02/51.11 | 1,774 (1769/5) | 374,120 |
| `P0_4b_post_pair_e5_B5000` | Post-Pair Active | 82.43/84.03/56.85 | 72.84/73.94/45.60 | 80.37/81.81/54.37 | 78.29/51.99 | 893 (891/2) | 188,281 |

### 7.3 强多语言句向量消融（`Event2018`, `P1-2`）

- **`bge_m3` Cosine Distribution (`Event2018 M_06`)**: `rand_pair_cos` p10/p50/p95 = `0.3563/0.4411/0.6496`; `knn15_cos` p10/p50/p95 = `0.6527/0.7452/0.9313`.
- **`me5_large` Cosine Distribution (`Event2018 M_06`)**: `rand_pair_cos` p10/p50/p95 = `0.791/0.8232/0.8858`; `knn15_cos` p10/p50/p95 = `0.8864/0.9156/0.9693`.

| Run (`exp_id`) | Encoder | $\tau_{\text{knn}}$ | Dev-5 AMI/ARI | `Event2018` Full-16 | `Event2018` HO-11 | HO-11 Micro AMI/ARI | Calls / Tokens | Wall(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P1_2_bge_m3_def_step0` | `bge_m3` | 0.50 | 74.92/42.77 | 81.61/82.24/55.49 | 84.65/85.27/61.28 | 84.47/61.10 | 0 / 0 | 1.8 |
| `P1_2_bge_m3_def_cosine_best` | `bge_m3` | 0.50 | 89.96/83.36 | 89.93/90.22/80.74 | 89.92/90.24/79.55 | 88.87/77.00 | 724 / 0 | 66.6 |
| `P1_2_bge_m3_def_fragsed_e5` | `bge_m3` | 0.50 | 87.63/79.70 | 91.53/91.80/87.68 | 93.30/93.56/91.31 | 93.11/90.96 | 1,757 / 1,761,796 | 253.9 |
| `P1_2_bge_m3_cal_step0` | `bge_m3` | 0.60 | 75.06/43.15 | 81.30/82.05/54.36 | 84.13/84.87/59.46 | 83.99/59.34 | 0 / 0 | 1.8 |
| `P1_2_bge_m3_cal_cosine_best` | `bge_m3` | 0.60 | 89.51/86.28 | 90.40/90.75/83.26 | 90.81/91.18/81.90 | 90.61/81.45 | 750 / 0 | 78.9 |
| `P1_2_bge_m3_cal_fragsed_e5` | `bge_m3` | 0.60 | 87.41/81.42 | 91.71/92.01/87.99 | 93.67/93.93/90.98 | 93.24/90.22 | 1,207 / 1,097,141 | 148.9 |
| `P1_2_me5_large_def_step0` | `me5_large` | 0.50 | 75.81/47.60 | 81.89/82.47/59.05 | 84.66/85.22/64.25 | 84.84/64.54 | 0 / 0 | 1.8 |
| `P1_2_me5_large_def_cosine_best` | `me5_large` | 0.50 | 0.84/0.12 | 2.79/3.30/0.50 | 3.67/4.22/0.67 | 4.48/0.83 | 235 / 0 | 118.7 |
| `P1_2_me5_large_def_fragsed_e5` | `me5_large` | 0.50 | 86.44/79.80 | 89.06/89.38/83.88 | 90.25/90.60/85.74 | 90.18/85.02 | 1,454 / 1,532,662 | 216.2 |
| `P1_2_me5_large_cal_step0` | `me5_large` | 0.50 | 75.81/47.60 | 81.89/82.47/59.05 | 84.66/85.22/64.25 | 84.84/64.54 | 0 / 0 | 2.4 |
| `P1_2_me5_large_cal_cosine_best` | `me5_large` | 0.50 | 0.84/0.12 | 2.79/3.30/0.50 | 3.67/4.22/0.67 | 4.48/0.83 | 235 / 0 | 114.5 |
| `P1_2_me5_large_cal_fragsed_e5` | `me5_large` | 0.50 | 86.44/79.80 | 89.06/89.38/83.88 | 90.25/90.60/85.74 | 90.18/85.02 | 1,454 / 1,532,662 | 7.1 |

| `Event2018` HO-11 对比 (`A vs B`) | Metric | Mean A | Mean B | Diff | 95% CI | Wilcoxon `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P1_2_bge_m3_cal_fragsed_e5 vs P1_2_bge_m3_cal_step0` | AMI | 93.67 | 84.13 | +9.53 | `[+7.10, +12.30]` | 9.77e-04 |
| `P1_2_bge_m3_cal_fragsed_e5 vs P1_2_bge_m3_cal_step0` | NMI | 93.93 | 84.87 | +9.06 | `[+6.73, +11.70]` | 9.77e-04 |
| `P1_2_bge_m3_cal_fragsed_e5 vs P1_2_bge_m3_cal_step0` | ARI | 90.98 | 59.46 | +31.51 | `[+23.40, +39.95]` | 9.77e-04 |
| `P1_2_bge_m3_cal_fragsed_e5 vs P1_2_bge_m3_cal_cosine_best` | AMI | 93.67 | 90.81 | +2.86 | `[+1.40, +4.73]` | 9.77e-04 |
| `P1_2_bge_m3_cal_fragsed_e5 vs P1_2_bge_m3_cal_cosine_best` | NMI | 93.93 | 91.18 | +2.75 | `[+1.36, +4.54]` | 9.77e-04 |
| `P1_2_bge_m3_cal_fragsed_e5 vs P1_2_bge_m3_cal_cosine_best` | ARI | 90.98 | 81.90 | +9.08 | `[+3.58, +15.83]` | 0.0049 |
| `P1_2_me5_large_cal_fragsed_e5 vs P1_2_me5_large_cal_step0` | AMI | 90.25 | 84.66 | +5.59 | `[+3.10, +8.34]` | 0.0020 |
| `P1_2_me5_large_cal_fragsed_e5 vs P1_2_me5_large_cal_step0` | NMI | 90.60 | 85.22 | +5.38 | `[+2.96, +8.04]` | 0.0029 |
| `P1_2_me5_large_cal_fragsed_e5 vs P1_2_me5_large_cal_step0` | ARI | 85.74 | 64.25 | +21.49 | `[+12.80, +31.02]` | 9.77e-04 |
| `P1_2_me5_large_cal_fragsed_e5 vs P1_2_me5_large_cal_cosine_best` | AMI | 90.25 | 3.67 | +86.58 | `[+83.75, +89.28]` | 9.77e-04 |
| `P1_2_me5_large_cal_fragsed_e5 vs P1_2_me5_large_cal_cosine_best` | NMI | 90.60 | 4.22 | +86.38 | `[+83.52, +89.13]` | 9.77e-04 |
| `P1_2_me5_large_cal_fragsed_e5 vs P1_2_me5_large_cal_cosine_best` | ARI | 85.74 | 0.67 | +85.07 | `[+76.63, +91.30]` | 9.77e-04 |
| `P1_2_bge_m3_cal_fragsed_e5 vs MiniLM_E5_Event2018` | AMI | 93.67 | 82.75 | +10.91 | `[+8.30, +13.58]` | 9.77e-04 |
| `P1_2_bge_m3_cal_fragsed_e5 vs MiniLM_E5_Event2018` | NMI | 93.93 | 83.47 | +10.46 | `[+7.95, +13.03]` | 9.77e-04 |
| `P1_2_bge_m3_cal_fragsed_e5 vs MiniLM_E5_Event2018` | ARI | 90.98 | 75.30 | +15.67 | `[+8.08, +23.56]` | 0.0068 |
| `P1_2_bge_m3_def_fragsed_e5 vs MiniLM_E5_Event2018` | AMI | 93.30 | 82.75 | +10.55 | `[+8.26, +12.90]` | 9.77e-04 |
| `P1_2_bge_m3_def_fragsed_e5 vs MiniLM_E5_Event2018` | NMI | 93.56 | 83.47 | +10.09 | `[+7.89, +12.37]` | 9.77e-04 |
| `P1_2_bge_m3_def_fragsed_e5 vs MiniLM_E5_Event2018` | ARI | 91.31 | 75.30 | +16.01 | `[+8.87, +23.03]` | 0.0029 |
| `P1_2_me5_large_cal_fragsed_e5 vs MiniLM_E5_Event2018` | AMI | 90.25 | 82.75 | +7.50 | `[+4.98, +10.34]` | 9.77e-04 |
| `P1_2_me5_large_cal_fragsed_e5 vs MiniLM_E5_Event2018` | NMI | 90.60 | 83.47 | +7.13 | `[+4.69, +9.90]` | 9.77e-04 |
| `P1_2_me5_large_cal_fragsed_e5 vs MiniLM_E5_Event2018` | ARI | 85.74 | 75.30 | +10.44 | `[+3.17, +18.49]` | 0.0244 |


## 8. R2 审稿硬化实验全量审计（Colab GPU 状态：`present`）

### 8.1 主模型 `Q5` 超参敏感性、关键词归因、位置偏置与 `sr0/no_rollover`（Full-37）

| Setting (`sys_id`) | 说明 | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37 Full` Macro | Calls (`Sp/Mg`) | Tokens | Net FS / FM Red. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q5_optimal` | Anchor: Q5 optimal (`inc_story, med=2, kw=0, k=1, tau=0.50`) | 91.96 / 92.69 / 88.60 | 83.42 / 83.96 / 78.84 | 89.08 / 89.76 / 85.86 | 88.27 / 88.91 / 84.38 | 2,041 (277/508) | 628,306 | +35,793,460 / -4,996,935 |
| `Q5_wo_split` | Component: w/o Step-1 Split (`enable_split=False`) | 91.86 / 92.55 / 88.27 | 83.10 / 83.60 / 78.39 | 89.03 / 89.67 / 85.90 | 88.07 / 88.68 / 84.00 | 1,064 (0/474) | 341,661 | +34,116,863 / -5,077,615 |
| `Q5_wo_cannot_link` | Component: w/o Hard Cannot-Link (`use_cannot_link=False`) | 91.97 / 92.69 / 88.60 | 83.42 / 83.96 / 78.84 | 89.08 / 89.76 / 85.86 | 88.27 / 88.91 / 84.38 | 2,041 (278/508) | 628,570 | +35,793,460 / -4,996,906 |
| `Q5_wo_merge` | Component: w/o Step-2 Merge (`enable_merge=False`) | 82.72 / 84.33 / 57.51 | 73.30 / 74.42 / 46.93 | 80.85 / 82.30 / 55.38 | 78.65 / 80.05 / 52.93 | 881 (278/0) | 255,616 | -15,088 / +22,516 |
| `Q5_kw2` | Summary Keywords: `max_keywords=2` | 91.75 / 92.47 / 87.99 | 83.57 / 84.13 / 79.53 | 89.43 / 90.11 / 86.78 | 88.21 / 88.86 / 84.33 | 2,196 (305/468) | 721,521 | +29,112,131 / -3,198,262 |
| `Q5_kw5` | Summary Keywords: `max_keywords=5` | 91.12 / 91.87 / 85.75 | 83.82 / 84.36 / 80.71 | 89.28 / 89.95 / 85.64 | 87.97 / 88.62 / 83.57 | 2,157 (294/467) | 751,296 | +26,671,674 / -2,401,273 |
| `Q5_med1` | Medoids Count: `max_medoids=1` | 91.38 / 92.14 / 85.74 | 80.35 / 80.97 / 71.82 | 87.80 / 88.52 / 81.80 | 86.61 / 87.31 / 79.72 | 2,007 (250/517) | 497,838 | +35,715,579 / -8,503,071 |
| `Q5_med3` | Medoids Count: `max_medoids=3` | 91.88 / 92.61 / 88.44 | 83.59 / 84.13 / 78.94 | 89.24 / 89.91 / 86.11 | 88.30 / 88.94 / 84.33 | 2,047 (286/497) | 742,544 | +35,816,508 / -4,993,195 |
| `Q5_k2` | Pack Window: `k=2` | 90.82 / 91.59 / 85.94 | 81.62 / 82.23 / 76.08 | 88.09 / 88.83 / 82.93 | 86.84 / 87.54 / 81.68 | 1,636 (278/456) | 548,767 | +27,118,401 / -4,375,049 |
| `Q5_k4` | Pack Window & Pos-Bias Anchor: `k=4 (sim_desc)` | 89.79 / 90.65 / 81.40 | 83.20 / 83.76 / 79.66 | 88.44 / 89.20 / 82.96 | 86.94 / 87.67 / 80.65 | 1,391 (278/460) | 489,911 | +19,048,896 / -2,631,761 |
| `Q5_k4_sim_asc` | Pos-Bias: `k=4 (sim_asc order)` | 89.52 / 90.39 / 80.61 | 81.60 / 82.22 / 75.01 | 87.68 / 88.47 / 80.27 | 86.10 / 86.86 / 78.19 | 1,408 (278/453) | 498,899 | +16,920,926 / -2,413,744 |
| `Q5_k4_shuffle` | Pos-Bias: `k=4 (shuffle order)` | 89.59 / 90.48 / 81.23 | 82.17 / 82.77 / 75.76 | 87.42 / 88.24 / 79.49 | 86.38 / 87.15 / 78.87 | 1,393 (278/456) | 493,929 | +25,718,537 / -3,232,568 |
| `Q5_rubric_balanced_k1` | Rubric at `k=1`: `balanced_subevent` (`kw=0`) | 91.32 / 92.11 / 86.47 | 83.30 / 83.89 / 79.35 | 88.90 / 89.63 / 84.90 | 87.85 / 88.55 / 83.39 | 2,207 (401/438) | 731,735 | +32,221,524 / -3,331,447 |
| `Q5_rubric_strict_k1` | Rubric at `k=1`: `strict` (`kw=0`) | 86.46 / 87.72 / 72.92 | 77.47 / 78.45 / 63.20 | 84.67 / 85.84 / 71.86 | 82.57 / 83.71 / 68.72 | 3,463 (729/194) | 1,052,270 | +5,742,395 / -472,750 |
| `Q5_tau0p45` | Cosine Gate: `tau_lo=0.45` | 91.85 / 92.55 / 88.22 | 83.41 / 83.94 / 78.89 | 89.06 / 89.72 / 85.68 | 88.20 / 88.83 / 84.19 | 2,591 (278/597) | 803,512 | +35,301,215 / -5,237,001 |
| `Q5_tau0p55` | Cosine Gate: `tau_lo=0.55` | 91.67 / 92.43 / 87.59 | 83.50 / 84.04 / 79.12 | 88.85 / 89.57 / 85.09 | 88.14 / 88.81 / 83.92 | 1,718 (278/448) | 522,858 | +35,058,953 / -4,683,137 |
| `Q5_B5k` | Budget `B=5k`: `sr=0.20, rollover=True` | 89.79 / 90.60 / 83.59 | 82.00 / 82.65 / 77.98 | 88.57 / 89.30 / 85.11 | 86.42 / 87.16 / 81.17 | 609 (80/289) | 182,871 | +15,634,609 / -2,081,807 |
| `Q5_B5k_no_rollover` | Budget `B=5k`: `sr=0.20, rollover=False` | 89.79 / 90.60 / 83.59 | 82.00 / 82.65 / 77.98 | 88.57 / 89.30 / 85.11 | 86.42 / 87.16 / 81.17 | 609 (80/289) | 182,871 | +15,634,609 / -2,081,807 |
| `Q5_B5k_sr0` | Budget `B=5k`: `sr=0.00 (Merge-only)` | 90.10 / 90.88 / 84.26 | 82.33 / 82.93 / 77.45 | 88.64 / 89.34 / 84.81 | 86.74 / 87.44 / 81.32 | 566 (0/337) | 171,749 | +18,258,377 / -3,648,672 |
| `Q5_B10k` | Budget `B=10k`: `sr=0.20, rollover=True` | 91.38 / 92.11 / 87.60 | 82.72 / 83.30 / 77.95 | 88.96 / 89.65 / 85.71 | 87.63 / 88.30 / 83.43 | 1,026 (138/396) | 313,303 | +30,813,581 / -4,686,945 |
| `Q5_B10k_no_rollover` | Budget `B=10k`: `sr=0.20, rollover=False` | 91.38 / 92.11 / 87.60 | 82.72 / 83.30 / 77.95 | 88.96 / 89.65 / 85.71 | 87.63 / 88.30 / 83.43 | 1,026 (138/396) | 313,303 | +30,813,581 / -4,686,945 |
| `Q5_B10k_sr0` | Budget `B=10k`: `sr=0.00 (Merge-only)` | 91.62 / 92.32 / 87.92 | 82.81 / 83.35 / 78.14 | 88.93 / 89.58 / 85.82 | 87.81 / 88.44 / 83.69 | 841 (0/422) | 264,354 | +32,248,600 / -4,844,959 |

### 8.2 正交调度拆分（Utility vs Cosine vs Size-Only vs 5-Seed Random, Full-37）

| Budget | Schedule | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37 Full` Macro | Calls / Tokens |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| B=5,000 | Utility `U(a)` (Size x Cos) (`Q5_B5k`) | 89.79 / 90.60 / 83.59 | 82.00 / 82.65 / 77.98 | 88.57 / 89.30 / 85.11 | 86.42 / 87.16 / 81.17 | 609 / 182,871 |
| B=5,000 | Cosine-Only Order (`Q5_B5k_cosine`) | 89.76 / 90.56 / 84.59 | 81.46 / 82.10 / 75.34 | 88.61 / 89.33 / 84.50 | 86.17 / 86.90 / 80.59 | 604 / 181,547 |
| B=5,000 | Size-Only Order (`Q5_B5k_size_only`) | 89.49 / 90.33 / 82.54 | 81.21 / 81.91 / 76.28 | 88.03 / 88.80 / 83.62 | 85.91 / 86.69 / 79.83 | 610 / 183,682 |
| B=5,000 | Random (seed=42) (`Q5_B5k_random`) | 86.87 / 87.91 / 73.87 | 74.39 / 75.35 / 50.97 | 83.97 / 84.98 / 67.67 | 81.47 / 82.48 / 63.97 | 610 / 183,449 |
| B=5,000 | **Random 5-Seed Mean ± Std** | 86.67±0.40/—/73.01±1.66 | 74.49±0.27/—/51.59±1.19 | **83.82±0.35 / 84.83±0.32 / 67.44±1.24** | 81.40±0.25 / — / 63.74±0.93 | — |
| B=10,000 | Utility `U(a)` (Size x Cos) (`Q5_B10k`) | 91.38 / 92.11 / 87.60 | 82.72 / 83.30 / 77.95 | 88.96 / 89.65 / 85.71 | 87.63 / 88.30 / 83.43 | 1,026 / 313,303 |
| B=10,000 | Cosine-Only Order (`Q5_B10k_cosine`) | 90.59 / 91.33 / 86.19 | 82.68 / 83.24 / 77.46 | 88.86 / 89.54 / 84.95 | 87.17 / 87.84 / 82.41 | 1,023 / 312,406 |
| B=10,000 | Size-Only Order (`Q5_B10k_size_only`) | 90.76 / 91.50 / 85.54 | 82.96 / 83.54 / 79.29 | 89.10 / 89.78 / 86.44 | 87.39 / 88.06 / 82.84 | 1,024 / 312,298 |
| B=10,000 | Random (seed=42) (`Q5_B10k_random`) | 88.96 / 89.80 / 81.61 | 76.35 / 77.18 / 57.57 | 86.43 / 87.24 / 76.66 | 83.51 / 84.34 / 71.21 | 1,028 / 313,536 |
| B=10,000 | **Random 5-Seed Mean ± Std** | 89.04±0.18/—/81.88±0.88 | 76.12±0.28/—/57.29±1.74 | **86.17±0.25 / 86.98±0.24 / 76.25±0.92** | 83.46±0.04 / — / 71.25±0.31 | — |

### 8.3 三层帖对基线因果天梯（Graph Re-solve vs Cluster-DSU `[noCL/CL]` vs Fragment-Level）

| Backend | Budget | Rung (`sys_id`) | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37 Full` Macro | Calls (`blk_cl`) / Tokens |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-8B` | B=20k | Rung 1: Post-Pair Graph Re-solve (`Q5_post_pair_B20000`) | 81.73 / 83.43 / 54.37 | 72.04 / 73.19 / 42.66 | 79.62 / 81.14 / 51.29 | 77.54 / 79.00 / 49.30 | 3,086 (0) / 744,174 |
| `Qwen3-8B` | B=20k | Rung 2a: Post-Pair + Cluster DSU (noCL) (`Q5_post_pair_dsu_nocl_B20000`) | 78.73 / 80.15 / 60.68 | 4.33 / 4.94 / 0.73 | 47.62 / 48.81 / 34.86 | 46.56 / 47.62 / 34.75 | 1,919 (0) / 480,513 |
| `Qwen3-8B` | B=20k | Rung 2b: Post-Pair + Cluster DSU (CL) (`Q5_post_pair_dsu_B20000`) | 82.59 / 83.80 / 67.96 | 37.81 / 38.71 / 19.57 | 64.18 / 65.36 / 46.63 | 63.22 / 64.30 / 47.03 | 1,202 (10679) / 298,886 |
| `Qwen3-8B` | B=20k | Rung 3: FRAG-SED Fragment (`Q5_B20k_sr10`) (`Q5_B20k_sr10`) | 91.90 / 92.60 / 88.39 | 83.13 / 83.66 / 78.41 | 89.05 / 89.71 / 85.83 | 88.11 / 88.74 / 84.07 | 1,320 (0) / 414,593 |
| `Qwen3-8B` | B=10k | Rung 1: Post-Pair Graph Re-solve (`Q5_post_pair_B10000`) | 82.26 / 83.88 / 56.13 | 72.53 / 73.65 / 45.09 | 80.20 / 81.67 / 53.76 | 78.05 / 79.46 / 51.36 | 1,554 (0) / 374,746 |
| `Qwen3-8B` | B=10k | Rung 2a: Post-Pair + Cluster DSU (noCL) (`Q5_post_pair_dsu_nocl_B10000`) | 81.42 / 82.72 / 64.99 | 22.23 / 23.49 / 6.13 | 57.56 / 58.96 / 40.03 | 55.83 / 57.11 / 39.54 | 1,332 (0) / 329,429 |
| `Qwen3-8B` | B=10k | Rung 2b: Post-Pair + Cluster DSU (CL) (`Q5_post_pair_dsu_B10000`) | 82.85 / 84.06 / 68.14 | 38.26 / 39.20 / 19.69 | 64.73 / 65.92 / 47.17 | 63.57 / 64.66 / 47.19 | 1,114 (8442) / 277,174 |
| `Qwen3-8B` | B=10k | Rung 3: FRAG-SED Fragment (`Q5_B10k`) (`Q5_B10k`) | 91.38 / 92.11 / 87.60 | 82.72 / 83.30 / 77.95 | 88.96 / 89.65 / 85.71 | 87.63 / 88.30 / 83.43 | 1,026 (0) / 313,303 |
| `Qwen3-8B` | B=5k | Rung 1: Post-Pair Graph Re-solve (`Q5_post_pair_B5000`) | 82.47 / 84.05 / 56.86 | 73.05 / 74.13 / 46.21 | 80.52 / 81.94 / 54.79 | 78.39 / 79.76 / 52.26 | 788 (0) / 190,002 |
| `Qwen3-8B` | B=5k | Rung 2a: Post-Pair + Cluster DSU (noCL) (`Q5_post_pair_dsu_nocl_B5000`) | 83.30 / 84.51 / 69.83 | 60.34 / 61.54 / 32.27 | 74.38 / 75.67 / 53.51 | 73.37 / 74.57 / 53.59 | 771 (0) / 188,426 |
| `Qwen3-8B` | B=5k | Rung 2b: Post-Pair + Cluster DSU (CL) (`Q5_post_pair_dsu_B5000`) | 83.38 / 84.58 / 69.45 | 61.74 / 62.85 / 36.09 | 75.10 / 76.32 / 55.43 | 74.03 / 75.18 / 55.02 | 726 (858) / 177,917 |
| `Qwen3-8B` | B=5k | Rung 3: FRAG-SED Fragment (`Q5_B5k`) (`Q5_B5k`) | 89.79 / 90.60 / 83.59 | 82.00 / 82.65 / 77.98 | 88.57 / 89.30 / 85.11 | 86.42 / 87.16 / 81.17 | 609 (0) / 182,871 |
| `Reranker E5` | B=20k | Rung 1: Post-Pair Graph Re-solve (`P0_4b_post_pair_e5_B20000`) | 81.70 / 83.41 / 54.33 | 71.83 / 73.00 / 42.89 | 79.50 / 81.04 / 51.28 | 77.44 / 78.91 / 49.38 | 3,533 (0) / 744,051 |
| `Reranker E5` | B=20k | Rung 2a: Post-Pair + Cluster DSU (noCL) (`R2_pair_dsu_nocl_e5_B20000`) | 77.79 / 79.26 / 59.08 | 9.71 / 10.52 / 1.86 | 50.35 / 51.69 / 34.47 | 48.35 / 49.54 / 34.34 | 1,990 (0) / 443,237 |
| `Reranker E5` | B=20k | Rung 2b: Post-Pair + Cluster DSU (CL) (`R2_pair_dsu_e5_B20000`) | 81.13 / 82.43 / 65.38 | 46.48 / 47.38 / 25.90 | 68.63 / 69.84 / 49.84 | 66.14 / 67.27 / 48.31 | 1,256 (15327) / 276,501 |
| `Reranker E5` | B=10k | Rung 1: Post-Pair Graph Re-solve (`P0_4b_post_pair_e5_B10000`) | 82.15 / 83.79 / 55.77 | 72.61 / 73.71 / 45.00 | 80.11 / 81.58 / 53.35 | 78.02 / 79.43 / 51.11 | 1,774 (0) / 374,120 |
| `Reranker E5` | B=10k | Rung 2a: Post-Pair + Cluster DSU (noCL) (`R2_pair_dsu_nocl_e5_B10000`) | 79.26 / 80.68 / 61.12 | 21.42 / 22.74 / 5.15 | 55.99 / 57.52 / 37.02 | 54.24 / 55.63 / 36.92 | 1,418 (0) / 311,055 |
| `Reranker E5` | B=10k | Rung 2b: Post-Pair + Cluster DSU (CL) (`R2_pair_dsu_e5_B10000`) | 81.57 / 82.86 / 65.98 | 46.80 / 47.74 / 25.93 | 68.77 / 70.00 / 49.87 | 66.54 / 67.67 / 48.66 | 1,168 (12693) / 256,719 |
| `Reranker E5` | B=5k | Rung 1: Post-Pair Graph Re-solve (`P0_4b_post_pair_e5_B5000`) | 82.43 / 84.03 / 56.85 | 72.84 / 73.94 / 45.60 | 80.37 / 81.81 / 54.37 | 78.29 / 79.66 / 51.99 | 893 (0) / 188,281 |
| `Reranker E5` | B=5k | Rung 2a: Post-Pair + Cluster DSU (noCL) (`R2_pair_dsu_nocl_e5_B5000`) | 81.04 / 82.38 / 64.90 | 57.20 / 58.39 / 29.27 | 72.51 / 73.85 / 50.99 | 70.73 / 72.01 / 49.49 | 857 (0) / 184,801 |
| `Reranker E5` | B=5k | Rung 2b: Post-Pair + Cluster DSU (CL) (`R2_pair_dsu_e5_B5000`) | 81.88 / 83.16 / 66.17 | 60.81 / 61.87 / 37.15 | 74.53 / 75.76 / 55.55 | 72.77 / 73.96 / 53.62 | 792 (1922) / 170,981 |
| `Reranker E5` | None | Rung 3: FRAG-SED Fragment (`E5_reranker`) (`E5_reranker`) | 90.41 / 91.24 / 83.79 | 81.42 / 82.11 / 74.48 | 87.51 / 88.33 / 79.97 | 86.52 / 87.29 / 79.76 | 1,437 (9) / 671,756 |

### 8.4 污染/粗粒度 Step-0 压力测试（`coarse_kmeans` & `noisy_2dse`, Step-1 & `cannot-link` 条件效用）

| Base | Variant (`sys_id`) | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37 Full` Macro | Calls (`Sp_acc`) | `blk_cl` | Tokens | Net FS / FM Red. |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `coarse_kmeans` | `R2_stress_coarse_kmeans_step0` | 79.34 / 80.57 / 56.18 | 65.19 / 66.41 / 31.44 | 75.39 / 76.65 / 47.53 | 73.22 / 74.45 / 45.48 | 0 (0) | 0 | 0 | +0 / +0 |
| `coarse_kmeans` | `R2_stress_coarse_kmeans_q5_full` | 88.63 / 89.33 / 87.30 | 78.32 / 78.90 / 73.23 | 84.91 / 85.61 / 82.48 | 84.18 / 84.82 / 81.22 | 1,419 (263) | 0 | 440,860 | +36,019,447 / -5,896,622 |
| `coarse_kmeans` | `R2_stress_coarse_kmeans_q5_wo_split` | 87.17 / 87.85 / 86.02 | 76.88 / 77.39 / 71.73 | 83.50 / 84.16 / 81.24 | 82.72 / 83.33 / 79.84 | 762 (0) | 0 | 247,178 | +34,822,785 / -5,728,264 |
| `coarse_kmeans` | `R2_stress_coarse_kmeans_q5_wo_cl` | 88.63 / 89.33 / 87.30 | 78.32 / 78.90 / 73.23 | 84.91 / 85.61 / 82.48 | 84.18 / 84.82 / 81.22 | 1,419 (263) | 0 | 440,860 | +36,019,447 / -5,896,622 |
| `coarse_kmeans` | `R2_stress_coarse_kmeans_q5bal_full` | 87.55 / 88.32 / 83.05 | 76.64 / 77.34 / 70.29 | 83.93 / 84.71 / 79.34 | 82.83 / 83.57 / 77.53 | 1,520 (354) | 0 | 507,780 | +28,807,008 / -3,617,602 |
| `coarse_kmeans` | `R2_stress_coarse_kmeans_q5bal_wo_split` | 86.25 / 86.99 / 81.67 | 76.62 / 77.18 / 71.63 | 83.23 / 83.94 / 79.40 | 82.09 / 82.75 / 77.33 | 814 (0) | 0 | 282,759 | +29,047,254 / -4,066,634 |
| `coarse_kmeans` | `R2_stress_coarse_kmeans_q5bal_wo_cl` | 87.55 / 88.32 / 83.05 | 76.64 / 77.34 / 70.29 | 83.93 / 84.71 / 79.34 | 82.83 / 83.57 / 77.53 | 1,520 (354) | 0 | 507,780 | +28,807,008 / -3,617,602 |
| `coarse_kmeans` | `R2_stress_coarse_kmeans_e5_full` | 86.46 / 87.28 / 80.22 | 76.32 / 77.04 / 68.75 | 83.53 / 84.34 / 77.35 | 82.08 / 82.85 / 75.26 | 1,000 (376) | 5 | 459,001 | +22,607,304 / -2,878,444 |
| `coarse_kmeans` | `R2_stress_coarse_kmeans_e5_wo_split` | 85.52 / 86.28 / 79.93 | 75.76 / 76.37 / 68.14 | 82.71 / 83.45 / 76.94 | 81.30 / 81.99 / 74.83 | 333 (0) | 5 | 271,377 | +23,391,576 / -2,760,857 |
| `coarse_kmeans` | `R2_stress_coarse_kmeans_e5_wo_cl` | 86.70 / 87.50 / 81.51 | 76.57 / 77.28 / 69.29 | 83.75 / 84.55 / 77.98 | 82.32 / 83.08 / 76.22 | 997 (376) | 0 | 454,842 | +23,011,206 / -3,120,012 |
| `coarse_kmeans` | `R2_stress_coarse_kmeans_e5_hyst` | 86.31 / 87.15 / 80.07 | 76.15 / 76.90 / 68.59 | 83.35 / 84.18 / 77.16 | 81.92 / 82.72 / 75.10 | 1,004 (442) | 12 | 464,428 | +22,553,541 / -2,862,935 |
| `coarse_kmeans` | `R2_stress_coarse_kmeans_a1_full` | 84.71 / 85.69 / 74.29 | 74.01 / 74.90 / 63.50 | 82.07 / 83.04 / 72.55 | 80.08 / 81.02 / 69.63 | 1,115 (530) | 7 | 641,864 | +9,648,916 / -1,098,977 |
| `coarse_kmeans` | `R2_stress_coarse_kmeans_a1_wo_split` | 83.78 / 84.66 / 73.78 | 73.87 / 74.59 / 63.19 | 81.46 / 82.30 / 72.30 | 79.49 / 80.30 / 69.20 | 427 (0) | 1 | 407,801 | +10,320,049 / -1,217,733 |
| `noisy_2dse` | `R2_stress_noisy_2dse_step0` | 84.84 / 85.90 / 64.13 | 75.95 / 76.70 / 54.24 | 83.05 / 84.01 / 62.70 | 80.99 / 81.92 / 59.85 | 0 (0) | 0 | 0 | +0 / +0 |
| `noisy_2dse` | `R2_stress_noisy_2dse_q5_full` | 91.64 / 92.26 / 88.17 | 84.06 / 84.52 / 79.68 | 89.23 / 89.80 / 86.72 | 88.36 / 88.91 / 84.50 | 1,486 (324) | 0 | 459,327 | +30,425,796 / -3,961,998 |
| `noisy_2dse` | `R2_stress_noisy_2dse_q5_wo_split` | 91.12 / 91.72 / 87.50 | 83.23 / 83.66 / 78.77 | 88.62 / 89.18 / 85.78 | 87.71 / 88.24 / 83.72 | 735 (0) | 0 | 240,585 | +28,455,949 / -4,064,837 |
| `noisy_2dse` | `R2_stress_noisy_2dse_q5_wo_cl` | 91.65 / 92.28 / 88.17 | 84.06 / 84.52 / 79.68 | 89.24 / 89.81 / 86.73 | 88.37 / 88.92 / 84.50 | 1,485 (325) | 0 | 459,326 | +30,425,796 / -3,961,860 |
| `noisy_2dse` | `R2_stress_noisy_2dse_q5bal_full` | 91.67 / 92.31 / 87.86 | 84.08 / 84.57 / 81.63 | 89.65 / 90.25 / 87.60 | 88.39 / 88.97 / 85.17 | 1,568 (417) | 0 | 522,386 | +26,968,460 / -2,091,304 |
| `noisy_2dse` | `R2_stress_noisy_2dse_q5bal_wo_split` | 91.46 / 92.05 / 87.90 | 83.54 / 83.98 / 80.94 | 89.22 / 89.77 / 87.53 | 88.04 / 88.56 / 84.89 | 806 (0) | 0 | 284,006 | +27,781,357 / -2,848,332 |
| `noisy_2dse` | `R2_stress_noisy_2dse_q5bal_wo_cl` | 91.67 / 92.31 / 87.86 | 84.08 / 84.57 / 81.63 | 89.65 / 90.25 / 87.60 | 88.39 / 88.97 / 85.17 | 1,568 (417) | 0 | 522,386 | +26,968,460 / -2,091,304 |
| `noisy_2dse` | `R2_stress_noisy_2dse_e5_full` | 90.43 / 91.12 / 84.75 | 83.23 / 83.76 / 78.54 | 88.59 / 89.24 / 83.55 | 87.32 / 87.94 / 82.07 | 1,057 (435) | 2 | 473,608 | +17,351,605 / -1,998,350 |
| `noisy_2dse` | `R2_stress_noisy_2dse_e5_wo_split` | 90.66 / 91.26 / 85.97 | 82.94 / 83.42 / 78.86 | 88.51 / 89.08 / 84.24 | 87.32 / 87.87 / 82.89 | 320 (0) | 2 | 260,067 | +17,916,568 / -1,715,823 |
| `noisy_2dse` | `R2_stress_noisy_2dse_e5_wo_cl` | 90.44 / 91.13 / 84.77 | 83.33 / 83.86 / 78.77 | 88.65 / 89.30 / 83.70 | 87.36 / 87.99 / 82.17 | 1,057 (435) | 0 | 473,646 | +17,446,411 / -2,012,234 |
| `noisy_2dse` | `R2_stress_noisy_2dse_e5_hyst` | 90.43 / 91.14 / 84.99 | 83.19 / 83.73 / 78.54 | 88.57 / 89.23 / 83.64 | 87.30 / 87.94 / 82.20 | 1,066 (504) | 4 | 480,673 | +18,230,892 / -1,946,933 |
| `noisy_2dse` | `R2_stress_noisy_2dse_a1_full` | 88.18 / 89.09 / 76.99 | 81.89 / 82.50 / 75.49 | 87.08 / 87.89 / 78.44 | 85.46 / 86.24 / 76.34 | 1,149 (592) | 3 | 622,098 | +9,801,128 / -644,890 |
| `noisy_2dse` | `R2_stress_noisy_2dse_a1_wo_split` | 88.36 / 89.13 / 77.23 | 81.45 / 81.98 / 74.44 | 86.94 / 87.64 / 78.11 | 85.37 / 86.04 / 76.03 | 394 (0) | 1 | 369,815 | +10,095,572 / -698,429 |

### 8.5 Step-0 图构超参 11 点敏感性网格（Full-37：`Step-0` vs `+ Q5` vs `+ E5`）

| `(k_knn, tau_knn, alpha)` | Step-0 `Event2012` | Step-0 `Event2018` | Step-0 `P27 HO` | `+ Q5` `P27 HO` | `+ Q5` `P37 Full` | `Q5` Calls / Tokens | **`+ E5` `P27 HO`** | `+ E5` `P37 Full` | `E5` Calls / Tokens |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(10, 0.40, 0.50)` | 78.41 / 80.53 / 45.40 | 67.60 / 69.27 / 32.29 | 76.15 / 78.11 / 42.13 | 89.00 / 89.63 / 84.86 | 88.49 / 89.07 / 84.78 | 3,093 / 956,051 | 88.05 / 88.82 / 82.07 | 86.35 / 87.11 / 79.78 | 2,187 / 1,117,842 |
| `(10, 0.50, 0.50)` | 77.91 / 80.27 / 44.46 | 67.67 / 69.39 / 32.60 | 75.79 / 77.94 / 41.63 | 89.19 / 89.88 / 86.19 | 88.23 / 88.88 / 84.98 | 3,219 / 990,665 | 87.78 / 88.63 / 82.44 | 86.19 / 87.02 / 79.23 | 2,292 / 1,178,822 |
| `(10, 0.60, 0.50)` | 76.13 / 79.09 / 42.69 | 67.26 / 69.42 / 32.17 | 74.54 / 77.24 / 40.22 | 89.26 / 90.03 / 86.52 | 88.33 / 89.07 / 85.28 | 4,383 / 1,331,718 | 87.35 / 88.38 / 81.64 | 85.81 / 86.81 / 79.77 | 2,913 / 1,621,402 |
| `(15, 0.40, 0.50)` | 82.92 / 84.30 / 57.93 | 73.52 / 74.50 / 47.88 | 81.10 / 82.35 / 56.14 | 89.06 / 89.68 / 84.71 | 88.28 / 88.87 / 83.40 | 1,958 / 604,542 | 88.17 / 88.89 / 82.03 | 86.75 / 87.43 / 80.18 | 1,417 / 675,895 |
| `(15, 0.50, 0.50)` | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 89.08 / 89.76 / 85.86 | 88.27 / 88.91 / 84.38 | 2,041 / 628,306 | 87.51 / 88.33 / 79.97 | 86.52 / 87.29 / 79.76 | 1,437 / 671,756 |
| `(15, 0.60, 0.50)` | 80.22 / 82.45 / 54.02 | 72.01 / 73.62 / 44.55 | 78.55 / 80.62 / 51.62 | 88.62 / 89.43 / 85.34 | 87.88 / 88.66 / 84.17 | 3,464 / 1,045,956 | 87.80 / 88.76 / 82.96 | 86.40 / 87.33 / 81.31 | 2,254 / 1,247,801 |
| `(25, 0.40, 0.50)` | 85.13 / 86.17 / 65.84 | 75.45 / 76.16 / 55.44 | 82.83 / 83.77 / 63.86 | 87.72 / 88.34 / 83.08 | 87.03 / 87.62 / 81.62 | 1,291 / 397,631 | 88.00 / 88.66 / 82.95 | 86.61 / 87.24 / 80.82 | 945 / 409,389 |
| `(25, 0.50, 0.50)` | 85.44 / 86.63 / 66.59 | 76.08 / 76.87 / 55.60 | 83.16 / 84.24 / 64.05 | 87.78 / 88.48 / 82.48 | 87.35 / 88.00 / 81.89 | 1,461 / 448,665 | 87.67 / 88.42 / 81.41 | 86.64 / 87.35 / 80.41 | 1,063 / 454,574 |
| `(25, 0.60, 0.50)` | 83.12 / 84.91 / 63.59 | 74.32 / 75.76 / 53.48 | 81.37 / 83.07 / 61.61 | 87.94 / 88.78 / 83.68 | 87.02 / 87.84 / 82.11 | 3,219 / 977,423 | 87.61 / 88.58 / 82.54 | 86.29 / 87.24 / 81.20 | 2,035 / 1,155,621 |
| `(15, 0.50, 0.00)` | 82.68 / 84.29 / 58.42 | 73.30 / 74.34 / 48.67 | 80.70 / 82.14 / 56.63 | 88.49 / 89.23 / 85.12 | 87.77 / 88.45 / 84.13 | 1,874 / 576,699 | 87.85 / 88.67 / 82.86 | 86.26 / 87.04 / 80.47 | 1,326 / 613,558 |
| `(15, 0.50, 1.00)` | 82.35 / 83.96 / 56.50 | 73.11 / 74.20 / 45.17 | 80.52 / 81.96 / 54.05 | 88.88 / 89.57 / 84.52 | 88.04 / 88.70 / 83.25 | 2,127 / 654,461 | 87.79 / 88.59 / 81.25 | 86.45 / 87.22 / 79.43 | 1,544 / 751,441 |

### 8.6 防泄漏 Dev-10 Full-37 匿名化对比（`Pseudonym` & `Blind`）

| Mode | Rubric (`sys_id`) | Dev-10 (3-Met / 5-Met) | Dev-10 Winner? | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P37 Full` Macro | Calls / Tokens | Net FM Red. |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pseudonym` | `strict` (`Q5_anon_pseudonym_strict`) | 68.248 / 69.739 | No | 84.21 / 85.76 / 66.98 | 75.12 / 76.22 / 54.79 | 82.37 / 83.80 / 64.45 | 80.28 / 81.64 / 61.71 | 4,166 / 1,496,679 | -248,478 |
| `pseudonym` | `balanced_subevent` (`Q5_anon_pseudonym_balanced`) | 72.944 / 73.624 | **Yes (Selected)** | 87.85 / 88.85 / 77.47 | 76.19 / 76.95 / 65.06 | 84.87 / 85.79 / 75.28 | 82.81 / 83.70 / 72.11 | 2,109 / 811,992 | -7,058,557 |
| `pseudonym` | `inclusive_story` (`Q5_anon_pseudonym`) | 68.405 / 68.650 | No | 88.81 / 89.70 / 81.56 | 68.20 / 69.01 / 50.02 | 82.68 / 83.56 / 70.98 | 79.89 / 80.75 / 67.92 | 1,787 / 641,255 | -22,491,343 |
| `blind` | `strict` (`Q5_anon_blind_strict`) | 65.994 / 67.788 | **Yes (Selected)** | 83.44 / 85.04 / 64.63 | 73.73 / 74.90 / 52.46 | 81.51 / 82.97 / 62.67 | 79.24 / 80.66 / 59.37 | 4,208 / 1,321,725 | -682,833 |
| `blind` | `balanced_subevent` (`Q5_anon_blind_balanced`) | 64.518 / 66.335 | No | 87.68 / 88.64 / 79.02 | 67.46 / 68.40 / 50.06 | 82.34 / 83.30 / 71.45 | 78.94 / 79.89 / 66.50 | 2,009 / 680,063 | -18,503,000 |
| `blind` | `inclusive_story` (`Q5_anon_blind`) | 62.805 / 63.934 | No | 87.46 / 88.42 / 78.03 | 60.47 / 61.38 / 40.05 | 78.76 / 79.75 / 65.14 | 75.79 / 76.73 / 61.61 | 1,735 / 543,605 | -30,449,207 |

### 8.7 多源方差分解（`HO-27 M_06+`）

| Variance Source | Scope | `n` | AMI (`mean ± std`) | NMI (`mean ± std`) | ARI (`mean ± std`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1. Repeat Stability (`temp=0.0`, 3 runs) | HO-27 | 3 | 89.08 ± 0.000 | 89.76 ± 0.000 | 85.86 ± 0.000 | Deterministic greedy decoding variance |
| 2. Random Scheduling (B=5,000, seeds 42..46) | HO-27 | 5 | 83.82 ± 0.348 | 84.83 ± 0.321 | 67.44 ± 1.237 | Full-37 ARI ± 0.930 |
| 2. Random Scheduling (B=10,000, seeds 42..46) | HO-27 | 5 | 86.17 ± 0.248 | 86.98 ± 0.243 | 76.25 ± 0.923 | Full-37 ARI ± 0.312 |
| 3. Prompt Paraphrase Framing (`temp=0.0`, 3 prompts) | HO-27 | 3 | 89.06 ± 0.097 | 89.73 ± 0.074 | 85.50 ± 0.529 | Default vs Newsroom (`para1`) vs Timeline (`para2`) |
| 4. Sampling Variance (`temp=0.3, top_p=0.95`, 3 seeds) | HO-27 | 3 | 89.07 ± 0.012 | 89.76 ± 0.006 | 85.86 ± 0.023 | Multi-seed stochastic decoding check |

### 8.8 逐块胜负统计、困难块 `Event2018 M_09` 与非单调预算诊断

| `HO-27` Contrast | Metric | Win | Tie | Loss | Degraded Blocks |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Q5_optimal vs Step0_2DSE` | AMI | 25 | 0 | 2 | EN_M_12(-1.00), FR_M_09(-1.02) |
| `Q5_optimal vs Step0_2DSE` | ARI | 25 | 0 | 2 | EN_M_12(-4.13), FR_M_09(-1.98) |
| `Q5_optimal vs HISEvent` | AMI | 23 | 0 | 4 | FR_M_08(-2.68), FR_M_09(-2.75), FR_M_13(-10.10), FR_M_14(-8.31) |
| `Q5_optimal vs HISEvent` | ARI | 22 | 0 | 5 | EN_M_20(-3.55), FR_M_09(-23.66), FR_M_12(-0.04), FR_M_13(-6.65), FR_M_14(-11.65) |
| `Q5_optimal vs RPLM_SED_d` | AMI | 26 | 0 | 1 | FR_M_16(-5.60) |
| `Q5_optimal vs RPLM_SED_d` | ARI | 23 | 0 | 4 | EN_M_13(-0.89), EN_M_20(-9.55), FR_M_07(-2.02), FR_M_16(-4.41) |
| `Q5_optimal vs RagSEDE` | AMI | 22 | 0 | 5 | EN_M_06(-0.80), EN_M_08(-0.56), EN_M_10(-0.17), EN_M_12(-0.66), EN_M_17(-2.54) |
| `Q5_optimal vs RagSEDE` | ARI | 20 | 0 | 7 | EN_M_06(-0.81), EN_M_08(-4.75), EN_M_10(-0.41), EN_M_12(-0.70), EN_M_15(-8.12), EN_M_17(-5.77), EN_M_20(-1.55) |
| `Q5_optimal vs IB_cosine_best` | AMI | 19 | 0 | 8 | EN_M_08(-1.22), EN_M_10(-0.03), EN_M_12(-2.62), EN_M_14(-0.25), EN_M_17(-5.06), EN_M_20(-1.06), FR_M_09(-8.80), FR_M_10(-1.00) |
| `Q5_optimal vs IB_cosine_best` | ARI | 19 | 0 | 8 | EN_M_08(-5.95), EN_M_12(-7.81), EN_M_14(-1.30), EN_M_17(-8.58), EN_M_20(-5.61), FR_M_09(-32.56), FR_M_10(-0.84), FR_M_11(-0.10) |
| `Q5_optimal vs E5_reranker` | AMI | 20 | 1 | 6 | EN_M_08(-0.24), EN_M_12(-1.79), EN_M_17(-4.45), EN_M_20(-3.03), FR_M_08(-0.69), FR_M_09(-2.26) |
| `Q5_optimal vs E5_reranker` | ARI | 19 | 1 | 7 | EN_M_09(-0.25), EN_M_10(-0.09), EN_M_12(-0.78), EN_M_17(-8.09), EN_M_20(-10.25), FR_M_08(-1.05), FR_M_09(-6.56) |

**`Event2018 M_09` ($K^*=31$) 逐系统拆合误差诊断：**

| System (`sys_id`) | $K_f$ | AMI | ARI | Split (`acc/cal`) | Merge (`ops/cal`) | Net FS Red. | Net FM Red. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Step0_2DSE` | 40 | 71.27 | 43.32 | 0/0 | 0/0 | +0 | +0 |
| `IB_cosine_best` | 29 | 79.05 | 73.90 | 0/0 | 11/18 | +541,640 | -210,148 |
| `Q_default` | 55 | 76.24 | 64.75 | 21/22 | 6/35 | +288,791 | -43,435 |
| `Q5_optimal` | 34 | 70.25 | 41.34 | 11/22 | 17/40 | +746,813 | -1,696,203 |
| `Q5_rubric_balanced_k1` | 42 | 72.99 | 46.48 | 13/22 | 11/61 | +424,975 | -797,574 |
| `Q5_rubric_strict_k1` | 55 | 76.22 | 61.60 | 21/22 | 6/108 | +245,241 | -42,808 |
| `Q5_anon_pseudonym` | 25 | 55.45 | 24.65 | 9/22 | 24/33 | +679,472 | -2,492,891 |
| `Q5_anon_pseudonym_balanced` | 38 | 61.70 | 36.11 | 16/22 | 18/53 | +383,404 | -1,099,294 |
| `Q5_anon_pseudonym_strict` | 60 | 71.50 | 43.39 | 21/22 | 1/182 | +14 | +1,495 |
| `E5_reranker` | 41 | 72.51 | 47.90 | 12/22 | 11/23 | +504,161 | -907,710 |
| `K3_kev_hyst` | 42 | 79.07 | 72.96 | 10/15 | 8/9 | +433,297 | -78,791 |
| `IB_oracle_upper` | 38 | 82.83 | 81.85 | 11/22 | 13/18 | +629,020 | -142,627 |

**未校准 `A1 (thr=0.50)` 预算非单调性 vs 校准 `E5 (thr=0.05)` 单调缩放：**

| Regime | `exp_id` | `P27 HO` (AMI/NMI/ARI) | `P37 Full` (AMI/ARI) | Calls (`Sp/Mg`) | Tokens | Diagnosis |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Uncalibrated `A1` (`thr=0.50`) | `C1_B2000` | 84.76 / 85.83 / 72.01 | 82.19 / 67.40 | 140 (74/66) | 91,978 | 2k tight cap |
| Uncalibrated `A1` (`thr=0.50`) | `C1_B5000` | 86.04 / 87.00 / 76.11 | 83.76 / 72.54 | 304 (143/161) | 189,124 | 5k cap |
| Uncalibrated `A1` (`thr=0.50`) | `C1_B10000` | 86.21 / 87.17 / 76.79 | 84.09 / 73.42 | 555 (276/279) | 332,056 | 10k cap |
| Uncalibrated `A1` (`thr=0.50`) | `C1_B20000` | 86.49 / 87.47 / 78.16 | 84.23 / 74.26 | 955 (529/426) | 561,714 | Peaks (`86.49`) before tail over-split/merge |
| Uncalibrated `A1` (`thr=0.50`) | `C2_B20k_sr0` | 86.50 / 87.38 / 77.14 | 84.39 / 73.74 | 448 (0/448) | 441,832 | Merge-only 20k (`86.50` > `A1`) |
| Uncalibrated `A1` (`thr=0.50`) | `A1_full_default` | 86.18 / 87.22 / 77.36 | 83.96 / 73.54 | 1,673 (880/793) | 1,018,829 | Unbounded drops `-0.31` vs `B=20k` (880 split calls) |
| Uncalibrated `A1` (`thr=0.50`) | `A2_wo_split` | 86.57 / 87.44 / 77.27 | 84.47 / 73.88 | 644 (0/644) | 624,003 | w/o Split recovers `+0.39` (`86.57`) |
| Calibrated `E5` (`thr=0.05`) | `E4_opt_B5000` | 87.22 / 88.04 / 79.47 | 85.45 / 77.63 | 345 (160/185) | 190,627 | Monotonic 5k (`87.22`) |
| Calibrated `E5` (`thr=0.05`) | `E4_opt_B10000` | 87.36 / 88.16 / 79.43 | 85.95 / 78.27 | 593 (297/296) | 314,695 | Monotonic 10k (`87.36`) |
| Calibrated `E5` (`thr=0.05`) | `E4_opt_B20000` | 87.47 / 88.28 / 79.88 | 86.38 / 79.51 | 1,021 (589/432) | 501,387 | Monotonic 20k (`87.47`) |
| Calibrated `E5` (`thr=0.05`) | `E5_optimal_combined` | 87.51 / 88.33 / 79.97 | 86.52 / 79.76 | 1,437 (880/557) | 671,756 | Monotonic Unbounded peak (`87.51`) |

### 8.9 Full-37 强多语言嵌入升级对比（`BAAI/bge-m3`: `Step-0` / `Cosine-Best` / `FRAG-SED × E5` / `FRAG-SED × Q5`）

| Regime | Stage (`sys_id`) | $\tau_{\text{knn}}$ | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P27 HO` Micro | `P37 Full` Macro | Calls / Tokens | Net FM (`EN` / `FR`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `def` | Step-0 (`2D-SE`, def) (`R2_bge_m3_def_step0`) | 0.50 | 82.91 / 84.11 / 60.95 | 81.61 / 82.24 / 55.49 | **84.38 / 85.37 / 61.45** | 83.32 / 84.25 / 58.52 | 82.35 / 83.30 / 58.59 | 0 / 0 | +0 / +0 |
| `def` | Cosine-Best (def) (`R2_bge_m3_def_cosine_best`) | 0.50 | 89.70 / 90.46 / 85.47 | 89.93 / 90.22 / 80.74 | **90.24 / 90.83 / 83.94** | 89.13 / 89.67 / 80.68 | 89.80 / 90.35 / 83.42 | 3,731 / 0 | -556,191 / -5,380,046 |
| `def` | `FRAG-SED × E5` (def) (`R2_bge_m3_def_fragsed_e5`) | 0.50 | 89.20 / 89.92 / 80.42 | 91.53 / 91.80 / 87.68 | **91.10 / 91.67 / 85.07** | 90.84 / 91.33 / 84.28 | 90.21 / 90.73 / 83.56 | 4,471 / 3,961,229 | -444,577 / -362,369 |
| `def` | `FRAG-SED × Q5` (def) (`R2_bge_m3_def_fragsed_q5`) | 0.50 | 90.39 / 91.02 / 86.91 | 90.78 / 91.03 / 85.26 | **90.12 / 90.64 / 84.67** | 89.29 / 89.75 / 82.50 | 90.56 / 91.03 / 86.19 | 10,268 / 3,141,831 | -1,307,870 / -4,072,235 |
| `cal` | Step-0 (`2D-SE`, Dev-5 cal) (`R2_bge_m3_cal_step0`) | 0.60 | 83.44 / 84.77 / 60.09 | 81.30 / 82.05 / 54.36 | **84.55 / 85.67 / 60.04** | 83.33 / 84.37 / 57.13 | 82.51 / 83.59 / 57.61 | 0 / 0 | +0 / +0 |
| `cal` | Cosine-Best (Dev-5 cal) (`R2_bge_m3_cal_cosine_best`) | 0.60 | 89.32 / 90.21 / 83.38 | 90.40 / 90.75 / 83.26 | **90.40 / 91.10 / 83.27** | 89.55 / 90.19 / 80.73 | 89.79 / 90.45 / 83.33 | 2,165 / 0 | -756,016 / -1,994,242 |
| `cal` | `FRAG-SED × E5` (Dev-5 cal) (`R2_bge_m3_cal_fragsed_e5`) | 0.60 | 89.89 / 90.66 / 82.91 | 91.71 / 92.01 / 87.99 | **91.93 / 92.51 / 86.60** | 91.42 / 91.93 / 85.18 | 90.68 / 91.24 / 85.11 | 2,624 / 2,014,295 | -304,838 / -346,256 |
| `cal` | `FRAG-SED × Q5` (Dev-5 cal) (`R2_bge_m3_cal_fragsed_q5`) | 0.60 | 90.79 / 91.45 / 86.47 | 89.67 / 90.00 / 81.31 | **90.69 / 91.24 / 84.78** | 89.78 / 90.28 / 82.42 | 90.30 / 90.82 / 84.24 | 5,360 / 1,661,024 | -979,781 / -5,228,587 |

**`F8_BGEM3_Full37` 配对显著性校验（`Pooled-27 HO`）：**

| `A vs B` | Metric | Mean A | Mean B | Diff | 95% CI | Raw `p` | **`p_holm`** | W/T/L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R2_bge_m3_cal_fragsed_q5 vs Q5_optimal` | AMI | 90.69 | 89.08 | +1.61 | `[+0.12, +3.08]` | 0.0772 | **0.3095** | 17/0/10 |
| `R2_bge_m3_cal_fragsed_q5 vs Q5_optimal` | NMI | 91.24 | 89.76 | +1.48 | `[+0.06, +2.90]` | 0.1056 | **0.4225** | 17/0/10 |
| `R2_bge_m3_cal_fragsed_q5 vs Q5_optimal` | ARI | 84.78 | 85.86 | -1.07 | `[-4.52, +2.10]` | 0.7676 | **1.0000** | 13/0/14 |
| `R2_bge_m3_def_fragsed_q5 vs Q5_optimal` | AMI | 90.12 | 89.08 | +1.04 | `[-0.78, +2.84]` | 0.3997 | **0.8702** | 13/0/14 |
| `R2_bge_m3_def_fragsed_q5 vs Q5_optimal` | NMI | 90.64 | 89.76 | +0.88 | `[-0.86, +2.63]` | 0.5303 | **1.0000** | 12/0/15 |
| `R2_bge_m3_def_fragsed_q5 vs Q5_optimal` | ARI | 84.67 | 85.86 | -1.19 | `[-4.88, +2.15]` | 0.8040 | **1.0000** | 11/0/16 |
| `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_step0` | AMI | 90.69 | 84.55 | +6.13 | `[+3.29, +9.10]` | 1.10e-04 | **0.0012** | 23/0/4 |
| `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_step0` | NMI | 91.24 | 85.67 | +5.57 | `[+2.89, +8.36]` | 1.43e-04 | **0.0016** | 23/0/4 |
| `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_step0` | ARI | 84.78 | 60.04 | +24.75 | `[+15.84, +34.02]` | 1.35e-05 | **1.48e-04** | 23/0/4 |
| `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_cosine_best` | AMI | 90.69 | 90.40 | +0.28 | `[-1.72, +2.25]` | 0.7857 | **0.8702** | 16/0/11 |
| `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_cosine_best` | NMI | 91.24 | 91.10 | +0.14 | `[-1.77, +2.01]` | 0.8779 | **1.0000** | 16/0/11 |
| `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_cosine_best` | ARI | 84.78 | 83.27 | +1.51 | `[-4.20, +7.37]` | 0.5619 | **1.0000** | 17/0/10 |
| `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_fragsed_e5` | AMI | 90.69 | 91.93 | -1.24 | `[-3.28, +0.70]` | 0.2901 | **0.8702** | 10/0/17 |
| `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_fragsed_e5` | NMI | 91.24 | 92.51 | -1.28 | `[-3.23, +0.58]` | 0.2386 | **0.7157** | 10/0/17 |
| `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_cal_fragsed_e5` | ARI | 84.78 | 86.60 | -1.81 | `[-8.56, +5.03]` | 0.5303 | **1.0000** | 12/0/15 |
| `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_def_fragsed_q5` | AMI | 90.69 | 90.12 | +0.56 | `[-0.46, +1.57]` | 0.0436 | **0.3049** | 20/0/7 |
| `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_def_fragsed_q5` | NMI | 91.24 | 90.64 | +0.59 | `[-0.41, +1.58]` | 0.0340 | **0.2380** | 20/0/7 |
| `R2_bge_m3_cal_fragsed_q5 vs R2_bge_m3_def_fragsed_q5` | ARI | 84.78 | 84.67 | +0.11 | `[-2.36, +1.99]` | 0.1225 | **0.8577** | 20/0/7 |
| `R2_bge_m3_cal_fragsed_e5 vs E5_reranker` | AMI | 91.93 | 87.51 | +4.42 | `[+1.90, +7.09]` | 0.0070 | **0.0630** | 18/0/9 |
| `R2_bge_m3_cal_fragsed_e5 vs E5_reranker` | NMI | 92.51 | 88.33 | +4.19 | `[+1.78, +6.75]` | 0.0070 | **0.0560** | 18/0/9 |
| `R2_bge_m3_cal_fragsed_e5 vs E5_reranker` | ARI | 86.60 | 79.97 | +6.62 | `[+0.48, +12.74]` | 0.0463 | **0.4164** | 17/0/10 |
| `R2_bge_m3_cal_fragsed_e5 vs Q5_optimal` | AMI | 91.93 | 89.08 | +2.85 | `[+0.52, +5.31]` | 0.0619 | **0.3095** | 16/0/11 |
| `R2_bge_m3_cal_fragsed_e5 vs Q5_optimal` | NMI | 92.51 | 89.76 | +2.75 | `[+0.51, +5.12]` | 0.0731 | **0.3657** | 16/0/11 |
| `R2_bge_m3_cal_fragsed_e5 vs Q5_optimal` | ARI | 86.60 | 85.86 | +0.74 | `[-5.27, +6.52]` | 0.2901 | **1.0000** | 17/0/10 |
| `R2_bge_m3_def_fragsed_e5 vs E5_reranker` | AMI | 91.10 | 87.51 | +3.59 | `[+1.07, +6.25]` | 0.0491 | **0.3049** | 16/0/11 |
| `R2_bge_m3_def_fragsed_e5 vs E5_reranker` | NMI | 91.67 | 88.33 | +3.34 | `[+0.90, +5.90]` | 0.0521 | **0.3125** | 16/0/11 |
| `R2_bge_m3_def_fragsed_e5 vs E5_reranker` | ARI | 85.07 | 79.97 | +5.10 | `[-1.16, +11.25]` | 0.1004 | **0.8033** | 17/0/10 |
| `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_step0` | AMI | 91.93 | 84.55 | +7.37 | `[+5.23, +9.62]` | 1.64e-06 | **1.97e-05** | 24/0/3 |
| `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_step0` | NMI | 92.51 | 85.67 | +6.85 | `[+4.83, +8.96]` | 1.64e-06 | **1.97e-05** | 24/0/3 |
| `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_step0` | ARI | 86.60 | 60.04 | +26.56 | `[+19.33, +34.21]` | 2.83e-07 | **3.40e-06** | 25/0/2 |
| `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | AMI | 91.93 | 90.40 | +1.52 | `[+0.16, +2.79]` | 0.0030 | **0.0297** | 22/0/5 |
| `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | NMI | 92.51 | 91.10 | +1.41 | `[+0.13, +2.61]` | 0.0030 | **0.0297** | 22/0/5 |
| `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | ARI | 86.60 | 83.27 | +3.33 | `[-1.88, +8.14]` | 0.0262 | **0.2623** | 19/0/8 |
| `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_def_fragsed_e5` | AMI | 91.93 | 91.10 | +0.82 | `[+0.24, +1.47]` | 0.0130 | **0.1041** | 19/0/8 |
| `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_def_fragsed_e5` | NMI | 92.51 | 91.67 | +0.85 | `[+0.31, +1.45]` | 0.0059 | **0.0535** | 20/0/7 |
| `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_def_fragsed_e5` | ARI | 86.60 | 85.07 | +1.52 | `[-0.20, +3.62]` | 0.2901 | **1.0000** | 17/0/10 |


## 9. 期刊审稿统计学稳健性、严格预算合规与单因素证据粒度审计 (`R3` / `F9`)

### 9.1 分语料效应量（`EN HO-16` / `FR HO-11`）与剔除 `Event2012 M_21`（`HO-26`）敏感性

| Scope | 对比组合 (`A vs B`) | Metric | Mean A | Mean B | Diff | 95% CI | Wilcoxon `p` | `r` / `dz` | W/T/L |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EN_HO16` | `Q5_optimal vs RagSEDE` | AMI | 92.19 | 89.06 | +3.13 | `[+0.92, +5.81]` | 0.0507 | +0.559 / +0.596 | 11/0/5 |
| `EN_HO16` | `Q5_optimal vs RagSEDE` | NMI | 92.96 | 90.06 | +2.89 | `[+0.86, +5.36]` | 0.0386 | +0.588 / +0.596 | 11/0/5 |
| `EN_HO16` | `Q5_optimal vs RagSEDE` | ARI | 89.61 | 78.31 | +11.30 | `[+2.81, +21.35]` | 0.1167 | +0.456 / +0.569 | 9/0/7 |
| `FR_HO11` | `Q5_optimal vs RagSEDE` | AMI | 84.55 | 73.27 | +11.28 | `[+8.18, +14.88]` | 9.77e-04 | +1.000 / +1.902 | 11/0/0 |
| `FR_HO11` | `Q5_optimal vs RagSEDE` | NMI | 85.11 | 74.91 | +10.20 | `[+7.28, +13.54]` | 9.77e-04 | +1.000 / +1.848 | 11/0/0 |
| `FR_HO11` | `Q5_optimal vs RagSEDE` | ARI | 80.40 | 59.09 | +21.31 | `[+13.92, +29.90]` | 9.77e-04 | +1.000 / +1.515 | 11/0/0 |
| `Pooled_26_NoM21` | `Q5_optimal vs RagSEDE` | AMI | 89.34 | 82.88 | +6.46 | `[+3.97, +9.22]` | 6.03e-05 | +0.829 / +0.932 | 21/0/5 |
| `Pooled_26_NoM21` | `Q5_optimal vs RagSEDE` | NMI | 89.99 | 84.12 | +5.88 | `[+3.59, +8.42]` | 4.41e-05 | +0.841 / +0.927 | 21/0/5 |
| `Pooled_26_NoM21` | `Q5_optimal vs RagSEDE` | ARI | 86.44 | 71.73 | +14.71 | `[+8.19, +21.98]` | 3.64e-04 | +0.755 / +0.811 | 19/0/7 |
| `EN_HO16` | `Q5_optimal vs HISEvent` | AMI | 92.19 | 82.50 | +9.69 | `[+6.96, +12.73]` | 3.05e-05 | +1.000 / +1.576 | 16/0/0 |
| `EN_HO16` | `Q5_optimal vs HISEvent` | NMI | 92.96 | 83.56 | +9.39 | `[+6.87, +12.20]` | 3.05e-05 | +1.000 / +1.646 | 16/0/0 |
| `EN_HO16` | `Q5_optimal vs HISEvent` | ARI | 89.61 | 64.19 | +25.42 | `[+16.06, +35.34]` | 9.16e-05 | +0.971 / +1.242 | 15/0/1 |
| `FR_HO11` | `Q5_optimal vs HISEvent` | AMI | 84.55 | 82.64 | +1.91 | `[-2.41, +6.28]` | 0.5195 | +0.242 / +0.250 | 7/0/4 |
| `FR_HO11` | `Q5_optimal vs HISEvent` | NMI | 85.11 | 83.27 | +1.84 | `[-2.41, +6.09]` | 0.6377 | +0.182 / +0.246 | 6/0/5 |
| `FR_HO11` | `Q5_optimal vs HISEvent` | ARI | 80.40 | 65.00 | +15.40 | `[+1.28, +29.45]` | 0.0830 | +0.606 / +0.618 | 7/0/4 |
| `Pooled_26_NoM21` | `Q5_optimal vs HISEvent` | AMI | 89.34 | 83.08 | +6.26 | `[+3.36, +9.19]` | 4.12e-04 | +0.749 / +0.808 | 22/0/4 |
| `Pooled_26_NoM21` | `Q5_optimal vs HISEvent` | NMI | 89.99 | 83.96 | +6.03 | `[+3.28, +8.80]` | 6.64e-04 | +0.727 / +0.817 | 21/0/5 |
| `Pooled_26_NoM21` | `Q5_optimal vs HISEvent` | ARI | 86.44 | 65.27 | +21.17 | `[+12.64, +29.84]` | 8.16e-05 | +0.818 / +0.924 | 21/0/5 |
| `EN_HO16` | `Q5_optimal vs RPLM_SED_d` | AMI | 92.19 | 85.81 | +6.38 | `[+4.92, +8.00]` | 3.05e-05 | +1.000 / +1.971 | 16/0/0 |
| `EN_HO16` | `Q5_optimal vs RPLM_SED_d` | NMI | 92.96 | 87.62 | +5.33 | `[+3.99, +6.62]` | 6.10e-05 | +0.985 / +1.909 | 15/0/1 |
| `EN_HO16` | `Q5_optimal vs RPLM_SED_d` | ARI | 89.61 | 81.88 | +7.73 | `[+2.63, +13.68]` | 0.0027 | +0.809 / +0.673 | 14/0/2 |
| `FR_HO11` | `Q5_optimal vs RPLM_SED_d` | AMI | 84.55 | 74.00 | +10.55 | `[+5.91, +14.50]` | 0.0029 | +0.939 / +1.386 | 10/0/1 |
| `FR_HO11` | `Q5_optimal vs RPLM_SED_d` | NMI | 85.11 | 74.91 | +10.20 | `[+5.49, +14.19]` | 0.0049 | +0.909 / +1.324 | 10/0/1 |
| `FR_HO11` | `Q5_optimal vs RPLM_SED_d` | ARI | 80.40 | 63.64 | +16.76 | `[+8.44, +24.52]` | 0.0098 | +0.849 / +1.189 | 9/0/2 |
| `Pooled_26_NoM21` | `Q5_optimal vs RPLM_SED_d` | AMI | 89.34 | 81.38 | +7.96 | `[+5.73, +10.12]` | 9.83e-07 | +0.949 / +1.373 | 25/0/1 |
| `Pooled_26_NoM21` | `Q5_optimal vs RPLM_SED_d` | NMI | 89.99 | 82.77 | +7.22 | `[+5.01, +9.46]` | 4.08e-06 | +0.914 / +1.232 | 24/0/2 |
| `Pooled_26_NoM21` | `Q5_optimal vs RPLM_SED_d` | ARI | 86.44 | 75.62 | +10.82 | `[+5.99, +15.82]` | 1.26e-04 | +0.801 / +0.830 | 22/0/4 |
| `EN_HO16` | `Q5_optimal vs IB_cosine_best` | AMI | 92.19 | 90.18 | +2.02 | `[-0.11, +4.66]` | 0.1591 | +0.412 / +0.396 | 10/0/6 |
| `EN_HO16` | `Q5_optimal vs IB_cosine_best` | NMI | 92.96 | 91.09 | +1.87 | `[-0.10, +4.32]` | 0.1591 | +0.412 / +0.395 | 10/0/6 |
| `EN_HO16` | `Q5_optimal vs IB_cosine_best` | ARI | 89.61 | 80.60 | +9.01 | `[+1.20, +18.01]` | 0.1046 | +0.471 / +0.505 | 11/0/5 |
| `FR_HO11` | `Q5_optimal vs IB_cosine_best` | AMI | 84.55 | 81.29 | +3.25 | `[-0.42, +7.49]` | 0.0674 | +0.636 / +0.470 | 9/0/2 |
| `FR_HO11` | `Q5_optimal vs IB_cosine_best` | NMI | 85.11 | 81.97 | +3.14 | `[-0.40, +7.24]` | 0.0674 | +0.636 / +0.469 | 9/0/2 |
| `FR_HO11` | `Q5_optimal vs IB_cosine_best` | ARI | 80.40 | 70.00 | +10.40 | `[-1.79, +23.09]` | 0.0830 | +0.606 / +0.473 | 8/0/3 |
| `Pooled_26_NoM21` | `Q5_optimal vs IB_cosine_best` | AMI | 89.34 | 86.90 | +2.44 | `[+0.33, +4.79]` | 0.0272 | +0.493 / +0.413 | 18/0/8 |
| `Pooled_26_NoM21` | `Q5_optimal vs IB_cosine_best` | NMI | 89.99 | 87.68 | +2.32 | `[+0.31, +4.55]` | 0.0236 | +0.504 / +0.412 | 18/0/8 |
| `Pooled_26_NoM21` | `Q5_optimal vs IB_cosine_best` | ARI | 86.44 | 77.44 | +9.00 | `[+1.90, +16.47]` | 0.0254 | +0.499 / +0.465 | 18/0/8 |
| `EN_HO16` | `Q5_optimal vs Step0_2DSE` | AMI | 92.19 | 83.98 | +8.22 | `[+5.22, +11.45]` | 1.53e-04 | +0.956 / +1.241 | 15/0/1 |
| `EN_HO16` | `Q5_optimal vs Step0_2DSE` | NMI | 92.96 | 85.59 | +7.36 | `[+4.63, +10.34]` | 1.53e-04 | +0.956 / +1.213 | 15/0/1 |
| `EN_HO16` | `Q5_optimal vs Step0_2DSE` | ARI | 89.61 | 57.79 | +31.82 | `[+21.00, +42.78]` | 1.53e-04 | +0.956 / +1.387 | 15/0/1 |
| `FR_HO11` | `Q5_optimal vs Step0_2DSE` | AMI | 84.55 | 76.08 | +8.47 | `[+4.77, +12.23]` | 0.0029 | +0.939 / +1.287 | 10/0/1 |
| `FR_HO11` | `Q5_optimal vs Step0_2DSE` | NMI | 85.11 | 77.16 | +7.95 | `[+4.39, +11.56]` | 0.0029 | +0.939 / +1.261 | 10/0/1 |
| `FR_HO11` | `Q5_optimal vs Step0_2DSE` | ARI | 80.40 | 51.82 | +28.58 | `[+17.42, +40.20]` | 0.0020 | +0.970 / +1.418 | 10/0/1 |
| `Pooled_26_NoM21` | `Q5_optimal vs Step0_2DSE` | AMI | 89.34 | 80.99 | +8.35 | `[+5.96, +10.91]` | 9.83e-07 | +0.949 / +1.265 | 24/0/2 |
| `Pooled_26_NoM21` | `Q5_optimal vs Step0_2DSE` | NMI | 89.99 | 82.35 | +7.64 | `[+5.39, +10.01]` | 9.83e-07 | +0.949 / +1.238 | 24/0/2 |
| `Pooled_26_NoM21` | `Q5_optimal vs Step0_2DSE` | ARI | 86.44 | 56.15 | +30.28 | `[+22.23, +38.56]` | 4.17e-07 | +0.966 / +1.382 | 24/0/2 |
| `EN_HO16` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | AMI | 90.73 | 90.12 | +0.61 | `[-1.22, +2.20]` | 0.2312 | +0.353 / +0.166 | 11/0/5 |
| `EN_HO16` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | NMI | 91.54 | 91.04 | +0.49 | `[-1.20, +1.96]` | 0.2312 | +0.353 / +0.144 | 11/0/5 |
| `EN_HO16` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | ARI | 83.59 | 84.21 | -0.63 | `[-7.70, +5.36]` | 0.5619 | +0.176 / -0.045 | 10/0/6 |
| `FR_HO11` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | AMI | 93.67 | 90.81 | +2.86 | `[+1.40, +4.73]` | 9.77e-04 | +1.000 / +0.951 | 11/0/0 |
| `FR_HO11` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | NMI | 93.93 | 91.18 | +2.75 | `[+1.36, +4.54]` | 9.77e-04 | +1.000 / +0.960 | 11/0/0 |
| `FR_HO11` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | ARI | 90.98 | 81.90 | +9.08 | `[+3.58, +15.83]` | 0.0049 | +0.909 / +0.833 | 9/0/2 |
| `Pooled_26_NoM21` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | AMI | 92.44 | 90.77 | +1.66 | `[+0.28, +2.97]` | 9.35e-04 | +0.709 / +0.472 | 22/0/4 |
| `Pooled_26_NoM21` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | NMI | 92.99 | 91.44 | +1.55 | `[+0.24, +2.79]` | 9.35e-04 | +0.709 / +0.466 | 22/0/4 |
| `Pooled_26_NoM21` | `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | ARI | 88.26 | 83.85 | +4.41 | `[-0.52, +9.04]` | 0.0067 | +0.595 / +0.354 | 19/0/7 |
| `EN_HO16` | `R3_Q5_B5k_strict vs RagSEDE` | AMI | 91.12 | 89.06 | +2.05 | `[+0.09, +3.92]` | 0.1167 | +0.456 / +0.502 | 11/0/5 |
| `EN_HO16` | `R3_Q5_B5k_strict vs RagSEDE` | NMI | 91.93 | 90.06 | +1.87 | `[+0.05, +3.60]` | 0.1167 | +0.456 / +0.493 | 10/0/6 |
| `EN_HO16` | `R3_Q5_B5k_strict vs RagSEDE` | ARI | 85.72 | 78.31 | +7.40 | `[-1.01, +15.38]` | 0.2114 | +0.368 / +0.426 | 9/0/7 |
| `FR_HO11` | `R3_Q5_B5k_strict vs RagSEDE` | AMI | 84.12 | 73.27 | +10.85 | `[+7.62, +14.29]` | 9.77e-04 | +1.000 / +1.834 | 11/0/0 |
| `FR_HO11` | `R3_Q5_B5k_strict vs RagSEDE` | NMI | 84.76 | 74.91 | +9.85 | `[+6.82, +13.05]` | 9.77e-04 | +1.000 / +1.774 | 11/0/0 |
| `FR_HO11` | `R3_Q5_B5k_strict vs RagSEDE` | ARI | 81.88 | 59.09 | +22.79 | `[+14.59, +31.45]` | 0.0020 | +0.970 / +1.517 | 10/0/1 |
| `Pooled_26_NoM21` | `R3_Q5_B5k_strict vs RagSEDE` | AMI | 88.51 | 82.88 | +5.63 | `[+3.21, +8.23]` | 2.82e-04 | +0.766 / +0.847 | 21/0/5 |
| `Pooled_26_NoM21` | `R3_Q5_B5k_strict vs RagSEDE` | NMI | 89.23 | 84.12 | +5.11 | `[+2.89, +7.52]` | 3.21e-04 | +0.761 / +0.835 | 20/0/6 |
| `Pooled_26_NoM21` | `R3_Q5_B5k_strict vs RagSEDE` | ARI | 84.72 | 71.73 | +12.99 | `[+6.27, +19.75]` | 0.0022 | +0.664 / +0.726 | 18/0/8 |

### 9.2 流内时间自相关稳健性：`Moving-Block Bootstrap (L=2, 3)` 与连续 3 日删窗检定 (`Pooled-27 HO`)

| 对比组合 (`A vs B`) | Metric | Diff | IID 95% CI | MBB ($L=2$) 95% CI | MBB ($L=3$) 95% CI | Leave-3-Out `min Diff` / `max p` (All $p<0.05$?) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q5_optimal vs RagSEDE` | AMI | +6.45 | `[+4.07, +9.07]` | `[+4.86, +8.28]` | `[+4.74, +8.41]` | `+5.29` / `2.39e-04` (`True`) |
| `Q5_optimal vs RagSEDE` | NMI | +5.87 | `[+3.70, +8.30]` | `[+4.39, +7.56]` | `[+4.28, +7.68]` | `+4.83` / `1.75e-04` (`True`) |
| `Q5_optimal vs RagSEDE` | ARI | +15.38 | `[+9.07, +22.30]` | `[+10.39, +20.86]` | `[+10.07, +21.72]` | `+13.34` / `0.0014` (`True`) |
| `Q5_optimal vs HISEvent` | AMI | +6.52 | `[+3.69, +9.41]` | `[+4.21, +8.82]` | `[+4.21, +8.82]` | `+5.66` / `0.0012` (`True`) |
| `Q5_optimal vs HISEvent` | NMI | +6.32 | `[+3.58, +9.05]` | `[+4.07, +8.54]` | `[+4.09, +8.52]` | `+5.48` / `0.0020` (`True`) |
| `Q5_optimal vs HISEvent` | ARI | +21.34 | `[+13.08, +29.86]` | `[+14.29, +28.66]` | `[+14.18, +28.64]` | `+18.93` / `2.78e-04` (`True`) |
| `Q5_optimal vs RPLM_SED_d` | AMI | +8.08 | `[+5.96, +10.19]` | `[+6.63, +9.49]` | `[+6.66, +9.32]` | `+7.27` / `3.93e-06` (`True`) |
| `Q5_optimal vs RPLM_SED_d` | NMI | +7.32 | `[+5.17, +9.44]` | `[+5.77, +8.78]` | `[+5.76, +8.71]` | `+6.39` / `1.63e-05` (`True`) |
| `Q5_optimal vs RPLM_SED_d` | ARI | +11.41 | `[+6.62, +16.23]` | `[+7.99, +15.09]` | `[+8.15, +14.75]` | `+9.44` / `4.94e-04` (`True`) |
| `Q5_optimal vs IB_cosine_best` | AMI | +2.52 | `[+0.48, +4.74]` | `[+0.47, +4.71]` | `[+0.35, +4.79]` | `+1.64` / `0.0787` (`False`) |
| `Q5_optimal vs IB_cosine_best` | NMI | +2.39 | `[+0.45, +4.50]` | `[+0.43, +4.49]` | `[+0.32, +4.54]` | `+1.54` / `0.0691` (`False`) |
| `Q5_optimal vs IB_cosine_best` | ARI | +9.58 | `[+2.60, +16.62]` | `[+3.28, +16.26]` | `[+2.85, +16.61]` | `+6.98` / `0.0738` (`False`) |
| `Q5_optimal vs Step0_2DSE` | AMI | +8.32 | `[+5.95, +10.82]` | `[+6.12, +10.62]` | `[+6.00, +10.69]` | `+7.70` / `3.93e-06` (`True`) |
| `Q5_optimal vs Step0_2DSE` | NMI | +7.60 | `[+5.40, +9.93]` | `[+5.52, +9.77]` | `[+5.41, +9.83]` | `+7.05` / `3.93e-06` (`True`) |
| `Q5_optimal vs Step0_2DSE` | ARI | +30.50 | `[+22.55, +38.65]` | `[+24.12, +37.10]` | `[+23.58, +37.65]` | `+28.10` / `1.67e-06` (`True`) |
| `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | AMI | +1.52 | `[+0.16, +2.79]` | `[+0.24, +2.74]` | `[+0.17, +2.73]` | `+1.19` / `0.0126` (`True`) |
| `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | NMI | +1.41 | `[+0.13, +2.61]` | `[+0.21, +2.56]` | `[+0.15, +2.54]` | `+1.09` / `0.0126` (`True`) |
| `R2_bge_m3_cal_fragsed_e5 vs R2_bge_m3_cal_cosine_best` | ARI | +3.33 | `[-1.88, +8.14]` | `[-1.46, +7.85]` | `[-1.85, +8.00]` | `+1.97` / `0.0951` (`False`) |
| `R3_Q5_B5k_strict vs RagSEDE` | AMI | +5.64 | `[+3.33, +8.12]` | `[+4.18, +7.11]` | `[+3.98, +7.19]` | `+4.50` / `0.0012` (`True`) |
| `R3_Q5_B5k_strict vs RagSEDE` | NMI | +5.12 | `[+2.99, +7.42]` | `[+3.74, +6.50]` | `[+3.55, +6.59]` | `+4.10` / `0.0014` (`True`) |
| `R3_Q5_B5k_strict vs RagSEDE` | ARI | +13.67 | `[+6.94, +20.26]` | `[+8.38, +18.65]` | `[+7.97, +18.98]` | `+11.54` / `0.0072` (`True`) |

### 9.3 逐块预算单位与超限合规明细 (`tokens/block`, Full-37)

| `sys_id` | Regime | Unit | Cap $B$ | 37-Block Total Tok | Blocks Over (`n/37`) | Sum Overshoot | Max Block Tok |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q5_B5k` | `soft_postcall` | `tokens/block` | 5,000 | 182,871 | **30 / 37** | 4,348 | 5,342 |
| `Q5_B10k` | `soft_postcall` | `tokens/block` | 10,000 | 313,303 | **18 / 37** | 2,840 | 10,290 |
| `Q5_B20k_sr10` | `soft_postcall` | `tokens/block` | 20,000 | 414,593 | **3 / 37** | 905 | 20,384 |
| `R3_Q5_B5k_strict` | `strict_precall` | `tokens/block` | 5,000 | 158,720 | **0 / 37** | 0 | 4,651 |
| `R3_Q5_B10k_strict` | `strict_precall` | `tokens/block` | 10,000 | 288,152 | **0 / 37** | 0 | 9,630 |
| `R3_Q5_B20k_strict` | `strict_precall` | `tokens/block` | 20,000 | 386,008 | **0 / 37** | 0 | 19,522 |
| `Q5_post_pair_B5000` | `soft_postcall` | `tokens/block` | 5,000 | 190,002 | **36 / 37** | 5,002 | 5,262 |
| `Q5_post_pair_B10000` | `soft_postcall` | `tokens/block` | 10,000 | 374,746 | **37 / 37** | 4,746 | 10,259 |
| `Q5_post_pair_B20000` | `soft_postcall` | `tokens/block` | 20,000 | 744,174 | **37 / 37** | 4,174 | 20,273 |
| `Q5_post_pair_dsu_B5000` | `soft_postcall` | `tokens/block` | 5,000 | 177,917 | **29 / 37** | 3,864 | 5,254 |
| `Q5_post_pair_dsu_B10000` | `soft_postcall` | `tokens/block` | 10,000 | 277,174 | **13 / 37** | 1,810 | 10,204 |
| `Q5_post_pair_dsu_B20000` | `soft_postcall` | `tokens/block` | 20,000 | 298,886 | **0 / 37** | 0 | 17,645 |
| `Q5_post_pair_dsu_nocl_B5000` | `soft_postcall` | `tokens/block` | 5,000 | 188,426 | **36 / 37** | 5,256 | 5,238 |
| `Q5_post_pair_dsu_nocl_B10000` | `soft_postcall` | `tokens/block` | 10,000 | 329,429 | **22 / 37** | 3,316 | 10,262 |
| `Q5_post_pair_dsu_nocl_B20000` | `soft_postcall` | `tokens/block` | 20,000 | 480,513 | **6 / 37** | 984 | 20,255 |
| `P0_4b_post_pair_e5_B5000` | `soft_postcall` | `tokens/block` | 5,000 | 188,281 | **37 / 37** | 3,281 | 5,219 |
| `P0_4b_post_pair_e5_B10000` | `soft_postcall` | `tokens/block` | 10,000 | 374,120 | **37 / 37** | 4,120 | 10,230 |
| `P0_4b_post_pair_e5_B20000` | `soft_postcall` | `tokens/block` | 20,000 | 744,051 | **37 / 37** | 4,051 | 20,245 |
| `R2_pair_dsu_e5_B5000` | `soft_postcall` | `tokens/block` | 5,000 | 170,981 | **25 / 37** | 2,712 | 5,226 |
| `R2_pair_dsu_e5_B10000` | `soft_postcall` | `tokens/block` | 10,000 | 256,719 | **9 / 37** | 981 | 10,184 |
| `R2_pair_dsu_e5_B20000` | `soft_postcall` | `tokens/block` | 20,000 | 276,501 | **0 / 37** | 0 | 15,364 |
| `R2_pair_dsu_nocl_e5_B5000` | `soft_postcall` | `tokens/block` | 5,000 | 184,801 | **32 / 37** | 3,850 | 5,251 |
| `R2_pair_dsu_nocl_e5_B10000` | `soft_postcall` | `tokens/block` | 10,000 | 311,055 | **21 / 37** | 3,111 | 10,242 |
| `R2_pair_dsu_nocl_e5_B20000` | `soft_postcall` | `tokens/block` | 20,000 | 443,237 | **8 / 37** | 931 | 20,194 |
| `R3_ev_med2_B10k` | `strict_precall` | `tokens/block` | 10,000 | 253,879 | **0 / 37** | 0 | 9,685 |
| `R3_ev_med2_B5k` | `strict_precall` | `tokens/block` | 5,000 | 154,532 | **0 / 37** | 0 | 4,657 |
| `R3_ev_med1_B10k` | `strict_precall` | `tokens/block` | 10,000 | 231,886 | **0 / 37** | 0 | 9,631 |
| `R3_ev_med1_B5k` | `strict_precall` | `tokens/block` | 5,000 | 148,703 | **0 / 37** | 0 | 4,710 |
| `R3_ev_boundary_B10k` | `strict_precall` | `tokens/block` | 10,000 | 207,428 | **0 / 37** | 0 | 9,698 |
| `R3_ev_boundary_B5k` | `strict_precall` | `tokens/block` | 5,000 | 146,078 | **0 / 37** | 0 | 4,699 |
| `R3_ev_random_B10k` | `strict_precall` | `tokens/block` | 10,000 | 230,842 | **0 / 37** | 0 | 9,650 |
| `R3_ev_random_B5k` | `strict_precall` | `tokens/block` | 5,000 | 148,738 | **0 / 37** | 0 | 4,678 |

### 9.4 代表帖选取策略消融（证据视图对比 `R3_ev_*`, 固定 `2D-SE` / 无 Split / `utility` / `k=1` / `CleanConstraintDSU`）

| Evidence Arm (`sys_id`) | Budget | `Event2012` Full | `Event2018` Full | **`P27 HO` Macro** | `P27 HO` Micro | `P37 Full` | Calls | Tokens (`over`) | Shown % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2-Medoid Fragment (`kw=0`) (`R3_ev_med2_unb`) | Unbounded | 91.86 / 92.55 / 88.27 | 83.10 / 83.60 / 78.39 | **89.03 / 89.67 / 85.90** | 87.69 / 88.28 / 84.23 | 88.07 / 88.68 / 84.00 | 1,064 | 341,661 (unb) | 2.13% |
| 1-Medoid Centroid (`kw=0`) (`R3_ev_med1_unb`) | Unbounded | 91.17 / 91.91 / 85.59 | 80.62 / 81.17 / 73.97 | **87.63 / 88.33 / 82.20** | 85.49 / 86.15 / 78.35 | 86.61 / 87.27 / 80.56 | 1,039 | 260,235 (unb) | 1.09% |
| 1-Boundary Post Pair (`max cos`) (`R3_ev_boundary_unb`) | Unbounded | 90.03 / 90.83 / 84.53 | 60.04 / 60.96 / 36.72 | **79.33 / 80.25 / 65.43** | 75.42 / 76.29 / 58.94 | 77.06 / 77.91 / 63.85 | 860 | 215,512 (unb) | 1.67% |
| 1-Random Post Pair (`seed=42`) (`R3_ev_random_unb`) | Unbounded | 90.22 / 90.99 / 84.69 | 77.53 / 78.15 / 67.78 | **86.55 / 87.28 / 79.86** | 84.37 / 85.07 / 76.07 | 84.74 / 85.44 / 77.38 | 1,054 | 265,911 (unb) | 2.08% |
| 2-Medoid Fragment (`kw=0`) (`R3_ev_med2_B10k`) | `B=10,000` (strict) | 91.44 / 92.15 / 87.65 | 82.85 / 83.39 / 78.18 | **88.96 / 89.62 / 85.85** | 87.56 / 88.16 / 84.12 | 87.73 / 88.37 / 83.55 | 811 | 253,879 (0) | 1.89% |
| 1-Medoid Centroid (`kw=0`) (`R3_ev_med1_B10k`) | `B=10,000` (strict) | 91.02 / 91.78 / 85.37 | 80.50 / 81.07 / 73.90 | **87.59 / 88.30 / 82.17** | 85.42 / 86.10 / 78.33 | 86.47 / 87.15 / 80.41 | 928 | 231,886 (0) | 1.03% |
| 1-Boundary Post Pair (`max cos`) (`R3_ev_boundary_B10k`) | `B=10,000` (strict) | 90.00 / 90.81 / 84.40 | 61.18 / 62.10 / 37.80 | **80.02 / 80.93 / 66.07** | 76.79 / 77.65 / 60.21 | 77.54 / 78.39 / 64.25 | 826 | 207,428 (0) | 1.61% |
| 1-Random Post Pair (`seed=42`) (`R3_ev_random_B10k`) | `B=10,000` (strict) | 90.18 / 90.96 / 84.67 | 77.71 / 78.36 / 67.82 | **86.56 / 87.30 / 79.87** | 84.40 / 85.12 / 76.09 | 84.79 / 85.51 / 77.38 | 916 | 230,842 (0) | 1.82% |
| 2-Medoid Fragment (`kw=0`) (`R3_ev_med2_B5k`) | `B=5,000` (strict) | 89.87 / 90.67 / 83.94 | 82.44 / 83.04 / 78.73 | **88.73 / 89.44 / 85.62** | 87.33 / 88.00 / 84.22 | 86.66 / 87.37 / 81.69 | 511 | 154,532 (0) | 1.41% |
| 1-Medoid Centroid (`kw=0`) (`R3_ev_med1_B5k`) | `B=5,000` (strict) | 89.21 / 90.06 / 81.19 | 81.25 / 81.87 / 75.06 | **87.47 / 88.23 / 81.42** | 85.27 / 86.01 / 77.41 | 85.77 / 86.52 / 78.54 | 609 | 148,703 (0) | 0.82% |
| 1-Boundary Post Pair (`max cos`) (`R3_ev_boundary_B5k`) | `B=5,000` (strict) | 88.05 / 88.95 / 79.96 | 73.26 / 74.07 / 55.85 | **83.76 / 84.63 / 72.35** | 81.66 / 82.49 / 68.30 | 81.66 / 82.52 / 69.53 | 589 | 146,078 (0) | 1.17% |
| 1-Random Post Pair (`seed=42`) (`R3_ev_random_B5k`) | `B=5,000` (strict) | 89.43 / 90.25 / 83.25 | 80.12 / 80.78 / 72.39 | **87.11 / 87.87 / 81.11** | 84.88 / 85.63 / 77.27 | 85.41 / 86.16 / 78.55 | 602 | 148,738 (0) | 1.21% |

**`F9_Journal_Controlled` 配对 Holm-Bonferroni 检定 (`Pooled-27 HO`)：**

| `A vs B` | Metric | Mean A | Mean B | Diff | 95% CI | Raw `p` | **`p_holm`** | W/T/L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R3_Q5_B5k_strict vs RagSEDE` | AMI | 88.26 | 82.63 | +5.64 | `[+3.33, +8.12]` | 1.62e-04 | **0.0026** | 22/0/5 |
| `R3_Q5_B5k_strict vs RagSEDE` | NMI | 89.01 | 83.89 | +5.12 | `[+2.99, +7.42]` | 1.84e-04 | **0.0029** | 21/0/6 |
| `R3_Q5_B5k_strict vs RagSEDE` | ARI | 84.16 | 70.48 | +13.67 | `[+6.94, +20.26]` | 0.0013 | **0.0199** | 19/0/8 |
| `R3_Q5_B5k_strict vs Step0_2DSE` | AMI | 88.26 | 80.76 | +7.51 | `[+5.68, +9.38]` | 2.09e-07 | **4.59e-06** | 25/0/2 |
| `R3_Q5_B5k_strict vs Step0_2DSE` | NMI | 89.01 | 82.16 | +6.85 | `[+5.14, +8.62]` | 2.83e-07 | **6.23e-06** | 25/0/2 |
| `R3_Q5_B5k_strict vs Step0_2DSE` | ARI | 84.16 | 55.35 | +28.80 | `[+22.34, +35.33]` | 7.45e-08 | **1.64e-06** | 26/0/1 |
| `R3_Q5_B10k_strict vs RagSEDE` | AMI | 88.97 | 82.63 | +6.34 | `[+4.02, +8.90]` | 1.35e-05 | **2.83e-04** | 22/0/5 |
| `R3_Q5_B10k_strict vs RagSEDE` | NMI | 89.65 | 83.89 | +5.76 | `[+3.63, +8.12]` | 1.14e-05 | **2.38e-04** | 23/0/4 |
| `R3_Q5_B10k_strict vs RagSEDE` | ARI | 85.73 | 70.48 | +15.25 | `[+8.97, +22.13]` | 1.43e-04 | **0.0028** | 20/0/7 |
| `R3_Q5_B20k_strict vs RagSEDE` | AMI | 89.06 | 82.63 | +6.43 | `[+4.09, +9.01]` | 1.35e-05 | **2.83e-04** | 22/0/5 |
| `R3_Q5_B20k_strict vs RagSEDE` | NMI | 89.72 | 83.89 | +5.83 | `[+3.68, +8.21]` | 1.14e-05 | **2.38e-04** | 23/0/4 |
| `R3_Q5_B20k_strict vs RagSEDE` | ARI | 85.85 | 70.48 | +15.37 | `[+9.09, +22.27]` | 1.43e-04 | **0.0028** | 20/0/7 |
| `R3_Q5_B5k_strict vs Q5_B5k` | AMI | 88.26 | 88.57 | -0.30 | `[-0.76, -0.01]` | 0.0329 | **0.1318** | 6/8/13 |
| `R3_Q5_B5k_strict vs Q5_B5k` | NMI | 89.01 | 89.30 | -0.29 | `[-0.72, -0.01]` | 0.0176 | **0.0879** | 6/8/13 |
| `R3_Q5_B5k_strict vs Q5_B5k` | ARI | 84.16 | 85.11 | -0.95 | `[-2.71, -0.01]` | 0.0141 | **0.0910** | 6/8/13 |
| `R3_Q5_B10k_strict vs Q5_B10k` | AMI | 88.97 | 88.96 | +0.00 | `[-0.04, +0.05]` | 0.6475 | **1.0000** | 7/9/11 |
| `R3_Q5_B10k_strict vs Q5_B10k` | NMI | 89.65 | 89.65 | -0.00 | `[-0.04, +0.05]` | 0.3491 | **0.6982** | 7/9/11 |
| `R3_Q5_B10k_strict vs Q5_B10k` | ARI | 85.73 | 85.71 | +0.02 | `[-0.06, +0.12]` | 0.1701 | **0.3402** | 5/9/13 |
| `R3_Q5_B20k_strict vs Q5_B20k_sr10` | AMI | 89.06 | 89.05 | +0.01 | `[-0.03, +0.06]` | 0.9133 | **1.0000** | 8/9/10 |
| `R3_Q5_B20k_strict vs Q5_B20k_sr10` | NMI | 89.72 | 89.71 | +0.00 | `[-0.04, +0.05]` | 0.5277 | **0.6982** | 8/9/10 |
| `R3_Q5_B20k_strict vs Q5_B20k_sr10` | ARI | 85.85 | 85.83 | +0.02 | `[-0.06, +0.13]` | 0.1841 | **0.3402** | 5/9/13 |
| `R3_ev_med2_unb vs R3_ev_med1_unb` | AMI | 89.03 | 87.63 | +1.40 | `[+0.56, +2.34]` | 0.0090 | **0.0562** | 13/7/7 |
| `R3_ev_med2_unb vs R3_ev_med1_unb` | NMI | 89.67 | 88.33 | +1.34 | `[+0.53, +2.27]` | 0.0090 | **0.0562** | 13/7/7 |
| `R3_ev_med2_unb vs R3_ev_med1_unb` | ARI | 85.90 | 82.20 | +3.70 | `[+1.41, +6.34]` | 0.0072 | **0.0578** | 14/7/6 |
| `R3_ev_med2_unb vs R3_ev_boundary_unb` | AMI | 89.03 | 79.33 | +9.70 | `[+5.52, +14.33]` | 2.35e-05 | **4.46e-04** | 23/1/3 |
| `R3_ev_med2_unb vs R3_ev_boundary_unb` | NMI | 89.67 | 80.25 | +9.42 | `[+5.35, +13.95]` | 2.35e-05 | **4.46e-04** | 23/1/3 |
| `R3_ev_med2_unb vs R3_ev_boundary_unb` | ARI | 85.90 | 65.43 | +20.47 | `[+11.78, +29.52]` | 1.32e-04 | **0.0028** | 21/1/5 |
| `R3_ev_med2_unb vs R3_ev_random_unb` | AMI | 89.03 | 86.55 | +2.48 | `[+1.04, +3.95]` | 0.0033 | **0.0330** | 19/5/3 |
| `R3_ev_med2_unb vs R3_ev_random_unb` | NMI | 89.67 | 87.28 | +2.39 | `[+1.02, +3.80]` | 0.0030 | **0.0297** | 19/5/3 |
| `R3_ev_med2_unb vs R3_ev_random_unb` | ARI | 85.90 | 79.86 | +6.04 | `[+1.47, +10.74]` | 0.0130 | **0.0910** | 18/5/4 |
| `R3_ev_med1_unb vs R3_ev_boundary_unb` | AMI | 87.63 | 79.33 | +8.30 | `[+4.28, +12.78]` | 2.85e-04 | **0.0043** | 20/3/4 |
| `R3_ev_med1_unb vs R3_ev_boundary_unb` | NMI | 88.33 | 80.25 | +8.08 | `[+4.17, +12.44]` | 2.28e-04 | **0.0034** | 20/3/4 |
| `R3_ev_med1_unb vs R3_ev_boundary_unb` | ARI | 82.20 | 65.43 | +16.76 | `[+8.28, +25.64]` | 0.0012 | **0.0199** | 18/3/6 |
| `R3_ev_boundary_unb vs R3_ev_random_unb` | AMI | 79.33 | 86.55 | -7.22 | `[-11.29, -3.38]` | 5.98e-04 | **0.0072** | 6/0/21 |
| `R3_ev_boundary_unb vs R3_ev_random_unb` | NMI | 80.25 | 87.28 | -7.03 | `[-11.01, -3.31]` | 5.98e-04 | **0.0072** | 6/0/21 |
| `R3_ev_boundary_unb vs R3_ev_random_unb` | ARI | 65.43 | 79.86 | -14.43 | `[-22.60, -5.81]` | 0.0017 | **0.0219** | 6/0/21 |
| `R3_ev_med2_B10k vs R3_ev_med1_B10k` | AMI | 88.96 | 87.59 | +1.37 | `[+0.57, +2.27]` | 0.0080 | **0.0562** | 13/7/7 |
| `R3_ev_med2_B10k vs R3_ev_med1_B10k` | NMI | 89.62 | 88.30 | +1.32 | `[+0.54, +2.20]` | 0.0080 | **0.0562** | 13/7/7 |
| `R3_ev_med2_B10k vs R3_ev_med1_B10k` | ARI | 85.85 | 82.17 | +3.67 | `[+1.42, +6.28]` | 0.0064 | **0.0578** | 14/7/6 |
| `R3_ev_med2_B10k vs R3_ev_boundary_B10k` | AMI | 88.96 | 80.02 | +8.95 | `[+5.29, +12.99]` | 2.35e-05 | **4.46e-04** | 23/1/3 |
| `R3_ev_med2_B10k vs R3_ev_boundary_B10k` | NMI | 89.62 | 80.93 | +8.69 | `[+5.13, +12.61]` | 2.35e-05 | **4.46e-04** | 23/1/3 |
| `R3_ev_med2_B10k vs R3_ev_boundary_B10k` | ARI | 85.85 | 66.07 | +19.78 | `[+11.49, +28.28]` | 1.32e-04 | **0.0028** | 21/1/5 |
| `R3_ev_med2_B10k vs R3_ev_random_B10k` | AMI | 88.96 | 86.56 | +2.40 | `[+1.00, +3.81]` | 0.0033 | **0.0330** | 19/5/3 |
| `R3_ev_med2_B10k vs R3_ev_random_B10k` | NMI | 89.62 | 87.30 | +2.31 | `[+0.97, +3.67]` | 0.0033 | **0.0297** | 19/5/3 |
| `R3_ev_med2_B10k vs R3_ev_random_B10k` | ARI | 85.85 | 79.87 | +5.98 | `[+1.44, +10.64]` | 0.0130 | **0.0910** | 18/5/4 |
| `R3_ev_med1_B10k vs R3_ev_boundary_B10k` | AMI | 87.59 | 80.02 | +7.57 | `[+4.00, +11.62]` | 2.85e-04 | **0.0043** | 20/3/4 |
| `R3_ev_med1_B10k vs R3_ev_boundary_B10k` | NMI | 88.30 | 80.93 | +7.37 | `[+3.91, +11.30]` | 2.28e-04 | **0.0034** | 20/3/4 |
| `R3_ev_med1_B10k vs R3_ev_boundary_B10k` | ARI | 82.17 | 66.07 | +16.11 | `[+7.87, +24.59]` | 0.0012 | **0.0199** | 18/3/6 |
| `R3_ev_boundary_B10k vs R3_ev_random_B10k` | AMI | 80.02 | 86.56 | -6.55 | `[-10.17, -3.13]` | 5.98e-04 | **0.0072** | 6/0/21 |
| `R3_ev_boundary_B10k vs R3_ev_random_B10k` | NMI | 80.93 | 87.30 | -6.38 | `[-9.90, -3.06]` | 5.98e-04 | **0.0072** | 6/0/21 |
| `R3_ev_boundary_B10k vs R3_ev_random_B10k` | ARI | 66.07 | 79.87 | -13.80 | `[-21.75, -5.45]` | 0.0017 | **0.0219** | 6/0/21 |
| `R3_ev_med2_B5k vs R3_ev_med1_B5k` | AMI | 88.73 | 87.47 | +1.26 | `[+0.26, +2.58]` | 0.0429 | **0.1318** | 11/9/7 |
| `R3_ev_med2_B5k vs R3_ev_med1_B5k` | NMI | 89.44 | 88.23 | +1.21 | `[+0.26, +2.49]` | 0.0475 | **0.1426** | 11/9/7 |
| `R3_ev_med2_B5k vs R3_ev_med1_B5k` | ARI | 85.62 | 81.42 | +4.20 | `[+0.95, +8.39]` | 0.0854 | **0.2562** | 11/9/7 |
| `R3_ev_med2_B5k vs R3_ev_boundary_B5k` | AMI | 88.73 | 83.76 | +4.98 | `[+3.09, +6.94]` | 7.84e-05 | **0.0013** | 22/1/4 |
| `R3_ev_med2_B5k vs R3_ev_boundary_B5k` | NMI | 89.44 | 84.63 | +4.81 | `[+3.00, +6.71]` | 7.84e-05 | **0.0013** | 22/1/4 |
| `R3_ev_med2_B5k vs R3_ev_boundary_B5k` | ARI | 85.62 | 72.35 | +13.27 | `[+7.75, +18.95]` | 3.26e-04 | **0.0055** | 21/1/5 |
| `R3_ev_med2_B5k vs R3_ev_random_B5k` | AMI | 88.73 | 87.11 | +1.63 | `[+0.21, +3.11]` | 0.0262 | **0.1308** | 17/5/5 |
| `R3_ev_med2_B5k vs R3_ev_random_B5k` | NMI | 89.44 | 87.87 | +1.58 | `[+0.23, +2.99]` | 0.0262 | **0.1046** | 17/5/5 |
| `R3_ev_med2_B5k vs R3_ev_random_B5k` | ARI | 85.62 | 81.11 | +4.51 | `[-0.14, +9.37]` | 0.0459 | **0.1835** | 16/5/6 |
| `R3_ev_med1_B5k vs R3_ev_boundary_B5k` | AMI | 87.47 | 83.76 | +3.72 | `[+1.86, +5.72]` | 5.46e-04 | **0.0071** | 20/3/4 |
| `R3_ev_med1_B5k vs R3_ev_boundary_B5k` | NMI | 88.23 | 84.63 | +3.60 | `[+1.81, +5.52]` | 4.91e-04 | **0.0064** | 20/3/4 |
| `R3_ev_med1_B5k vs R3_ev_boundary_B5k` | ARI | 81.42 | 72.35 | +9.07 | `[+3.38, +14.83]` | 0.0030 | **0.0326** | 18/3/6 |
| `R3_ev_boundary_B5k vs R3_ev_random_B5k` | AMI | 83.76 | 87.11 | -3.35 | `[-5.73, -1.04]` | 0.0046 | **0.0369** | 7/0/20 |
| `R3_ev_boundary_B5k vs R3_ev_random_B5k` | NMI | 84.63 | 87.87 | -3.24 | `[-5.51, -1.04]` | 0.0046 | **0.0369** | 7/0/20 |
| `R3_ev_boundary_B5k vs R3_ev_random_B5k` | ARI | 72.35 | 81.11 | -8.77 | `[-15.32, -1.86]` | 0.0042 | **0.0423** | 6/0/21 |

