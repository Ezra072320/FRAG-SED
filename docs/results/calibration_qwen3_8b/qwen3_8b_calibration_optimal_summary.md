# FRAG-SED x `Qwen/Qwen3-8B` (API) Hyperparameter Calibration & Optimal Search Report

- **Dev-10 Stage-1 Anchor (`M_01..M_05`)**: `Q1_inclusive_nokw` (Dev-10 composite=`80.507`, AMI/NMI/ARI=`82.88/83.54/74.39`)
- **Stage-2 Per-Factor Combined Candidate**: `{'prompt_style': 'inclusive_story', 'max_medoids': 1, 'max_keywords': 0, 'k': 1, 'tau_lo': 0.55, 'm_split': 8, 'delta': 0.12, 'enable_split': True, 'use_cannot_link': True}`
- **Final Dev-10 Selected Winner (`final_dev_winner_id`)**: `Q2_k1` -> `{'prompt_style': 'inclusive_story', 'max_medoids': 2, 'max_keywords': 0, 'k': 1, 'tau_lo': 0.5, 'm_split': 8, 'delta': 0.12, 'enable_split': True, 'use_cannot_link': True}`

## 1. Dev-10 Stage 1: Baseline vs Prompt Rubrics & Medoids-Only (`M_01..M_05`)

| Exp ID | Setting | Dev-10 Score | Dev-10 (AMI/NMI/ARI) | EN Dev (AMI/NMI/ARI) | FR Dev (AMI/NMI/ARI) | Calls (Sp/Acc -> Mg/Ops) | Dev Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q0_step0_2dse` | Step 0 only (2D-SE, B=0) | 66.213 | 72.72/73.92/46.37 | 78.68/80.06/56.66 | 66.75/67.78/36.08 | 0 (0/0 -> 0/0) | 0 |
| `Q1_base_default` | Baseline strict (2M+5KW) | 75.285 | 78.13/79.11/65.51 | 81.97/83.09/67.62 | 74.29/75.13/63.40 | 529 (240/195 -> 289/84) | 236,260 |
| `Q1_strict_nokw` | strict (2M+0KW, clean headers) | 74.202 | 77.30/78.35/63.26 | 81.22/82.42/66.06 | 73.39/74.27/60.46 | 558 (240/202 -> 318/69) | 216,622 |
| `Q1_balanced_def` | balanced_subevent (2M+5KW) | 80.070 | 82.20/82.91/73.44 | 84.63/85.49/71.91 | 79.77/80.32/74.98 | 411 (240/125 -> 171/141) | 182,355 |
| `Q1_balanced_nokw` | balanced_subevent (2M+0KW) | 79.383 | 81.92/82.64/71.78 | 85.95/86.80/72.19 | 77.89/78.48/71.38 | 401 (240/118 -> 161/145) | 156,698 |
| `Q1_asym_nokw` | asymmetric (2M+0KW) | 79.902 | 82.55/83.23/72.45 | 86.78/87.58/72.86 | 78.31/78.87/72.03 | 399 (240/103 -> 159/151) | 153,280 |
| `Q1_inclusive_nokw` | inclusive_story (2M+0KW) | 80.507 | 82.88/83.54/74.39 | 86.15/86.93/73.55 | 79.61/80.14/75.23 | 399 (240/85 -> 159/161) | 145,386 |

## 2.max_medoids: Dev-10 One-Factor Synergy around `Q1_inclusive_nokw`

| Exp ID | Setting | Dev-10 Score | Dev-10 (AMI/NMI/ARI) | EN Dev (AMI/NMI/ARI) | FR Dev (AMI/NMI/ARI) | Calls (Sp/Acc -> Mg/Ops) | Dev Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q2_med1` | Anchor + max_medoids=1 | 81.326 | 83.57/84.20/77.47 | 87.49/88.24/77.82 | 79.66/80.15/77.13 | 380 (240/78 -> 140/164) | 106,467 |
| `Q1_inclusive_nokw` | inclusive_story (2M+0KW) | 80.507 | 82.88/83.54/74.39 | 86.15/86.93/73.55 | 79.61/80.14/75.23 | 399 (240/85 -> 159/161) | 145,386 |
| `Q2_med3` | Anchor + max_medoids=3 | 80.252 | 82.90/83.53/73.67 | 87.37/88.11/75.64 | 78.42/78.96/71.70 | 388 (240/87 -> 148/155) | 168,948 |

## 2.k: Dev-10 One-Factor Synergy around `Q1_inclusive_nokw`

| Exp ID | Setting | Dev-10 Score | Dev-10 (AMI/NMI/ARI) | EN Dev (AMI/NMI/ARI) | FR Dev (AMI/NMI/ARI) | Calls (Sp/Acc -> Mg/Ops) | Dev Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q2_k1` | Anchor + k=1 | 83.709 | 86.08/86.62/80.39 | 91.22/91.82/85.37 | 80.94/81.42/75.41 | 568 (240/85 -> 328/174) | 175,263 |
| `Q2_k2` | Anchor + k=2 | 81.807 | 83.45/84.06/78.28 | 89.10/89.75/84.81 | 77.80/78.37/71.75 | 479 (240/85 -> 239/160) | 163,491 |
| `Q1_inclusive_nokw` | inclusive_story (2M+0KW) | 80.507 | 82.88/83.54/74.39 | 86.15/86.93/73.55 | 79.61/80.14/75.23 | 399 (240/85 -> 159/161) | 145,386 |
| `Q2_k6` | Anchor + k=6 | 80.288 | 82.49/83.11/74.89 | 87.70/88.38/80.23 | 77.27/77.85/69.54 | 371 (240/85 -> 131/160) | 137,273 |

## 2.tau_lo: Dev-10 One-Factor Synergy around `Q1_inclusive_nokw`

| Exp ID | Setting | Dev-10 Score | Dev-10 (AMI/NMI/ARI) | EN Dev (AMI/NMI/ARI) | FR Dev (AMI/NMI/ARI) | Calls (Sp/Acc -> Mg/Ops) | Dev Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q2_tau0p40` | Anchor + tau_lo=0.40 | 80.486 | 83.04/83.64/75.09 | 86.85/87.56/74.03 | 79.24/79.72/76.14 | 530 (240/85 -> 290/214) | 213,295 |
| `Q2_tau0p45` | Anchor + tau_lo=0.45 | 80.205 | 82.61/83.26/74.67 | 85.88/86.64/73.08 | 79.35/79.87/76.27 | 461 (240/85 -> 221/184) | 176,290 |
| `Q1_inclusive_nokw` | inclusive_story (2M+0KW) | 80.507 | 82.88/83.54/74.39 | 86.15/86.93/73.55 | 79.61/80.14/75.23 | 399 (240/85 -> 159/161) | 145,386 |
| `Q2_tau0p55` | Anchor + tau_lo=0.55 | 80.532 | 82.61/83.29/74.67 | 85.44/86.26/72.82 | 79.78/80.32/76.52 | 360 (240/85 -> 120/138) | 126,077 |

## 2.m_split: Dev-10 One-Factor Synergy around `Q1_inclusive_nokw`

| Exp ID | Setting | Dev-10 Score | Dev-10 (AMI/NMI/ARI) | EN Dev (AMI/NMI/ARI) | FR Dev (AMI/NMI/ARI) | Calls (Sp/Acc -> Mg/Ops) | Dev Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q1_inclusive_nokw` | inclusive_story (2M+0KW) | 80.507 | 82.88/83.54/74.39 | 86.15/86.93/73.55 | 79.61/80.14/75.23 | 399 (240/85 -> 159/161) | 145,386 |
| `Q2_ms16` | Anchor + m_split=16 | 79.279 | 81.93/82.60/71.95 | 86.16/86.94/73.55 | 77.71/78.27/70.35 | 360 (203/75 -> 157/159) | 134,026 |
| `Q2_ms32` | Anchor + m_split=32 | 79.080 | 81.84/82.50/71.44 | 86.22/86.99/73.57 | 77.45/78.01/69.31 | 300 (143/61 -> 157/158) | 117,252 |

## 2.delta: Dev-10 One-Factor Synergy around `Q1_inclusive_nokw`

| Exp ID | Setting | Dev-10 Score | Dev-10 (AMI/NMI/ARI) | EN Dev (AMI/NMI/ARI) | FR Dev (AMI/NMI/ARI) | Calls (Sp/Acc -> Mg/Ops) | Dev Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q1_inclusive_nokw` | inclusive_story (2M+0KW) | 80.507 | 82.88/83.54/74.39 | 86.15/86.93/73.55 | 79.61/80.14/75.23 | 399 (240/85 -> 159/161) | 145,386 |
| `Q2_d0p18` | Anchor + delta=0.18 | 80.244 | 82.75/83.41/73.88 | 86.15/86.93/73.56 | 79.36/79.89/74.20 | 376 (219/80 -> 157/159) | 138,217 |
| `Q2_d0p24` | Anchor + delta=0.24 | 79.722 | 82.40/83.05/73.84 | 86.16/86.94/73.56 | 78.63/79.16/74.12 | 344 (191/75 -> 153/161) | 128,442 |

## 2.enable_split: Dev-10 One-Factor Synergy around `Q1_inclusive_nokw`

| Exp ID | Setting | Dev-10 Score | Dev-10 (AMI/NMI/ARI) | EN Dev (AMI/NMI/ARI) | FR Dev (AMI/NMI/ARI) | Calls (Sp/Acc -> Mg/Ops) | Dev Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q1_inclusive_nokw` | inclusive_story (2M+0KW) | 80.507 | 82.88/83.54/74.39 | 86.15/86.93/73.55 | 79.61/80.14/75.23 | 399 (240/85 -> 159/161) | 145,386 |
| `Q2_wo_split` | Anchor w/o Step 1 Split | 78.647 | 81.73/82.37/71.50 | 86.04/86.79/73.43 | 77.42/77.94/69.56 | 148 (0/0 -> 148/145) | 71,287 |

## 3. Dev-10 Global Leaderboard (All Stage 1–2b Candidates)

| Rank | Exp ID | Setting | Dev-10 Score | Dev-10 (AMI/NMI/ARI) | EN Dev (AMI/NMI/ARI) | FR Dev (AMI/NMI/ARI) | Calls (Sp/Acc -> Mg/Ops) | Dev Tokens |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| #1 | `Q2_k1` | Anchor + k=1 | 83.709 | 86.08/86.62/80.39 | 91.22/91.82/85.37 | 80.94/81.42/75.41 | 568 (240/85 -> 328/174) | 175,263 |
| #2 | `Q2_k2` | Anchor + k=2 | 81.807 | 83.45/84.06/78.28 | 89.10/89.75/84.81 | 77.80/78.37/71.75 | 479 (240/85 -> 239/160) | 163,491 |
| #3 | `Q3_opt_combined_dev` | Combined Dev Guard (inclusive_story,med=1,kw=0,k=1,tau=0.55,ms=8,d=0.12) | 81.369 | 83.91/84.54/76.19 | 89.66/90.36/81.76 | 78.15/78.71/70.63 | 493 (240/78 -> 253/160) | 122,541 |
| #4 | `Q2_med1` | Anchor + max_medoids=1 | 81.326 | 83.57/84.20/77.47 | 87.49/88.24/77.82 | 79.66/80.15/77.13 | 380 (240/78 -> 140/164) | 106,467 |
| #5 | `Q2_tau0p55` | Anchor + tau_lo=0.55 | 80.532 | 82.61/83.29/74.67 | 85.44/86.26/72.82 | 79.78/80.32/76.52 | 360 (240/85 -> 120/138) | 126,077 |
| #6 | `Q1_inclusive_nokw` | inclusive_story (2M+0KW) | 80.507 | 82.88/83.54/74.39 | 86.15/86.93/73.55 | 79.61/80.14/75.23 | 399 (240/85 -> 159/161) | 145,386 |
| #7 | `Q2_tau0p40` | Anchor + tau_lo=0.40 | 80.486 | 83.04/83.64/75.09 | 86.85/87.56/74.03 | 79.24/79.72/76.14 | 530 (240/85 -> 290/214) | 213,295 |
| #8 | `Q2_k6` | Anchor + k=6 | 80.288 | 82.49/83.11/74.89 | 87.70/88.38/80.23 | 77.27/77.85/69.54 | 371 (240/85 -> 131/160) | 137,273 |
| #9 | `Q2_med3` | Anchor + max_medoids=3 | 80.252 | 82.90/83.53/73.67 | 87.37/88.11/75.64 | 78.42/78.96/71.70 | 388 (240/87 -> 148/155) | 168,948 |
| #10 | `Q2_d0p18` | Anchor + delta=0.18 | 80.244 | 82.75/83.41/73.88 | 86.15/86.93/73.56 | 79.36/79.89/74.20 | 376 (219/80 -> 157/159) | 138,217 |
| #11 | `Q2_tau0p45` | Anchor + tau_lo=0.45 | 80.205 | 82.61/83.26/74.67 | 85.88/86.64/73.08 | 79.35/79.87/76.27 | 461 (240/85 -> 221/184) | 176,290 |
| #12 | `Q1_balanced_def` | balanced_subevent (2M+5KW) | 80.070 | 82.20/82.91/73.44 | 84.63/85.49/71.91 | 79.77/80.32/74.98 | 411 (240/125 -> 171/141) | 182,355 |

## 4. Full-37 Validation & Bounded Budget Frontier (`M_01..M_21` + `M_01..M_16`)

| Exp ID | Setting | EN2012 Full (AMI/NMI/ARI) | FR2018 Full (AMI/NMI/ARI) | Pooled-27 HO (AMI/NMI/ARI) | Pooled-37 Full (AMI/NMI/ARI) | 3-Mean | Calls (Sp/Mg) | Tokens (Prompt+Comp) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q0_step0_2dse_full37` | Step 0 only (2D-SE, B=0) | 82.72/84.27/57.52 | 73.16/74.23/46.90 | 80.76/82.16/55.35 | 78.59/79.93/52.93 | 70.48 | 0 (0/0) | 0 (0+0) |
| `Q5_base_default_full37` | Baseline strict (2M+5KW, k=4, tau=0.50, ms=8, d=0.12) | 86.36/87.63/72.49 | 78.39/79.30/66.71 | 84.68/85.85/71.65 | 82.91/84.03/69.99 | 78.98 | 1712 (881/831) | 731,452 (722,309+9,143) |
| `Q5_optimal_full37` | Optimal (inclusive_story,med=2,kw=0,k=1,tau=0.50,ms=8,d=0.12) | 91.96/92.69/88.60 | 83.42/83.96/78.84 | 89.08/89.76/85.86 | 88.27/88.91/84.38 | 87.19 | 2041 (881/1160) | 628,306 (616,995+11,311) |
| `Q5_opt_B5000` | Optimal B=5,000 (sr=0.20) | 89.79/90.60/83.59 | 82.00/82.65/77.98 | 88.57/89.30/85.11 | 86.42/87.16/81.17 | 84.92 | 609 (144/465) | 182,871 (179,473+3,398) |
| `Q5_opt_B10000` | Optimal B=10,000 (sr=0.20) | 91.38/92.11/87.60 | 82.72/83.30/77.95 | 88.96/89.65/85.71 | 87.63/88.30/83.43 | 86.45 | 1026 (277/749) | 313,303 (307,638+5,665) |
| `Q5_opt_B20000` | Optimal B=20,000 (sr=0.20) | 91.87/92.59/88.38 | 83.14/83.68/78.36 | 89.03/89.71/85.79 | 88.09/88.74/84.05 | 86.96 | 1568 (529/1039) | 485,793 (477,164+8,629) |
| `Q5_opt_B20000_sr10` | Optimal B=20,000 (sr=0.10) | 91.90/92.60/88.39 | 83.13/83.66/78.41 | 89.05/89.71/85.83 | 88.11/88.74/84.07 | 86.97 | 1320 (277/1043) | 414,593 (407,388+7,205) |

## 5. Zero-Token Cross-Day Longitudinal Linking (`M_06+`)

| Dataset | Partition Source | Linking Mode | tau_proto | G-ARI | G-AMI | G-Micro-B3 | G-Macro-B3 | G-Tail-B3 | Pred Events |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Event2018` | `Step0_2DSE` | `no_link` | 0.85 | 27.51 | 75.67 | 43.93 | 58.41 | 43.96 | 423 |
| `Event2018` | `Step0_2DSE` | `proto_only` | 0.80 | 43.25 | 77.58 | 59.93 | 65.47 | 42.33 | 274 |
| `Event2018` | `Step0_2DSE` | `proto_only` | 0.85 | 44.14 | 78.90 | 60.42 | 67.86 | 43.23 | 293 |
| `Event2018` | `Step0_2DSE` | `proto_only` | 0.90 | 41.25 | 79.15 | 59.74 | 68.43 | 43.25 | 310 |
| `Event2018` | `Step0_2DSE` | `proto_attr_only` | 0.85 | 46.90 | 79.24 | 61.54 | 67.91 | 43.14 | 286 |
| `Event2018` | `Step0_2DSE` | `oracle_band` | 0.85 | 48.54 | 80.47 | 62.89 | 69.53 | 44.18 | 280 |
| `Event2018` | `Q5_base_default_full37` | `no_link` | 0.85 | 40.72 | 78.51 | 52.82 | 61.83 | 53.77 | 541 |
| `Event2018` | `Q5_base_default_full37` | `proto_only` | 0.80 | 62.98 | 81.81 | 70.47 | 71.87 | 54.64 | 394 |
| `Event2018` | `Q5_base_default_full37` | `proto_only` | 0.85 | 64.09 | 82.82 | 71.16 | 73.00 | 54.97 | 410 |
| `Event2018` | `Q5_base_default_full37` | `proto_only` | 0.90 | 62.52 | 82.78 | 70.45 | 73.20 | 54.43 | 424 |
| `Event2018` | `Q5_base_default_full37` | `proto_attr_only` | 0.85 | 64.63 | 82.97 | 71.65 | 73.02 | 54.93 | 407 |
| `Event2018` | `Q5_base_default_full37` | `oracle_band` | 0.85 | 66.30 | 83.85 | 72.60 | 74.38 | 55.50 | 401 |
| `Event2018` | `Q5_optimal_full37` | `no_link` | 0.85 | 48.69 | 80.80 | 60.68 | 62.12 | 51.07 | 333 |
| `Event2018` | `Q5_optimal_full37` | `proto_only` | 0.80 | 63.14 | 83.54 | 74.62 | 69.30 | 52.18 | 219 |
| `Event2018` | `Q5_optimal_full37` | `proto_only` | 0.85 | 67.32 | 84.53 | 75.80 | 69.93 | 52.28 | 226 |
| `Event2018` | `Q5_optimal_full37` | `proto_only` | 0.90 | 66.49 | 84.28 | 74.25 | 70.46 | 51.75 | 240 |
| `Event2018` | `Q5_optimal_full37` | `proto_attr_only` | 0.85 | 68.83 | 84.78 | 76.50 | 70.19 | 52.19 | 223 |
| `Event2018` | `Q5_optimal_full37` | `oracle_band` | 0.85 | 70.92 | 85.62 | 77.94 | 71.75 | 52.60 | 221 |
| `Event2012` | `Step0_2DSE` | `no_link` | 0.85 | 36.74 | 85.04 | 63.61 | 66.39 | 57.05 | 1066 |
| `Event2012` | `Step0_2DSE` | `proto_only` | 0.80 | 38.67 | 85.78 | 69.99 | 68.89 | 56.19 | 849 |
| `Event2012` | `Step0_2DSE` | `proto_only` | 0.85 | 39.69 | 86.41 | 70.57 | 71.05 | 58.26 | 886 |
| `Event2012` | `Step0_2DSE` | `proto_only` | 0.90 | 39.43 | 86.29 | 69.53 | 70.91 | 57.31 | 931 |
| `Event2012` | `Step0_2DSE` | `proto_attr_only` | 0.85 | 39.17 | 86.15 | 70.40 | 70.49 | 56.19 | 865 |
| `Event2012` | `Step0_2DSE` | `oracle_band` | 0.85 | 40.16 | 86.85 | 71.23 | 73.40 | 57.65 | 864 |
| `Event2012` | `Q5_base_default_full37` | `no_link` | 0.85 | 52.65 | 87.63 | 71.15 | 68.25 | 61.45 | 1307 |
| `Event2012` | `Q5_base_default_full37` | `proto_only` | 0.80 | 51.24 | 88.25 | 76.28 | 71.61 | 61.80 | 1075 |
| `Event2012` | `Q5_base_default_full37` | `proto_only` | 0.85 | 52.73 | 88.69 | 76.71 | 72.47 | 64.70 | 1110 |
| `Event2012` | `Q5_base_default_full37` | `proto_only` | 0.90 | 53.01 | 88.79 | 76.27 | 72.82 | 62.47 | 1167 |
| `Event2012` | `Q5_base_default_full37` | `proto_attr_only` | 0.85 | 52.02 | 88.48 | 76.44 | 72.51 | 64.45 | 1092 |
| `Event2012` | `Q5_base_default_full37` | `oracle_band` | 0.85 | 55.58 | 89.52 | 78.32 | 75.41 | 63.91 | 1081 |
| `Event2012` | `Q5_optimal_full37` | `no_link` | 0.85 | 87.03 | 91.43 | 81.13 | 68.36 | 61.40 | 1014 |
| `Event2012` | `Q5_optimal_full37` | `proto_only` | 0.80 | 80.62 | 91.93 | 83.89 | 71.32 | 61.74 | 803 |
| `Event2012` | `Q5_optimal_full37` | `proto_only` | 0.85 | 83.71 | 92.30 | 84.60 | 71.72 | 64.68 | 835 |
| `Event2012` | `Q5_optimal_full37` | `proto_only` | 0.90 | 84.36 | 92.34 | 84.14 | 72.44 | 62.49 | 889 |
| `Event2012` | `Q5_optimal_full37` | `proto_attr_only` | 0.85 | 81.21 | 92.08 | 84.26 | 71.81 | 64.06 | 817 |
| `Event2012` | `Q5_optimal_full37` | `oracle_band` | 0.85 | 86.94 | 93.31 | 86.43 | 75.09 | 63.88 | 813 |
