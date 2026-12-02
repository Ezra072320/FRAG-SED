# FRAG-SED x `jaredpalmer/kev-9b` (Laya Calibrated Configuration) Experiment Report

## 1. Experimental Setup & Inherited Laya Hyperparameters

- **Decision Model**: `jaredpalmer/kev-9b` (`Qwen/Qwen3.5-9B-Base` + LoRA r=16 + `PointerHead`)
- **Runtime GPU / Precision**: `Tesla T4` (`15.64 GB` VRAM) | `precision_tag=nf4_bf16` | calibrated `temperature=2.1936` | `completion_tokens=0`
- **Inherited Laya Optimal Shared Hyperparameters (Zero Re-Ablation)**:
  - `question_mode = "score"`, `prompt_style = "event"`, `state_style = "clean"`, `use_rotation = False`
  - `max_medoids = 1`, `max_keywords = 0` (Medoids-Only clean headers)
  - `match_threshold = 0.70`, `tau_lo = 0.70`, `k = 2`
  - Evaluated variants: `K1_laya_opt_wo_split` (`enable_split=False`), `K2_laya_opt_unified` (`m_split=32, delta=0.18`), `K3_laya_opt_hysteresis` (`m_split=32, delta=0.18, split_threshold=0.35`)
- **Best Kev-9B Configuration (Pooled-37 3-Mean)**: `K1_laya_opt_wo_split` (Pooled-37 AMI/NMI/ARI=`83.07/84.04/68.87`, Pooled-27 HO=`84.98/85.99/71.24`)

## 2. Full-37 & Held-Out Summary vs Laya Archived Reference

| Exp ID | Setting | EN2012 Full (AMI/NMI/ARI) | FR2018 Full (AMI/NMI/ARI) | Pooled-27 HO (AMI/NMI/ARI) | Pooled-37 Full (AMI/NMI/ARI) | 3-Mean | Calls (Sp/Mg) | Input Tokens | Wall(s) | Probs p25/p50/p75 (EN / FR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `K0_step0_2dse` | Step 0 only (2D-SE, B=0) | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 78.62 / 79.96 / 53.08 | 70.55 | 0 (0/0) | 0 | 7.4 | - / - |
| `K1_laya_opt_wo_split` | Laya Global #1 (score/event/clean, med=1, kw=0, thr=0.70, tau=0.70, k=2, w/o Split) | 87.00 / 88.08 / 71.74 | 77.92 / 78.73 / 65.10 | 84.98 / 85.99 / 71.24 | 83.07 / 84.04 / 68.87 | 78.66 | 292 (0/292) | 56,919 | 499.0 | 0.49/0.75/0.87 / 0.18/0.44/0.70 |
| `K2_laya_opt_unified` | Laya Dev-10 Unified (score/event/clean, med=1, kw=0, thr=0.70, ms=32, d=0.18, tau=0.70, k=2) | 86.67 / 87.84 / 71.27 | 78.04 / 78.92 / 65.99 | 84.71 / 85.79 / 70.82 | 82.94 / 83.98 / 68.99 | 78.64 | 737 (447/290) | 105,563 | 910.1 | 0.31/0.58/0.81 / 0.16/0.41/0.69 |
| `K3_laya_opt_hysteresis` | Laya Hysteresis (score/event/clean, med=1, kw=0, thr=0.70, st=0.35, ms=32, d=0.18, tau=0.70, k=2) | 86.96 / 88.08 / 71.73 | 77.93 / 78.78 / 65.03 | 84.95 / 85.99 / 71.18 | 83.06 / 84.06 / 68.83 | 78.65 | 740 (447/293) | 106,422 | 79.4 | 0.31/0.59/0.81 / 0.16/0.41/0.69 |
| `L4_opt_wo_split (Laya ref)` | laya-multilingual Global #1 (score/event/clean, w/o Split) | 86.01 / 87.20 / 69.48 | 75.27 / 76.20 / 54.35 | 83.38 / 84.50 / 64.80 | 81.36 / 82.44 / 62.94 | 75.58 | 335 (0/335) | 79,831 | - | - |
| `L5_optimal_unified (Laya ref)` | laya-multilingual Dev-10 Unified (ms=32, d=0.18, tau=0.70, k=2) | 85.55 / 86.86 / 69.02 | 75.12 / 76.14 / 53.96 | 83.04 / 84.27 / 64.41 | 81.04 / 82.22 / 62.51 | 75.26 | 788 (447/341) | 139,514 | - | - |
| `L5_optimal_hysteresis (Laya ref)` | laya-multilingual Hysteresis (ms=32, d=0.18, st=0.35, tau=0.70, k=2) | 85.89 / 87.12 / 69.28 | 75.12 / 76.10 / 53.79 | 83.29 / 84.45 / 64.64 | 81.23 / 82.35 / 62.58 | 75.39 | 785 (447/338) | 139,598 | - | - |

## 3. Error Transition & Safety Audit

| Exp ID | Dataset | `delta_AMI` (vs Step 0) | Net FS Reduction | Net FM Reduction | Split Accepted / Calls | Merge Ops / Calls | Shown % | Trunc Pairs / Parse Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `K1_laya_opt_wo_split` | `Event2018` | +4.75 | +4,328,227 | -617,714 | 0 / 0 | 79 / 175 | 0.51% | 0 / 0 |
| `K1_laya_opt_wo_split` | `Event2012` | +4.23 | +4,350,287 | -39,861 | 0 / 0 | 101 / 117 | 0.57% | 0 / 0 |
| `K2_laya_opt_unified` | `Event2018` | +4.87 | +5,048,490 | -569,126 | 132 / 170 | 80 / 173 | 1.06% | 0 / 0 |
| `K2_laya_opt_unified` | `Event2012` | +3.90 | +4,289,685 | -22,141 | 190 / 277 | 101 / 117 | 1.59% | 0 / 0 |
| `K3_laya_opt_hysteresis` | `Event2018` | +4.76 | +4,289,697 | -593,686 | 85 / 170 | 78 / 175 | 1.06% | 0 / 0 |
| `K3_laya_opt_hysteresis` | `Event2012` | +4.20 | +4,334,054 | -25,126 | 106 / 277 | 101 / 118 | 1.60% | 0 / 0 |

## 4. Per-Block Breakdown for Best Kev-9B Configuration (`K1_laya_opt_wo_split`)

### 4.1 Event2018

| Block | N | K* | K_0 | K_f | AMI | NMI | ARI | Split (calls/acc) | Merge (calls/ops) | Input Tokens |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M_01` | 5356 | 22 | 45 | 34 | 73.85 | 74.38 | 61.50 | 0 / 0 | 13 / 11 | 3,187 |
| `M_02` | 3186 | 19 | 52 | 46 | 64.73 | 65.88 | 41.66 | 0 / 0 | 16 / 6 | 3,611 |
| `M_03` | 2644 | 15 | 31 | 27 | 70.81 | 71.47 | 48.41 | 0 / 0 | 10 / 4 | 2,498 |
| `M_04` | 3179 | 19 | 38 | 31 | 69.27 | 70.11 | 55.59 | 0 / 0 | 17 / 7 | 4,260 |
| `M_05` | 2662 | 27 | 35 | 32 | 85.04 | 85.69 | 74.32 | 0 / 0 | 5 / 3 | 1,155 |
| `M_06` | 4200 | 26 | 40 | 33 | 80.83 | 81.39 | 75.74 | 0 / 0 | 9 / 7 | 1,812 |
| `M_07` | 3454 | 23 | 41 | 37 | 77.72 | 78.40 | 51.43 | 0 / 0 | 11 / 4 | 2,566 |
| `M_08` | 2257 | 25 | 32 | 32 | 83.64 | 84.51 | 68.53 | 0 / 0 | 7 / 0 | 1,515 |
| `M_09` | 3669 | 31 | 40 | 32 | 78.77 | 79.57 | 72.88 | 0 / 0 | 9 / 8 | 2,211 |
| `M_10` | 2385 | 32 | 39 | 37 | 84.33 | 85.26 | 82.84 | 0 / 0 | 7 / 2 | 1,474 |
| `M_11` | 2802 | 31 | 46 | 36 | 86.83 | 87.48 | 86.22 | 0 / 0 | 7 / 10 | 1,429 |
| `M_12` | 2927 | 29 | 44 | 43 | 84.91 | 85.64 | 76.35 | 0 / 0 | 3 / 1 | 374 |
| `M_13` | 4884 | 28 | 51 | 44 | 72.74 | 73.66 | 69.10 | 0 / 0 | 39 / 7 | 9,488 |
| `M_14` | 3065 | 26 | 32 | 29 | 80.11 | 80.82 | 72.94 | 0 / 0 | 10 / 3 | 2,351 |
| `M_15` | 2411 | 25 | 32 | 26 | 85.37 | 85.88 | 76.78 | 0 / 0 | 8 / 6 | 1,280 |
| `M_16` | 1107 | 14 | 26 | 26 | 67.77 | 69.50 | 27.39 | 0 / 0 | 4 / 0 | 630 |

### 4.2 Event2012

| Block | N | K* | K_0 | K_f | AMI | NMI | ARI | Split (calls/acc) | Merge (calls/ops) | Input Tokens |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M_01` | 8722 | 41 | 182 | 161 | 46.56 | 48.66 | 12.19 | 0 / 0 | 20 / 21 | 3,238 |
| `M_02` | 1491 | 30 | 66 | 63 | 94.47 | 94.98 | 92.81 | 0 / 0 | 2 / 3 | 342 |
| `M_03` | 1835 | 33 | 57 | 53 | 95.59 | 95.95 | 96.07 | 0 / 0 | 4 / 4 | 512 |
| `M_04` | 2010 | 38 | 61 | 59 | 87.92 | 89.11 | 56.24 | 0 / 0 | 6 / 2 | 696 |
| `M_05` | 1834 | 30 | 61 | 57 | 90.84 | 91.54 | 85.95 | 0 / 0 | 4 / 4 | 553 |
| `M_06` | 1276 | 44 | 48 | 44 | 95.07 | 95.69 | 95.96 | 0 / 0 | 2 / 4 | 442 |
| `M_07` | 5278 | 57 | 106 | 102 | 71.02 | 73.02 | 24.39 | 0 / 0 | 6 / 4 | 1,029 |
| `M_08` | 1560 | 53 | 59 | 57 | 95.65 | 96.25 | 93.20 | 0 / 0 | 2 / 2 | 235 |
| `M_09` | 1363 | 38 | 52 | 50 | 91.16 | 92.26 | 68.16 | 0 / 0 | 3 / 2 | 291 |
| `M_10` | 1096 | 33 | 49 | 47 | 94.80 | 95.40 | 93.61 | 0 / 0 | 3 / 2 | 335 |
| `M_11` | 1232 | 30 | 45 | 38 | 89.63 | 90.68 | 70.74 | 0 / 0 | 6 / 7 | 1,109 |
| `M_12` | 3237 | 42 | 85 | 80 | 93.15 | 93.65 | 91.39 | 0 / 0 | 5 / 5 | 663 |
| `M_13` | 1972 | 40 | 73 | 67 | 87.00 | 88.19 | 74.59 | 0 / 0 | 5 / 6 | 867 |
| `M_14` | 2956 | 43 | 80 | 75 | 91.82 | 92.39 | 87.15 | 0 / 0 | 4 / 5 | 531 |
| `M_15` | 2549 | 42 | 77 | 71 | 77.65 | 79.58 | 37.00 | 0 / 0 | 16 / 6 | 2,245 |
| `M_16` | 910 | 27 | 38 | 32 | 95.29 | 95.72 | 96.02 | 0 / 0 | 5 / 6 | 791 |
| `M_17` | 2676 | 35 | 72 | 66 | 90.00 | 90.64 | 77.80 | 0 / 0 | 6 / 6 | 1,004 |
| `M_18` | 1887 | 32 | 66 | 63 | 87.93 | 88.89 | 74.04 | 0 / 0 | 5 / 3 | 572 |
| `M_19` | 1399 | 28 | 49 | 44 | 89.18 | 90.05 | 70.54 | 0 / 0 | 5 / 5 | 588 |
| `M_20` | 893 | 34 | 81 | 81 | 83.89 | 87.02 | 62.71 | 0 / 0 | 3 / 0 | 383 |
| `M_21` | 2411 | 33 | 86 | 82 | 78.30 | 80.08 | 45.98 | 0 / 0 | 5 / 4 | 652 |

## 5. Zero-Token Cross-Day Longitudinal Linking (`M_06+`)

| Dataset | Source | Linking Mode | tau_proto | G-AMI | G-ARI | G-Micro-B3 | G-Macro-B3 | G-Tail-B3 | Pred Events |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Event2018` | `K1_laya_opt_wo_split` | `no_link` | 0.85 | 78.59 | 41.34 | 53.22 | 60.38 | 43.79 | 375 |
| `Event2018` | `K1_laya_opt_wo_split` | `proto_only` | 0.80 | 82.10 | 63.98 | 70.65 | 68.30 | 42.21 | 240 |
| `Event2018` | `K1_laya_opt_wo_split` | `proto_only` | 0.85 | 82.84 | 64.90 | 71.03 | 70.23 | 42.94 | 258 |
| `Event2018` | `K1_laya_opt_wo_split` | `proto_only` | 0.90 | 82.72 | 64.06 | 70.82 | 70.56 | 42.94 | 269 |
| `Event2018` | `K1_laya_opt_wo_split` | `proto_attr_only` | 0.85 | 83.31 | 67.03 | 72.12 | 70.30 | 42.94 | 254 |
| `Event2018` | `K1_laya_opt_wo_split` | `oracle_band` | 0.85 | 83.61 | 66.51 | 72.25 | 71.49 | 44.04 | 245 |
| `Event2018` | `K2_laya_opt_unified` | `no_link` | 0.85 | 78.46 | 41.08 | 52.93 | 62.13 | 54.94 | 461 |
| `Event2018` | `K2_laya_opt_unified` | `proto_only` | 0.80 | 82.24 | 64.40 | 70.78 | 70.69 | 55.50 | 320 |
| `Event2018` | `K2_laya_opt_unified` | `proto_only` | 0.85 | 82.69 | 64.70 | 70.80 | 72.58 | 56.22 | 338 |
| `Event2018` | `K2_laya_opt_unified` | `proto_only` | 0.90 | 82.56 | 63.84 | 70.57 | 72.79 | 55.68 | 351 |
| `Event2018` | `K2_laya_opt_unified` | `proto_attr_only` | 0.85 | 83.16 | 66.85 | 71.91 | 72.62 | 56.22 | 333 |
| `Event2018` | `K2_laya_opt_unified` | `oracle_band` | 0.85 | 83.46 | 66.33 | 72.06 | 73.74 | 56.78 | 326 |
| `Event2018` | `K3_laya_opt_hysteresis` | `no_link` | 0.85 | 78.55 | 41.15 | 53.06 | 62.29 | 54.94 | 432 |
| `Event2018` | `K3_laya_opt_hysteresis` | `proto_only` | 0.80 | 82.24 | 64.44 | 70.77 | 70.79 | 55.27 | 291 |
| `Event2018` | `K3_laya_opt_hysteresis` | `proto_only` | 0.85 | 82.80 | 64.80 | 70.93 | 72.72 | 56.22 | 310 |
| `Event2018` | `K3_laya_opt_hysteresis` | `proto_only` | 0.90 | 82.67 | 63.94 | 70.71 | 72.94 | 55.68 | 322 |
| `Event2018` | `K3_laya_opt_hysteresis` | `proto_attr_only` | 0.85 | 83.26 | 66.95 | 72.04 | 72.76 | 56.22 | 305 |
| `Event2018` | `K3_laya_opt_hysteresis` | `oracle_band` | 0.85 | 83.57 | 66.43 | 72.19 | 73.88 | 56.78 | 298 |
| `Event2012` | `K1_laya_opt_wo_split` | `no_link` | 0.85 | 87.77 | 49.48 | 70.97 | 68.92 | 57.04 | 999 |
| `Event2012` | `K1_laya_opt_wo_split` | `proto_only` | 0.80 | 88.37 | 48.89 | 76.16 | 71.33 | 56.16 | 787 |
| `Event2012` | `K1_laya_opt_wo_split` | `proto_only` | 0.85 | 88.89 | 50.24 | 76.81 | 72.86 | 58.23 | 818 |
| `Event2012` | `K1_laya_opt_wo_split` | `proto_only` | 0.90 | 89.05 | 50.84 | 76.48 | 73.22 | 57.33 | 866 |
| `Event2012` | `K1_laya_opt_wo_split` | `proto_attr_only` | 0.85 | 88.62 | 49.44 | 76.45 | 72.22 | 56.16 | 800 |
| `Event2012` | `K1_laya_opt_wo_split` | `oracle_band` | 0.85 | 89.77 | 52.00 | 78.32 | 75.82 | 57.64 | 793 |
| `Event2012` | `K2_laya_opt_unified` | `no_link` | 0.85 | 87.47 | 48.93 | 70.52 | 68.91 | 60.19 | 1136 |
| `Event2012` | `K2_laya_opt_unified` | `proto_only` | 0.80 | 88.13 | 48.43 | 75.85 | 71.81 | 60.34 | 916 |
| `Event2012` | `K2_laya_opt_unified` | `proto_only` | 0.85 | 88.62 | 49.73 | 76.44 | 73.22 | 62.39 | 949 |
| `Event2012` | `K2_laya_opt_unified` | `proto_only` | 0.90 | 88.73 | 50.29 | 76.01 | 73.39 | 60.95 | 1001 |
| `Event2012` | `K2_laya_opt_unified` | `proto_attr_only` | 0.85 | 88.45 | 49.25 | 76.22 | 72.83 | 60.34 | 932 |
| `Event2012` | `K2_laya_opt_unified` | `oracle_band` | 0.85 | 89.39 | 51.02 | 77.71 | 75.99 | 62.34 | 924 |
| `Event2012` | `K3_laya_opt_hysteresis` | `no_link` | 0.85 | 87.69 | 49.37 | 70.84 | 69.16 | 60.19 | 1073 |
| `Event2012` | `K3_laya_opt_hysteresis` | `proto_only` | 0.80 | 88.34 | 48.85 | 76.16 | 71.93 | 60.33 | 855 |
| `Event2012` | `K3_laya_opt_hysteresis` | `proto_only` | 0.85 | 88.85 | 50.18 | 76.77 | 73.40 | 62.39 | 886 |
| `Event2012` | `K3_laya_opt_hysteresis` | `proto_only` | 0.90 | 88.96 | 50.75 | 76.34 | 73.56 | 60.95 | 938 |
| `Event2012` | `K3_laya_opt_hysteresis` | `proto_attr_only` | 0.85 | 88.58 | 49.39 | 76.42 | 72.74 | 60.33 | 868 |
| `Event2012` | `K3_laya_opt_hysteresis` | `oracle_band` | 0.85 | 89.69 | 51.92 | 78.17 | 76.19 | 62.34 | 862 |
