# FRAG-SED x `Cloudflare/clef-flash` (9B, Laya Calibrated Configuration) Experiment Report

## 1. Experimental Setup & Inherited Laya Hyperparameters

- **Decision Model**: `Cloudflare/clef-flash` (`Qwen/Qwen3.5-9B` + `JointSchemaHead` via `joint_schema_model.py`)
- **Runtime GPU / Precision**: `Tesla T4` (`15.64 GB` VRAM) | `precision_tag=nf4_bf16` | `max_length=16384` | `output_tokens=0`
- **Inherited Laya Optimal Shared Hyperparameters (Zero Re-Ablation)**:
  - `question_mode = "score"`, `prompt_style = "event"`, `state_style = "clean"`, `use_rotation = False`
  - `max_medoids = 1`, `max_keywords = 0` (Medoids-Only clean headers)
  - `match_threshold = 0.70`, `tau_lo = 0.70`, `k = 2`
  - Evaluated variants: `C1_laya_opt_wo_split` (`enable_split=False`), `C2_laya_opt_unified` (`m_split=32, delta=0.18`), `C3_laya_opt_hysteresis` (`m_split=32, delta=0.18, split_threshold=0.35`)
- **Best Clef-Flash Configuration (Pooled-37 3-Mean)**: `C3_laya_opt_hysteresis` (Pooled-37 AMI/NMI/ARI=`82.12/83.17/65.56`, Pooled-27 HO=`84.33/85.42/68.95`)

## 2. Full-37 & Held-Out Summary vs Laya Archived Reference

| Exp ID | Setting | EN2012 Full (AMI/NMI/ARI) | FR2018 Full (AMI/NMI/ARI) | Pooled-27 HO (AMI/NMI/ARI) | Pooled-37 Full (AMI/NMI/ARI) | 3-Mean | Calls (Sp/Mg) | Input Tokens | Wall(s) | Probs p25/p50/p75 (EN / FR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C0_step0_2dse` | Step 0 only (2D-SE, B=0) | 82.77 / 84.32 / 57.78 | 73.17 / 74.23 / 46.90 | 80.76 / 82.16 / 55.35 | 78.62 / 79.96 / 53.08 | 70.55 | 0 (0/0) | 0 | 2.5 | - / - |
| `C1_laya_opt_wo_split` | Laya Global #1 (score/event/clean, med=1, kw=0, thr=0.70, tau=0.70, k=2, w/o Split) | 86.85 / 87.95 / 71.61 | 75.81 / 76.72 / 57.41 | 84.32 / 85.37 / 68.92 | 82.08 / 83.09 / 65.47 | 76.88 | 337 (0/337) | 142,666 | 1090.1 | 0.49/0.73/0.86 / 0.17/0.37/0.56 |
| `C2_laya_opt_unified` | Laya Dev-10 Unified (score/event/clean, med=1, kw=0, thr=0.70, ms=32, d=0.18, tau=0.70, k=2) | 86.49 / 87.69 / 71.44 | 75.74 / 76.74 / 57.57 | 84.03 / 85.18 / 68.77 | 81.84 / 82.95 / 65.44 | 76.74 | 779 (447/332) | 245,912 | 1590.5 | 0.34/0.55/0.78 / 0.15/0.34/0.55 |
| `C3_laya_opt_hysteresis` | Laya Hysteresis (score/event/clean, med=1, kw=0, thr=0.70, st=0.35, ms=32, d=0.18, tau=0.70, k=2) | 86.86 / 87.99 / 71.65 | 75.89 / 76.85 / 57.57 | 84.33 / 85.42 / 68.95 | 82.12 / 83.17 / 65.56 | 76.95 | 779 (447/332) | 246,924 | 146.5 | 0.34/0.55/0.78 / 0.15/0.35/0.55 |
| `L4_opt_wo_split (Laya ref)` | laya-multilingual Global #1 (score/event/clean, w/o Split) | 86.01 / 87.20 / 69.48 | 75.27 / 76.20 / 54.35 | 83.38 / 84.50 / 64.80 | 81.36 / 82.44 / 62.94 | 75.58 | 335 (0/335) | 79,831 | - | - |
| `L5_optimal_unified (Laya ref)` | laya-multilingual Dev-10 Unified (ms=32, d=0.18, tau=0.70, k=2) | 85.55 / 86.86 / 69.02 | 75.12 / 76.14 / 53.96 | 83.04 / 84.27 / 64.41 | 81.04 / 82.22 / 62.51 | 75.26 | 788 (447/341) | 139,514 | - | - |
| `L5_optimal_hysteresis (Laya ref)` | laya-multilingual Hysteresis (ms=32, d=0.18, st=0.35, tau=0.70, k=2) | 85.89 / 87.12 / 69.28 | 75.12 / 76.10 / 53.79 | 83.29 / 84.45 / 64.64 | 81.23 / 82.35 / 62.58 | 75.39 | 785 (447/338) | 139,598 | - | - |

## 3. Error Transition & Safety Audit

| Exp ID | Dataset | `delta_AMI` (vs Step 0) | Net FS Reduction | Net FM Reduction | Split Accepted / Calls | Merge Ops / Calls | Shown % | Trunc Pairs / Parse Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C1_laya_opt_wo_split` | `Event2018` | +2.64 | +1,928,187 | -261,912 | 0 / 0 | 48 / 219 | 0.51% | 0 / 0 |
| `C1_laya_opt_wo_split` | `Event2012` | +4.08 | +3,800,620 | -55,635 | 0 / 0 | 96 / 118 | 0.56% | 0 / 0 |
| `C2_laya_opt_unified` | `Event2018` | +2.57 | +2,130,828 | -248,399 | 155 / 170 | 47 / 214 | 1.06% | 0 / 0 |
| `C2_laya_opt_unified` | `Event2012` | +3.72 | +3,731,663 | -24,152 | 224 / 277 | 95 / 118 | 1.60% | 0 / 0 |
| `C3_laya_opt_hysteresis` | `Event2018` | +2.72 | +2,129,338 | -254,673 | 92 / 170 | 46 / 215 | 1.06% | 0 / 0 |
| `C3_laya_opt_hysteresis` | `Event2012` | +4.09 | +3,793,613 | -46,146 | 99 / 277 | 96 / 117 | 1.59% | 0 / 0 |

## 4. Per-Block Breakdown for Best Clef-Flash Configuration (`C3_laya_opt_hysteresis`)

### 4.1 Event2018

| Block | N | K* | K_0 | K_f | AMI | NMI | ARI | Split (calls/acc) | Merge (calls/ops) | Input Tokens |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M_01` | 5356 | 22 | 45 | 49 | 66.97 | 67.75 | 39.12 | 10 / 9 | 17 / 5 | 11,142 |
| `M_02` | 3186 | 19 | 52 | 54 | 64.69 | 65.92 | 41.38 | 14 / 8 | 15 / 6 | 11,143 |
| `M_03` | 2644 | 15 | 31 | 37 | 65.63 | 66.55 | 32.96 | 9 / 6 | 15 / 0 | 9,844 |
| `M_04` | 3179 | 19 | 38 | 45 | 63.91 | 65.11 | 33.38 | 13 / 8 | 29 / 1 | 17,849 |
| `M_05` | 2662 | 27 | 35 | 37 | 85.26 | 85.94 | 74.41 | 10 / 5 | 5 / 3 | 4,777 |
| `M_06` | 4200 | 26 | 40 | 35 | 82.33 | 82.87 | 78.17 | 14 / 2 | 10 / 7 | 7,745 |
| `M_07` | 3454 | 23 | 41 | 44 | 74.48 | 75.35 | 44.64 | 6 / 3 | 14 / 0 | 7,819 |
| `M_08` | 2257 | 25 | 32 | 35 | 84.32 | 85.18 | 70.05 | 11 / 4 | 5 / 1 | 5,088 |
| `M_09` | 3669 | 31 | 40 | 49 | 71.75 | 73.06 | 43.47 | 15 / 10 | 17 / 1 | 11,715 |
| `M_10` | 2385 | 32 | 39 | 42 | 83.63 | 84.67 | 80.89 | 8 / 4 | 8 / 1 | 5,574 |
| `M_11` | 2802 | 31 | 46 | 46 | 81.64 | 82.63 | 59.31 | 12 / 7 | 12 / 7 | 8,717 |
| `M_12` | 2927 | 29 | 44 | 52 | 84.77 | 85.55 | 76.22 | 15 / 9 | 3 / 1 | 4,500 |
| `M_13` | 4884 | 28 | 51 | 52 | 72.28 | 73.29 | 68.17 | 10 / 6 | 43 / 5 | 24,067 |
| `M_14` | 3065 | 26 | 32 | 33 | 80.30 | 81.04 | 73.02 | 9 / 4 | 10 / 3 | 6,863 |
| `M_15` | 2411 | 25 | 32 | 29 | 84.95 | 85.51 | 78.89 | 7 / 2 | 8 / 5 | 4,294 |
| `M_16` | 1107 | 14 | 26 | 31 | 67.31 | 69.19 | 27.03 | 7 / 5 | 4 / 0 | 3,136 |

### 4.2 Event2012

| Block | N | K* | K_0 | K_f | AMI | NMI | ARI | Split (calls/acc) | Merge (calls/ops) | Input Tokens |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M_01` | 8722 | 41 | 182 | 178 | 45.57 | 47.75 | 10.38 | 34 / 16 | 20 / 20 | 15,154 |
| `M_02` | 1491 | 30 | 66 | 67 | 94.46 | 94.99 | 92.77 | 8 / 4 | 2 / 3 | 2,613 |
| `M_03` | 1835 | 33 | 57 | 57 | 95.54 | 95.91 | 95.94 | 12 / 4 | 4 / 4 | 3,929 |
| `M_04` | 2010 | 38 | 61 | 61 | 88.53 | 89.64 | 57.96 | 12 / 4 | 6 / 4 | 4,344 |
| `M_05` | 1834 | 30 | 61 | 59 | 90.79 | 91.50 | 85.96 | 8 / 2 | 4 / 4 | 2,915 |
| `M_06` | 1276 | 44 | 48 | 48 | 94.28 | 95.02 | 93.44 | 11 / 3 | 2 / 3 | 3,509 |
| `M_07` | 5278 | 57 | 106 | 107 | 72.10 | 74.07 | 28.62 | 22 / 5 | 6 / 4 | 7,388 |
| `M_08` | 1560 | 53 | 59 | 65 | 95.72 | 96.33 | 93.23 | 16 / 8 | 2 / 2 | 4,230 |
| `M_09` | 1363 | 38 | 52 | 55 | 90.21 | 91.48 | 65.49 | 11 / 4 | 3 / 1 | 3,152 |
| `M_10` | 1096 | 33 | 49 | 49 | 94.76 | 95.38 | 93.76 | 8 / 2 | 3 / 2 | 2,582 |
| `M_11` | 1232 | 30 | 45 | 42 | 92.87 | 93.64 | 95.33 | 13 / 3 | 6 / 6 | 5,110 |
| `M_12` | 3237 | 42 | 85 | 86 | 91.78 | 92.40 | 86.30 | 17 / 6 | 5 / 5 | 5,536 |
| `M_13` | 1972 | 40 | 73 | 68 | 88.15 | 89.23 | 75.94 | 9 / 2 | 4 / 7 | 3,836 |
| `M_14` | 2956 | 43 | 80 | 83 | 89.27 | 90.07 | 76.27 | 14 / 6 | 4 / 3 | 4,673 |
| `M_15` | 2549 | 42 | 77 | 77 | 76.16 | 78.25 | 29.75 | 16 / 6 | 17 / 6 | 9,866 |
| `M_16` | 910 | 27 | 38 | 34 | 95.58 | 95.99 | 96.23 | 8 / 2 | 5 / 6 | 3,589 |
| `M_17` | 2676 | 35 | 72 | 70 | 91.35 | 91.92 | 83.28 | 14 / 5 | 6 / 7 | 5,293 |
| `M_18` | 1887 | 32 | 66 | 69 | 87.99 | 88.98 | 73.98 | 17 / 6 | 5 / 3 | 5,150 |
| `M_19` | 1399 | 28 | 49 | 47 | 88.89 | 89.81 | 70.32 | 7 / 2 | 5 / 4 | 2,867 |
| `M_20` | 893 | 34 | 81 | 85 | 84.35 | 87.48 | 63.09 | 8 / 4 | 3 / 0 | 2,685 |
| `M_21` | 2411 | 33 | 86 | 89 | 75.76 | 77.85 | 36.66 | 12 / 5 | 5 / 2 | 4,230 |

## 5. Zero-Token Cross-Day Longitudinal Linking (`M_06+`)

| Dataset | Source | Linking Mode | tau_proto | G-AMI | G-ARI | G-Micro-B3 | G-Macro-B3 | G-Tail-B3 | Pred Events |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Event2018` | `C1_laya_opt_wo_split` | `no_link` | 0.85 | 77.63 | 36.63 | 50.55 | 59.86 | 43.34 | 391 |
| `Event2018` | `C1_laya_opt_wo_split` | `proto_only` | 0.80 | 81.02 | 58.82 | 68.40 | 67.86 | 42.29 | 246 |
| `Event2018` | `C1_laya_opt_wo_split` | `proto_only` | 0.85 | 81.67 | 58.03 | 68.39 | 70.00 | 43.02 | 267 |
| `Event2018` | `C1_laya_opt_wo_split` | `proto_only` | 0.90 | 81.72 | 57.40 | 68.28 | 70.45 | 43.02 | 280 |
| `Event2018` | `C1_laya_opt_wo_split` | `proto_attr_only` | 0.85 | 82.00 | 59.92 | 69.38 | 69.98 | 43.02 | 262 |
| `Event2018` | `C1_laya_opt_wo_split` | `oracle_band` | 0.85 | 82.63 | 60.83 | 70.14 | 71.45 | 44.12 | 257 |
| `Event2018` | `C2_laya_opt_unified` | `no_link` | 0.85 | 77.49 | 36.50 | 50.26 | 61.35 | 54.94 | 492 |
| `Event2018` | `C2_laya_opt_unified` | `proto_only` | 0.80 | 80.69 | 57.58 | 68.10 | 70.41 | 55.55 | 344 |
| `Event2018` | `C2_laya_opt_unified` | `proto_only` | 0.85 | 81.54 | 57.91 | 68.18 | 72.13 | 56.27 | 362 |
| `Event2018` | `C2_laya_opt_unified` | `proto_only` | 0.90 | 81.75 | 57.48 | 68.18 | 72.51 | 55.73 | 379 |
| `Event2018` | `C2_laya_opt_unified` | `proto_attr_only` | 0.85 | 81.77 | 59.24 | 68.70 | 71.99 | 56.27 | 356 |
| `Event2018` | `C2_laya_opt_unified` | `oracle_band` | 0.85 | 82.66 | 60.95 | 70.11 | 73.52 | 56.83 | 356 |
| `Event2018` | `C3_laya_opt_hysteresis` | `no_link` | 0.85 | 77.63 | 36.58 | 50.52 | 61.90 | 54.93 | 448 |
| `Event2018` | `C3_laya_opt_hysteresis` | `proto_only` | 0.80 | 80.82 | 57.67 | 68.29 | 70.49 | 55.54 | 300 |
| `Event2018` | `C3_laya_opt_hysteresis` | `proto_only` | 0.85 | 81.69 | 58.01 | 68.42 | 72.64 | 56.26 | 319 |
| `Event2018` | `C3_laya_opt_hysteresis` | `proto_only` | 0.90 | 81.74 | 57.35 | 68.31 | 72.99 | 55.72 | 334 |
| `Event2018` | `C3_laya_opt_hysteresis` | `proto_attr_only` | 0.85 | 82.05 | 59.93 | 69.47 | 72.64 | 56.26 | 313 |
| `Event2018` | `C3_laya_opt_hysteresis` | `oracle_band` | 0.85 | 82.65 | 60.81 | 70.22 | 74.00 | 56.82 | 312 |
| `Event2012` | `C1_laya_opt_wo_split` | `no_link` | 0.85 | 87.59 | 49.96 | 70.77 | 68.77 | 57.04 | 1005 |
| `Event2012` | `C1_laya_opt_wo_split` | `proto_only` | 0.80 | 88.17 | 49.14 | 75.89 | 71.13 | 56.16 | 792 |
| `Event2012` | `C1_laya_opt_wo_split` | `proto_only` | 0.85 | 88.70 | 50.48 | 76.54 | 72.71 | 58.23 | 824 |
| `Event2012` | `C1_laya_opt_wo_split` | `proto_only` | 0.90 | 88.85 | 51.19 | 76.23 | 73.02 | 57.33 | 871 |
| `Event2012` | `C1_laya_opt_wo_split` | `proto_attr_only` | 0.85 | 88.42 | 49.69 | 76.19 | 72.05 | 56.16 | 805 |
| `Event2012` | `C1_laya_opt_wo_split` | `oracle_band` | 0.85 | 89.82 | 54.50 | 78.67 | 75.73 | 57.63 | 798 |
| `Event2012` | `C2_laya_opt_unified` | `no_link` | 0.85 | 87.33 | 49.80 | 70.37 | 68.73 | 60.20 | 1163 |
| `Event2012` | `C2_laya_opt_unified` | `proto_only` | 0.80 | 87.98 | 49.08 | 75.66 | 71.68 | 60.33 | 943 |
| `Event2012` | `C2_laya_opt_unified` | `proto_only` | 0.85 | 88.47 | 50.39 | 76.24 | 73.09 | 62.39 | 978 |
| `Event2012` | `C2_laya_opt_unified` | `proto_only` | 0.90 | 88.59 | 51.07 | 75.83 | 73.18 | 60.95 | 1027 |
| `Event2012` | `C2_laya_opt_unified` | `proto_attr_only` | 0.85 | 88.27 | 49.89 | 76.01 | 72.72 | 60.33 | 955 |
| `Event2012` | `C2_laya_opt_unified` | `oracle_band` | 0.85 | 89.46 | 53.74 | 78.05 | 75.87 | 62.33 | 951 |
| `Event2012` | `C3_laya_opt_hysteresis` | `no_link` | 0.85 | 87.55 | 49.98 | 70.74 | 69.00 | 59.33 | 1074 |
| `Event2012` | `C3_laya_opt_hysteresis` | `proto_only` | 0.80 | 88.17 | 49.19 | 75.93 | 71.59 | 59.47 | 855 |
| `Event2012` | `C3_laya_opt_hysteresis` | `proto_only` | 0.85 | 88.69 | 50.53 | 76.55 | 73.13 | 61.52 | 888 |
| `Event2012` | `C3_laya_opt_hysteresis` | `proto_only` | 0.90 | 88.79 | 51.21 | 76.15 | 73.27 | 60.08 | 939 |
| `Event2012` | `C3_laya_opt_hysteresis` | `proto_attr_only` | 0.85 | 88.41 | 49.74 | 76.20 | 72.46 | 59.47 | 869 |
| `Event2012` | `C3_laya_opt_hysteresis` | `oracle_band` | 0.85 | 89.77 | 54.67 | 78.60 | 75.90 | 60.38 | 864 |
