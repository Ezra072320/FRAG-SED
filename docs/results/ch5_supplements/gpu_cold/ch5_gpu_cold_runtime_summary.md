# Chapter 5 GPU Cold-Cache Runtime Summary

- **Step-0 Cold GPU**: `Tesla T4` | Full-37 Step-0 = `193.82s` | 3-Largest Step-0 = `38.51s`

| Model (`exp_id`) | GPU / Prec | Load (s) | `Event2012` (`AMI/NMI/ARI`) | `Event2018` (`AMI/NMI/ARI`) | Calls | Tokens | Verif Full-37 (s) | E2E Full-37 (s) | 3-Largest E2E (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `convaiinnovations/laya-multilingual` (`L5_optimal_hysteresis`) | Tesla T4 (`fp32`) | 12.8 | 85.89/87.12/69.28 | 75.12/76.10/53.79 | 785 | 139,598 | 29.75 | 223.57 | 43.81 |
| `Qwen/Qwen3-Reranker-0.6B` (`E5_optimal_combined`) | Tesla T4 (`fp16`) | 23.9 | 90.40/91.24/83.79 | 81.43/82.11/74.48 | 1,436 | 671,218 | 341.30 | 535.12 | 77.84 |
| `jaredpalmer/kev-9b` (`K3_laya_opt_hysteresis`) | Tesla T4 (`nf4_bf16`) | 954.4 | 86.96/88.08/71.73 | 77.93/78.78/65.03 | 740 | 106,422 | 1300.35 | 1494.17 | 392.71 |
| `Cloudflare/clef-flash` (`C3_laya_opt_hysteresis`) | Tesla T4 (`nf4_bf16`) | 341.5 | 86.86/87.99/71.65 | 75.89/76.85/57.57 | 779 | 246,924 | 1842.03 | 2035.85 | 332.39 |
