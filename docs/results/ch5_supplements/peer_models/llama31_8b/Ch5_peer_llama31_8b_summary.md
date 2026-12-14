# FRAG-SED Peer LLM Cold Summary: `llama31_8b` (`NousResearch/Meta-Llama-3.1-8B-Instruct`)

- **Hardware / Precision**: `Tesla T4` (`nf4_bf16`, source=`explicit`, ollama_mode=`None`)
- **Cache Hits Verified**: `0` | **Parse Errors**: `11` | **Thinking Chars**: `0`

| Model | `Event2012` Full-21 | `Event2018` Full-16 | `Pooled-27` HO | `Pooled-37` Avg | Calls | Tokens (`EN / FR / Total`) | Exposure | Verif Cold (`37` / `3L`) | E2E T4-Ref (`37` / `3L`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FragSED × llama31_8b` | 90.14/90.98/83.80 | 75.60/76.29/60.10 | 85.18/85.98/76.02 | 83.86/84.63/73.55 | 1,820 | 260,805 / 289,513 / 550,318 | 4.13% | 4925.66s / 676.64s | 5119.48s / 715.15s |
