# FRAG-SED Peer LLM Cold Summary: `deepseek_r1_8b` (`deepseek-r1:8b`)

- **Hardware / Precision**: `Tesla T4` (`ollama_gguf`, source=`ollama_local`, ollama_mode=`generate_raw_prefill`)
- **Cache Hits Verified**: `0` | **Parse Errors**: `0` | **Thinking Chars**: `0`

| Model | `Event2012` Full-21 | `Event2018` Full-16 | `Pooled-27` HO | `Pooled-37` Avg | Calls | Tokens (`EN / FR / Total`) | Exposure | Verif Cold (`37` / `3L`) | E2E T4-Ref (`37` / `3L`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FragSED × deepseek_r1_8b` | 87.37/88.51/75.02 | 80.36/81.14/71.45 | 85.73/86.77/74.79 | 84.34/85.32/73.47 | 2,759 | 320,488 / 511,068 / 831,556 | 4.00% | 966.12s / 136.15s | 1159.94s / 174.66s |
