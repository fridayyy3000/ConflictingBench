
## FC / Inc (%), test split

| method | Nemotron (thinking on) RAMDocs | Nemotron (thinking on) CONFLICTS | Qwen (thinking off) RAMDocs | Qwen (thinking off) CONFLICTS | Gemma (thinking off) RAMDocs | Gemma (thinking off) CONFLICTS |
|---|---|---|---|---|---|---|
| Final (A'+B+E+E') | 54.2 / 21.2 | 65.6 / 26.8 | 47.0 / 25.8 | 66.2 / 27.4 | 51.5 / 21.5 | 70.4 / 20.4 |
| Variant 3 | 53.8 / 18.2 | 65.4 / 27.1 | 45.8 / 22.5 | 57.8 / 33.5 | 37.8 / 23.2 | 66.8 / 20.4 |
| Hybrid RAG | 49.2 / 19.0 | 64.0 / 28.2 | 45.2 / 25.2 | 55.0 / 37.4 | 41.0 / 21.0 | 68.7 / 19.0 |
| Rankify | 49.2 / 26.0 | 58.4 / 33.2 | 41.2 / 24.5 | 54.2 / 37.2 | 45.2 / 23.0 | 72.3 / 19.6 |
| GOV-RAG strict + hybrid | 45.2 / 18.2 | 71.8 / 21.8 | 44.2 / 23.8 | 63.1 / 27.9 | 35.0 / 20.8 | 65.9 / 21.8 |

## FC / Inc (%), full split

| method | Nemotron (thinking on) RAMDocs | Nemotron (thinking on) CONFLICTS | Qwen (thinking off) RAMDocs | Qwen (thinking off) CONFLICTS | Gemma (thinking off) RAMDocs | Gemma (thinking off) CONFLICTS |
|---|---|---|---|---|---|---|
| Final (A'+B+E+E') | 53.2 / 21.0 | 67.2 / 26.2 | 46.8 / 25.2 | 67.5 / 26.0 | 50.4 / 22.0 | 71.0 / 19.9 |
| Variant 3 | 53.4 / 16.4 | 64.6 / 28.6 | 45.0 / 22.4 | 57.9 / 33.2 | 37.4 / 22.6 | 67.9 / 19.9 |
| Hybrid RAG | 50.0 / 18.0 | 62.9 / 28.8 | 45.2 / 25.4 | 55.9 / 35.6 | 40.6 / 21.0 | 70.1 / 17.5 |
| Rankify | 49.6 / 24.4 | 60.3 / 31.4 | 41.2 / 24.8 | 55.0 / 36.2 | 45.4 / 23.8 | 72.5 / 18.1 |
| GOV-RAG strict + hybrid | 45.2 / 17.0 | 70.3 / 22.9 | 43.8 / 23.0 | 63.8 / 27.1 | 34.4 / 20.6 | 67.2 / 20.3 |

## Final runs: decision mix, answer_rebuilt, thinking (full set)

| run | n | answered | unresolved_conflict | insufficient/other | answer_rebuilt | FC/PC/Inc counts | thinking |
|---|---|---|---|---|---|---|---|
| Nemotron (thinking on) ramdocs | 500 | 488 | 2 | 10 (insufficient_evidence 10) | 2 | 266/129/105 | True |
| Nemotron (thinking on) conflicts | 458 | 366 | 61 | 31 (insufficient_evidence 18, needs_information 13) | 7 | 308/30/120 | True |
| Qwen (thinking off) ramdocs | 500 | 478 | 6 | 16 (insufficient_evidence 16) | 1 | 234/140/126 | False |
| Qwen (thinking off) conflicts | 458 | 345 | 81 | 32 (insufficient_evidence 20, needs_information 12) | 4 | 309/30/119 | False |
| Gemma (thinking off) ramdocs | 500 | 465 | 20 | 15 (insufficient_evidence 15) | 3 | 252/138/110 | False |
| Gemma (thinking off) conflicts | 458 | 298 | 142 | 18 (insufficient_evidence 18) | 1 | 325/42/91 | False |
