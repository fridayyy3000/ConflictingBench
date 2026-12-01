# Paper table (judge: openai/gpt-oss-120b for every row). Cells: FC / Inc in %; PC is the remainder.

Higher FC and lower Inc are better. Avg = unweighted mean over the 6 generator x dataset cells.

## Main table

| Method | CONFLICTS Nemotron 3.5 Super | CONFLICTS Qwen3.8-27B | CONFLICTS Gemma-4-31B-it | RAMDocs Nemotron 3.5 Super | RAMDocs Qwen3.8-27B | RAMDocs Gemma-4-31B-it | Avg FC | Avg Inc |
|---|---|---|---|---|---|---|---|---|
| Direct CoT (few-shot, no retrieval) | 51.4 / 38.5 | 43.3 / 47.8 | 53.1 / 39.9 | 8.5 / 62.2 | 3.2 / 85.0 | 4.2 / 86.2 | 27.3 | 60.0 |
| Vanilla RAG | 50.3 / 43.9 | 56.1 / 34.6 | 69.3 / 17.0 | 50.0 / 19.8 | 43.8 / 25.0 | 38.5 / 21.8 | 51.3 | 27.0 |
| Hybrid RAG (BM25 + dense, RRF) | 64.0 / 28.2 | 55.0 / 37.4 | 68.7 / 19.0 | 49.2 / 19.0 | 45.2 / 25.2 | 41.0 / 21.0 | 53.9 | 25.0 |
| LlamaIndex default (top-k 2) | 50.6 / 40.5 | 52.5 / 38.3 | 52.0 / 37.1 | 26.5 / 34.2 | 25.0 / 35.8 | 22.8 / 35.5 | 38.2 | 36.9 |
| LlamaIndex default (top-k 8) | 63.4 / 29.3 | 61.5 / 27.9 | 68.4 / 21.2 | 42.8 / 26.0 | 46.5 / 25.2 | 40.2 / 25.5 | 53.8 | 25.9 |
| Rankify (monoT5 + basic-rag) | 58.4 / 33.2 | 54.2 / 37.1 | 72.3 / 19.6 | 49.2 / 26.0 | 41.2 / 24.5 | 45.2 / 23.0 | 53.4 | 27.2 |
| **GOV-RAG** (hybrid retrieval, answer-and-flag final) | 65.6 / 26.8 | 66.2 / 27.4 | 70.4 / 20.4 | 54.2 / 21.2 | 47.0 / 25.8 | 51.5 / 21.5 | 59.2 | 23.8 |

## Ablation: GOV-RAG policies (hybrid retrieval)

| Method | CONFLICTS Nemotron 3.5 Super | CONFLICTS Qwen3.8-27B | CONFLICTS Gemma-4-31B-it | RAMDocs Nemotron 3.5 Super | RAMDocs Qwen3.8-27B | RAMDocs Gemma-4-31B-it | Avg FC | Avg Inc |
|---|---|---|---|---|---|---|---|---|
| final A'+B+E+E' (paper GOV-RAG row) | 65.6 / 26.8 | 66.2 / 27.4 | 70.4 / 20.4 | 54.2 / 21.2 | 47.0 / 25.8 | 51.5 / 21.5 | 59.2 | 23.8 |
| strict + hybrid | 71.8 / 21.8 | 63.1 / 27.9 | 65.9 / 21.8 | 45.2 / 18.2 | 44.2 / 23.8 | 35.0 / 20.8 | 54.2 | 22.4 |
| Variant 3: answer-and-flag without commitment | 65.4 / 27.1 | 57.8 / 33.5 | 66.8 / 20.4 | 53.8 / 18.2 | 45.8 / 22.5 | 37.8 / 23.2 | 54.5 | 24.2 |
| A-only | 64.0 / 29.3 | 65.4 / 26.3 | 67.9 / 22.4 | 39.2 / 21.8 | 44.0 / 23.5 | 36.5 / 18.2 | 52.8 | 23.6 |

