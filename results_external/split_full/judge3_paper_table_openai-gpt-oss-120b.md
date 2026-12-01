# Paper table (judge: openai/gpt-oss-120b for every row). Cells: FC / Inc in %; PC is the remainder.

Higher FC and lower Inc are better. Avg = unweighted mean over the 6 generator x dataset cells.

## Main table

| Method | CONFLICTS Nemotron 3.5 Super | CONFLICTS Qwen3.8-27B | CONFLICTS Gemma-4-31B-it | RAMDocs Nemotron 3.5 Super | RAMDocs Qwen3.8-27B | RAMDocs Gemma-4-31B-it | Avg FC | Avg Inc |
|---|---|---|---|---|---|---|---|---|
| Direct CoT (few-shot, no retrieval) | 52.4 / 38.0 | 43.2 / 47.2 | 53.5 / 38.4 | 8.2 / 63.6 | 3.0 / 84.2 | 4.0 / 85.8 | 27.4 | 59.5 |
| Vanilla RAG | 50.2 / 43.7 | 56.5 / 33.8 | 71.0 / 16.2 | 49.4 / 19.0 | 43.4 / 26.2 | 37.4 / 21.4 | 51.3 | 26.7 |
| Hybrid RAG (BM25 + dense, RRF) | 62.9 / 28.8 | 55.9 / 35.6 | 70.1 / 17.5 | 50.0 / 18.0 | 45.2 / 25.4 | 40.6 / 21.0 | 54.1 | 24.4 |
| LlamaIndex default (top-k 2) | 50.9 / 40.4 | 52.6 / 38.6 | 51.5 / 37.5 | 26.0 / 33.6 | 25.2 / 35.2 | 22.8 / 35.2 | 38.2 | 36.8 |
| LlamaIndex default (top-k 8) | 64.0 / 28.4 | 61.4 / 28.4 | 69.4 / 19.6 | 43.0 / 26.0 | 45.4 / 25.8 | 39.6 / 25.2 | 53.8 | 25.6 |
| Rankify (monoT5 + basic-rag) | 60.3 / 31.4 | 55.0 / 36.2 | 72.5 / 18.1 | 49.6 / 24.4 | 41.2 / 24.8 | 45.4 / 23.8 | 54.0 | 26.5 |
| **GOV-RAG** (hybrid retrieval, answer-and-flag final) | 67.2 / 26.2 | 67.5 / 26.0 | 71.0 / 19.9 | 53.2 / 21.0 | 46.8 / 25.2 | 50.4 / 22.0 | 59.3 | 23.4 |

## Ablation: GOV-RAG policies (hybrid retrieval)

| Method | CONFLICTS Nemotron 3.5 Super | CONFLICTS Qwen3.8-27B | CONFLICTS Gemma-4-31B-it | RAMDocs Nemotron 3.5 Super | RAMDocs Qwen3.8-27B | RAMDocs Gemma-4-31B-it | Avg FC | Avg Inc |
|---|---|---|---|---|---|---|---|---|
| final A'+B+E+E' (paper GOV-RAG row) | 67.2 / 26.2 | 67.5 / 26.0 | 71.0 / 19.9 | 53.2 / 21.0 | 46.8 / 25.2 | 50.4 / 22.0 | 59.3 | 23.4 |
| strict + hybrid | 70.3 / 22.9 | 63.8 / 27.1 | 67.2 / 20.3 | 45.2 / 17.0 | 43.8 / 23.0 | 34.4 / 20.6 | 54.1 | 21.8 |
| Variant 3: answer-and-flag without commitment | 64.6 / 28.6 | 57.9 / 33.2 | 67.9 / 19.9 | 53.4 / 16.4 | 45.0 / 22.4 | 37.4 / 22.6 | 54.4 | 23.8 |
| A-only | 63.8 / 29.5 | 66.8 / 24.2 | 69.7 / 21.4 | 40.0 / 21.0 | 44.0 / 23.2 | 35.4 / 18.6 | 53.3 | 23.0 |

