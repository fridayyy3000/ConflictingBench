# LLM-judge results (judge: openai/gpt-oss-120b for every row); cells are FC / Inc in %, PC is the remainder

## Across generators (All items, FC / Inc)

### CONFLICTS

| Method | Nemotron 3.5 Super (NVIDIA API) | Qwen3.8-27B (local vLLM, thinking off) | Gemma-4-31B-it (local vLLM, thinking off) |
|---|---|---|---|
| Direct CoT (few-shot, no retrieval) | 51.4 / 38.5 | 43.3 / 47.8 | 53.1 / 39.9 |
| Vanilla RAG | 50.3 / 43.9 | 56.1 / 34.6 | 69.3 / 17.0 |
| Hybrid RAG (BM25 + dense, RRF) | 64.0 / 28.2 | 55.0 / 37.4 | 68.7 / 19.0 |
| LlamaIndex default (top-k 2) | 50.6 / 40.5 | 52.5 / 38.3 | 52.0 / 37.1 |
| LlamaIndex default (top-k 8) | 63.4 / 29.3 | 61.5 / 27.9 | 68.4 / 21.2 |
| Rankify (monoT5 + basic-rag) | 58.4 / 33.2 | 54.2 / 37.1 | 72.3 / 19.6 |
| GOV-RAG (strict, dense; ablation) | 64.2 / 28.5 | 61.7 / 27.9 | 64.5 / 22.4 |
| GOV-RAG + hybrid retrieval (strict) | 71.8 / 21.8 | 63.1 / 27.9 | 65.9 / 21.8 |
| GOV-RAG answer-and-flag (dense) | 64.8 / 28.8 | 58.9 / 33.5 | 67.0 / 20.7 |
| GOV-RAG answer-and-flag + hybrid | 65.4 / 27.1 | 57.8 / 33.5 | 66.8 / 20.4 |
| GOV-RAG answer-and-flag A-only + hybrid | 64.0 / 29.3 | 65.4 / 26.3 | 67.9 / 22.4 |
| GOV-RAG answer-and-flag final (A'+B+E+E') + hybrid | 65.6 / 26.8 | 66.2 / 27.4 | 70.4 / 20.4 |

### RAMDocs

| Method | Nemotron 3.5 Super (NVIDIA API) | Qwen3.8-27B (local vLLM, thinking off) | Gemma-4-31B-it (local vLLM, thinking off) |
|---|---|---|---|
| Direct CoT (few-shot, no retrieval) | 8.5 / 62.2 | 3.2 / 85.0 | 4.2 / 86.2 |
| Vanilla RAG | 50.0 / 19.8 | 43.8 / 25.0 | 38.5 / 21.8 |
| Hybrid RAG (BM25 + dense, RRF) | 49.2 / 19.0 | 45.2 / 25.2 | 41.0 / 21.0 |
| LlamaIndex default (top-k 2) | 26.5 / 34.2 | 25.0 / 35.8 | 22.8 / 35.5 |
| LlamaIndex default (top-k 8) | 42.8 / 26.0 | 46.5 / 25.2 | 40.2 / 25.5 |
| Rankify (monoT5 + basic-rag) | 49.2 / 26.0 | 41.2 / 24.5 | 45.2 / 23.0 |
| GOV-RAG (strict, dense; ablation) | 45.0 / 18.5 | 43.8 / 23.5 | 35.2 / 21.0 |
| GOV-RAG + hybrid retrieval (strict) | 45.2 / 18.2 | 44.2 / 23.8 | 35.0 / 20.8 |
| GOV-RAG answer-and-flag (dense) | 53.2 / 17.5 | 45.2 / 23.2 | 38.5 / 23.5 |
| GOV-RAG answer-and-flag + hybrid | 53.8 / 18.2 | 45.8 / 22.5 | 37.8 / 23.2 |
| GOV-RAG answer-and-flag A-only + hybrid | 39.2 / 21.8 | 44.0 / 23.5 | 36.5 / 18.2 |
| GOV-RAG answer-and-flag final (A'+B+E+E') + hybrid | 54.2 / 21.2 | 47.0 / 25.8 | 51.5 / 21.5 |

## Generator: Nemotron 3.5 Super (NVIDIA API)

### CONFLICTS

| Method | All (n) | No conf. (n) | Compl. (n) | Outdated (n) | Misinfo (n) | Opinions (n) | With ref. (n) |
|---|---|---|---|---|---|---|---|
| Direct CoT (few-shot, no retrieval) | 51.4 / 38.5 (358) | 54.2 / 29.8 (131) | 71.3 / 19.1 (94) | 47.7 / 47.7 (44) | 100.0 / 0.0 (3) | 25.6 / 69.8 (86) | 53.2 / 32.8 (186) |
| Vanilla RAG | 50.3 / 43.9 (358) | 67.2 / 29.8 (131) | 52.1 / 33.0 (94) | 65.9 / 34.1 (44) | 66.7 / 33.3 (3) | 13.9 / 82.6 (86) | 67.2 / 30.6 (186) |
| Hybrid RAG (BM25 + dense, RRF) | 64.0 / 28.2 (358) | 82.4 / 9.9 (131) | 74.5 / 9.6 (94) | 72.7 / 25.0 (44) | 100.0 / 0.0 (3) | 18.6 / 79.1 (86) | 80.1 / 14.0 (186) |
| LlamaIndex default (top-k 2) | 50.6 / 40.5 (358) | 75.6 / 18.3 (131) | 47.9 / 34.0 (94) | 50.0 / 50.0 (44) | 66.7 / 33.3 (3) | 15.1 / 76.7 (86) | 68.8 / 26.3 (186) |
| LlamaIndex default (top-k 8) | 63.4 / 29.3 (358) | 82.4 / 10.7 (131) | 61.7 / 24.5 (94) | 77.3 / 22.7 (44) | 100.0 / 0.0 (3) | 27.9 / 67.4 (86) | 81.2 / 14.0 (186) |
| Rankify (monoT5 + basic-rag) | 58.4 / 33.2 (358) | 82.4 / 10.7 (131) | 55.3 / 23.4 (94) | 79.5 / 20.4 (44) | 100.0 / 0.0 (3) | 12.8 / 86.0 (86) | 81.7 / 13.4 (186) |
| GOV-RAG (strict, dense; ablation) | 64.2 / 28.5 (358) | 67.2 / 20.6 (131) | 74.5 / 17.0 (94) | 63.6 / 34.1 (44) | 66.7 / 33.3 (3) | 48.8 / 50.0 (86) | 66.1 / 24.7 (186) |
| GOV-RAG + hybrid retrieval (strict) | 71.8 / 21.8 (358) | 74.8 / 13.7 (131) | 88.3 / 5.3 (94) | 70.5 / 27.3 (44) | 66.7 / 33.3 (3) | 50.0 / 48.8 (86) | 73.1 / 18.3 (186) |
| GOV-RAG answer-and-flag (dense) | 64.8 / 28.8 (358) | 77.9 / 10.7 (131) | 87.2 / 7.5 (94) | 77.3 / 20.4 (44) | 100.0 / 0.0 (3) | 12.8 / 84.9 (86) | 78.0 / 13.4 (186) |
| GOV-RAG answer-and-flag + hybrid | 65.4 / 27.1 (358) | 74.8 / 9.9 (131) | 90.4 / 5.3 (94) | 79.5 / 18.2 (44) | 100.0 / 0.0 (3) | 15.1 / 82.6 (86) | 76.9 / 11.8 (186) |
| GOV-RAG answer-and-flag A-only + hybrid | 64.0 / 29.3 (358) | 68.7 / 19.9 (131) | 69.2 / 23.4 (94) | 65.9 / 31.8 (44) | 100.0 / 0.0 (3) | 48.8 / 50.0 (86) | 68.8 / 22.0 (186) |
| GOV-RAG answer-and-flag final (A'+B+E+E') + hybrid | 65.6 / 26.8 (358) | 76.3 / 14.5 (131) | 71.3 / 18.1 (94) | 75.0 / 22.7 (44) | 66.7 / 0.0 (3) | 38.4 / 58.1 (86) | 75.3 / 17.2 (186) |

### RAMDocs

| Method | All (n) | 1 gold (n) | 2 gold (n) | 3 gold (n) | With misinfo (n) | No misinfo (n) |
|---|---|---|---|---|---|---|
| Direct CoT (few-shot, no retrieval) | 8.5 / 62.2 (400) | 16.3 / 69.8 (86) | 10.8 / 54.8 (157) | 1.9 / 65.6 (157) | 9.3 / 65.2 (247) | 7.2 / 57.5 (153) |
| Vanilla RAG | 50.0 / 19.8 (400) | 58.1 / 22.1 (86) | 53.5 / 15.9 (157) | 42.0 / 22.3 (157) | 38.1 / 24.7 (247) | 69.3 / 11.8 (153) |
| Hybrid RAG (BM25 + dense, RRF) | 49.2 / 19.0 (400) | 58.1 / 24.4 (86) | 51.6 / 15.9 (157) | 42.0 / 19.1 (157) | 36.4 / 25.5 (247) | 69.9 / 8.5 (153) |
| LlamaIndex default (top-k 2) | 26.5 / 34.2 (400) | 47.7 / 31.4 (86) | 38.9 / 34.4 (157) | 2.5 / 35.7 (157) | 18.6 / 51.0 (247) | 39.2 / 7.2 (153) |
| LlamaIndex default (top-k 8) | 42.8 / 26.0 (400) | 45.4 / 20.9 (86) | 46.5 / 26.8 (157) | 37.6 / 28.0 (157) | 25.5 / 36.8 (247) | 70.6 / 8.5 (153) |
| Rankify (monoT5 + basic-rag) | 49.2 / 26.0 (400) | 50.0 / 25.6 (86) | 52.2 / 22.9 (157) | 45.9 / 29.3 (157) | 36.0 / 33.6 (247) | 70.6 / 13.7 (153) |
| GOV-RAG (strict, dense; ablation) | 45.0 / 18.5 (400) | 40.7 / 22.1 (86) | 50.3 / 15.9 (157) | 42.0 / 19.1 (157) | 27.9 / 23.9 (247) | 72.5 / 9.8 (153) |
| GOV-RAG + hybrid retrieval (strict) | 45.2 / 18.2 (400) | 41.9 / 19.8 (86) | 50.3 / 18.5 (157) | 42.0 / 17.2 (157) | 28.3 / 22.3 (247) | 72.5 / 11.8 (153) |
| GOV-RAG answer-and-flag (dense) | 53.2 / 17.5 (400) | 58.1 / 20.9 (86) | 59.2 / 14.0 (157) | 44.6 / 19.1 (157) | 42.1 / 23.5 (247) | 71.2 / 7.8 (153) |
| GOV-RAG answer-and-flag + hybrid | 53.8 / 18.2 (400) | 60.5 / 22.1 (86) | 58.0 / 15.9 (157) | 45.9 / 18.5 (157) | 42.1 / 22.7 (247) | 72.5 / 11.1 (153) |
| GOV-RAG answer-and-flag A-only + hybrid | 39.2 / 21.8 (400) | 40.7 / 23.3 (86) | 49.0 / 20.4 (157) | 28.7 / 22.3 (157) | 27.1 / 28.7 (247) | 58.8 / 10.5 (153) |
| GOV-RAG answer-and-flag final (A'+B+E+E') + hybrid | 54.2 / 21.2 (400) | 66.3 / 23.3 (86) | 56.0 / 19.8 (157) | 45.9 / 21.7 (157) | 45.8 / 28.7 (247) | 68.0 / 9.2 (153) |

## Generator: Qwen3.8-27B (local vLLM, thinking off)

### CONFLICTS

| Method | All (n) | No conf. (n) | Compl. (n) | Outdated (n) | Misinfo (n) | Opinions (n) | With ref. (n) |
|---|---|---|---|---|---|---|---|
| Direct CoT (few-shot, no retrieval) | 43.3 / 47.8 (358) | 49.6 / 40.5 (131) | 62.8 / 21.3 (94) | 34.1 / 65.9 (44) | 66.7 / 33.3 (3) | 16.3 / 79.1 (86) | 45.7 / 46.2 (186) |
| Vanilla RAG | 56.1 / 34.6 (358) | 77.1 / 16.0 (131) | 52.1 / 29.8 (94) | 75.0 / 20.4 (44) | 100.0 / 0.0 (3) | 17.4 / 76.7 (86) | 76.3 / 16.7 (186) |
| Hybrid RAG (BM25 + dense, RRF) | 55.0 / 37.4 (358) | 78.6 / 16.0 (131) | 46.8 / 36.2 (94) | 75.0 / 22.7 (44) | 100.0 / 0.0 (3) | 16.3 / 80.2 (86) | 77.4 / 17.2 (186) |
| LlamaIndex default (top-k 2) | 52.5 / 38.3 (358) | 71.0 / 17.6 (131) | 59.6 / 26.6 (94) | 52.3 / 47.7 (44) | 66.7 / 33.3 (3) | 16.3 / 77.9 (86) | 66.1 / 25.8 (186) |
| LlamaIndex default (top-k 8) | 61.5 / 27.9 (358) | 74.0 / 10.7 (131) | 75.5 / 16.0 (94) | 72.7 / 22.7 (44) | 100.0 / 0.0 (3) | 19.8 / 70.9 (86) | 74.2 / 14.0 (186) |
| Rankify (monoT5 + basic-rag) | 54.2 / 37.1 (358) | 80.2 / 12.2 (131) | 48.9 / 31.9 (94) | 79.5 / 18.2 (44) | 100.0 / 0.0 (3) | 5.8 / 91.9 (86) | 80.1 / 14.0 (186) |
| GOV-RAG (strict, dense; ablation) | 61.7 / 27.9 (358) | 68.7 / 17.6 (131) | 69.2 / 14.9 (94) | 70.5 / 25.0 (44) | 100.0 / 0.0 (3) | 37.2 / 60.5 (86) | 69.9 / 18.8 (186) |
| GOV-RAG + hybrid retrieval (strict) | 63.1 / 27.9 (358) | 69.5 / 19.1 (131) | 74.5 / 14.9 (94) | 68.2 / 27.3 (44) | 100.0 / 0.0 (3) | 37.2 / 57.0 (86) | 69.9 / 20.4 (186) |
| GOV-RAG answer-and-flag (dense) | 58.9 / 33.5 (358) | 71.8 / 17.6 (131) | 69.2 / 18.1 (94) | 75.0 / 25.0 (44) | 100.0 / 0.0 (3) | 18.6 / 80.2 (86) | 73.1 / 18.8 (186) |
| GOV-RAG answer-and-flag + hybrid | 57.8 / 33.5 (358) | 71.0 / 16.0 (131) | 70.2 / 17.0 (94) | 75.0 / 25.0 (44) | 100.0 / 0.0 (3) | 13.9 / 83.7 (86) | 72.6 / 17.7 (186) |
| GOV-RAG answer-and-flag A-only + hybrid | 65.4 / 26.3 (358) | 68.7 / 19.1 (131) | 69.2 / 18.1 (94) | 70.5 / 27.3 (44) | 100.0 / 0.0 (3) | 52.3 / 46.5 (86) | 69.9 / 21.0 (186) |
| GOV-RAG answer-and-flag final (A'+B+E+E') + hybrid | 66.2 / 27.4 (358) | 74.8 / 19.9 (131) | 64.9 / 21.3 (94) | 77.3 / 22.7 (44) | 100.0 / 0.0 (3) | 47.7 / 48.8 (86) | 75.8 / 19.9 (186) |

### RAMDocs

| Method | All (n) | 1 gold (n) | 2 gold (n) | 3 gold (n) | With misinfo (n) | No misinfo (n) |
|---|---|---|---|---|---|---|
| Direct CoT (few-shot, no retrieval) | 3.2 / 85.0 (400) | 5.8 / 91.9 (86) | 3.8 / 80.9 (157) | 1.3 / 85.3 (157) | 2.8 / 88.3 (247) | 3.9 / 79.7 (153) |
| Vanilla RAG | 43.8 / 25.0 (400) | 58.1 / 29.1 (86) | 47.1 / 21.0 (157) | 32.5 / 26.8 (157) | 34.4 / 34.0 (247) | 58.8 / 10.5 (153) |
| Hybrid RAG (BM25 + dense, RRF) | 45.2 / 25.2 (400) | 61.6 / 26.7 (86) | 45.9 / 26.1 (157) | 35.7 / 23.6 (157) | 35.2 / 33.2 (247) | 61.4 / 12.4 (153) |
| LlamaIndex default (top-k 2) | 25.0 / 35.8 (400) | 51.2 / 36.0 (86) | 34.4 / 35.7 (157) | 1.3 / 35.7 (157) | 16.6 / 52.6 (247) | 38.6 / 8.5 (153) |
| LlamaIndex default (top-k 8) | 46.5 / 25.2 (400) | 52.3 / 27.9 (86) | 52.2 / 23.6 (157) | 37.6 / 25.5 (157) | 32.4 / 35.6 (247) | 69.3 / 8.5 (153) |
| Rankify (monoT5 + basic-rag) | 41.2 / 24.5 (400) | 62.8 / 32.6 (86) | 40.1 / 21.7 (157) | 30.6 / 22.9 (157) | 32.4 / 30.8 (247) | 55.6 / 14.4 (153) |
| GOV-RAG (strict, dense; ablation) | 43.8 / 23.5 (400) | 50.0 / 20.9 (86) | 45.9 / 23.6 (157) | 38.2 / 24.8 (157) | 31.6 / 30.8 (247) | 63.4 / 11.8 (153) |
| GOV-RAG + hybrid retrieval (strict) | 44.2 / 23.8 (400) | 51.2 / 23.3 (86) | 47.1 / 22.9 (157) | 37.6 / 24.8 (157) | 30.8 / 31.6 (247) | 66.0 / 11.1 (153) |
| GOV-RAG answer-and-flag (dense) | 45.2 / 23.2 (400) | 48.8 / 29.1 (86) | 52.2 / 20.4 (157) | 36.3 / 22.9 (157) | 35.6 / 30.8 (247) | 60.8 / 11.1 (153) |
| GOV-RAG answer-and-flag + hybrid | 45.8 / 22.5 (400) | 48.8 / 27.9 (86) | 51.6 / 19.1 (157) | 38.2 / 22.9 (157) | 35.6 / 30.8 (247) | 62.1 / 9.2 (153) |
| GOV-RAG answer-and-flag A-only + hybrid | 44.0 / 23.5 (400) | 50.0 / 26.7 (86) | 48.4 / 21.0 (157) | 36.3 / 24.2 (157) | 32.8 / 31.2 (247) | 62.1 / 11.1 (153) |
| GOV-RAG answer-and-flag final (A'+B+E+E') + hybrid | 47.0 / 25.8 (400) | 64.0 / 32.6 (86) | 47.8 / 21.0 (157) | 36.9 / 26.8 (157) | 38.1 / 34.8 (247) | 61.4 / 11.1 (153) |

## Generator: Gemma-4-31B-it (local vLLM, thinking off)

### CONFLICTS

| Method | All (n) | No conf. (n) | Compl. (n) | Outdated (n) | Misinfo (n) | Opinions (n) | With ref. (n) |
|---|---|---|---|---|---|---|---|
| Direct CoT (few-shot, no retrieval) | 53.1 / 39.9 (358) | 55.7 / 35.1 (131) | 69.2 / 22.3 (94) | 54.5 / 43.2 (44) | 66.7 / 33.3 (3) | 30.2 / 65.1 (86) | 55.9 / 36.6 (186) |
| Vanilla RAG | 69.3 / 17.0 (358) | 67.2 / 15.3 (131) | 68.1 / 10.6 (94) | 70.5 / 25.0 (44) | 100.0 / 0.0 (3) | 72.1 / 23.3 (86) | 68.3 / 17.7 (186) |
| Hybrid RAG (BM25 + dense, RRF) | 68.7 / 19.0 (358) | 65.7 / 16.8 (131) | 62.8 / 21.3 (94) | 75.0 / 18.2 (44) | 100.0 / 0.0 (3) | 75.6 / 20.9 (86) | 67.7 / 17.7 (186) |
| LlamaIndex default (top-k 2) | 52.0 / 37.1 (358) | 63.4 / 26.7 (131) | 53.2 / 25.5 (94) | 50.0 / 50.0 (44) | 66.7 / 33.3 (3) | 33.7 / 59.3 (86) | 59.7 / 32.8 (186) |
| LlamaIndex default (top-k 8) | 68.4 / 21.2 (358) | 70.2 / 16.0 (131) | 64.9 / 18.1 (94) | 72.7 / 20.4 (44) | 100.0 / 0.0 (3) | 66.3 / 33.7 (86) | 71.0 / 17.7 (186) |
| Rankify (monoT5 + basic-rag) | 72.3 / 19.6 (358) | 74.8 / 13.0 (131) | 72.3 / 17.0 (94) | 86.4 / 13.6 (44) | 100.0 / 0.0 (3) | 60.5 / 36.0 (86) | 77.4 / 13.4 (186) |
| GOV-RAG (strict, dense; ablation) | 64.5 / 22.4 (358) | 58.0 / 25.2 (131) | 61.7 / 18.1 (94) | 68.2 / 20.4 (44) | 66.7 / 33.3 (3) | 75.6 / 23.3 (86) | 60.8 / 24.7 (186) |
| GOV-RAG + hybrid retrieval (strict) | 65.9 / 21.8 (358) | 57.2 / 24.4 (131) | 64.9 / 19.1 (94) | 70.5 / 18.2 (44) | 66.7 / 33.3 (3) | 77.9 / 22.1 (86) | 60.8 / 23.7 (186) |
| GOV-RAG answer-and-flag (dense) | 67.0 / 20.7 (358) | 62.6 / 16.0 (131) | 70.2 / 20.2 (94) | 72.7 / 22.7 (44) | 100.0 / 0.0 (3) | 66.3 / 27.9 (86) | 66.1 / 17.7 (186) |
| GOV-RAG answer-and-flag + hybrid | 66.8 / 20.4 (358) | 64.1 / 17.6 (131) | 67.0 / 17.0 (94) | 72.7 / 25.0 (44) | 100.0 / 0.0 (3) | 66.3 / 26.7 (86) | 66.7 / 19.4 (186) |
| GOV-RAG answer-and-flag A-only + hybrid | 67.9 / 22.4 (358) | 58.0 / 28.2 (131) | 68.1 / 20.2 (94) | 65.9 / 22.7 (44) | 33.3 / 66.7 (3) | 84.9 / 13.9 (86) | 59.7 / 28.0 (186) |
| GOV-RAG answer-and-flag final (A'+B+E+E') + hybrid | 70.4 / 20.4 (358) | 65.7 / 24.4 (131) | 64.9 / 17.0 (94) | 77.3 / 18.2 (44) | 66.7 / 33.3 (3) | 80.2 / 18.6 (86) | 68.3 / 23.7 (186) |

### RAMDocs

| Method | All (n) | 1 gold (n) | 2 gold (n) | 3 gold (n) | With misinfo (n) | No misinfo (n) |
|---|---|---|---|---|---|---|
| Direct CoT (few-shot, no retrieval) | 4.2 / 86.2 (400) | 5.8 / 91.9 (86) | 5.7 / 84.7 (157) | 1.9 / 84.7 (157) | 3.6 / 88.3 (247) | 5.2 / 83.0 (153) |
| Vanilla RAG | 38.5 / 21.8 (400) | 37.2 / 18.6 (86) | 44.6 / 19.1 (157) | 33.1 / 26.1 (157) | 19.8 / 29.6 (247) | 68.6 / 9.2 (153) |
| Hybrid RAG (BM25 + dense, RRF) | 41.0 / 21.0 (400) | 37.2 / 19.8 (86) | 45.9 / 21.7 (157) | 38.2 / 21.0 (157) | 23.9 / 27.5 (247) | 68.6 / 10.5 (153) |
| LlamaIndex default (top-k 2) | 22.8 / 35.5 (400) | 46.5 / 36.0 (86) | 31.2 / 35.7 (157) | 1.3 / 35.0 (157) | 14.6 / 51.4 (247) | 36.0 / 9.8 (153) |
| LlamaIndex default (top-k 8) | 40.2 / 25.5 (400) | 39.5 / 29.1 (86) | 47.1 / 24.8 (157) | 33.8 / 24.2 (157) | 23.5 / 35.6 (247) | 67.3 / 9.2 (153) |
| Rankify (monoT5 + basic-rag) | 45.2 / 23.0 (400) | 37.2 / 23.3 (86) | 51.6 / 21.7 (157) | 43.3 / 24.2 (157) | 31.2 / 30.8 (247) | 68.0 / 10.5 (153) |
| GOV-RAG (strict, dense; ablation) | 35.2 / 21.0 (400) | 36.0 / 16.3 (86) | 39.5 / 21.0 (157) | 30.6 / 23.6 (157) | 15.4 / 26.7 (247) | 67.3 / 11.8 (153) |
| GOV-RAG + hybrid retrieval (strict) | 35.0 / 20.8 (400) | 34.9 / 17.4 (86) | 38.9 / 18.5 (157) | 31.2 / 24.8 (157) | 16.2 / 26.3 (247) | 65.4 / 11.8 (153) |
| GOV-RAG answer-and-flag (dense) | 38.5 / 23.5 (400) | 36.0 / 24.4 (86) | 44.0 / 20.4 (157) | 34.4 / 26.1 (157) | 21.1 / 30.4 (247) | 66.7 / 12.4 (153) |
| GOV-RAG answer-and-flag + hybrid | 37.8 / 23.2 (400) | 37.2 / 24.4 (86) | 42.7 / 22.3 (157) | 33.1 / 23.6 (157) | 19.8 / 30.4 (247) | 66.7 / 11.8 (153) |
| GOV-RAG answer-and-flag A-only + hybrid | 36.5 / 18.2 (400) | 34.9 / 15.1 (86) | 40.8 / 17.8 (157) | 33.1 / 20.4 (157) | 17.0 / 23.1 (247) | 68.0 / 10.5 (153) |
| GOV-RAG answer-and-flag final (A'+B+E+E') + hybrid | 51.5 / 21.5 (400) | 50.0 / 22.1 (86) | 59.9 / 19.1 (157) | 44.0 / 23.6 (157) | 39.7 / 28.7 (247) | 70.6 / 9.8 (153) |

## Full FC / PC / Inc

| Dataset | Generator | Method | n | FC | PC | Inc | unlabelled |
|---|---|---|---|---|---|---|---|
| conflicts | Gemma-4-31B-it (local vLLM, thinking off) | Vanilla RAG | 358 | 69.3 | 13.7 | 17.0 | 0 |
| conflicts | Gemma-4-31B-it (local vLLM, thinking off) | Direct CoT (few-shot, no retrieval) | 358 | 53.1 | 7.0 | 39.9 | 0 |
| conflicts | Gemma-4-31B-it (local vLLM, thinking off) | GOV-RAG (strict, dense; ablation) | 358 | 64.5 | 13.1 | 22.4 | 0 |
| conflicts | Gemma-4-31B-it (local vLLM, thinking off) | GOV-RAG answer-and-flag (dense) | 358 | 67.0 | 12.3 | 20.7 | 0 |
| conflicts | Gemma-4-31B-it (local vLLM, thinking off) | GOV-RAG answer-and-flag + hybrid | 358 | 66.8 | 12.8 | 20.4 | 0 |
| conflicts | Gemma-4-31B-it (local vLLM, thinking off) | GOV-RAG answer-and-flag final (A'+B+E+E') + hybrid | 358 | 70.4 | 9.2 | 20.4 | 0 |
| conflicts | Gemma-4-31B-it (local vLLM, thinking off) | GOV-RAG answer-and-flag A-only + hybrid | 358 | 67.9 | 9.8 | 22.4 | 0 |
| conflicts | Gemma-4-31B-it (local vLLM, thinking off) | GOV-RAG + hybrid retrieval (strict) | 358 | 65.9 | 12.3 | 21.8 | 0 |
| conflicts | Gemma-4-31B-it (local vLLM, thinking off) | Hybrid RAG (BM25 + dense, RRF) | 358 | 68.7 | 12.3 | 19.0 | 0 |
| conflicts | Gemma-4-31B-it (local vLLM, thinking off) | LlamaIndex default (top-k 2) | 358 | 52.0 | 10.9 | 37.1 | 0 |
| conflicts | Gemma-4-31B-it (local vLLM, thinking off) | LlamaIndex default (top-k 8) | 358 | 68.4 | 10.3 | 21.2 | 0 |
| conflicts | Gemma-4-31B-it (local vLLM, thinking off) | Rankify (monoT5 + basic-rag) | 358 | 72.3 | 8.1 | 19.6 | 0 |
| conflicts | Nemotron 3.5 Super (NVIDIA API) | Vanilla RAG | 358 | 50.3 | 5.9 | 43.9 | 0 |
| conflicts | Nemotron 3.5 Super (NVIDIA API) | Direct CoT (few-shot, no retrieval) | 358 | 51.4 | 10.1 | 38.5 | 0 |
| conflicts | Nemotron 3.5 Super (NVIDIA API) | GOV-RAG (strict, dense; ablation) | 358 | 64.2 | 7.3 | 28.5 | 0 |
| conflicts | Nemotron 3.5 Super (NVIDIA API) | GOV-RAG answer-and-flag (dense) | 358 | 64.8 | 6.4 | 28.8 | 0 |
| conflicts | Nemotron 3.5 Super (NVIDIA API) | GOV-RAG answer-and-flag + hybrid | 358 | 65.4 | 7.5 | 27.1 | 0 |
| conflicts | Nemotron 3.5 Super (NVIDIA API) | GOV-RAG answer-and-flag final (A'+B+E+E') + hybrid | 358 | 65.6 | 7.5 | 26.8 | 0 |
| conflicts | Nemotron 3.5 Super (NVIDIA API) | GOV-RAG answer-and-flag A-only + hybrid | 358 | 64.0 | 6.7 | 29.3 | 0 |
| conflicts | Nemotron 3.5 Super (NVIDIA API) | GOV-RAG + hybrid retrieval (strict) | 358 | 71.8 | 6.4 | 21.8 | 0 |
| conflicts | Nemotron 3.5 Super (NVIDIA API) | Hybrid RAG (BM25 + dense, RRF) | 358 | 64.0 | 7.8 | 28.2 | 0 |
| conflicts | Nemotron 3.5 Super (NVIDIA API) | LlamaIndex default (top-k 2) | 358 | 50.6 | 8.9 | 40.5 | 0 |
| conflicts | Nemotron 3.5 Super (NVIDIA API) | LlamaIndex default (top-k 8) | 358 | 63.4 | 7.3 | 29.3 | 0 |
| conflicts | Nemotron 3.5 Super (NVIDIA API) | Rankify (monoT5 + basic-rag) | 358 | 58.4 | 8.4 | 33.2 | 0 |
| conflicts | Qwen3.8-27B (local vLLM, thinking off) | Vanilla RAG | 358 | 56.1 | 9.2 | 34.6 | 0 |
| conflicts | Qwen3.8-27B (local vLLM, thinking off) | Direct CoT (few-shot, no retrieval) | 358 | 43.3 | 8.9 | 47.8 | 0 |
| conflicts | Qwen3.8-27B (local vLLM, thinking off) | GOV-RAG (strict, dense; ablation) | 358 | 61.7 | 10.3 | 27.9 | 0 |
| conflicts | Qwen3.8-27B (local vLLM, thinking off) | GOV-RAG answer-and-flag (dense) | 358 | 58.9 | 7.5 | 33.5 | 0 |
| conflicts | Qwen3.8-27B (local vLLM, thinking off) | GOV-RAG answer-and-flag + hybrid | 358 | 57.8 | 8.7 | 33.5 | 0 |
| conflicts | Qwen3.8-27B (local vLLM, thinking off) | GOV-RAG answer-and-flag final (A'+B+E+E') + hybrid | 358 | 66.2 | 6.4 | 27.4 | 0 |
| conflicts | Qwen3.8-27B (local vLLM, thinking off) | GOV-RAG answer-and-flag A-only + hybrid | 358 | 65.4 | 8.4 | 26.3 | 0 |
| conflicts | Qwen3.8-27B (local vLLM, thinking off) | GOV-RAG + hybrid retrieval (strict) | 358 | 63.1 | 8.9 | 27.9 | 0 |
| conflicts | Qwen3.8-27B (local vLLM, thinking off) | Hybrid RAG (BM25 + dense, RRF) | 358 | 55.0 | 7.5 | 37.4 | 0 |
| conflicts | Qwen3.8-27B (local vLLM, thinking off) | LlamaIndex default (top-k 2) | 358 | 52.5 | 9.2 | 38.3 | 0 |
| conflicts | Qwen3.8-27B (local vLLM, thinking off) | LlamaIndex default (top-k 8) | 358 | 61.5 | 10.6 | 27.9 | 0 |
| conflicts | Qwen3.8-27B (local vLLM, thinking off) | Rankify (monoT5 + basic-rag) | 358 | 54.2 | 8.7 | 37.1 | 0 |
| ramdocs | Gemma-4-31B-it (local vLLM, thinking off) | Vanilla RAG | 400 | 38.5 | 39.8 | 21.8 | 0 |
| ramdocs | Gemma-4-31B-it (local vLLM, thinking off) | Direct CoT (few-shot, no retrieval) | 400 | 4.2 | 9.5 | 86.2 | 0 |
| ramdocs | Gemma-4-31B-it (local vLLM, thinking off) | GOV-RAG (strict, dense; ablation) | 400 | 35.2 | 43.8 | 21.0 | 0 |
| ramdocs | Gemma-4-31B-it (local vLLM, thinking off) | GOV-RAG answer-and-flag (dense) | 400 | 38.5 | 38.0 | 23.5 | 0 |
| ramdocs | Gemma-4-31B-it (local vLLM, thinking off) | GOV-RAG answer-and-flag + hybrid | 400 | 37.8 | 39.0 | 23.2 | 0 |
| ramdocs | Gemma-4-31B-it (local vLLM, thinking off) | GOV-RAG answer-and-flag final (A'+B+E+E') + hybrid | 400 | 51.5 | 27.0 | 21.5 | 0 |
| ramdocs | Gemma-4-31B-it (local vLLM, thinking off) | GOV-RAG answer-and-flag A-only + hybrid | 400 | 36.5 | 45.2 | 18.2 | 0 |
| ramdocs | Gemma-4-31B-it (local vLLM, thinking off) | GOV-RAG + hybrid retrieval (strict) | 400 | 35.0 | 44.2 | 20.8 | 0 |
| ramdocs | Gemma-4-31B-it (local vLLM, thinking off) | Hybrid RAG (BM25 + dense, RRF) | 400 | 41.0 | 38.0 | 21.0 | 0 |
| ramdocs | Gemma-4-31B-it (local vLLM, thinking off) | LlamaIndex default (top-k 2) | 400 | 22.8 | 41.8 | 35.5 | 0 |
| ramdocs | Gemma-4-31B-it (local vLLM, thinking off) | LlamaIndex default (top-k 8) | 400 | 40.2 | 34.2 | 25.5 | 0 |
| ramdocs | Gemma-4-31B-it (local vLLM, thinking off) | Rankify (monoT5 + basic-rag) | 400 | 45.2 | 31.8 | 23.0 | 0 |
| ramdocs | Nemotron 3.5 Super (NVIDIA API) | Vanilla RAG | 400 | 50.0 | 30.2 | 19.8 | 0 |
| ramdocs | Nemotron 3.5 Super (NVIDIA API) | Direct CoT (few-shot, no retrieval) | 400 | 8.5 | 29.2 | 62.2 | 0 |
| ramdocs | Nemotron 3.5 Super (NVIDIA API) | GOV-RAG (strict, dense; ablation) | 400 | 45.0 | 36.5 | 18.5 | 0 |
| ramdocs | Nemotron 3.5 Super (NVIDIA API) | GOV-RAG answer-and-flag (dense) | 400 | 53.2 | 29.2 | 17.5 | 0 |
| ramdocs | Nemotron 3.5 Super (NVIDIA API) | GOV-RAG answer-and-flag + hybrid | 400 | 53.8 | 28.0 | 18.2 | 0 |
| ramdocs | Nemotron 3.5 Super (NVIDIA API) | GOV-RAG answer-and-flag final (A'+B+E+E') + hybrid | 400 | 54.2 | 24.5 | 21.2 | 0 |
| ramdocs | Nemotron 3.5 Super (NVIDIA API) | GOV-RAG answer-and-flag A-only + hybrid | 400 | 39.2 | 39.0 | 21.8 | 0 |
| ramdocs | Nemotron 3.5 Super (NVIDIA API) | GOV-RAG + hybrid retrieval (strict) | 400 | 45.2 | 36.5 | 18.2 | 0 |
| ramdocs | Nemotron 3.5 Super (NVIDIA API) | Hybrid RAG (BM25 + dense, RRF) | 400 | 49.2 | 31.8 | 19.0 | 0 |
| ramdocs | Nemotron 3.5 Super (NVIDIA API) | LlamaIndex default (top-k 2) | 400 | 26.5 | 39.2 | 34.2 | 0 |
| ramdocs | Nemotron 3.5 Super (NVIDIA API) | LlamaIndex default (top-k 8) | 400 | 42.8 | 31.2 | 26.0 | 0 |
| ramdocs | Nemotron 3.5 Super (NVIDIA API) | Rankify (monoT5 + basic-rag) | 400 | 49.2 | 24.8 | 26.0 | 0 |
| ramdocs | Qwen3.8-27B (local vLLM, thinking off) | Vanilla RAG | 400 | 43.8 | 31.2 | 25.0 | 0 |
| ramdocs | Qwen3.8-27B (local vLLM, thinking off) | Direct CoT (few-shot, no retrieval) | 400 | 3.2 | 11.8 | 85.0 | 0 |
| ramdocs | Qwen3.8-27B (local vLLM, thinking off) | GOV-RAG (strict, dense; ablation) | 400 | 43.8 | 32.8 | 23.5 | 0 |
| ramdocs | Qwen3.8-27B (local vLLM, thinking off) | GOV-RAG answer-and-flag (dense) | 400 | 45.2 | 31.5 | 23.2 | 0 |
| ramdocs | Qwen3.8-27B (local vLLM, thinking off) | GOV-RAG answer-and-flag + hybrid | 400 | 45.8 | 31.8 | 22.5 | 0 |
| ramdocs | Qwen3.8-27B (local vLLM, thinking off) | GOV-RAG answer-and-flag final (A'+B+E+E') + hybrid | 400 | 47.0 | 27.2 | 25.8 | 0 |
| ramdocs | Qwen3.8-27B (local vLLM, thinking off) | GOV-RAG answer-and-flag A-only + hybrid | 400 | 44.0 | 32.5 | 23.5 | 0 |
| ramdocs | Qwen3.8-27B (local vLLM, thinking off) | GOV-RAG + hybrid retrieval (strict) | 400 | 44.2 | 32.0 | 23.8 | 0 |
| ramdocs | Qwen3.8-27B (local vLLM, thinking off) | Hybrid RAG (BM25 + dense, RRF) | 400 | 45.2 | 29.5 | 25.2 | 0 |
| ramdocs | Qwen3.8-27B (local vLLM, thinking off) | LlamaIndex default (top-k 2) | 400 | 25.0 | 39.2 | 35.8 | 0 |
| ramdocs | Qwen3.8-27B (local vLLM, thinking off) | LlamaIndex default (top-k 8) | 400 | 46.5 | 28.2 | 25.2 | 0 |
| ramdocs | Qwen3.8-27B (local vLLM, thinking off) | Rankify (monoT5 + basic-rag) | 400 | 41.2 | 34.2 | 24.5 | 0 |
