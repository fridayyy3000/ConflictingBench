# Final row (A'+B+E+E') on held-out items: all minus (seed-2026 dev ∪ 127 Gemma RAMDocs diagnostic ∪ 40 CONFLICTS opinion)

Judge: openai/gpt-oss-120b. Diagnostic overlap with dev is counted once.

| dataset | generator | n all | dev | diagnostic | union excluded | held-out n | FC / Inc (%) held-out | FC/PC/Inc counts | FC / Inc (%) test split |
|---|---|---|---|---|---|---|---|---|---|
| conflicts | Nemotron | 458 | 100 | 40 | 130 | 328 | 67.4 / 25.0 | 221/25/82 | 65.6 / 26.8 |
| conflicts | Qwen3.8-27B | 458 | 100 | 40 | 130 | 328 | 66.5 / 26.8 | 218/22/88 | 66.2 / 27.4 |
| conflicts | Gemma-4-31B-it | 458 | 100 | 40 | 130 | 328 | 68.0 / 22.3 | 223/32/73 | 70.4 / 20.4 |
| ramdocs | Nemotron | 500 | 100 | 127 | 200 | 300 | 54.3 / 21.0 | 163/74/63 | 54.2 / 21.2 |
| ramdocs | Qwen3.8-27B | 500 | 100 | 127 | 200 | 300 | 48.0 / 22.7 | 144/88/68 | 47.0 / 25.8 |
| ramdocs | Gemma-4-31B-it | 500 | 100 | 127 | 200 | 300 | 55.0 / 23.7 | 165/64/71 | 51.5 / 21.5 |
