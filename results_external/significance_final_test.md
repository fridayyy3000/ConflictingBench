# Paired significance: govrag_hybrid_answerandflag_final vs RAG baselines and GOV-RAG ablations (test split; judge gpt-oss-120b)

Δ = GOV-RAG row minus comparison, in points. FC: positive is better for GOV-RAG. Inc: negative is better.
Per-cell p: exact McNemar on discordant pairs (\* p<0.05, \*\* p<0.01, uncorrected). Pooled: mean of the 6 cell Δs, paired bootstrap 95% CI (B=10000), sign-flip permutation p, Holm-corrected within each family.

## FC

| vs | conf Nemotron | conf Qwen | conf Gemma | ramd Nemotron | ramd Qwen | ramd Gemma | pooled Δ [95% CI] | p (perm) | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| *RAG baselines* | | | | | | | | | |
| Vanilla RAG | +15.4** | +10.1** | +1.1 | +4.2 | +3.2 | +13.0** | +7.8 [+6.1, +9.5] | 0.0001 | 0.0005 |
| Hybrid RAG | +1.7 | +11.2** | +1.7 | +5.0* | +1.8 | +10.5** | +5.3 [+3.6, +7.0] | 0.0001 | 0.0005 |
| LlamaIndex k2 | +15.1** | +13.7** | +18.4** | +27.8** | +22.0** | +28.7** | +21.0 [+18.8, +23.2] | 0.0001 | 0.0005 |
| LlamaIndex k8 | +2.2 | +4.7 | +2.0 | +11.5** | +0.5 | +11.2** | +5.4 [+3.5, +7.2] | 0.0001 | 0.0005 |
| Rankify | +7.3** | +12.0** | -2.0 | +5.0* | +5.8* | +6.2** | +5.7 [+3.8, +7.6] | 0.0001 | 0.0005 |
| *GOV-RAG ablations* | | | | | | | | | |
| Variant 3 | +0.3 | +8.4** | +3.6 | +0.5 | +1.2 | +13.8** | +4.6 [+3.1, +6.2] | 0.0001 | 0.0002 |
| strict + hybrid | -6.1** | +3.1 | +4.5* | +9.0** | +2.8 | +16.5** | +4.9 [+3.3, +6.5] | 0.0001 | 0.0002 |

## Inc

| vs | conf Nemotron | conf Qwen | conf Gemma | ramd Nemotron | ramd Qwen | ramd Gemma | pooled Δ [95% CI] | p (perm) | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| *RAG baselines* | | | | | | | | | |
| Vanilla RAG | -17.0** | -7.3** | +3.4 | +1.5 | +0.8 | -0.2 | -3.2 [-4.8, -1.5] | 0.0003 | 0.0012 |
| Hybrid RAG | -1.4 | -10.1** | +1.4 | +2.2 | +0.5 | +0.5 | -1.1 [-2.8, +0.5] | 0.1767 | 0.1767 |
| LlamaIndex k2 | -13.7** | -10.9** | -16.8** | -13.0** | -10.0** | -14.0** | -13.1 [-15.1, -11.0] | 0.0001 | 0.0005 |
| LlamaIndex k8 | -2.5 | -0.6 | -0.8 | -4.8* | +0.5 | -4.0 | -2.0 [-3.7, -0.3] | 0.0221 | 0.0442 |
| Rankify | -6.4** | -9.8** | +0.8 | -4.8* | +1.2 | -1.5 | -3.4 [-5.2, -1.7] | 0.0005 | 0.0015 |
| *GOV-RAG ablations* | | | | | | | | | |
| Variant 3 | -0.3 | -6.1** | +0.0 | +3.0 | +3.2* | -1.8 | -0.3 [-1.8, +1.1] | 0.6706 | 0.6706 |
| strict + hybrid | +5.0* | -0.6 | -1.4 | +3.0 | +2.0 | +0.8 | +1.5 [+0.1, +2.9] | 0.0435 | 0.0870 |

Items per cell: conf Nemotron 358, conf Qwen 358, conf Gemma 358, ramd Nemotron 400, ramd Qwen 400, ramd Gemma 400

