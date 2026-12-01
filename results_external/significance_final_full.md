# Paired significance: govrag_hybrid_answerandflag_final vs RAG baselines and GOV-RAG ablations (full split; judge gpt-oss-120b)

Δ = GOV-RAG row minus comparison, in points. FC: positive is better for GOV-RAG. Inc: negative is better.
Per-cell p: exact McNemar on discordant pairs (\* p<0.05, \*\* p<0.01, uncorrected). Pooled: mean of the 6 cell Δs, paired bootstrap 95% CI (B=10000), sign-flip permutation p, Holm-corrected within each family.

## FC

| vs | conf Nemotron | conf Qwen | conf Gemma | ramd Nemotron | ramd Qwen | ramd Gemma | pooled Δ [95% CI] | p (perm) | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| *RAG baselines* | | | | | | | | | |
| Vanilla RAG | +17.0** | +10.9** | +0.0 | +3.8* | +3.4 | +13.0** | +8.0 [+6.6, +9.5] | 0.0001 | 0.0005 |
| Hybrid RAG | +4.4 | +11.6** | +0.9 | +3.2 | +1.6 | +9.8** | +5.2 [+3.7, +6.7] | 0.0001 | 0.0005 |
| LlamaIndex k2 | +16.4** | +14.8** | +19.4** | +27.2** | +21.6** | +27.6** | +21.2 [+19.2, +23.1] | 0.0001 | 0.0005 |
| LlamaIndex k8 | +3.3 | +6.1** | +1.5 | +10.2** | +1.4 | +10.8** | +5.6 [+3.9, +7.2] | 0.0001 | 0.0005 |
| Rankify | +7.0** | +12.4** | -1.5 | +3.6 | +5.6** | +5.0* | +5.4 [+3.7, +7.1] | 0.0001 | 0.0005 |
| *GOV-RAG ablations* | | | | | | | | | |
| Variant 3 | +2.6 | +9.6** | +3.1 | -0.2 | +1.8 | +13.0** | +5.0 [+3.5, +6.4] | 0.0001 | 0.0002 |
| strict + hybrid | -3.1 | +3.7* | +3.7* | +8.0** | +3.0 | +16.0** | +5.2 [+3.8, +6.6] | 0.0001 | 0.0002 |

## Inc

| vs | conf Nemotron | conf Qwen | conf Gemma | ramd Nemotron | ramd Qwen | ramd Gemma | pooled Δ [95% CI] | p (perm) | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| *RAG baselines* | | | | | | | | | |
| Vanilla RAG | -17.5** | -7.9** | +3.7* | +2.0 | -1.0 | +0.6 | -3.3 [-4.8, -1.9] | 0.0001 | 0.0005 |
| Hybrid RAG | -2.6 | -9.6** | +2.4 | +3.0 | -0.2 | +1.0 | -1.0 [-2.4, +0.4] | 0.1787 | 0.1787 |
| LlamaIndex k2 | -14.2** | -12.7** | -17.7** | -12.6** | -10.0** | -13.2** | -13.4 [-15.3, -11.5] | 0.0001 | 0.0005 |
| LlamaIndex k8 | -2.2 | -2.4 | +0.2 | -5.0* | -0.6 | -3.2 | -2.2 [-3.7, -0.6] | 0.0064 | 0.0128 |
| Rankify | -5.2* | -10.3** | +1.7 | -3.4 | +0.4 | -1.8 | -3.1 [-4.7, -1.5] | 0.0001 | 0.0005 |
| *GOV-RAG ablations* | | | | | | | | | |
| Variant 3 | -2.4 | -7.2** | +0.0 | +4.6** | +2.8 | -0.6 | -0.5 [-1.8, +0.9] | 0.4975 | 0.4975 |
| strict + hybrid | +3.3 | -1.1 | -0.4 | +4.0* | +2.2 | +1.4 | +1.6 [+0.3, +2.9] | 0.0197 | 0.0394 |

Items per cell: conf Nemotron 458, conf Qwen 458, conf Gemma 458, ramd Nemotron 500, ramd Qwen 500, ramd Gemma 500

