# Paired significance: govrag_hybrid_answerandflag_final vs RAG baselines and GOV-RAG ablations (heldout split; judge gpt-oss-120b)

Δ = GOV-RAG row minus comparison, in points. FC: positive is better for GOV-RAG. Inc: negative is better.
Per-cell p: exact McNemar on discordant pairs (\* p<0.05, \*\* p<0.01, uncorrected). Pooled: mean of the 6 cell Δs, paired bootstrap 95% CI (B=10000), sign-flip permutation p, Holm-corrected within each family.

## FC

| vs | conf Nemotron | conf Qwen | conf Gemma | ramd Nemotron | ramd Qwen | ramd Gemma | pooled Δ [95% CI] | p (perm) | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| *RAG baselines* | | | | | | | | | |
| Vanilla RAG | +13.7** | +6.7** | +0.3 | +0.7 | +0.7 | +4.7* | +4.5 [+2.8, +6.2] | 0.0001 | 0.0005 |
| Hybrid RAG | -1.2 | +7.3** | +0.6 | -0.3 | +0.3 | +4.3* | +1.8 [+0.2, +3.5] | 0.0324 | 0.0648 |
| LlamaIndex k2 | +14.0** | +10.7** | +14.6** | +22.3** | +18.7** | +28.3** | +18.1 [+15.7, +20.5] | 0.0001 | 0.0005 |
| LlamaIndex k8 | -0.3 | +1.2 | +0.3 | +3.7 | -4.0 | +6.7** | +1.3 [-0.6, +3.1] | 0.1847 | 0.1847 |
| Rankify | +4.0 | +7.6** | -4.3 | +0.0 | +6.3* | +4.3 | +3.0 [+1.1, +4.9] | 0.0026 | 0.0078 |
| *GOV-RAG ablations* | | | | | | | | | |
| Variant 3 | -2.4 | +4.6* | +2.1 | -3.0 | +0.3 | +4.7** | +1.0 [-0.5, +2.6] | 0.1813 | 0.3626 |
| strict + hybrid | -5.8* | +0.9 | +4.6* | -1.3 | -1.3 | +9.3** | +1.1 [-0.5, +2.6] | 0.2014 | 0.3626 |

## Inc

| vs | conf Nemotron | conf Qwen | conf Gemma | ramd Nemotron | ramd Qwen | ramd Gemma | pooled Δ [95% CI] | p (perm) | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| *RAG baselines* | | | | | | | | | |
| Vanilla RAG | -15.2** | -3.7 | +4.3* | -1.0 | -2.3 | -0.7 | -3.1 [-4.7, -1.5] | 0.0003 | 0.0012 |
| Hybrid RAG | +1.8 | -5.8* | +2.7 | +1.3 | -2.3 | -0.7 | -0.5 [-2.1, +1.2] | 0.5711 | 0.5711 |
| LlamaIndex k2 | -11.9** | -8.2** | -13.7** | -4.7 | -6.3* | -5.7* | -8.4 [-10.6, -6.3] | 0.0001 | 0.0005 |
| LlamaIndex k8 | -0.3 | +2.7 | +1.2 | -4.0 | -2.7 | -3.0 | -1.0 [-2.7, +0.7] | 0.2519 | 0.5037 |
| Rankify | -2.4 | -5.5* | +3.0 | -4.3 | -3.0 | -2.0 | -2.4 [-4.2, -0.5] | 0.0105 | 0.0315 |
| *GOV-RAG ablations* | | | | | | | | | |
| Variant 3 | +2.7 | -1.8 | +1.5 | +1.7 | +0.0 | -7.3** | -0.5 [-2.0, +1.0] | 0.4838 | 0.4838 |
| strict + hybrid | +5.2** | +1.5 | -0.9 | +1.3 | +0.0 | -0.7 | +1.1 [-0.4, +2.5] | 0.1587 | 0.3174 |

Items per cell: conf Nemotron 328, conf Qwen 328, conf Gemma 328, ramd Nemotron 300, ramd Qwen 300, ramd Gemma 300

