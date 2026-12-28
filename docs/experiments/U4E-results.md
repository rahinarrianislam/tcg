# U4-E results

Run:
results/u4e_ranking_attention_v1/20261228_142437_640733

Provenance:
results/_provenance/u4e/20261228T192437_187f871c5bab.json

| Variant | Macro AUROC | Macro AP | HYP AP |
|---|---:|---:|---:|
| Original dual | 0.943799 | 0.854718 | 0.718827 |
| Joint BCE | 0.944032 | 0.854842 | 0.718765 |
| Macro ranking | 0.944074 | 0.854886 | 0.718842 |
| Targeted ranking | 0.937554 | 0.841800 | 0.668117 |

Macro ranking did not establish improvement over BCE.

Targeted ranking increased non-LVH AP from 0.095033
to 0.134322 and IVCD AP from 0.326502 to 0.359358.

However, targeted ranking significantly reduced macro
AUROC and HYP AP relative to the original dual model.

Non-LVH and IVCD sensitivity gains were statistically
inconclusive after multiplicity adjustment.

Decision: neither ranking objective advances.
Retain the U4-C model.

Next: joint encoder representation fine-tuning.
