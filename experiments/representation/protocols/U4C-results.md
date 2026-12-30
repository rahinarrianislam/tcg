# U4-C: Five-seed dual-Transformer results

Run:
results/u4c_dual_confirmation_v1/20261228_140757_885918

Provenance:
results/_provenance/u4c/20261228T190757_d5e0bafd003f.json

## Development performance

| Model | Macro AUROC | Macro AP | Macro F1 |
|---|---:|---:|---:|
| Frozen SSL | 0.947170 | 0.861873 | 0.767011 |
| Frozen AC15 | 0.945514 | 0.858670 | 0.761953 |
| Equal fusion | 0.947809 | 0.863355 | 0.764802 |
| Self-fusion | 0.947115 | 0.862220 | 0.772110 |
| Dual Transformer | 0.948260 | 0.863551 | 0.776687 |

Dual versus self-fusion macro AUROC:
+0.001145, adjusted CI [0.000058, 0.002232].

Dual versus frozen SSL:
+0.001090, adjusted CI [-0.000209, 0.002388].

Dual versus equal fusion:
+0.000451, adjusted CI [-0.000693, 0.001595].

The dual Transformer has the highest point estimates
for macro AUROC, AP and F1. Superiority over frozen SSL
and equal fusion remains statistically unestablished.

HYP AUROC was unchanged relative to frozen SSL.
HYP F1 increased from 0.612529 to 0.628319.

Balanced five-encoder mixed ensembles did not outperform
the five-encoder SSL ensemble in macro AUROC.

These results justify further investigation of learned
Transformer complementarity, subtype supervision and
representation-level fine-tuning.

Fold 9 and fold 10 were not evaluated.
