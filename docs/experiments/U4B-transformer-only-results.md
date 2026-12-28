# U4-B results

Run:
results/u4b_transformer_only_v1/20261228_140120_374193

Provenance:
results/_provenance/20261228T190120_d421f02d3bbc.json

## Development results

| Model | Macro AUROC | Macro AP | Macro F1 |
|---|---:|---:|---:|
| Frozen SSL | 0.941539 | 0.849714 | 0.758833 |
| Frozen AC15 | 0.936383 | 0.839919 | 0.741077 |
| Equal fusion | 0.943891 | 0.854833 | 0.753536 |
| Self-fusion | 0.941661 | 0.849860 | 0.763963 |
| Dual | 0.943799 | 0.854718 | 0.763668 |

The dual Transformer improved macro AUROC over frozen SSL
by 0.002260, adjusted CI [0.000464, 0.004056].

Against parameter-matched self-fusion, the difference was
0.002137, adjusted CI [0.000833, 0.003442].

HYP AP increased from 0.711780 to 0.718827.
The adjusted interval included zero.

The advancement criterion was met. Learned fusion did not
establish superiority over equal probability fusion.

These are single-seed development results, not independent
clinical or commercial superiority evidence.
