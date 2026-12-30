# H8-A Results

Run: 20261227_202314_815593
Provenance: 20261228T012314_9e77e1fc7cff.json

All 20 optimizations converged following covariance preconditioning.

## Fold 8 at 98% specificity target

| Model | AUROC | AP | LVH TP | Non-LVH TP | FP |
|---|---:|---:|---:|---:|---:|
| Frozen | .92327 | .71972 | 136 | 2 | 37 |
| Binary | .92493 | .72277 | 132 | 3 | 37 |
| Split | .92632 | .72554 | 132 | 6 | 37 |
| Binary-OP | .91888 | .71533 | 129 | 7 | 37 |
| Split-OP | .92213 | .72000 | 126 | 8 | 37 |

Non-LVH AUROC improved from .81429 to .85464 under Split-OP.
At the 95% target Binary achieved 179 versus 171 true positives,
including 164 versus 161 LVH true positives.

No candidate satisfied the prespecified 98% advancement screen.
Fold 9 was not evaluated. No fold 10 or external scoring occurred.

Proceed to nonlinear subtype-specific lead attention with explicit
P-wave/QRS morphology and high-scoring-negative ranking.
