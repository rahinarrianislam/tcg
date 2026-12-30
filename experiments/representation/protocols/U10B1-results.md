# U10-B1 — Statement-specific modality fusion results

Run 20261229_020031_813045.
Seed 42. PTB-XL fold 8 development.

The original dual control reproduced with zero maximum
logit discrepancy.

| Architecture | Supported AUROC | Supported AP |
|---|---:|---:|
| Morphology | 0.897357 | 0.423371 |
| Original dual | 0.916427 | 0.449381 |
| Separate attention | 0.916584 | 0.447450 |
| Static gate | 0.917187 | 0.450104 |
| Dynamic gate | 0.917330 | 0.450749 |
| Category gate | 0.921069 | 0.463477 |

Category gating achieved supported diagnostic AP 0.495956,
rhythm AP 0.714651 and form AP 0.268261.

Across all 71 statements it achieved AUROC 0.914511
and AP 0.298975.

The separate and category-gated models allocated 38,231
parameters each. Learned gating was less effective on the
supported aggregate endpoints in this seed.

Category gating was selected after development inspection.
The historical U10-A2 manifest linkage remains unresolved.
Checkpoint compatibility, fingerprints and prediction
reproduction were verified.

These results remain exploratory.
