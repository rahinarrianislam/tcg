# GEV7-B: External validation results

Run: results/gev7_coverage_v1/20261228_193828_814937

## Extraction coverage

- Total recordings: 10,344
- Successfully evaluated: 10,333
- Extraction failures: 11
- Coverage: 99.894%
- All 11 failures reproduced under unchanged extraction.

## Primary diagnostic results

| Class | PTB-XL AUROC | Georgia AUROC | Georgia AP |
|---|---:|---:|---:|
| CD | 0.936157 | 0.891019 | 0.710524 |
| HYP | 0.911621 | 0.806925 | 0.575562 |
| STTC | 0.941498 | 0.825672 | 0.761410 |
| Macro | 0.929758 | 0.841206 | 0.682499 |

Georgia macro AUROC 95% CI: 0.835976–0.846203.

Macro AUROC difference: -0.088553.
95% CI: -0.098844 to -0.078442.

Georgia macro Brier: 0.150612.
Georgia expanded-crosswalk macro AUROC: 0.838119.

## Missing-prediction sensitivity analysis

Primary macro AUROC bounds: 0.839534–0.841521.

The 11 extraction failures cannot account for the
observed external discrimination deficit.

## Verification

- Five original seeds reproduced with zero error.
- Both prospective provenance stages completed.
- No external training or recalibration.
- Original tensor archives retained.
- Weighted metric and missing-prediction tests passed.

## Limitations

Recording-level Georgia bootstrap.
Dataset independence audit remains necessary.
Diagnostic definitions and cohort prevalence differ.
No claims of clinical superiority or deployment readiness.
Future Georgia comparisons are secondary analyses.
