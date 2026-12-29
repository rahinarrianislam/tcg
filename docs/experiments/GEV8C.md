# GEV8-C: Matched external comparator statistics

## Cohort

10,281 technically eligible Georgia ECGs with frozen
predictions from all four comparison models.

Retain the original GEV5 endpoint eligibility masks.

## Primary comparisons

- TCG SSL minus XResNet101: CD/HYP/STTC macro AUROC.
- TCG SSL minus Inception1D: CD/HYP/STTC macro AUROC.
- TCG SSL minus DeepECG-SL: CD/HYP macro AUROC.

Use paired recording-level bootstrap resampling for Georgia.
Apply Bonferroni adjustment across the three primary contrasts.

## Secondary analyses

Classwise AUROC, AP, Brier score, two-class macro performance,
expanded diagnostic crosswalk point estimates, and comparative
PTB-XL-to-Georgia performance changes.

Use patient-clustered bootstrap resampling for PTB-XL.

Use 5,000 resamples per cohort.

DeepECG uses unlabeled cohort-adaptive vendor preprocessing.
Checkpoint-level training independence remains qualified.
Bootstrap intervals are conditional on finalized predictions.

No training, threshold selection or calibration.
