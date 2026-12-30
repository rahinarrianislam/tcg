# H7-C | Internal transfer of the H7-B 75/25 rule

## Motivation

H7-A run 20261227_195923_486915 established frozen
representation subtype discrimination.

H7-B run 20261227_200440_864252 evaluated shared
false-positive budgets.

At the cross-fitted 98% target, fold 8 results were
145 versus 137 true positives at 37 false positives each.

LVH detections fell from 135 to 131.
Other HYP detections rose from 2 to 14.

The candidate was selected using fold 8.

Fold 9 has informed prior analyses and remains an
internal evaluation cohort.

## Procedure

Reproduce the same three-class lead classifier on folds
1-7 using seeds 42-46.

Verify every fitted specialist against archived fold 8
predictions.

Lock cutoffs using all 1,861 fold 8 negatives before
scoring fold 9.

Allow 37 false positives for frozen SSL alone.

The alternative uses the union of frozen SSL at 27
false positives and the non-LVH specialist at 10
false positives.

Do not retune thresholds using fold 9.

Evaluate all HYP-eligible fold 9 recordings.

## Statistical analysis

Report sensitivity changes overall and by subtype,
together with specificity changes.

Use 10,000 paired patient-clustered resamples conditional
on fixed classifiers and cutoffs.

Bonferroni percentile intervals cover the four
exploratory contrasts.

## Advancement criteria

Require observed specificity of at least 98%, positive
adjusted lower confidence limits for overall and non-LVH
sensitivity gains, and no net LVH detection loss.

The final LVH check is descriptive.

Passing does not establish formal noninferiority,
clinical utility or external validity.

## Reproduction

    venv/bin/python -B -u -m experiments.representation.h7c_transfer

Archive the fitted specialist parameters, locked thresholds,
paired statistics and execution manifest.
