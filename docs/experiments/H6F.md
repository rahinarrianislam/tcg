# H6-F — Matched HYP subtype discrimination

## Motivation

H6-E identified 125 LVH-containing recordings among
126 frozen SSL HYP true positives.

At the locked threshold, sensitivity was 125/210 among
LVH-containing positives and 1/58 among non-LVH positives.

## Objective

Determine whether the observed disparity reflects weak
score discrimination, threshold transfer, or a problem
shared with alternative ECG representations.

## Cohort

Use the established PTB-XL fold 9 internal evaluation cohort.

Use all eligible HYP-negative ECGs as a shared reference
for subtype ranking.

Exclude other HYP-positive ECGs from each subtype comparison.

Evaluate LVH-containing and non-LVH HYP separately.

Evaluate exact single-code subtypes descriptively.

## Comparators

Frozen TCG SSL, GE 12SL features, Glasgow features,
ECGDeli features, XResNet101 and Inception1D.

Commercial feature classifiers are distinct from native
commercial interpretation systems.

## Metrics

AUROC, average precision, sensitivity at matched 95% and
98% specificity, and median positive probability.

All matched-specificity comparisons are exploratory
within-fold ROC analyses.

Thresholds must not be transferred to external evaluation.

## Interpretation

Low sensitivity at a frozen cutoff can coexist with useful
ranking ability.

Small subtype cohorts require cautious interpretation.

This analysis is exploratory and does not establish
superiority or subtype-specific clinical validity.

No training, architecture selection on fold 10, external
evaluation or checkpoint modification is performed.
