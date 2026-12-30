# M8-A — Commercial AUROC deficit decomposition

## Objective

Identify the diagnostic code groups contributing to
the frozen TCG-SSL AUROC deficit relative to supervised
GE 12SL and Glasgow feature classifiers.

## Method

For each eligible positive ECG, calculate the proportion
of eligible negative ECGs receiving a lower diagnostic
score, with tied scores receiving half credit.

The mean positive-record concordance exactly equals
classwise AUROC.

Partition positive ECGs by their complete positive
diagnostic code signature. The prevalence-weighted
differences in concordance exactly reconstruct the
overall AUROC difference.

HYP additionally receives an LVH versus non-LVH
partition using the existing diagnostic audit.

Evaluate native GE-only and TCG-only correct decisions
using the immutable M6 fixed-threshold predictions.

All groups are exploratory and descriptive. No model
selection, fitting or threshold adjustment occurs.
Fold 10 is excluded.
