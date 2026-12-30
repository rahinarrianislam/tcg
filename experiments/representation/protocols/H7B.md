# H7-B | Shared HYP false-positive budget

## Motivation

H7-A run 20261227_195923_486915 identified substantial
non-LVH discrimination in frozen spatial lead embeddings.

On fold 8, the non-LVH specialist obtained AUROC 0.88851
and AP 0.30285, compared with 0.81429 and 0.08194 for
the original frozen HYP classifier.

The original classifier detected 2 of 55 non-LVH positives
at matched 98% specificity. The specialist detected 18.

The specialist comparison excluded LVH positives.

## Objective

Determine whether the original SSL HYP classifier and
the non-LVH specialist can complement one another under
a shared false-positive constraint.

## Cohort

Use only H7-A fold 8 predictions.

Negative ECGs: 1861.
LVH-containing positives: 213.
Remaining HYP positives: 55.

## Methods

Evaluate the original SSL classifier, composite subtype
classifier and non-LVH specialist.

Define two-branch detection as the logical union of
the frozen HYP and non-LVH specialist decisions.

For fixed allocations, divide the available false-positive
budget between the original and specialist classifiers.

Evaluate original/specialist allocations of 90/10, 75/25
and 50/50.

Thresholds are determined using negative scores only.

Evaluate both 95% and 98% specificity targets.

Use five patient-separated partitions for cross-fitted
threshold estimation. These partitions do not refit
the H7-A models.

The H7-A backbone previously used fold 8 for stopping.

## Exploratory frontier

Enumerate possible original-classifier false-positive
budgets and allocate remaining capacity to the specialist
among negatives not already detected.

The resulting frontier uses evaluation labels and is
an optimistic within-cohort analysis.

Do not transfer optimized frontier thresholds to other
cohorts or report them as independent validation.

## Outputs

Report overall, LVH and non-LVH detections, false positives,
specificity, sensitivity and paired gains and losses.

Store fixed allocation, cross-fitted and exploratory
results separately.

No original models or predictions are modified.

No fold 9, fold 10 or Georgia evaluation is performed.
