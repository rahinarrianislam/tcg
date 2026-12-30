# GEV8-D: Matched external diagnostic subtype decomposition

## Objective

Determine the diagnostic subtype contributions to the external
AUROC differences between frozen TCG-SSL and its comparators.

## Cohort

Use the exact GEV8-C common cohort of 10,281 Georgia recordings.
Retain the independently frozen GEV5 endpoint eligibility rules.

## Methods

Partition superclass-positive recordings by their exact sets of
native positive diagnostic codes. Compare each partition against
the same superclass-negative recordings.

The contribution of each partition to the comparator-minus-TCG
AUROC difference is its AUROC difference multiplied by its
fraction of superclass-positive recordings.

Verify that the contributions sum to the original full-class
AUROC difference.

All subtype analyses are exploratory. No threshold selection,
model fitting, checkpoint changes, or external adaptation
are permitted.

DeepECG-SL is evaluated only for its supported CD/HYP endpoints.

## Provenance

Hash the original prediction archives, frozen reference,
cohort inventory, source headers and resulting tables.
