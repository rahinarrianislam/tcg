# GEV7-B: Coverage-aware external validation

## Frozen protocol amendment

Of 10,344 Georgia recordings, 10,333 successfully
completed the original extraction procedure.

Eleven reproducible extraction failures were identified
without accessing diagnostic labels or predictions.

Primary diagnostic metrics are conditional on successful
extraction and the original endpoint eligibility criteria.
Extraction failures remain part of the cohort denominator
for coverage reporting.

## Endpoints

CD, HYP and STTC, using the frozen GEV5 reference.

Report AUROC, average precision, Brier score and their
macro averages, with 2,000 bootstrap replicates.

Use patient-clustered resampling for PTB-XL and
recording-level resampling for Georgia.

Retain the original primary and expanded crosswalks.

## Missing predictions

Report classwise positive, negative and masked counts
among excluded recordings.

Calculate conservative best/worst-case ranking bounds
and Brier bounds for the entire eligible cohort.
These are sensitivity analyses, not imputed predictions.

## Restrictions

No training, calibration, threshold optimization,
checkpoint modification, crosswalk adjustment or
changes to the original extraction and inference modules.

The extraction cohort is locked before inference.
Diagnostic labels are accessed only during evaluation.
