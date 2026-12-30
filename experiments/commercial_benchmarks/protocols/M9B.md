# M9-B — Matched public ECG model benchmarking

## Objective

Compare frozen TCG SSL against released ECGFounder and DeepECG
diagnostic models, existing commercial-feature classifiers, and
matched waveform classifiers.

## Cohort and integrity

The original PTB-XL fold-9 cohort contains 2,146 ECGs from 1,917
patients. Original class eligibility masks remain unchanged.
M9-A provenance hashes and native-to-superclass score mappings
are independently verified.

## Endpoints

Primary ranking metrics are AUROC and average precision.
Five-class macro performance is reported only for systems
with all five mapped outputs. A separate CD/HYP macro is
reported for all systems.

Sensitivity at 95% and 98% specificity is an empirical ROC
endpoint, not a prospectively calibrated operating threshold.

HYP subtype groups use positive LVH annotations and shared
eligible HYP negatives. IVCD uses positive IVCD annotations
and shared eligible CD negatives. Rare subgroup results are
descriptive.

## Statistical procedure

Ten thousand paired patient-clustered bootstrap resamples.
Simultaneous 95% intervals use the maximum standardized
bootstrap deviation across all nondegenerate contrasts.

Positive differences favor TCG SSL. Intervals containing zero
do not establish superiority or equivalence.

## Limitations

Commercial-feature classifiers and native commercial diagnostic
outputs are distinct comparators.

ECGFounder and DeepECG use mapped native diagnostic outputs.
Label coverage and training population differences may affect
comparability. Their released weights are not assumed to be
commercially deployed clinical products.

No model retraining, label-dependent crosswalk modification,
fold-10 evaluation, or threshold optimization is permitted.

## Provenance isolation

M9-B writes its manifests to results/_provenance/m9b.
This separates the new manifest destination from the existing
M9-A provenance manifests declared as immutable inputs.
All original integrity checks remain enabled.
