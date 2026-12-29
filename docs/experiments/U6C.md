# U6-C: Diagnosis-specific finite waveform interventions

## Objective

Evaluate whether frozen diagnosis-specific Transformer queries
respond to observable changes in reconstructed ECG morphology.

## Cohort and models

Reuse the exact 446 fold-8 recordings from U6-B and the
seed-42 frozen SSL, parent-control and native-query models.

No fitting, threshold optimization or additional validation
cohort evaluation is permitted.

## Interventions

Symmetric finite changes at two doses:

- Earlier P-component midpoints: 10 and 20 ms.
- P-component temporal dilation: 10 and 20 percent.
- P-component amplitude scaling: 10 and 20 percent.
- QRS-component amplitude scaling: 10 and 20 percent.
- T-component amplitude scaling: 10 and 20 percent.

Use the original fitting bounds. For each intervention, retain
only lead-beats supporting both directions of the larger dose.
Use this same mask for both doses and report intervention coverage.

Reconstruct the waveform and recompute the complete AC15
encoding using the original frozen normalization.

Report actual waveform RMS displacement and localization.
Do not interpret effects as real patient disease transitions.

## Statistical analysis

Report positive and shared-negative control responses.

Primary exploratory contrasts use the larger symmetric dose:

- 1AVB: earlier P timing.
- LAO/LAE: P temporal dilation.
- LVH: QRS amplitude scaling.

Estimate patient-weighted logit differences and native-minus-
control differences using 10,000 patient bootstrap draws.
Apply Bonferroni adjustment across nine primary contrasts.

## Limitations

These are finite interventions on fitted reconstructed beats,
not physiological simulations or independently adjudicated
clinical counterfactuals. Independently fitted lead morphology
does not guarantee preservation of inter-lead constraints.

CDF midpoint and dilation parameters are not direct clinical
measurements of PR interval or P-wave duration.

The LAE directional hypothesis is exploratory. All results
are development-cohort and single-seed evidence.
