# U8-B — Direct twelve-lead recovery pilot

## Objective

Recover recordings excluded from the historical matched cohort
while preserving the analytical TCG representation.

## Design

- Sixteen missing training recordings.
- Prioritize paced rhythm and other underrepresented rhythms.
- Four existing training controls.
- Distinct patients across all pilot recordings.
- Deterministic selection with seed 20261229.
- Original H5 preprocessing.
- Original QRS detection-lead hierarchy.
- Base optimizer for II, V1 and V5.
- Analytical A2 optimizer for the remaining nine leads.
- Original base fallback for unsuccessful A2 convergence.
- Retain all complete detected beat windows.

## Compatibility checks

For historical controls:

- Exact QRS anchor reproduction.
- Independent reconstruction-error verification.
- 95th percentile waveform difference <= 1 uV.
- Maximum waveform difference <= 10 uV.
- Median absolute reconstruction RMSE difference <= 0.1 uV.

These are preliminary engineering compatibility gates,
not formal statistical equivalence or clinical validation.

## Integrity

Only training recordings may be extracted.
Existing tensors must remain unchanged.
Recovered tensors and refitted controls occupy separate directories.
Record failures, boundary exclusions, beat counts and reconstruction error.

Filtered morphology does not necessarily preserve pacing spikes.
Detected anchor intervals are not independently validated RR intervals.

Review pilot results before full recovery.
