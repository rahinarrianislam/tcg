# GEV7-A: Georgia extraction failure investigation

## Objective

Investigate the 11 unsuccessful extractions following
processing of all 10,344 Georgia ECG recordings.

## Protocol

- Retry each failed recording once using the unchanged
  original extraction implementation.
- Preserve all 10,333 successful tensor archives.
- Store retry artifacts separately.
- Capture full exception types, source lines and tracebacks.
- Do not access diagnostic labels or model predictions.
- Do not change the solver, detector, beat limit or
  convergence criteria.

## Subsequent evaluation

Recordings that remain non-evaluable must be reported as
extraction failures. Any coverage-conditioned diagnostic
evaluation must document the excluded records, classwise
denominators and limitations before Georgia predictions
are evaluated.
