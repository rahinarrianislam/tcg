# Benchmark Independence

## Policy

A partition is not independently held out merely because
the final training script excludes it.

Historical evaluation, threshold selection, architecture
selection and repeated access must also be considered.

## Evidence classifications

- Confirmed training access
- Confirmed development or selection access
- Confirmed evaluation access
- Indirect dependency access
- Documentation-only reference
- Unresolved

## Initial findings

U4-C and U5-A source code specifies folds 1-7 for
training and fold 8 for development evaluation.

This does not establish historical independence of
folds 9 and 10 or the provenance of upstream checkpoints.

See benchmark_candidates.json for automated source
references requiring manual adjudication.

A source reference alone is not proof of data access
or benchmark contamination.


## 2026-12-28 — Historical benchmark audit

### Fold 9

Historical validation and confirmation access is indicated
by analytical, commercial, SSL, representation, attribution
and diagnostic comparison implementations.

Fold 9 must not be described as globally untouched.

### Fold 10

Historical test evaluation is supported by:

- experiments/commercial_benchmarks/train_commercial_lgbm.py
- results/commercial/commercial_lgbm_results.csv

The implementation explicitly identifies the test
partition as fold 10. Archived test metrics exist for
six commercial-feature LightGBM configurations.

Historical execution identity and upstream split mapping
remain subject to further verification.

A separate paired CNN fold-10 implementation exists,
but its execution has not yet been established.

### Current Transformer development

Newer experiments explicitly exclude folds 9 and 10
from development evaluation.

Upstream checkpoint selection and preprocessing
dependencies still require independent assessment.

### Disposition

Do not claim globally untouched PTB-XL test partitions.
Preserve historical results and disclose prior access.
Prioritize independently governed external validation.


## Flagship Transformer dependency audit

### Upstream encoders

SSL morphology:
- Training: folds 1-7.
- Stopping: fold 8.
- Evaluation: fold 9.
- Checkpoint selection: stopping loss.

AC15 hierarchical:
- Training: folds 1-7.
- Stopping: fold 8.
- Evaluation: fold 9.
- Development-only normalization implemented.

### Dual-encoder Transformer

U4-B and U4-C:
- Training: folds 1-7.
- Development evaluation: fold 8.
- Fold 9 and fold 10 excluded from direct evaluation.
- Dependencies: C_ssl and H_physiological encoders.

### Assessment

No direct gradient-training leakage was identified
in the inspected training routines.

Historical architecture-selection exposure remains
possible because both upstream encoders were evaluated
on fold 9.

Checkpoint identities, cached normalization artifacts
and actual execution configurations require verification.

Fold 8 results must be designated development results,
not independent test performance.
