# TCG Research Log

## Purpose

Record substantive scientific experiments, including negative
results, methodological changes and reproducibility limitations.

Historical entries must be distinguished from prospective records.
Successful execution does not establish scientific validity.

## Experiment record

- Experiment ID:
- Date:
- Research question:
- Scientific role: exploratory / supporting / primary
- Dataset and version:
- Cohort and exclusions:
- Training partition:
- Development partition:
- Evaluation partition:
- Model and configuration:
- Random seeds:
- Source and Git revision:
- Computational environment:
- Evaluation metrics:
- Statistical methodology:
- Result artifacts:
- Findings:
- Limitations:
- Verification status:
- Subsequent research decision:

## Recovered research records

### W4-A — Paired wearable prediction agreement

- Role: supporting wearable research.
- Source: experiments/wearable/w4_paired_diagnostics.py
- Protocol: experiments/wearable/W4A.md
- Results: results/w4_paired_diagnostics_v1/20261228_024649
- Complete pairs: 584/601.
- Participants analyzed: 31.
- Primary MAE contrast: -0.018539.
- 95% CI: [-0.029190, -0.006898].
- Original source and protocol preserved.
- Primary statistical reproduction previously reported.
- Limitations: complete-case selection, score compression,
  absence of pathological diagnostic ground truth.
- Disposition: retain as prediction-agreement evidence,
  not clinical diagnostic accuracy evidence.

## Ongoing work

Historical experiment recovery and benchmark independence
assessment remain open.


## 2026-12-28 — Reproducibility audit

- Audit revision:
  dcb2e4e7c5a03f6e3ed59bf29239efa8fee0c86b
- Experiment modules: 168.
- Historical source hash matches: 130/130.
- Newly inventoried modules: 38.
- Syntax checks: 168/168 passed.
- Missing historical modules: 0.
- Historical completion records: 74.
- Prospective provenance records: 47.
- Completed prospective runs: 45.
- Failed prospective runs: 2.

These counts do not represent independent experiments.

### Failed execution recovery

H8-A residual readout:

- Failed: 20261228T011916_0c65a70c1156
- Completed successor: 20261228T012314_9e77e1fc7cff

M9 ECGFounder pilot:

- Failed: 20261228T071747_83bf428297d8
- Completed successor: 20261228T071918_64d1ad3b5bfb

Both failures returned exit code 1.
Both successors returned exit code 0.

Original exception details were not recorded in
the execution_error field. Root causes remain unresolved.

Retain all provenance records. Successful execution
does not establish scientific validity.


## U4-C — Complete artifact integrity verification

Original run: 20261228T190757_d5e0bafd003f

- Source records: 262/262 matched.
- Input records: 24/24 matched.
- Output records: 24/24 matched.
- Total file entries: 310/310 matched.
- Missing artifacts: 0.
- Hash mismatches: 0.
- Original input changes: none.
- Original source changes: none.
- Seeds: 42, 43, 44, 45, 46.

Artifact integrity verified by local SHA-256 comparison.

This establishes preservation of the recorded execution
artifacts, not independent scientific reproduction or
absence of historical model-selection bias.


## SSL and AC15 — Upstream checkpoint recovery

Historical checkpoint metadata inspection:

- SSL checkpoints: 5/5 loaded successfully.
- AC15 checkpoints: 5/5 loaded successfully.
- Seeds: 42, 43, 44, 45, 46.
- Architecture: H_physiological.
- SSL strategy: C_ssl.
- SSL selected epochs: 9, 7, 10, 9, 4.
- AC15 selected epochs: 11, 15, 14, 13, 10.

AC15 configuration:

- Width: 48.
- Attention heads: 4.
- Maximum epochs: 45.
- Patience: 8.
- Batch size: 32.
- Learning rate: 0.0005.
- Dropout: 0.15.
- Device: MPS.
- PyTorch: 2.15.0.
- NumPy: 2.5.4.

Historical computational resources:

- SSL: 367.55 elapsed minutes.
- AC15: 136.909 elapsed minutes.
- SSL: 15 diagnostic and 5 pretraining runs.
- AC15: 35 model runs.

Checkpoint metadata is consistent with the expected
encoder families and seeds.

Full SSL training configuration, original upstream
execution identity and independent numerical
reproduction remain unverified.

Artifact integrity is not equivalent to scientific
validity or benchmark independence.
