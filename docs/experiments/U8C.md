# U8-C: Full native-statement cohort recovery

## Objective

Recover all missing PTB-XL tensor representations in the
locked U8-A folds 1–9 inventory without modifying existing
representations.

## Rationale

U8-A identified substantial rhythm-dependent extraction
missingness, particularly for paced ECGs and atrial flutter.
U8-B recovered all 16 missing pilot recordings and reproduced
four historical controls exactly.

## Protocol

- Locked recovery cohort: 373 recordings.
- Reuse 16 independently verified U8-B recovery archives.
- Extract the remaining 357 recordings using the unchanged
  historical base-three/A2-nine fitting procedure.
- Preserve the original preprocessing, lead ordering,
  QRS detection hierarchy and waveform parameterization.
- Store recovered tensors separately from historical tensors.
- Validate archive identities, dimensions, convergence,
  numerical finiteness and waveform reconstruction.
- Record individual extraction failures without silently
  substituting or discarding recordings.
- Use hash-verified per-record receipts for interrupted runs.
- Require identical source, input and environment fingerprints
  when resuming an interrupted run.

## Endpoints

- Extraction success and failure by fold.
- Recovery coverage for all 71 native SCP-ECG statements
  in training and development.
- Reconstruction RMSE and beat-count distributions.
- Frequency of recordings exceeding the historical beat cap.
- Exact preservation of the original tensor inventory.

## Leakage controls

Fold 9 is processed using waveform data only.
Fold 10 is excluded entirely.
No diagnostic models are fitted.
No validation thresholds are selected.

## Interpretation

Extraction success establishes representation availability,
not independent QRS detection accuracy or clinical validity.
Remaining failures must be documented before cohort locking.

## Source availability correction

The first U8-C launch failed during source inventory
construction because a metadata-listed raw waveform
header was absent.

The corrected protocol audits every locked recording,
hashes all available source files, records missing source
paths explicitly and retains unavailable recordings in
the original denominator. Missing-source failures are
distinguished from numerical extraction failures.

Source availability is locked before extraction and
verified again when execution starts or resumes.

## Serialization correction

Corrected literal newline escaping in the source audit. Verified exact JSON round-trip equality using all 373 original inventory records before restarting. No extraction, cohort or mathematical changes.
