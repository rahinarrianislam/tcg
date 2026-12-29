# M9-C — Taxonomy-matched supervised transfer

## Objective

Determine how publicly released frozen ECG diagnostic models perform
when their native outputs are adapted to the exact TCG target taxonomy.

## Protocol

Use the matched 14,953 training ECGs from folds 1-7 and 2,129
development ECGs from fold 8.

Reuse the verified M9-A pretrained checkpoints and native inference
implementation. No pretrained weights are modified.

Development features are extracted separately by fold. This bounds
memory usage and preserves a fold-level batch definition for DeepECG's
cohort-dependent spectral preprocessing.

The first stage is label-blind native-score extraction.
Subsequent readouts will use development labels and eligibility masks.
Readout regularization will be selected on fold 8.

Fold 9 is reserved for locked internal evaluation. Fold 10 remains
untouched.

## Interpretation

This is an adapted supervised score-readout benchmark, not an
evaluation of native commercial diagnostic statements and not
end-to-end fine-tuning.

Native and adapted results must be reported separately.
