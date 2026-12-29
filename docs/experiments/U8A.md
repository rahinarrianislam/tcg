# U8-A — Native statement targets and cohort inventory

## Objective

Establish the complete 71-statement prediction contract for the
unified spatiotemporal Transformer, independently of tensor availability.

## Label policy

The primary endpoint is native SCP annotation presence.

- Retain all 71 unique statements.
- Preserve diagnostic, form and rhythm memberships and overlaps.
- Preserve original likelihood values.
- Represent absent likelihoods as NaN.
- Do not treat zero likelihood as a negative annotation.
- Mask empty annotation dictionaries.
- Secondary sensitivity policy masks documented diagnostic
  statements with unknown (zero) likelihood.
- No assumption that annotation absence establishes clinical absence.

## Cohorts

- Folds 1–7: training.
- Fold 8: development.
- Folds 9–10: excluded from target encoding in this experiment.
- Patient separation is mandatory.
- Tensor availability does not determine target inclusion.
- Recovery inventory includes missing recordings from folds 1–9.

Superclass presence unions are recorded for subsequent evaluation.
They do not replace historical confidence-aware benchmark targets.

## References

https://physionet.org/content/ptb-xl/1.0.3/

https://github.com/helme/ecg_ptbxl_benchmarking/blob/master/code/utils/utils.py

## Outputs

Vocabulary, target and eligibility arrays, raw likelihoods, label
support, cohort inventory, recovery queue and provenance manifest.

No waveform fitting, model training, threshold selection or
external evaluation is performed.
