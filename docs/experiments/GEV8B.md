# GEV8-B: Frozen external waveform comparators

## Primary objective

Determine whether the external TCG generalization deficit
is also observed in competing waveform classifiers.

## Models

- Matched 12-lead XResNet101, seeds 42–46.
- Matched 12-lead Inception1D, seeds 42–46.
- Existing DeepECG-SL 77-class supervised checkpoint.

ECGFounder is excluded pending resolution of potential
Emory training-data overlap.

## Input eligibility

Use the successfully extracted GEV7-B recordings that also
satisfy the original waveform input requirements:
12 leads, finite signals, 500 Hz, and 5,000 samples.

Report any additional exclusions before scoring.

## Inference

Reproduce saved PTB-XL probabilities before external inference.

Retain the original waveform training normalization.
Retain the existing DeepECG vendor preprocessing, including
its unlabeled target-cohort spectral adjustment.

This DeepECG procedure is cohort-adaptive preprocessing,
not strictly fixed preprocessing. No model weights are changed.

No Georgia diagnostic labels are examined during inference.

## Subsequent evaluation

Compare all eligible models on identical external recordings
and endpoint-specific annotation masks.

Use CD/HYP/STTC for matched waveform networks and
CD/HYP for the validated DeepECG crosswalk.

Georgia results remain secondary external analyses.
Exact checkpoint-level training independence remains a
qualification for the DeepECG comparison.
