# H6 results and H6-E follow-up

## Experiment identity

Internal PTB-XL fold 9.

H6 run 20261227_194005_558047.

Manifest 20261228T004005_81b1cce27150.

All 15 regression tests passed.

The original methodology is preserved in H6.md.

Thresholds were determined separately per arm on fold 8.

## Full-lead results

| Model | AP | TP / 268 | FP / 1877 | STTC absent TP / 136 | Isolated TP / 64 |
|---|---:|---:|---:|---:|---:|
| Frozen | .6922 | 126 | 39 | 38 | 24 |
| Pooled | .6883 | 120 | 40 | 37 | 24 |
| Conditional | .6890 | 121 | 39 | 34 | 21 |

## Statistical interpretation

Neither candidate advanced.

The frozen model also missed the 98% overall specificity
target under its transferred threshold.

Conditional versus frozen sensitivity without STTC changed
by -2.94 percentage points at the locked cutoffs.

The adjusted 95% interval was -7.96 to +2.08 percentage points.

At subgroup-matched specificity, the difference was +2.94
percentage points with an adjusted interval of -6.12 to +12.00.

The latter comparison uses fold 9 ROC curves.

All 10,000 patient resamples were valid.

One contrast had no estimable interval.

These results do not demonstrate equivalence.

## Error complementarity

The conditional arm lost four STTC-negative positives
and recovered none.

Three losses were isolated HYP.

Of the 98 STTC-negative HYP recordings missed by frozen SSL,
the pooled classifier recovered one and the conditional
classifier recovered none.

Consequently, 97 recordings were missed by all three.

## Exploratory reduced-lead findings

The four additional detections under the conditional
lead II classifier were all STTC-positive.

The single-lead findings remain exploratory.

## Decision

Retain the frozen SSL ensemble.

Neither H6 classifier advances to independent evaluation.

## H6-E investigation

H6-E is a post hoc descriptive audit of exact positive
HYP code combinations.

Each ECG contributes once per mutually exclusive stratum.

Isolated HYP is separated from other STTC-negative HYP.

Masked STTC remains separate.

No refitting or threshold changes are permitted.

Run experiments.representation.h6e_misses through
reproducibility.provenance using the H6 run, recording
label audit and a fresh output directory.
