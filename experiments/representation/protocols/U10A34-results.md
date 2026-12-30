# U10-A3/A4 — Development findings

U10-A3 run 20261229_014643_345346.
U10-A4 run 20261229_014643_345240.

All 355 original statement metrics reproduced.

The patient-clustered bootstrap included 1,881 patients
and 5,000 paired draws. Twenty-four contrasts were jointly
adjusted. The fixed inferential set contained 35 statements.

Original dual minus morphology:

| Group | AUROC difference | AP difference |
|---|---:|---:|
| All supported | 0.019070 | 0.026010 |
| Diagnostic | -0.005778 | -0.020533 |
| Rhythm | 0.089530 | 0.175227 |
| Form | 0.019952 | 0.019949 |

Adjusted diagnostic intervals excluded zero for both
metrics. Rhythm improvements were also supported.

Historical-only AFIB AP increased from 0.716634 to 0.826709.
Historical-only PVC AP increased from 0.493505 to 0.613679.

PACE recovery-only AUROC was 0.996734. Within recovered
recordings, dual PACE AUROC was 0.823810, with 30 positive
and 14 negative recordings.

The exploratory category routing control reached 0.915360
macro AUROC and 0.296600 macro AP across all 71 statements.

These findings are conditional on seed 42 and development
fold 8. Individual statement changes remain descriptive.
