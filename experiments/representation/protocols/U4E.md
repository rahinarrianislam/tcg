# U4-E: Direct ranking optimization

## Objective
Improve macro AUROC and difficult diagnostic subtype
ranking without replacing either Transformer encoder.

## Controls
Reuse the verified U4-D original dual and joint BCE
development predictions.

## Interventions
1. Macro ranking:
   BCE + 0.25 * mean classwise pairwise logistic loss.

2. Targeted ranking:
   BCE + 0.25 * (0.5 * macro ranking +
                 0.5 * difficult-subtype ranking).

Difficult subtypes are non-LVH HYP and IVCD.
Use the highest-scoring 10% of eligible annotation-negative
recordings within each training minibatch for targeted
ranking.

## Training
Identical U4-D initialization, seed, spatial and fusion
learning rates, cohort, minibatch order and eight epochs.

No auxiliary subtype prediction loss.

## Evaluation
Fold 8 only. Macro and classwise ranking metrics, F1,
Brier score, subgroup discrimination and empirical
sensitivity at 98% specificity.

Use 2,000 paired patient-clustered bootstrap draws for
exploratory simultaneous confidence intervals.

Do not select or optimize using fold 9 or fold 10.
