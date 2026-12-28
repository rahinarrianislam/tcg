# H8-A — Subtype-aware residual HYP classification

## Objective

Recover non-LVH HYP detections while preserving LVH performance and
controlling false positives. H7-C's threshold union failed this goal.

## Representation

Use the original five frozen SSL encoders, seeds 42-46.
Extract the 12 pre-query lead embeddings of width 48.
Standardize each feature using folds 1-7 only.

For each seed, learn two affine residual branches from the 576 lead
features, with 1,154 total trainable coefficients including intercepts.

Each branch adds a correction to the original HYP logit and the
logarithm of its training subtype prior. Log-sum-exp combines the
branches into one HYP logit. Zero residual coefficients reproduce
the original clipped probability.

## Matched experiments

All four arms have identical feature inputs and parameter counts.

- binary: aggregate binary cross-entropy
- split: binary cross-entropy plus balanced positive-subtype loss
- binary_op: binary cross-entropy plus operating-point loss
- split_op: subtype loss and operating-point loss

All arms use L2 coefficient regularization of 0.01.
Subtype loss weight is 0.15.

The operating-point objective uses the 98th percentile of training
negative frozen logits as a training margin. It penalizes negatives
above the margin, previously detected LVH positives below the margin,
and non-LVH positives below the margin.

The squared-hinge coefficients are respectively 5.0, 0.10 and 0.025.
These are fixed exploratory hyperparameters, not validated clinical
operating points. Both operating-point arms use subtype labels in
their margin losses.

Fit using deterministic L-BFGS-B and analytic gradients.
Verify gradients numerically and verify zero-residual identity.
Do not update any original Transformer parameters.

## Evaluation

Train on folds 1-7. Screen the five-seed ensembles on fold 8.
Report aggregate and subtype ranking metrics.
Report shared false-positive budgets of 93 and 37.

For internal transfer, require preservation of the frozen LVH true
positive count and at least five additional non-LVH true positives
at the 37-false-positive development budget.

Among qualifying arms select the maximum total true positives,
then maximum non-LVH true positives, then declared arm order.
This is an exploratory advancement criterion.

Save the candidate and all cutoffs before fold 9 scoring.
Transfer only a qualifying candidate to fold 9.
Use unchanged fold 8 thresholds and H7-C's paired patient bootstrap
procedure and advancement criteria.

Fold 8 is development data. Fold 9 is an extensively examined
internal evaluation cohort, not an independent confirmation.
Do not evaluate fold 10 or any external cohort.

Retain embeddings, fitted coefficients, thresholds, predictions
and provenance to facilitate subsequent architectural experiments.


## Numerical optimizer correction

Initial run: 20261228T011916_0c65a70c1156.

The original optimizer reached its iteration limit during seed 42
before producing a valid fitted model.

Use training-only covariance preconditioning:

    G = X.T X / n
    G = V diag(s) V.T
    B = V diag((REG + 0.25 max(s,0))^(-1/2))

For each branch optimize the transformed coordinates z with w = B z.
The loss, coefficient regularization and analytic gradients remain
defined in the original coefficient space.

Use at most three 800-iteration optimization attempts, warm-starting
each retry. Require finite solutions, loss no greater than the initial
loss, and infinity-norm gradients at most 1e-4 in both coordinate
systems. Do not accept an iteration-limit result without these checks.

Reuse the verified seed-42 embeddings from the failed run as a
declared provenance input. All five seeds remain subject to identical
fitting and evaluation procedures.

No diagnostic endpoint, hyperparameter weight, cohort or advancement
criterion was changed.
