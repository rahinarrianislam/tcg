# U6-D: Independent ECG measurement validation

## Objective

Evaluate the correspondence and diagnostic specificity of frozen
TCG-SSL diagnostic query scores using independently extracted
conventional ECG measurements.

## Cohort

Exactly the 2,129 development recordings from U6-A.
Preserve annotation eligibility and patient identities.

## Primary endpoints

For both GE 12SL and Glasgow Uni-G:

- 1AVB: PR_Int_Global.
- LAO/LAE: P_DurFull_II.
- LVH: Sokolow-Lyon voltage, defined as the magnitude of
  S in V1 plus the larger R amplitude in V5 or V6.

Primary provider comparisons use common measurement availability.

Evaluate associations within annotation-positive patients.
Report all-eligible and annotation-negative associations separately.

## Secondary endpoints

- Cornell voltage: R_aVL minus signed S_V3.
- P-wave duration in V1 and P-wave area in II.
- Provider-specific V1 P-wave area.
- ECGDeli PQ_Int_II, P_DurFull_II and signed R_Amp_V5.

ECGDeli's PQ interval is not pooled with commercial global PR
intervals. Its signed R/S amplitude conventions are not assumed
to support conventional voltage index construction.

Net P-wave area is not P-wave terminal force.

## Statistical analysis

Aggregate matched measurements and prediction scores by patient
median within each analysis stratum.

Compute Spearman correlations for frozen SSL, matched parent
queries, native diagnosis queries and the two other native queries.

Six primary measurement/provider combinations with five contrasts
each: native correlation, native-minus-frozen, native-minus-parent,
and native-minus-each-other-native-query.

Use 20,000 paired patient bootstrap draws, with Bonferroni-adjusted
percentile intervals across the 30 primary contrasts.

Secondary endpoints and other strata are descriptive.

## Restrictions

No model fitting, threshold tuning, label changes or external
cohort evaluation. Measurement tables are used only for evaluation.

Associations do not establish causal explanations, anatomical
disease status, or independent clinical ground truth.
