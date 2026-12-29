# GEV7-C: External generalization decomposition

Exploratory analysis following the completed frozen
GEV7-B external evaluation.

## Objectives

1. Compare reconstruction quality and beat-count distributions.
2. Decompose AUROC using disjoint positive/negative strata.
3. Standardize Georgia pairwise concordance to the PTB-XL
   positive and negative quality-stratum distributions.
4. Assess prevalence-standardized average precision.
5. Describe calibration and probabilistic prediction errors.
6. Decompose Georgia AUROC errors by native diagnostic codes.

## Restrictions

No model fitting, calibration, threshold optimization,
prediction modification or diagnostic crosswalk modification.

Quality standardization is descriptive, not causal.
Prevalence-standardized AP is a sensitivity analysis.
Native diagnostic groups use the common annotation-negative pool.
Small subgroups remain exploratory.

Georgia results must not be used for architecture selection.
