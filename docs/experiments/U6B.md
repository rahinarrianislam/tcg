# U6-B: Diagnosis-specific explanation faithfulness

Evaluate exact six-group Shapley explanations of U6-A
native diagnostic queries and matched controls.

Use all eligible fold-8 target-positive recordings and
up to 128 patient-distinct shared-negative controls.

Compare two reference constructions:
1. Zero in the existing normalized feature space.
2. A training-fold CD/HYP annotation-negative donor
   selected by beat-count proximity.

Keep reconstructed waveform summaries in a separate group
because those features depend on the complete waveform.

Calculate exact additive logit attributions, direct group
deletion effects and reference sensitivity.

Verify full-input prediction reproduction and Shapley
additivity for every recording, reference and diagnosis.

Feature substitution is a model intervention, not a
physically valid cardiac counterfactual or causal diagnosis.

All analyses are exploratory. No model training, fold-9/10
evaluation, Georgia evaluation or threshold selection.
