# U4-D: Subtype-supervised dual Transformer

## Objective
Determine whether auxiliary diagnostic subtype supervision
improves shared Transformer representations.

## Design
Initialize from the verified U4-B seed-42 dual Transformer.

Freeze morphology and temporal attention.
Fine-tune both spatial attention layers, normalization
layers and the existing cross-attention fusion module.

Compare identical models trained with:
1. Standard superclass BCE.
2. Superclass BCE plus subtype auxiliary BCE.

## Subtype supervision
Use official diagnostic SCP statements for CD, HYP and MI.

Positive likelihood defines an annotation-positive code.
Explicit zero-likelihood statements are masked.
Superclass eligibility rules remain in effect.

Include codes with at least 20 positive training ECGs.
Determine all counts and loss weights exclusively from
folds 1-7.

Use inverse-frequency positive weights capped at 25.
Auxiliary loss coefficient: 0.25.

Subtype queries are used for training supervision, not
explicit postprocessing of superclass probabilities.

## Training
Seed 42.
Eight fixed epochs.
AdamW.
Spatial learning rate: 0.00005.
Fusion learning rate: 0.0001.

## Evaluation
Fold 8 only.
Macro and classwise AUROC, AP, F1 and Brier.
Exploratory subtype results for non-LVH HYP and IVCD.
Paired patient-bootstrap intervals.

No original checkpoints may be modified.
No fold-9 or fold-10 predictions are computed.
