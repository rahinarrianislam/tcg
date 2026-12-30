# U5-A: Joint dual-Transformer encoder fine-tuning

## Objective
Determine whether morphology and temporal representation
fine-tuning improves the existing unified dual Transformer.

## Initialization
Independently pretrained SSL and AC15 Transformer encoders.
Verified U4-B seed-42 cross-attention fusion checkpoint.

## Architecture
Two Transformer encoders, shared diagnostic fusion.
The SSL anchor logits are computed from the same SSL
encoder participating in cross-attention.

No third inference encoder.

## Comparisons
Late:
Train spatial attention, lead normalization and fusion.

Full:
Train morphology, temporal, spatial and fusion parameters.

Existing encoder diagnostic query/readout parameters
remain frozen in both configurations.

## Optimization
Seed 42.
Six fixed epochs.
Batch size 16.
AdamW with encoder LR 0.00005 and fusion LR 0.0001.
Masked superclass BCE.

## Cohort
Train on PTB-XL folds 1-7.
Evaluate fold 8.
No fold-9 or fold-10 predictions.

## Analysis
Classwise and macro AUROC, AP, F1 and Brier.
Non-LVH HYP and IVCD subgroup discrimination.
2,000 patient-clustered bootstrap draws with simultaneous
adjustment of paired exploratory contrasts.

No original pretrained weights may be modified.
