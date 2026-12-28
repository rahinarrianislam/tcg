# U4-B: Transformer-only complementary representations

## Objective
Determine whether independently trained supervised and
self-supervised TCG Transformers provide complementary
lead representations through learned cross-attention.

## Architecture
Both encoders remain frozen. Their post-spatial-attention
lead embeddings are combined using bidirectional
cross-attention and five learned diagnostic queries.

The diagnostic residual is initialized to zero.

## Controls
- Frozen C_ssl.
- Frozen H_physiological AC15.
- Equal probability fusion.
- SSL self-fusion with identical trainable parameter count.
- Dual cross-attention fusion.

## Cohort
Training: PTB-XL folds 1-7.
Development evaluation: fold 8.
Fold 9 and fold 10 are not evaluated.

## Screening
Seed 42, eight fixed training epochs.
Masked binary cross-entropy.
AdamW, learning rate 0.0003.

## Outcomes
Classwise and macro AUROC, AP, F1 and Brier score.
Exploratory paired patient-bootstrap contrasts.
No confirmatory superiority claims from this screen.

## Advancement
Require improved macro AUROC over frozen SSL and the
parameter-matched self-fusion control. Review macro AP,
CD performance and HYP performance before five-seed
confirmation.

No original tensors, preprocessing or pretrained
checkpoints may be modified.
