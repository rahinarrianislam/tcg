# U4-C: Five-seed dual-Transformer confirmation

## Objective
Confirm Transformer-only complementary representations
using seeds 42-46.

## Controls
- Frozen SSL.
- Frozen AC15.
- Equal probability fusion.
- Parameter-matched SSL self-fusion.
- Dual cross-attention.

Reuse the verified U4-B seed-42 predictions and checkpoints.
Train remaining fusion modules with the unchanged U4-B
architecture, optimizer, learning rate and eight-epoch budget.

## Cohort
Training folds 1-7.
Development evaluation fold 8.
No fold-9 or fold-10 predictions are computed.

## Analysis
Arithmetic probability ensembles across five seeds.
10,000 paired patient-clustered bootstrap iterations.
Simultaneous adjusted intervals for the original U4-B
comparison family.

Additionally evaluate every balanced five-model mixture
of supervised and SSL Transformer checkpoints, with
two or three checkpoints from each family.
Report average performance across all combinations,
without selecting the best configuration.

## Decision
Retain both equal and learned fusion until all matched
development results are reviewed.

No original model weights, normalization statistics or
TCG archives may be modified.
