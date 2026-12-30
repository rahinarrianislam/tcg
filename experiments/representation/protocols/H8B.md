# H8-B — Nonlinear subtype-specific morphology attention

H8-A did not preserve LVH sensitivity at the 98% specificity target.

Use the verified H8-A frozen lead embeddings for seeds 42-46.
Construct recording-level median and MAD summaries of normalized
AC15 P/Q/R/S parameters and reconstructed QRS extrema/range.
These are complementary morphology coordinates, not independently
validated anatomical measurements.

Each lead receives a 32-dimensional nonlinear embedding, a learned
lead identity, and optional P-wave and QRS projections.

Two learned subtype queries attend independently across the twelve
leads. Combine their weighted embeddings with a spatial residual
readout. Add the residual branch logits to the frozen HYP logit
and training subtype log priors. Aggregate with log-sum-exp.

Initialize residual output weights to zero.

Compare four equal-parameter arms:
1. Binary supervision, embedding input only.
2. Subtype supervision, embedding input only.
3. Subtype supervision with early-wave morphology.
4. Subtype supervision, morphology, and ranking loss.

Embedding-only controls receive zero morphology inputs.
All arms use binary cross-entropy. Subtype arms add balanced
positive conditional subtype loss with weight 0.15.

Ranking uses softplus pairwise loss between each positive subtype
and the highest-scoring 2% of minibatch negatives, with weight 0.08
per subtype. Penalize reductions below original logits for training
LVH positives exceeding the original training negative 98th
percentile, with weight 0.10.

Train for eight epochs, batch size approximately 256,
AdamW learning rate 0.001, weight decay 0.01.
Gradient norm clipped at 5. All settings fixed before scoring.

Fit normalization and models exclusively on folds 1-7.
Use fold 8 for descriptive development screening.
Save per-seed coefficients, attention, probabilities and cutoffs.

Retain H8-A advancement criteria: at most 37 false positives,
no net LVH detection loss and at least five additional non-LVH
detections. Select qualifying arm by total true positives,
then non-LVH true positives, then declared arm order.

If qualified, perform locked fold 9 transfer using H7-C evaluation
and advancement criteria. Fold 9 is not independent confirmation.

No fold 10 or external scoring. Attention weights are mechanism
diagnostics, not causal attribution or clinical explanations.
