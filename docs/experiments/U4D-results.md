# U4-D results

Run:
results/u4d_subtype_attention_v1/20261228_141714_807768

Provenance:
results/_provenance/u4d/20261228T191714_f092a27c50b0.json

The joint BCE control achieved macro AUROC 0.944032.
Subtype supervision achieved 0.944039.

The adjusted macro AUROC contrast was +0.000007,
CI [-0.000705, 0.000718].

HYP AP declined from 0.718765 to 0.717915.

Non-LVH sensitivity at the empirical 98% specificity
operating point declined from 0.072727 for the original
dual Transformer to 0.018182 with subtype supervision.

The auxiliary objective learned its training targets
without establishing improvement in superclass ranking.

Decision: do not advance U4-D subtype supervision.
Retain U4-C as the current leading dual Transformer.
