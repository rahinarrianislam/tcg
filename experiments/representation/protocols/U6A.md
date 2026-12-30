# U6-A: Direct native diagnostic Transformer queries

## Hypothesis

The frozen TCG-SSL representation contains information that
dedicated diagnostic queries can recover more effectively than
superclass-supervised queries.

## Experimental design

Seed 42 development screen. Train on folds 1–7 and evaluate on
fold 8. Use the existing U4-D subtype eligibility implementation.

Three prespecified targets: 1AVB, LAO/LAE and LVH.

Compare parameter-matched Transformer attention readouts:

- Parent control: CD, HYP and HYP supervision.
- Native queries: 1AVB, LAO/LAE and LVH supervision.

Both arms use the same frozen encoder, initialization policy,
training schedule, weighting rule and minibatch ordering.

Evaluate native annotation discrimination and discrimination
against shared superclass-negative populations.

No external evaluation or fold-9/10 evaluation. All results
are exploratory pending independent multi-seed confirmation.
