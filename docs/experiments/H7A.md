# H7-A | Frozen subtype probes

## Motivation

H6-E run 20261227_194440 and H6-F run
20261227_195056_499155 motivated this screen.

At locked thresholds, frozen SSL detected 125/210
LVH-containing and 1/58 other HYP positives.

At fold 9 matched 98% specificity those counts were
123/210 and 1/58.

Non-LVH AUROC was 0.7753 versus 0.8327 for the
classifier using Glasgow features.

These are descriptive internal comparisons.

## Objective

Determine whether subtype supervision improves recognition
of non-LVH hypertrophy using existing frozen representations.

Compare the diagnostic HYP query with normalized lead
embeddings before diagnostic query attention.

## Representations

Query representation contains 48 features.

Lead representation contains 12 normalized spatial
embeddings of width 48, flattened to 576 features.

Differences between these representations can reflect
both information content and dimensionality.

## Classifiers

Fit binary HYP and three-class logistic probes to both
representations.

Negative, LVH-containing HYP, and remaining HYP are
mutually exclusive.

Positive LVH takes precedence in mixed-code recordings.

Use the existing eligibility definition.

Fit scalers and classifiers on folds 1-7 exclusively.

Use C=0.01, no class weighting and seeds 42-46.

Average corresponding probabilities across seeds.

Sum both positive probabilities for the composite
HYP score.

Report the non-LVH channel separately as a diagnostic.
It cannot replace the composite HYP score.

## Evaluation

Explore fold 8 only, previously used for stopping.

The primary ranking endpoint is non-LVH AUROC against
the same eligible HYP-negative recordings.

Report AP and ROC sensitivity at 95% and 98% specificity.

Monitor overall HYP and LVH performance.

No threshold transfer, model promotion, fold 9/10
prediction evaluation or external evaluation.

## Reproduction

Run from the repository root.

    venv/bin/python -B -u -m experiments.representation.h7a_probe

Results are stored under results/h7a_probe_v1.

Execution fingerprints are recorded under
results/_provenance.
