# W4-A — Paired wearable diagnostic score agreement

## Objective

Evaluate the transfer stability of frozen and variable-lead TCG
SSL classifiers between synchronized clinical and wearable ECGs.

## Cohort

The original W1 simultaneous smartwatch cohort contains 647
windows, of which 601 have author-designated reliable alignment.
The participants are healthy volunteers.

A pilot uses 16 windows from eight participants, with one
pre-exercise and one post-exercise recording per participant.
The full experiment includes all 601 reliable windows.

## Experimental arms

1. Native clinical lead I, sampled at 500 Hz.
2. The same clinical signal anti-aliased to 128 Hz.
3. Actual simultaneous smartwatch ECG at 128 Hz.

All arms represent an identical central ten-second interval.
All use the existing 360 Hz TCG preprocessing, A2 fitting with
original-solver fallback, AC15 encoding and frozen normalization.

Missing leads are excluded before morphological encoding.
No fabricated ECG leads are treated as observed data.

## Models

Five-seed frozen SSL and five-seed U2 variable-lead SSL.

PTB-XL lead-I checkpoint reproduction and missing-lead isolation
are verified before wearable extraction.

## Endpoints

Primary: participant-weighted difference in mean absolute
diagnostic-score drift between variable-lead and frozen SSL
for smartwatch versus native clinical input.

Secondary: classwise probability disagreement, signed drift,
descriptive threshold-0.5 discordance, sampling effects,
device effects and pre/post-exercise variation.

The primary contrast uses 10,000 participant bootstrap resamples.
Secondary absolute intervals are descriptive and unadjusted.

## Eligibility and failures

All reliable windows are attempted. Complete pairs require
successful extraction in all three arms. Every failure and
fallback is recorded. Pilot advancement requires at least
14 of 16 complete pairs.

## Limitations

The cohort establishes device-transfer agreement, not
sensitivity or specificity for cardiac pathology.

Clinical lead-I predictions are comparison scores, not
diagnostic ground truth. A threshold of 0.5 is used only
for descriptive score discordance.

A model with smaller score differences is not necessarily
more diagnostically accurate.
