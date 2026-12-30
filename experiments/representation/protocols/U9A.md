# U9-A: Independently annotated QRS timing validation

## Dataset

LUDB v1.0.1, 200 subjects, 12 leads, 500 Hz.

https://physionet.org/content/ludb/1.0.1/

Kalyakulina et al., IEEE Access, 2020.
DOI: 10.1109/ACCESS.2020.3029211.

## Detector

The frozen U8 detector and preprocessing configuration.

Reproduce preprocessing and anchors on all 20 U8-B
pilot controls and recovered recordings before
external evaluation.

## Reference

Fixed Lead II QRS peak annotations, symbol N.

The reference lead is not selected based on detector
performance or fallback lead.

Restrict both predictions and reference annotations
to the valid TCG extraction interval.

## Endpoints

Primary matching tolerance: 150 ms.
Secondary stringent tolerance: 50 ms.

- Sensitivity, positive predictive value and F1.
- Signed and absolute matched-anchor error.
- Median and 95th-percentile absolute timing error.
- Adjacent RR interval coverage and absolute error.
- Explicit detector and annotation failures.

Matching maximizes one-to-one ordered match count,
then minimizes total absolute matching error.

RR errors are evaluated only for consecutive reference
and detected beats. Report interval coverage to account
for intervals unavailable due to missed or extra beats.

## Statistics

5,000 subject bootstrap draws for pooled detection
metrics. No detector tuning or candidate selection
on this cohort.

## Limitations

A lead-specific QRS annotation is not necessarily
identical to the maximum-amplitude R-wave landmark.

LUDB does not establish comprehensive performance
across ambulatory ECG or all rhythm subtypes.

A separate MIT-BIH rhythm stress test is required.

## Isolation

No original tensor modifications, diagnostic training,
fold-9 annotations or fold-10 inputs.
