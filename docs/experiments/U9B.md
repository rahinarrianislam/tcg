# U9-B: Temporal representation construction

Input: locked U8-D representation registry.

Construct beat-aligned temporal features for training
and development recordings only.

Features:
- Previous RR interval in seconds.
- Following RR interval in seconds.
- Signed difference between adjacent RR intervals.
- Recording median RR interval.
- Log ratio of preceding RR to recording median.
- Absolute anchor position in seconds.

Store the original physical measurements, observed-value
masks, normalized features, dynamic recording offsets and
ECG identifiers.

Missing intervals remain explicitly masked.
No nominal RR values are substituted for missing evidence.

Fit normalization exclusively on observed training values.
Use median and interquartile range with a documented
standard deviation fallback for constant interquartile range.

Retain all available beats without truncation.
No class labels, fold-9 or fold-10 tensors are used.

No model fitting or modifications to original archives.
