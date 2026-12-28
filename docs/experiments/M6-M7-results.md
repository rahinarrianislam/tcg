# M6–M7 — Native GE 12SL benchmark results

## Cohort

PTB-XL fold 9, 2,146 ECGs, 1,917 patients.
Frozen five-seed TCG-SSL ensemble.

## M6: Fixed-threshold comparison

Strict mapping:

| Metric | GE 12SL | TCG-SSL |
|---|---:|---:|
| Macro F1 | 0.655125 | 0.754536 |
| Sensitivity | 0.603279 | 0.715824 |
| Specificity | 0.918777 | 0.934640 |
| Precision | 0.732528 | 0.813253 |
| Balanced accuracy | 0.761028 | 0.825232 |
| MCC | 0.560480 | 0.685152 |

All six strict macro adjusted intervals favor TCG-SSL.

## M7: Matched empirical operating points

| Mapping | Sensitivity gain | Adjusted 95% CI | Specificity gain | Adjusted 95% CI |
|---|---:|---|---:|---|
| Strict | 0.152195 | [0.102411, 0.201979] | 0.046071 | [0.031495, 0.060647] |
| Extended | 0.155427 | [0.108971, 0.201882] | 0.043496 | [0.028790, 0.058202] |
| Full | 0.170760 | [0.124727, 0.216794] | 0.045660 | [0.033371, 0.057948] |

Strict patient-separated cross-fitting:

- GE sensitivity: 0.603279
- TCG sensitivity: 0.754959
- GE specificity: 0.918777
- TCG specificity: 0.918943

Cross-fitted estimates are descriptive.

## Limitations

Native binary interpretation statements and supervised
classifiers trained on commercial ECG measurements are
distinct comparators.

M5 continuous-score AUROC superiority against GE and
Glasgow feature classifiers remains unestablished.

HYP non-LVH detection remains a weakness.

These results establish endpoint-specific superiority
on the mapped PTB-XL cohort, without establishing
general clinical superiority or independent external
validation.

## Results

- results/m6_native_ssl_v1/20261228_013724_795568
- results/m7_native_operating_points_v1/20261228_014615_826321

M7 provenance:
20261228T064615_d47f7533e8f3.json
