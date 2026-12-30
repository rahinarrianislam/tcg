# M9-A/B — Frozen public ECG model benchmark results

## Cohort and statistical procedure

- 2,146 ECGs from 1,917 patients.
- Eight models.
- 10,000 paired patient-clustered bootstrap draws.
- 264 simultaneously adjusted comparisons.
- 49 comparisons favored TCG; 215 were inconclusive.
- No adjusted comparison favored a reference model.
- Fold 10 remained excluded.

## Five-class macro performance

| Model | AUROC | AP |
|---|---:|---:|
| Glasgow_features | 0.940184 | 0.840856 |
| GE_12SL_features | 0.940085 | 0.841057 |
| Inception1D | 0.936718 | 0.833968 |
| XResNet101 | 0.936562 | 0.831709 |
| TCG_SSL | 0.934420 | 0.833944 |
| ECGDeli_features | 0.929966 | 0.818648 |
| ECGFounder | 0.862973 | 0.679226 |

## Common CD/HYP macro performance

| Model | AUROC | AP |
|---|---:|---:|
| Glasgow_features | 0.936544 | 0.797461 |
| GE_12SL_features | 0.934847 | 0.794447 |
| ECGDeli_features | 0.930714 | 0.785155 |
| Inception1D | 0.927740 | 0.784836 |
| XResNet101 | 0.925595 | 0.775434 |
| TCG_SSL | 0.923889 | 0.779410 |
| DeepECG_SL | 0.869395 | 0.621785 |
| ECGFounder | 0.854263 | 0.618219 |

## Adjusted comparisons against released diagnostic networks

| Reference | Endpoint | Metric | Difference | Adjusted 95% CI |
|---|---|---|---:|---|
| ECGFounder | CD | AUROC | 0.043046 | [0.018016, 0.068077] |
| ECGFounder | CD | AP | 0.079901 | [0.034706, 0.125096] |
| ECGFounder | CD | sens95 | 0.139394 | [0.024362, 0.254426] |
| ECGFounder | CD | sens98 | 0.153535 | [0.000150, 0.306921] |
| ECGFounder | HYP | AUROC | 0.096206 | [0.033084, 0.159328] |
| ECGFounder | HYP | AP | 0.242481 | [0.102861, 0.382100] |
| ECGFounder | HYP | sens95 | 0.253731 | [0.063766, 0.443697] |
| ECGFounder | HYP | sens98 | 0.253731 | [0.068525, 0.438937] |
| ECGFounder | MACRO_CD_HYP | AUROC | 0.069626 | [0.035991, 0.103261] |
| ECGFounder | MACRO_CD_HYP | AP | 0.161191 | [0.088075, 0.234306] |
| ECGFounder | MACRO_CD_HYP | sens95 | 0.196563 | [0.087048, 0.306077] |
| ECGFounder | MACRO_CD_HYP | sens98 | 0.203633 | [0.084799, 0.322468] |
| ECGFounder | MACRO_5 | AUROC | 0.071448 | [0.053820, 0.089075] |
| ECGFounder | MACRO_5 | AP | 0.154717 | [0.115385, 0.194050] |
| ECGFounder | MACRO_5 | sens95 | 0.226269 | [0.152665, 0.299874] |
| ECGFounder | MACRO_5 | sens98 | 0.248186 | [0.163937, 0.332436] |
| DeepECG_SL | CD | AUROC | 0.053502 | [0.022175, 0.084829] |
| DeepECG_SL | CD | AP | 0.108325 | [0.050386, 0.166263] |
| DeepECG_SL | CD | sens95 | 0.195960 | [0.078658, 0.313262] |
| DeepECG_SL | CD | sens98 | 0.193939 | [0.039038, 0.348841] |
| DeepECG_SL | HYP | AUROC | 0.055485 | [0.009213, 0.101758] |
| DeepECG_SL | HYP | AP | 0.206925 | [0.086086, 0.327763] |
| DeepECG_SL | HYP | sens95 | 0.141791 | [-0.037525, 0.321107] |
| DeepECG_SL | HYP | sens98 | 0.268657 | [0.080631, 0.456682] |
| DeepECG_SL | MACRO_CD_HYP | AUROC | 0.054494 | [0.026709, 0.082278] |
| DeepECG_SL | MACRO_CD_HYP | AP | 0.157625 | [0.090136, 0.225113] |
| DeepECG_SL | MACRO_CD_HYP | sens95 | 0.168875 | [0.059545, 0.278206] |
| DeepECG_SL | MACRO_CD_HYP | sens98 | 0.231298 | [0.109418, 0.353178] |

## Interpretation

TCG demonstrates statistically supported advantages over the released diagnostic networks under the locked native-score crosswalk protocol.

GE 12SL and Glasgow feature classifiers retain higher macro AUROC point estimates. Inconclusive comparisons do not establish equivalence.

The benchmark does not establish universal clinical superiority. Diagnostic ontology differences and training population differences remain relevant limitations.

Result directory: `results/m9b_public_benchmark_v1/20261228_023325`
Provenance manifest: `results/_provenance/m9b/20261228T073331_77a868e3807f.json`
