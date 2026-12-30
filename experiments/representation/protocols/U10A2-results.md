# U10-A2 — Development results

Run 20261229_013605_952720.
Support audit 20261229_013605_952517.
Seed 42. Development fold 8.

All 71 native annotation-presence targets were evaluated.

| Arm | Macro AUROC | Macro AP |
|---|---:|---:|
| Morphology | 0.897238 | 0.277685 |
| Timing | 0.682185 | 0.116086 |
| Dual original | 0.907762 | 0.285618 |
| Dual selective | 0.909017 | 0.281039 |
| Dual all | 0.908614 | 0.279878 |

Original dual fusion increased rhythm macro AP from
0.350894 to 0.445127 and decreased diagnostic macro AP
from 0.297340 to 0.279620.

All dual arms showed lower diagnostic macro AUROC and AP
than morphology alone.

Thirty-six statements had fewer than twenty positive
development patients.

All thirty PACE-positive development recordings originated
from the recovered cohort. Recovery status was excluded
from predictive inputs. Possible indirect dependence
requires additional analysis.

These results are exploratory, single-seed and uncalibrated.
No architecture is selected for confirmatory evaluation.
