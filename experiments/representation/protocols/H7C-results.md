# H7-C results — Locked threshold transfer

Run: 20261227_200949_575538
Provenance: 20261228T010949_ffda21e60b7a.json

The five frozen SSL models and five specialist probes were reproduced.
The fold 8 selected 75/25 false-positive allocation was transferred
without threshold retuning.

| Endpoint | Frozen | Candidate |
|---|---:|---:|
| HYP true positives | 126 | 124 |
| LVH true positives | 125 | 116 |
| Non-LVH true positives | 1 | 8 |
| False positives | 39 | 46 |
| Specificity | 0.979222 | 0.975493 |

Adjusted patient-bootstrap sensitivity differences, percentage points:

- Overall: -0.746 [-5.273, 3.512]
- LVH: -4.286 [-8.877, -0.433]
- Non-LVH: +12.069 [0.000, 25.473]
- Specificity: -0.373 [-1.107, 0.318]

Decision: reject H7-C as a replacement for frozen SSL.

The subtype signal remains promising, but independent threshold
allocation did not preserve LVH performance or the specificity target.
Proceed to learned subtype-aware residual classification.

No fold 10 or external evaluation was performed.
