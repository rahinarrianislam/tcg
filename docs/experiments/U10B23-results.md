# U10-B2/B3 — Statistical and downstream replication results

U10-B2 run 20261229_020923_355631.
U10-B3 run 20261229_020923_355647.

The seed-42 patient-clustered analysis used 5,000 paired
draws and 48 jointly adjusted comparisons.

Category gating improved overall supported AUROC and AP
against morphology, original dual, separate attention,
static gating and dynamic gating.

Differences against the exploratory two-model category
routing control were inconclusive.

Sixteen additional models were fitted across seeds 43–46.
All models used the same frozen SSL-42 morphology encoder.

Category gating exceeded morphology, original dual and
separate attention on supported overall AUROC and AP in
all four additional downstream initialization seeds.

Category gating remained below morphology-only diagnostic
AUROC and AP in all four additional seeds.

Five-seed category-gated ensemble results:

| Endpoint | AUROC | AP |
|---|---:|---:|
| All 71 | 0.918503 | 0.309711 |
| Supported 35 | 0.924262 | 0.470975 |
| Supported diagnostic | 0.927749 | 0.504701 |
| Supported rhythm | 0.956317 | 0.718337 |
| Supported form | 0.896625 | 0.274216 |

These are development results conditional on one frozen
morphology encoder. Independent encoder replication and
held-out evaluation remain outstanding.

No clinical interpretation or superiority claim follows
from these experiments alone.
