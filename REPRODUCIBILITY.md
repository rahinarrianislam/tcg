# TCG Reproducibility

This repository separates scientific implementations,
experiment records and executable reproduction workflows.

- experiments/: original research implementations
- reproducibility/verification/: verified reproduction entry points
- configs/: frozen experimental configurations
- reproducibility/: research records and provenance
- tests/: mathematical and software verification
- datasets/registry.json: dataset documentation

## Environment

Use the recorded environment under
reproducibility/environment/.

## Research records

- reproducibility/RESEARCH_LOG.md
- reproducibility/REPORTING_CHECKLIST.md
- reproducibility/BENCHMARK_HISTORY.md
- reproducibility/experiment_manifest.json

The historical manifest is preserved unchanged.
Inventory snapshots supplement it without asserting
historical execution identity.

Restricted data and patient-level outputs must not
be committed to public Git.
