# Verification

Run these commands from the repository root. Set `TCG_PYTHON` to override
the default interpreter at `venv/bin/python`.

```bash
bash reproducibility/verification/mathematical_validation.sh
bash reproducibility/verification/dual_transformer.sh
bash reproducibility/verification/dual_transformer.sh --bootstrap
```

The first command runs the scientific regression suite. The other two
read existing dual Transformer results under `results/dual_transformer/`.
The bootstrap option also checks the paired statistical analysis.

The historical artifact verifier checks file sizes and SHA-256 hashes
against the original run manifest. [Path migrations](../path_migrations.json)
resolve relocated protocols. See the [provenance guide](../README.md)
for recording new runs.
