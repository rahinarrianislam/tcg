# TCG Research Reproducibility

## Historical experiments

The recovered_sources.json manifest records retrospectively
recovered implementations and archived artifact SHA-256 hashes.

Retrospective recovery is not proof of exact historical
execution identity. Superseded implementations are retained
under recovered/.

## Prospective experiments

Run new experiments through the provenance wrapper:

    venv/bin/python -m reproducibility.provenance \
        --module experiments.example \
        --input path/to/input \
        --output path/to/output \
        --seed 42 \
        -- --stage confirm

Declare all relevant datasets, checkpoints, configuration
files, and external dependencies as inputs.

Declare seeds used by the experiment itself. The wrapper
records seeds but does not set them inside the experiment.

Manifests default to results/_provenance/.

## Execution statuses

- running: execution started; verification pending.
- completed: successful exit, unchanged recorded sources
  and inputs, and new or changed output artifacts.
- failed: execution returned a failure or raised an error.
- integrity_warning: recorded sources, inputs, or Git HEAD changed.
- output_warning: no new or changed output artifacts.
- verification_failed: post-execution verification failed.

## Limitations

Source inventory covers tracked and non-ignored repository
source and configuration files with supported extensions.

External or ignored dependencies must be explicitly declared.
Symlink inputs and outputs are not supported.

Package versions do not establish binary-level identity.
Pre/post hashes cannot detect transient changes that are
reverted during execution. Abrupt process termination may
leave a manifest marked running.

SHA-256 establishes content integrity relative to a trusted
record, not tamper-proof storage or scientific validity.

Keep datasets, checkpoints, patient-level outputs, shell
history, and machine-specific run manifests outside public Git.

## Synthetic verification

    venv/bin/python -B -m unittest reproducibility.test_provenance -v
