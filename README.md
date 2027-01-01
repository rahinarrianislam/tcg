# Tensor Cardiography

[![Scientific regression tests](https://github.com/rahinarrianislam/tcg/actions/workflows/tests.yml/badge.svg)](https://github.com/rahinarrianislam/tcg/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)

Tensor Cardiography (TCG) implements parametric ECG decomposition,
beat-aligned tensor extraction, waveform reconstruction and
physiological Transformer inference.

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Pretrained%20Model-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/rahinaislam/TCG-Physiological-Transformer)
[![Docker](https://img.shields.io/badge/Docker-1.0.0-2496ED?logo=docker&logoColor=white)](https://github.com/users/rahinarrianislam/packages/container/package/tcg)

## Pretrained model

[TCG Physiological Transformer](https://huggingface.co/rahinaislam/TCG-Physiological-Transformer)

The jointly optimized dual-encoder Transformer integrates
self-supervised morphological learning and geometrically invariant
physiological representations, supporting 71 native ECG statements
and 21 experimental diagnostic staging outputs.

### Download

Install the Hugging Face client and authenticate.

```bash
python -m pip install huggingface_hub
hf auth login
```

Download the model artifacts.

```bash
hf download rahinaislam/TCG-Physiological-Transformer --local-dir pretrained/TCG-Physiological-Transformer
```

### Model artifacts

| File | Description |
|---|---|
| `model.safetensors` | Pretrained weights |
| `config.json` | Model configuration |
| `checkpoint_structure.json` | Checkpoint structure |
| `modeling_tcg.py` | Transformer architecture |
| `serialization_tcg.py` | Model serialization |
| `tcg.py` | Model interface |
| `requirements.txt` | Model dependencies |
| `README.md` | Model documentation |

### Install model dependencies

```bash
python -m pip install -r pretrained/TCG-Physiological-Transformer/requirements.txt
```

Refer to the Hugging Face repository README for model initialization,
input specifications and inference instructions.

## Requirements

The primary development environment uses Python 3.13.8 on macOS.

| Component | Requirement |
|---|---|
| Python | 3.13 |
| Package manager | pip |
| Signal processing | NumPy, SciPy, WFDB |
| Data processing | pandas, joblib |
| Classification | scikit-learn, LightGBM |
| Neural networks | PyTorch |
| Visualization | Matplotlib |
| Testing | pytest, pytest-cov, Ruff |

Core tensor extraction runs on the CPU. Neural network experiments
may support hardware acceleration depending on the implementation
and available PyTorch backend.

The continuous integration workflow runs the scientific regression
suite on Ubuntu with Python 3.13. Full experiment compatibility across
operating systems has not been established.

## Installation

### Clone the repository

```bash
git clone https://github.com/rahinarrianislam/tcg.git
cd tcg
```

### Create a virtual environment

```bash
python3.13 -m venv venv
source venv/bin/activate

python -m pip install --upgrade pip
```

Confirm the active Python interpreter.

```bash
python --version
python -c "import sys; print(sys.executable)"
```

### Install dependencies

Choose the dependency set appropriate for your workflow.

| File | Purpose |
|---|---|
| [`requirements-core.txt`](requirements-core.txt) | Signal processing, fitting and tensor extraction |
| [`requirements-research.txt`](requirements-research.txt) | Core dependencies, classification and research experiments |
| [`requirements-dev.txt`](requirements-dev.txt) | Core dependencies, regression testing and linting |

For tensor extraction and reconstruction only:

```bash
python -m pip install -r requirements-core.txt
```

For the broader research environment:

```bash
python -m pip install -r requirements-research.txt
```

For development and testing:

```bash
python -m pip install -r requirements-dev.txt
```

The research and development requirements include the core
dependencies. Both can be installed in the same environment.

Verify dependency consistency.

```bash
python -m pip check
```

### Verify the installation

The following synthetic reconstruction test requires no external
datasets.

```bash
python - <<'PY'
import numpy as np

from preprocessing.tcg_tensor import fit, model

waveform = np.exp(-0.5 * (fit.T_AX / 12.0) ** 2)
result = model.fit_10cdf_beat(waveform)

assert result["converged"]
assert len(result["params"]) == 31
assert np.isfinite(result["fitted_mV"]).all()

print("PASS | 10-CDF reconstruction")
PY
```

## Docker

The reproducible research environment supports Linux ARM64 and AMD64.

### Pull the image

Authenticate using your GitHub username and a personal access token with package read permissions.

```bash
docker login ghcr.io
docker pull ghcr.io/rahinarrianislam/tcg:1.0.0
```

### Verify the installation

```bash
docker run --rm ghcr.io/rahinarrianislam/tcg:1.0.0 python -m pytest -v
```

### Start the research environment

```bash
docker run --rm -it ghcr.io/rahinarrianislam/tcg:1.0.0 bash
```

### Mount datasets and pretrained weights

```bash
mkdir -p results
docker run --rm -it     -v "$PWD/ptb-xl:/opt/tcg/ptb-xl:ro"     -v "$PWD/pretrained:/opt/tcg/pretrained:ro"     -v "$PWD/results:/opt/tcg/results"     ghcr.io/rahinarrianislam/tcg:1.0.0 bash
```

Datasets and model weights are downloaded separately.
The mounted results directory must be writable by the container user.

### Build from source

```bash
docker build --target research -t tcg:local .
```

See the [Dockerfile](Dockerfile),
[dependency lock](requirements-container-lock.txt) and
[container verification](reproducibility/verification/container.md).

## Dataset preparation

### PTB-XL

The primary dataset is
[PTB-XL version 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/).

Download the dataset from PhysioNet and extract it into the following
directory structure relative to the repository root.

```text
tcg/
└── ptb-xl/
    └── 1.0.3/
        ├── ptbxl_database.csv
        ├── scp_statements.csv
        ├── records100/
        └── records500/
```

The tensor extraction pipeline reads high-resolution recordings using
the `filename_hr` field in `ptbxl_database.csv`.

Verify the required paths.

```bash
python - <<'PY'
from pathlib import Path

import pandas as pd

root = Path("ptb-xl/1.0.3")

for name in ("ptbxl_database.csv", "scp_statements.csv", "records500"):
    path = root / name
    if not path.exists():
        raise FileNotFoundError(path)

records = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")

assert records.index.is_unique
assert {"patient_id", "strat_fold", "filename_hr"} <= set(records.columns)

record = root / records.loc[13821, "filename_hr"]

for suffix in (".hea", ".dat"):
    if not record.with_suffix(suffix).is_file():
        raise FileNotFoundError(record.with_suffix(suffix))

print("PASS | PTB-XL metadata and example recording")
PY
```

### PTB-XL+

Experiments comparing conventional ECG features require
[PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/).

Place the extracted feature tables in the following directory.

```text
tcg/
└── ptbxl_plus/
    └── features/
        ├── 12sl_features.csv
        ├── unig_features.csv
        └── ecgdeli_features.csv
```

| File | Feature source |
|---|---|
| `12sl_features.csv` | GE Marquette 12SL |
| `unig_features.csv` | University of Glasgow |
| `ecgdeli_features.csv` | ECGDeli |

Feature tables are aligned with the tensor cohort using ECG
identifiers. Comparisons of extracted features should be distinguished
from evaluations of diagnostic statements produced by the original
software.

### Additional datasets

The following datasets support separate validation, reconstruction
and robustness experiments.

| Dataset | Application |
|---|---|
| [LUDB](https://physionet.org/content/ludb/) | Waveform delineation and physiological landmark validation |
| [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/) | Reference ECG recordings |
| [MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/) | Standardized noise robustness |
| [ScientISST MOVE](https://physionet.org/content/scientisst-move-biosignals/1.0.1/) | Wearable physiological signal analysis |

Collaborator-provided wearable recordings require separate data access and preparation arrangements.

These datasets are optional for the core PTB-XL workflow. Their
experiments have separate acquisition, preprocessing and directory
requirements.

Raw recordings, patient-level data, extracted tensors and trained
model artifacts are maintained separately from the source repository.

## Quick start

Run the following commands from the repository root with the virtual
environment activated.

### Extract a single recording

```bash
python -m preprocessing.tcg_tensor
```

The example processes PTB-XL recording `13821` and creates:

```text
tcg_tensor_13821.npz
```

Running the example again replaces the existing example archive.

The extraction pipeline performs the following operations.

1. Read the high-resolution ECG recording.
2. Select leads II, V1 and V5.
3. Resample the signals to 360 Hz.
4. Apply notch and bandpass filtering.
5. Detect QRS locations and align complete beat windows.
6. Fit the constrained 10-CDF model to each lead and beat.
7. Validate and save the resulting tensor archive.

### Inspect the extracted tensor

```bash
python - <<'PY'
import numpy as np

with np.load("tcg_tensor_13821.npz", allow_pickle=False) as data:
    tensor = data["tensor"]

    print("ECG ID:", data["ecg_id"].item())
    print("Leads:", data["leads"])
    print("Tensor shape:", tensor.shape)
    print("Sampling rate:", data["sampling_hz"].item())
    print("Retained beats:", tensor.shape[-1])
    print("Converged fits:", data["converged"].sum())
    print("Total fits:", data["converged"].size)
    print("Median RMSE (uV):", np.median(data["rmse_mV"]) * 1000)

    assert tensor.shape[:3] == (3, 10, 3)
    assert np.isfinite(tensor).all()
PY
```

A successful extraction produces a tensor with shape
`(3, 10, 3, B)`, where `B` is the number of retained beats.

## Cohort extraction

### Generate the full tensor cohort

```bash
python -u -m preprocessing.tensor_cohort
```

The cohort builder constructs the recording manifest and extracts
individual ECG tensors using parallel CPU workers.

> [!IMPORTANT]
> Full-cohort extraction is computationally intensive. Verify the
> single-record workflow before starting a complete extraction.
> The current cohort builder uses four parallel workers.

### Generated artifacts

| Artifact | Description |
|---|---|
| `tensor_cohort_full_manifest.csv` | ECG identifiers, patient identifiers, labels and partitions |
| `tensor_cohort_completed.txt` | Successfully extracted recording identifiers |
| `tcg_tensor_<ecg_id>.npz` | Individual tensor archives |

### Resume interrupted extraction

Rerun the original command.

```bash
python -u -m preprocessing.tensor_cohort
```

The extractor checks the completion log and existing archives before
scheduling pending recordings.

Existing archives are checked for recording identity, lead ordering,
sampling frequency, tensor dimensions and finite values.

Preserve the completion log and tensor archives together. Avoid running
multiple cohort extractors against the same output directory.

### Check extraction progress

```bash
python - <<'PY'
from pathlib import Path

import pandas as pd

manifest = pd.read_csv("tensor_cohort_full_manifest.csv")
log = Path("tensor_cohort_completed.txt")

completed = set(log.read_text().split()) if log.exists() else set()
expected = set(manifest.ecg_id.astype(str))

available = {
    identifier for identifier in completed & expected
    if Path(f"tcg_tensor_{identifier}.npz").is_file()
}

print("Expected recordings:", len(expected))
print("Completed recordings:", len(available))
print("Remaining recordings:", len(expected - available))
print(f"Progress: {100 * len(available) / len(expected):.2f}%")
PY
```

Review reported extraction failures before running downstream
experiments.

## Running experiments

Install the research dependencies before running classification
experiments.

```bash
python -m pip install -r requirements-research.txt
```

The following workflow reproduces the historical matched PTB-XL
representation benchmark. For pretrained Transformer inference,
refer to the Hugging Face model documentation.

### 1. Align the recording cohort

Requires the completed tensor cohort and PTB-XL+ feature tables.

```bash
python -m experiments.commercial_benchmarks.cohort_alignment
```

The alignment process checks recording identifiers, class membership,
feature availability and patient separation.

Primary output:

```text
results/commercial/matched_cohort.csv
```

The current implementation checks the reference study cohort of
21,386 successfully extracted recordings. A different extraction
outcome or dataset version may trigger a validation error.

Investigate discrepancies before changing cohort assertions.

### 2. Construct diagnostic targets

Generate the recording-level diagnostic label audit before running
the multilabel representation study.

```bash
python - <<'PY'
from experiments.commercial_benchmarks import diagnostic_label_audit as audit

audit.OUTPUT.mkdir(parents=True, exist_ok=True)

records, statements = audit.build_audit()
audit.summarize_labels(records)

print("Audited recordings:", len(records))
print("Output:", audit.OUTPUT)
PY
```

Primary output:

```text
results/diagnostic_label_audit/recording_label_audit.csv
```

The complete diagnostic audit also analyzes saved classifier
predictions and therefore requires additional benchmark artifacts.

### 3. Train the representation benchmark

```bash
python -u -m experiments.commercial_benchmarks.representation_multilabel
```

This benchmark compares nine tensor representations under three
classification strategies.

| Strategy | Target formulation |
|---|---|
| `multiclass` | One assigned diagnostic superclass |
| `binary_assigned` | Independent binary classifiers using assigned labels |
| `binary_multilabel` | Independent binary classifiers using eligible multilabel targets |

The reference configuration uses ten random seeds and 7,920 model
fits across its representations, classes and held-out folds.

Experiment outputs are organized by configuration fingerprint.

```text
results/
└── representation_multilabel_v1/
    └── <run_id>/
        ├── configuration.json
        ├── checkpoints/
        ├── predictions/
        ├── ensemble_results.csv
        ├── individual_results.csv
        ├── per_class_results.csv
        ├── locked_thresholds.csv
        ├── seed_summary.csv
        └── DONE.txt
```

Rerunning the same experiment with an unchanged fingerprint allows
existing valid checkpoints to be reused.

Changes to the source, inputs or configuration may produce a new
fingerprint.

### 4. Run statistical evaluation

List completed representation studies.

```bash
find results/representation_multilabel_v1 -name DONE.txt -print
```

Run statistical verification for the desired study by supplying its
directory name to `--run`.

For the original reference configuration:

```bash
python -u -m experiments.commercial_benchmarks.representation_statistics \
    --run 44094890d0e4c99dae60
```

Use the fingerprint produced by your own training run when it differs
from the reference configuration.

The statistical evaluation verifies saved predictions and computes
paired patient-level comparisons.

```text
results/representation_multilabel_v1/<run_id>/statistics_v1/
```

### Additional experiment families

| Area | Purpose |
|---|---|
| Commercial benchmarking | Matched conventional ECG feature comparisons |
| Representation learning | Tensor encodings, morphology and waveform grouping |
| Neural classification | CNN and Transformer architectures |
| Optimization | Numerical fitting and computational efficiency |
| Reconstruction | Waveform fidelity and information preservation |
| Explainability | Feature attribution and controlled perturbations |
| Robustness | Noise sensitivity and reconstruction under artifacts |
| Wearable analysis | Signal quality and motion-related reconstruction |

Experimental modules may depend on previously generated datasets,
feature caches, model checkpoints or prediction archives. Inspect the
corresponding module before execution.

## Tensor format

The core three-lead extractor stores one compressed NumPy archive
per ECG recording.

### Dimensions

```text
tensor.shape = (3, 10, 3, B)
```

| Axis | Dimension | Description |
|---|---:|---|
| 0 | 3 | ECG leads |
| 1 | 10 | Waveform components |
| 2 | 3 | Fitted parameters |
| 3 | B | Retained beats |

### Ordering

| Attribute | Order |
|---|---|
| Leads | II, V1, V5 |
| Components | P+, P−, Q+, Q−, R+, R−, S+, S−, T+, T− |
| Parameters | Weight, midpoint, spread |

Each lead-beat fit contains 30 component parameters and one separately
stored baseline.

### Archive fields

| Field | Shape | Description |
|---|---|---|
| `tensor` | `(3, 10, 3, B)` | Fitted component parameters |
| `baseline_mV` | `(3, B)` | Baseline potential |
| `rmse_mV` | `(3, B)` | Reconstruction error |
| `converged` | `(3, B)` | Optimizer convergence status |
| `qrs_samples` | `(B,)` | QRS sample locations |
| `ecg_id` | Scalar | Recording identifier |
| `sampling_hz` | Scalar | Sampling frequency |
| `leads` | `(3,)` | Lead names |
| `components` | `(10,)` | Component names |
| `fields` | `(3,)` | Parameter names |

### Parameter units

| Parameter | Unit |
|---|---|
| `weight_mV` | Millivolts |
| `midpoint_ms` | Milliseconds relative to the QRS marker |
| `spread_ms` | Milliseconds |
| `baseline_mV` | Millivolts |

Some experiments extend the representation to twelve leads.
Read the archive metadata before assuming a particular lead count
or ordering.

## Repository structure

| Directory | Purpose |
|---|---|
| [`preprocessing/`](preprocessing/) | Signal processing, waveform fitting and tensor extraction |
| [`models/`](models/) | Classification architectures and training implementations |
| [`experiments/`](experiments/) | Research experiments and benchmark workflows |
| [`reproducibility/`](reproducibility/) | Run provenance and [verification commands](reproducibility/verification/) |
| [`evaluation/`](evaluation/) | Statistical evaluation, diagnostic mapping and error analysis |
| [`plots/`](plots/) | Figure generation and visualization |
| [`tests/`](tests/) | Scientific regression tests |
| [`archive/`](archive/) | Historical and superseded implementations |
| [`.github/workflows/`](.github/workflows/) | Continuous integration |

### Core implementation

| Module | Responsibility |
|---|---|
| [`fit.py`](preprocessing/fit.py) | Waveform functions, signal constants and numerical fitting |
| [`cdf10_model.py`](preprocessing/cdf10_model.py) | Constrained 10-CDF beat reconstruction |
| [`tcg_tensor.py`](preprocessing/tcg_tensor.py) | Beat alignment and tensor construction |
| [`tensor_cohort.py`](preprocessing/tensor_cohort.py) | Cohort selection and resumable extraction |
| [`ptbxl_pipeline.py`](preprocessing/ptbxl_pipeline.py) | Earlier PTB-XL feature extraction workflow |

### Classification and evaluation

| Module | Responsibility |
|---|---|
| [`models/lightgbm/`](models/lightgbm/) | Gradient-boosted classifiers |
| [`models/cnn/`](models/cnn/) | Convolutional architectures |
| [`models/transformer/`](models/transformer/) | Transformer architectures |
| [`cohort_alignment.py`](experiments/commercial_benchmarks/cohort_alignment.py) | Recording-level cohort matching |
| [`diagnostic_label_audit.py`](experiments/commercial_benchmarks/diagnostic_label_audit.py) | Label ambiguity and diagnostic co-occurrence |
| [`waveform_ablation.py`](experiments/commercial_benchmarks/waveform_ablation.py) | Waveform representation ablations |
| [`train_multilabel_tcg.py`](experiments/commercial_benchmarks/train_multilabel_tcg.py) | Independent multilabel classification |
| [`representation_multilabel.py`](experiments/commercial_benchmarks/representation_multilabel.py) | Representation and target comparisons |
| [`representation_statistics.py`](experiments/commercial_benchmarks/representation_statistics.py) | Prediction verification and statistical inference |

Historical implementations are retained for comparison and may use
different input formats, assumptions or evaluation protocols.

## Testing

Install development dependencies.

```bash
python -m pip install -r requirements-dev.txt
```

### Run the regression suite

```bash
python -m pytest -v
```

### Generate a coverage report

```bash
python -m pytest -v \
    --cov=preprocessing \
    --cov-report=term-missing
```

### Check code quality

```bash
python -m ruff check tests preprocessing
```

### Verify Python syntax

```bash
python -m compileall -q \
    preprocessing models experiments evaluation plots tests
```

The regression suite covers numerical fitting, reconstruction,
tensor serialization, cohort integrity, patient separation and
statistical calculations.

GitHub Actions runs automated checks on pushes and pull requests
targeting `main`.

See the [continuous integration workflow](.github/workflows/tests.yml)
for the exact configuration.

## Reproducibility

### Diagnostic targets

Historical classification benchmarks use five PTB-XL diagnostic
superclasses. The current physiological Transformer supports 71 native
ECG statements and 21 experimental staging outputs.

| Code | Diagnostic superclass |
|---|---|
| `CD` | Conduction disturbance |
| `HYP` | Hypertrophy |
| `MI` | Myocardial infarction |
| `NORM` | Normal ECG |
| `STTC` | ST/T changes |

Single-label and multilabel experiments use different target
definitions. Their metrics should be interpreted within the
corresponding evaluation protocol.

### Patient partitions

The reference multilabel development workflow uses the following
PTB-XL partitions.

| Folds | Purpose |
|---|---|
| 1–7 | Model development |
| 8 | Early stopping |
| 9 | Validation |
| 10 | Test partition, excluded from this development workflow |

Cross-validation experiments additionally hold out individual
development folds when constructing out-of-fold predictions.

Partition membership is defined at the patient level. Multiple ECGs
from the same patient must remain within the same partition.

### Experiment provenance

Record the following information when reproducing an experiment.

- Git commit and local source modifications.
- Python version and installed dependencies.
- Dataset version and recording cohort.
- Patient partitions and target definitions.
- Preprocessing and fitting configuration.
- Model hyperparameters and random seeds.
- Decision thresholds and selection procedures.
- Prediction archives and statistical settings.

Capture the local environment using:

```bash
git rev-parse HEAD
git status --short
python --version
python -m pip freeze
```

The requirements files record direct dependencies from the development
environment. They do not constitute a complete platform-independent
environment lock.

### Statistical evaluation

Depending on the experiment, evaluation includes AUROC, average
precision, F1, sensitivity, specificity, precision, Brier score and
waveform reconstruction error.

Paired patient-level bootstrap analyses resample patients while
retaining their associated recordings. Individual studies define their
comparison families and multiplicity adjustments.

### Data management

Keep raw recordings, patient-derived arrays, local caches, prediction
archives and model checkpoints outside version control.

Review staged files before committing changes.

```bash
git status --short
git diff --cached --stat
```

## Troubleshooting

<details>
<summary>Python is unavailable or the wrong environment is active</summary>

```bash
source venv/bin/activate
python --version
python -c "import sys; print(sys.executable)"
```

Alternatively, invoke the virtual environment directly.

```bash
venv/bin/python -m preprocessing.tcg_tensor
```

</details>

<details>
<summary>ModuleNotFoundError when running a script</summary>

Run commands from the repository root using module execution.

```bash
python -m preprocessing.tcg_tensor
```

Confirm that the required dependency set has been installed.

```bash
python -m pip check
```

</details>

<details>
<summary>Missing ECG recordings or metadata</summary>

Check the PTB-XL directory structure and confirm that the recording
paths referenced by `filename_hr` exist.

The extraction pipeline expects both the waveform data and associated
WFDB headers.

</details>

<details>
<summary>Interrupted tensor extraction</summary>

Preserve the existing tensor archives and completion log, then rerun:

```bash
python -u -m preprocessing.tensor_cohort
```

Check the reported number of reused recordings and review any failed
ECG identifiers.

</details>

<details>
<summary>Unexpected cohort size or alignment failure</summary>

Verify the dataset version, completion log, recording identifiers,
patient partitions and PTB-XL+ feature availability.

Several benchmark modules intentionally enforce the reference cohort
configuration. Investigate differences before modifying these checks.

</details>

<details>
<summary>High CPU utilization during parallel experiments</summary>

Limit numerical library thread counts before launching CPU-intensive
experiments.

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
```

These settings limit supported numerical libraries. Explicit worker
counts configured within individual experiments remain independent.

</details>

<details>
<summary>Check PyTorch hardware acceleration</summary>

```bash
python - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("MPS available:", torch.backends.mps.is_available())
PY
```

Hardware support depends on the installed PyTorch build, operating
system and individual experiment implementation.

</details>

## References

### Tensor Cardiography

- Tsukada et al. (2024). [Tensor cardiography: A novel ECG analysis of deviations in collective myocardial action potential transitions based on point processes and cumulative distribution functions](https://doi.org/10.1371/journal.pdig.0000273). *PLOS Digital Health.*
- Tsukada et al. (2026). [Enhanced precision of tensor electrocardiography through increased cumulative distribution function resolution: Validation in healthy individuals](https://doi.org/10.64898/2026.05.31.26354561). *medRxiv preprint.*

### Datasets and physiological validation

- Wagner et al. (2020). [PTB-XL, a large publicly available electrocardiography dataset](https://doi.org/10.1038/s41597-020-0495-6). *Scientific Data.* [Dataset v1.0.3](https://doi.org/10.13026/kfzx-aw45).
- Strodthoff et al. (2023). [PTB-XL+, a comprehensive electrocardiographic feature dataset](https://doi.org/10.1038/s41597-023-02153-8). *Scientific Data.* [Dataset v1.0.1](https://doi.org/10.13026/g6h6-7g88).
- Kalyakulina et al. (2020). [LUDB: A New Open-Access Validation Tool for Electrocardiogram Delineation Algorithms](https://doi.org/10.1109/ACCESS.2020.3029211). *IEEE Access.* [Dataset v1.0.1](https://doi.org/10.13026/eegm-h675).
- Moody and Mark (2001). [The impact of the MIT-BIH Arrhythmia Database](https://doi.org/10.1109/51.932724). *IEEE Engineering in Medicine and Biology Magazine.* [Dataset](https://doi.org/10.13026/C2F305).
- Moody, Muldrow and Mark (1984). [A noise stress test for arrhythmia detectors](https://ecg.mit.edu/george/publications/nst-cinc-1984.pdf). *Computers in Cardiology.* [MIT-BIH Noise Stress Test Database](https://doi.org/10.13026/C2HS3T).
- Areias Saraiva et al. (2024). [ScientISST MOVE: Annotated Wearable Multimodal Biosignals recorded during Everyday Life Activities in Naturalistic Environments](https://doi.org/10.13026/hyxq-r919). *PhysioNet.* Version 1.0.1.
- Goldberger et al. (2000). [PhysioBank, PhysioToolkit, and PhysioNet](https://doi.org/10.1161/01.CIR.101.23.e215). *Circulation.*
- Pollard et al. (2026). [PhysioNet as a global platform for biomedical research](https://doi.org/10.1038/s44360-026-00096-z). *Nature Health.*

Dataset releases listed here should be checked against the exact
versions recorded in individual experiment configurations.

### Conventional ECG features and classification benchmarks

- Pilia et al. (2021). [ECGdeli: An open source ECG delineation toolbox for MATLAB](https://doi.org/10.1016/j.softx.2020.100639). *SoftwareX.*
- Strodthoff et al. (2021). [Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL](https://doi.org/10.1109/JBHI.2020.3022989). *IEEE Journal of Biomedical and Health Informatics.*

GE Marquette 12SL and University of Glasgow feature comparisons use
the corresponding feature tables distributed through PTB-XL+.

### Numerical optimization and parameter identifiability

- Golub and Pereyra (2003). [Separable nonlinear least squares: The variable projection method and its applications](https://doi.org/10.1088/0266-5611/19/2/201). *Inverse Problems.*
- Raue et al. (2009). [Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood](https://doi.org/10.1093/bioinformatics/btp358). *Bioinformatics.*
- Akiba et al. (2019). [Optuna: A Next-generation Hyperparameter Optimization Framework](https://doi.org/10.1145/3292500.3330701). *KDD.*

### Machine learning architectures

- Ke et al. (2017). [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://papers.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). *NeurIPS.*
- He et al. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). *CVPR.*
- Fawaz et al. (2020). [InceptionTime: Finding AlexNet for Time Series Classification](https://doi.org/10.1007/s10618-020-00710-y). *Data Mining and Knowledge Discovery.*
- Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). *NeurIPS.*
- Zaheer et al. (2017). [Deep Sets](https://papers.nips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html). *NeurIPS.*
- Ronneberger, Fischer and Brox (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597). *MICCAI.*

### Explainability and statistical evaluation

- Lundberg and Lee (2017). [A Unified Approach to Interpreting Model Predictions](https://papers.nips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html). *NeurIPS.*
- Efron and Tibshirani (1993). *An Introduction to the Bootstrap.* Chapman & Hall.

### Related methodological literature

The following work provides methodological context and informs
ongoing research. Inclusion does not imply that the original
architecture or pretrained weights have been reproduced.

- Chen et al. (2025). [Versatile Cardiovascular Signal Generation with a Unified Diffusion Transformer (UniCardio)](https://arxiv.org/abs/2505.22306).
- [Guiding Masked Representation Learning to Capture Spatio-Temporal Relationship of Electrocardiogram (ST-MEM)](https://arxiv.org/abs/2402.09450). *ICLR 2024.*
- [ECG-FM: An Open Electrocardiogram Foundation Model](https://arxiv.org/abs/2408.05178).
- Rueda, Larriba and Peddada (2019). [Frequency Modulated Möbius Model Accurately Predicts Rhythmic Signals in Biological and Physical Sciences](https://doi.org/10.1038/s41598-019-54569-1). *Scientific Reports.*
- Rueda, Larriba and Lamela (2021). [The hidden waves in the ECG uncovered revealing a sound automated interpretation method](https://doi.org/10.1038/s41598-021-82520-w). *Scientific Reports.*
- Jain and Wallace (2019). [Attention is not Explanation](https://doi.org/10.18653/v1/N19-1357). *NAACL.*
- Adebayo et al. (2018). [Sanity Checks for Saliency Maps](https://proceedings.neurips.cc/paper_files/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html). *NeurIPS.*

### Additional datasets identified for evaluation

- [Simultaneous smartwatch and 12-lead electrocardiograms](https://physionet.org/content/smartwatch-and-12-lead-ecg/1.0.0/).
- [Brno University of Technology ECG Quality Database (BUT QDB)](https://physionet.org/content/butqdb/1.0.0/).

These resources are candidates for additional external validation.
