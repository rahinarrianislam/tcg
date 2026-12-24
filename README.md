# Tensor Cardiography (TCG)

Physiologically interpretable electrocardiogram representation using
parametric waveform decomposition and machine learning.

## Overview

This repository investigates whether electrocardiograms can be represented
as structured tensors of waveform parameters while retaining information
relevant to cardiac classification.

The representation decomposes individual beats into parameterized
components associated with the P wave, QRS complex and T wave.
Each component has an amplitude, temporal location and spread.

The research evaluates four central questions.

- How accurately can the parametric representation reconstruct ECG signals?
- How much diagnostic information survives the transformation?
- Can models operating on structured tensors compete with conventional
  ECG features and waveform-based classifiers?
- Can model predictions be explained through identifiable waveform
  components and their physiological relationships?

The project includes numerical fitting, gradient-boosted models,
convolutional networks, Transformer architectures, statistical evaluation
and reconstruction experiments.

This is research software. It has not been validated for clinical use.

## Installation

The development environment uses Python 3.13.8 on macOS.
Core tensor extraction runs on the CPU.

### 1. Clone the repository

```bash
git clone https://github.com/rahinarrianislam/tcg.git
cd tcg
```

### 2. Create a virtual environment

```bash
python3.13 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install dependencies

For preprocessing, tensor extraction and reconstruction, run

```bash
python -m pip install -r requirements-core.txt
```

For additional classification and research dependencies, run

```bash
python -m pip install -r requirements-research.txt
```

The requirements record direct dependency versions from the development
environment. Individual experimental modules may require additional
packages or external datasets.

### 4. Verify the installation

Run the following synthetic waveform test from the repository root.
No ECG dataset is required.

```bash
python -c "import numpy as np; from preprocessing.tcg_tensor import fit, model; r = model.fit_10cdf_beat(np.exp(-0.5*(fit.T_AX/12)**2)); assert r['converged'] and len(r['params']) == 31 and np.isfinite(r['fitted_mV']).all(); print('PASS | 10-CDF reconstruction')"
```

Expected output

```text
PASS | 10-CDF reconstruction
```

## Data preparation

### PTB-XL

The primary development dataset is
[PTB-XL version 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/).

Download the dataset from PhysioNet and extract it into the following
directory structure.

```text
tcg/
    ptb-xl/
        1.0.3/
            ptbxl_database.csv
            scp_statements.csv
            records500/
            records100/
```

The tensor extraction pipeline reads the high-resolution waveform files
specified by the `filename_hr` metadata field.

Check the required paths before extraction.

```bash
python -c "from pathlib import Path; d=Path('ptb-xl/1.0.3'); assert all((d/x).exists() for x in ['ptbxl_database.csv','scp_statements.csv','records500']); print('PASS | PTB-XL paths')"
```

Raw datasets, patient-level prediction archives and generated tensor
files are maintained locally.

### Additional datasets

Separate experiments investigate waveform delineation, noise robustness
and wearable acquisition.

- [LUDB](https://physionet.org/content/ludb/) for waveform annotations.
- [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/)
  for reference ECG recordings.
- [MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/)
  for standardized noise stress testing.

These datasets are optional for the core PTB-XL extraction workflow.
Dataset-specific experiments may require separate preparation scripts.

## Running the pipeline

Run all commands from the repository root with the virtual environment
activated.

### Step 1. Extract a single ECG

```bash
python -m preprocessing.tcg_tensor
```

The example processes ECG 13821 and writes `tcg_tensor_13821.npz`
in the repository root. Running it again replaces that example archive.

The extraction pipeline performs the following operations.

1. Read the high-resolution ECG recording.
2. Select leads II, V1 and V5.
3. Resample the selected signals to 360 Hz.
4. Apply notch and bandpass filtering.
5. Detect QRS locations and extract complete, aligned beat windows.
6. Fit the constrained 10-CDF model independently to each lead and beat.
7. Store the fitted tensor, baseline, reconstruction error and metadata.

### Step 2. Inspect the tensor

```bash
python -c "import numpy as np; z=np.load('tcg_tensor_13821.npz',allow_pickle=False); print('Fields:',z.files); print('Shape:',z['tensor'].shape); print('Leads:',z['leads']); print('Converged:',z['converged'].sum(),'/',z['converged'].size)"
```

### Step 3. Extract the full cohort

```bash
python -u -m preprocessing.tensorcohort
```

Full-cohort extraction is computationally intensive. Run the single-record
example first and ensure sufficient disk space is available.

The extraction process produces the following local artifacts.

| Artifact | Purpose |
|---|---|
| `tensor_cohort_full_manifest.csv` | Recording identifiers, patient identifiers, labels and partitions |
| `tcg_tensor_<ecg_id>.npz` | Individual ECG tensor archives |
| `tensor_cohort_completed.txt` | Extraction progress tracking |

The cohort builder supports resuming interrupted extraction using its
completion log and existing archives. Review any reported failures before
training downstream models.

### Step 4. Run research experiments

Classification experiments use extracted tensors and experiment-specific
cohort manifests, target definitions and feature sources.

The repository map below identifies the relevant implementations.
Commercial feature comparisons require their corresponding external
feature tables. Statistical evaluation requires saved model predictions.

## Tensor representation

For an ECG with B retained beats, the primary tensor has shape
`(3, 10, 3, B)`.

| Axis | Size | Meaning |
|---|---:|---|
| Lead | 3 | II, V1, V5 |
| Component | 10 | P+, P−, Q+, Q−, R+, R−, S+, S−, T+, T− |
| Parameter | 3 | Weight, midpoint, spread |
| Beat | B | Complete aligned beats |

Each lead and beat contains 30 component parameters and one separately
stored baseline.

| Field | Unit | Meaning |
|---|---|---|
| `weight_mV` | mV | Component weight |
| `midpoint_ms` | ms | Temporal midpoint relative to the QRS marker |
| `spread_ms` | ms | Component spread |
| `baseline_mV` | mV | Shared baseline for one lead and beat |
| `rmse_mV` | mV | Waveform reconstruction error |

The fitted waveform components are mathematical representations.
Their physiological correspondence requires independent validation.

## Classification and evaluation

The project investigates five PTB-XL diagnostic superclasses.

| Code | Diagnostic superclass |
|---|---|
| CD | Conduction disturbance |
| HYP | Hypertrophy |
| MI | Myocardial infarction |
| NORM | Normal ECG |
| STTC | ST/T changes |

Both single-label and multilabel formulations are investigated.
Their metrics should be interpreted within the corresponding target
definition and evaluation cohort.

The base cohort manifest follows these partitions.

| PTB-XL folds | Purpose |
|---|---|
| 1–8 | Training and model development |
| 9 | Validation |
| 10 | Test partition |

Experiments using a separate stopping set may reserve fold 8 for
early stopping. Cross-validation experiments define their own held-out
development folds.

Evaluation includes AUROC, average precision, F1, recall, precision,
specificity, calibration and reconstruction error where applicable.

Paired patient-level bootstrap comparisons resample patients while
retaining their associated ECGs. Individual experiments specify their
comparison families and multiplicity adjustments.

## Explainability

The central research objective is to connect model behavior to
interpretable ECG structure.

The evaluation investigates waveform-component relevance, lead-specific
contributions, parameter sensitivity, reconstruction fidelity and the
effect of controlled changes to the representation.

Physiological alignment and attribution faithfulness are separate
evaluation questions. A component name alone does not establish that
the fitted component corresponds to an annotated physiological event.

## Repository map

| Path | Responsibility |
|---|---|
| [`preprocessing/fit.py`](preprocessing/fit.py) | CDF waveform model, numerical optimization and signal constants. |
| [`preprocessing/10cdfmodel.py`](preprocessing/10cdfmodel.py) | Constrained 10-CDF beat fitting and reconstruction. |
| [`preprocessing/tcg_tensor.py`](preprocessing/tcg_tensor.py) | Three-lead, beat-aligned tensor extraction. |
| [`preprocessing/tensorcohort.py`](preprocessing/tensorcohort.py) | Cohort construction and resumable tensor extraction. |
| [`preprocessing/ptbxl_pipeline.py`](preprocessing/ptbxl_pipeline.py) | Earlier PTB-XL feature extraction pipeline. |
| [`models/lightgbm/`](models/lightgbm/) | Gradient-boosted classification models. |
| [`models/cnn/`](models/cnn/) | Convolutional architectures and tensor classification. |
| [`models/transformer/`](models/transformer/) | Transformer architectures. |
| [`experiments/commercial/matched_comparison.py`](experiments/commercial/matched_comparison.py) | Matched comparisons against conventional ECG representations. |
| [`experiments/commercial/matched_statistics.py`](experiments/commercial/matched_statistics.py) | Paired patient-bootstrap comparisons. |
| [`experiments/commercial/waveform_ablation.py`](experiments/commercial/waveform_ablation.py) | Waveform component ablation experiments. |
| [`experiments/commercial/diagnostic_label_audit.py`](experiments/commercial/diagnostic_label_audit.py) | Diagnostic label ambiguity and co-occurrence analysis. |
| [`experiments/commercial/train_multilabel_tcg.py`](experiments/commercial/train_multilabel_tcg.py) | Multilabel TCG classification. |
| [`experiments/commercial/representation_multilabel.py`](experiments/commercial/representation_multilabel.py) | Representation and supervision strategy comparisons. |
| [`experiments/commercial/representation_statistics.py`](experiments/commercial/representation_statistics.py) | Statistical verification of representation experiments. |
| [`experiments/unicardio/`](experiments/unicardio/) | TCG-conditioned neural reconstruction experiments. |
| [`evaluation/`](evaluation/) | Evaluation, diagnostic mapping and error analysis. |
| [`plots/`](plots/) | Research figure generation. |
| [`archive/`](archive/) | Historical and superseded research implementations. |

## Reproducibility

For each experiment, retain the following information.

- Git commit and any local source modifications.
- Python and dependency versions.
- Dataset version and cohort definition.
- Patient partitions and target construction.
- Random seeds and model configuration.
- Decision thresholds and their selection procedure.
- Prediction archives and statistical evaluation settings.

Generated results and model checkpoints are stored separately from
the source code. Preserve the corresponding configurations when
reproducing published results.

## Troubleshooting

**Python command unavailable**

```bash
source venv/bin/activate
python --version
```

**Module import errors**

Run Python modules from the repository root using `python -m`.
Confirm that the appropriate requirements file has been installed.

**Missing ECG recordings**

Verify the dataset directory and the relative paths referenced by
`ptbxl_database.csv`.

**Interrupted cohort extraction**

Retain the existing tensor archives and completion log.
Rerun the cohort extraction module and review its progress summary.

## Attribution

The parametric ECG representation builds on prior work by Tsukada
and colleagues on tensor cardiography.

PTB-XL is provided by Wagner and colleagues through PhysioNet.

- Wagner et al. [PTB-XL, a large publicly available electrocardiography dataset, version 1.0.3](https://doi.org/10.13026/kfzx-aw45).
- [PhysioNet](https://physionet.org/).

Consult the original dataset documentation for attribution and
redistribution requirements.
