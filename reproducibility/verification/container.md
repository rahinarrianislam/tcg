# Container reproducibility

| Component | Configuration |
|---|---|
| Version | 1.0.0 |
| Platforms | Linux ARM64 and AMD64 |
| Python | 3.13.8 |
| PyTorch | 2.15.0 CPU |
| Hash-locked dependencies | 73 |
| Regression tests | 25/25 per architecture |
| Frozen inference cohort | 2,173 ECGs |
| Transformer outputs | 92 |
| Compression comparisons | 52,152 |

## Immutable image

`ghcr.io/rahinarrianislam/tcg@sha256:b8a8518dd524206eb6dc311e2b4593a510ec599b6c8a37ae3e69131753f8aca8`

## Verification scope

- Release inference and internal representations reproduce byte-exactly on their respective tested platforms.
- Frozen-tensor cross-platform inference satisfies numerical equivalence.
- Independent raw parameter extraction does not satisfy cross-platform equivalence.
- AMD64 execution was verified under emulation.
- PyWavelets distribution version 1.10.0 contains internal module version 1.8.0, as verified against the official wheels.
- Pretrained weights and ECG recordings are distributed separately.
