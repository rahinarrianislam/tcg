#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

PYTHON="${TCG_PYTHON:-venv/bin/python}"

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

"$PYTHON" -B reproducibility/verification/verify_dual_transformer.py

if [[ "${1:-}" == "--bootstrap" ]]; then
    "$PYTHON" -B -u reproducibility/verification/verify_dual_bootstrap.py
fi
