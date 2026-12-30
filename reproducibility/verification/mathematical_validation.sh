#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

PYTHON="${TCG_PYTHON:-venv/bin/python}"

export PYTHONDONTWRITEBYTECODE=1

echo "=== COMPUTATIONAL ENVIRONMENT ==="
"$PYTHON" --version
git rev-parse HEAD

echo "=== MATHEMATICAL AND SCIENTIFIC TESTS ==="
"$PYTHON" -B -m unittest discover \
    -s tests -p 'test_*.py' -v
