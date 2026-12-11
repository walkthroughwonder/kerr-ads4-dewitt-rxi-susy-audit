#!/usr/bin/env bash
set -euo pipefail

MODE="${1:---verify-fast}"
PY="${PYTHON:-python3}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "================================================================================"
echo " PAPER V (v1.0): 4D DEWITT R_xi CROSS-DIMENSIONAL PT-EP & CCMM SUSY SUITE ($MODE)"
echo "================================================================================"

if [[ "$MODE" == "--full" ]]; then
  echo "[1/2] Running full recomputation of Gates P5-00..P5-04, datasets & figure..."
  "$PY" -u src/verify_all_paper5.py --full
  echo "[2/2] Note: --full regenerated data/*.json and data/fig_p5_4d_dewitt_rxi_audit.png; all 5 gates passed."
else
  echo "[1/2] Running 5-gate fast verification (P5-00..P5-04) + live 1D/2D/R_xi/SUSY/NHEG checks..."
  "$PY" -u src/verify_all_paper5.py --verify-fast
  echo "[2/2] Verifying SHA-256 cryptographic manifest..."
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c MANIFEST_SHA256.txt
  else
    sha256sum -c MANIFEST_SHA256.txt
  fi
fi

echo "ALL PAPER V (v1.0) CHECKS PASSED CLEANLY!"
