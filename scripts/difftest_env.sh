#!/usr/bin/env bash
# Create a Python venv for the Pallas differential test (test/difftest):
# jax at the commit pinned in docs/conventions.md, CPU-only jaxlib.
#   scripts/difftest_env.sh [VENV]   (default: ./deps/jax-venv)
# Then configure with -DTUDA_DIFFTEST_PYTHON=<VENV>/bin/python.
set -euo pipefail
VENV=${1:-deps/jax-venv}
HERE=$(cd "$(dirname "$0")/.." && pwd)
python3 -m venv "$VENV"
"$VENV/bin/pip" install -q -r "$HERE/test/difftest/requirements.txt"
"$VENV/bin/python" -I -c "import jax, jaxlib; print('jax', jax.__version__, 'jaxlib', jaxlib.__version__)"
echo "use: -DTUDA_DIFFTEST_PYTHON=$VENV/bin/python"
