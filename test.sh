#!/bin/sh
# Lint and run the unit tests. Ollama is not needed.
cd "$(dirname "$0")" || exit 1

PYTHON=.venv/bin/python
[ -x "$PYTHON" ] || { echo "Run ./setup.sh first."; exit 1; }

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME

"$PYTHON" -m pyflakes app.py config.py src tests scripts || exit 1
"$PYTHON" -m coverage run -m unittest tests.test_pipeline "$@" || exit 1
"$PYTHON" -m coverage report --include="app.py,config.py,src/*"
