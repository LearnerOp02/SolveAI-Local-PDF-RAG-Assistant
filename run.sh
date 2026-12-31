#!/bin/sh
# Start SolveAI with its own Python environment. No activation needed.
cd "$(dirname "$0")" || exit 1

PYTHON=.venv/bin/python

if [ ! -x "$PYTHON" ]; then
    echo "SolveAI is not set up yet. Run: ./setup.sh"
    exit 1
fi

# Ignore packages installed outside the environment.
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME

"$PYTHON" scripts/check_setup.py || exit 1
exec "$PYTHON" app.py "$@"
