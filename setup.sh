#!/bin/sh
# First-time setup, safe to run again after requirements change.
#   ./setup.sh                  install SolveAI
#   ./setup.sh --claim-check    also download the optional 84 MB checking model
cd "$(dirname "$0")" || exit 1

fail() {
    echo "Setup stopped: $1" >&2
    exit 1
}

case "$1" in
    ""|--claim-check) ;;
    *) fail "unknown option '$1'. Use --claim-check or nothing." ;;
esac

if [ ! -d .venv ]; then
    PYTHON=""
    for candidate in python3.12 /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12; do
        if command -v "$candidate" >/dev/null 2>&1; then
            PYTHON=$candidate
            break
        fi
    done
    [ -n "$PYTHON" ] || fail "Python 3.12 not found. Install it with: brew install python@3.12"

    echo "Creating .venv with $PYTHON"
    "$PYTHON" -m venv .venv || fail "could not create .venv"
fi

VERSION=$(.venv/bin/python -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)
[ "$VERSION" = "3.12" ] || fail ".venv uses Python '$VERSION', not 3.12. Delete the .venv folder and run ./setup.sh again."

echo "Installing packages"
.venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt -c constraints.txt \
    || fail "packages could not be installed (see the messages above)"

if [ ! -f .env ]; then
    cp .env.example .env && echo "Created .env from .env.example"
fi

if [ "$1" = "--claim-check" ]; then
    .venv/bin/python -m src.claim_check || fail "the checking model could not be downloaded"
fi

if ! command -v ollama >/dev/null 2>&1; then
    echo "Ollama is not installed. Get it from https://ollama.com/"
else
    echo "If the models are missing, run:"
    echo "  ollama pull qwen2.5:3b"
    echo "  ollama pull nomic-embed-text"
fi

echo "Done. Start SolveAI with: ./run.sh"
