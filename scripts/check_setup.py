"""
Checks run by run.sh before SolveAI starts.

Missing or different packages stop the start. Problems with Ollama are only
reported, because the pages for managing documents work without it.
"""

import socket
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 7860


def pinned_packages(requirements):
    """Return the name==version pairs of a requirements file."""

    pins = []

    for line in requirements.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()

        if "==" in line:
            name, version = line.split("==", 1)
            pins.append((name.strip(), version.strip()))

    return pins


def package_problems(pins):
    """Describe every package that is missing or at another version."""

    problems = []

    for name, wanted in pins:
        try:
            found = metadata.version(name)
        except metadata.PackageNotFoundError:
            problems.append(f"{name} is not installed (needs {wanted})")
            continue

        if found != wanted:
            problems.append(f"{name} is {found}, needs {wanted}")

    return problems


def port_in_use(port=PORT):
    """Check whether something already listens where SolveAI would."""

    with socket.socket() as connection:
        connection.settimeout(1)
        return connection.connect_ex(("127.0.0.1", port)) == 0


def missing_models(installed, needed):
    """Return the needed models that Ollama does not have."""

    names = set(installed)
    names.update(name.removesuffix(":latest") for name in installed)

    return [model for model in needed if model not in names]


def ollama_warnings():
    """Describe what would stop questions from being answered."""

    import ollama

    from config import EMBEDDING_MODEL, OLLAMA_MODEL

    try:
        installed = [item.model for item in ollama.list().models]
    except Exception:
        return ["Ollama is not running. Open the Ollama app to ask questions."]

    return [
        f"Model '{model}' is missing. Run: ollama pull {model}"
        for model in missing_models(
            installed, [OLLAMA_MODEL, EMBEDDING_MODEL]
        )
    ]


def main():
    problems = package_problems(pinned_packages(ROOT / "requirements.txt"))

    if problems:
        print("The environment does not match requirements.txt:")
        print("\n".join(f"  - {problem}" for problem in problems))
        print("Run ./setup.sh to fix it.")
        return 1

    if port_in_use():
        print(
            f"Port {PORT} is busy. SolveAI may already be running: "
            f"open http://127.0.0.1:{PORT} or stop the other copy."
        )
        return 1

    sys.path.insert(0, str(ROOT))

    try:
        warnings = ollama_warnings()
    except ValueError as error:
        print(f"Problem in .env: {error}")
        return 1

    for warning in warnings:
        print(f"Warning: {warning}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
