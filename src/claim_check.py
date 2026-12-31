"""
Catch statements that say the opposite of their source.

Comparing words cannot tell "causes starvation" from "does not cause
starvation". A small natural language inference model can. It is optional:
download it once with

    python -m src.claim_check

Without it, answers are checked by words and numbers only.
"""

import hashlib
import re
import urllib.request

from config import PROJECT_ROOT

MODEL_DIR = PROJECT_ROOT / "models" / "nli"

# cross-encoder/nli-MiniLM2-L6-H768 (Apache 2.0), pinned to one revision.
SOURCE = (
    "https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/resolve/"
    "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d/"
)

# Local name: (remote path, SHA-256).
FILES = {
    "model.onnx": (
        "onnx/model_qint8_arm64.onnx",
        "449024a8711a3e655cad410cb2192158f9897fc2a32b65dbb817922351150db7"
    ),
    "tokenizer.json": (
        "tokenizer.json",
        "82139106e603ee4e1d5bc99d056ccbed5a92bc24848b1b5a7137c26e00d0dbf6"
    )
}

# Chosen on 82 statements from real answers, where it flagged none, while
# catching about half of the same statements with their meaning reversed.
CONTRADICTION = 0.95
ENTAILMENT = 0.5

# A statement is compared with the few stretches of a passage closest to it.
SENTENCES_PER_PIECE = 2
PIECES = 3

_model = None


def available():
    """Check whether the model has been downloaded."""

    return all((MODEL_DIR / name).is_file() for name in FILES)


def download():
    """Fetch the model files and verify that they are the expected ones."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for name, (remote, expected) in FILES.items():
        print(f"Downloading {name}...")

        with urllib.request.urlopen(SOURCE + remote, timeout=300) as reply:
            content = reply.read()

        if hashlib.sha256(content).hexdigest() != expected:
            raise RuntimeError(f"{name} does not match its checksum.")

        (MODEL_DIR / name).write_bytes(content)

    print(f"Saved in {MODEL_DIR}")


def _load():
    """Load the model once, or return None if it cannot be used."""

    global _model

    if _model is None and available():
        try:
            import onnxruntime
            from tokenizers import Tokenizer, Truncation

            tokenizer = Tokenizer.from_file(
                str(MODEL_DIR / "tokenizer.json")
            ).compile()
            session = onnxruntime.InferenceSession(
                str(MODEL_DIR / "model.onnx"),
                providers=["CPUExecutionProvider"]
            )
            _model = (tokenizer, session, Truncation(max_length=512))

        except Exception as error:
            print(f"Claim checking is off: {error}")

    return _model


def _judge(premise, claim):
    """Return how strongly the premise contradicts and supports a claim."""

    import numpy

    tokenizer, session, truncation = _load()
    encoded = tokenizer.encode([premise, claim], truncation=truncation)
    inputs = {
        "input_ids": encoded.ids,
        "attention_mask": encoded.attention_mask
    }
    scores = session.run(None, {
        name: numpy.array([values], dtype=numpy.int64)
        for name, values in inputs.items()
    })[0][0]

    probabilities = numpy.exp(scores - scores.max())
    probabilities /= probabilities.sum()

    # The model's classes are contradiction, entailment and neutral.
    return float(probabilities[0]), float(probabilities[1])


def _words(text):
    return set(re.findall(r"[a-z]{3,}", text.lower()))


def _closest_pieces(claim, passage):
    """Return the stretches of a passage that share most with a claim."""

    sentences = [
        part
        for part in re.split(
            r"(?<=[.!?])\s+|\s*[\uf0a7\uf0d8•]\s*|(?<=[a-z])-\s", passage
        )
        if len(part.split()) > 2
    ] or [passage]

    pieces = [
        " ".join(sentences[start:start + SENTENCES_PER_PIECE])
        for start in range(len(sentences))
    ]
    wanted = _words(claim)

    return sorted(
        pieces,
        key=lambda piece: -len(wanted & _words(piece))
        / (len(_words(piece)) ** 0.3 + 1)
    )[:PIECES]


def contradicts(claim, passages):
    """
    Check whether the passages say the opposite of a claim.

    One supporting stretch outweighs a contradicting one, because a
    passage often discusses more than one thing.
    """

    if not passages or _load() is None:
        return False

    judgements = [
        _judge(piece, claim)
        for passage in passages
        for piece in _closest_pieces(claim, passage)
    ]

    return (
        max(contradiction for contradiction, _ in judgements)
        >= CONTRADICTION
        and max(support for _, support in judgements) < ENTAILMENT
    )


if __name__ == "__main__":
    download()
