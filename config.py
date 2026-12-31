
import os
import re
from pathlib import Path
from dotenv import load_dotenv


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_FILE)


# ============================================================
# CONFIGURATION HELPERS
# ============================================================

def get_string(name, default):
    """Read and validate a non-empty string setting."""

    value = os.getenv(name, default).strip()

    if not value:
        raise ValueError(
            f"Invalid configuration: {name} cannot be empty."
        )

    return value


def get_integer(name, default):
    """Read and validate an integer setting."""

    value = os.getenv(name, str(default)).strip()

    try:
        return int(value)
    except ValueError:
        raise ValueError(
            f"Invalid configuration: {name} must be an integer."
        )


def get_float(name, default):
    """Read and validate a floating-point setting."""

    value = os.getenv(name, str(default)).strip()

    try:
        return float(value)
    except ValueError:
        raise ValueError(
            f"Invalid configuration: {name} must be a number."
        )


# ============================================================
# AI MODEL SETTINGS
# ============================================================

OLLAMA_MODEL = get_string(
    "OLLAMA_MODEL",
    "qwen2.5:3b"
)

EMBEDDING_MODEL = get_string(
    "EMBEDDING_MODEL",
    "nomic-embed-text"
)

# Tokens available for the prompt and the answer together. Ollama silently
# cuts off prompts that do not fit.
CONTEXT_WINDOW = get_integer(
    "CONTEXT_WINDOW",
    8192
)

# Upper limit that stops runaway answers.
MAX_ANSWER_TOKENS = get_integer(
    "MAX_ANSWER_TOKENS",
    1024
)

# Seconds to wait for the model before giving up with a message.
OLLAMA_TIMEOUT = get_integer(
    "OLLAMA_TIMEOUT",
    120
)

# How long Ollama keeps the model in memory after a question.
KEEP_ALIVE = get_string(
    "KEEP_ALIVE",
    "30m"
)


# ============================================================
# DATABASE SETTINGS
# ============================================================

CHROMA_PATH_VALUE = get_string(
    "CHROMA_PATH",
    "database/chroma_db"
)

CHROMA_PATH = Path(CHROMA_PATH_VALUE)

# Resolve relative paths from the project directory.
if not CHROMA_PATH.is_absolute():
    CHROMA_PATH = PROJECT_ROOT / CHROMA_PATH

CHROMA_PATH = str(CHROMA_PATH.resolve())

COLLECTION_NAME = get_string(
    "COLLECTION_NAME",
    "solveai_documents"
)


# ============================================================
# TEXT PROCESSING SETTINGS
# ============================================================

CHUNK_SIZE = get_integer(
    "CHUNK_SIZE",
    800
)

CHUNK_OVERLAP = get_integer(
    "CHUNK_OVERLAP",
    120
)

TOP_K = get_integer(
    "TOP_K",
    4
)

SIMILARITY_THRESHOLD = get_float(
    "SIMILARITY_THRESHOLD",
    0.60
)


# A question with more parts than this is still answered, but only this
# many are searched separately, so that the passages fit the prompt.
MAX_SEARCHED_TOPICS = 8

# The text before and after this many of the best passages is included, so
# that tables and lists split between two passages stay together. More of
# them makes answers longer and slower without fixing more questions.
NEIGHBOUR_PASSAGES = 1


# ============================================================
# INPUT LIMITS
# ============================================================

# Characters. A longer question would crowd out the evidence.
MAX_QUESTION_LENGTH = get_integer(
    "MAX_QUESTION_LENGTH",
    2000
)

MAX_PDF_SIZE_MB = get_integer(
    "MAX_PDF_SIZE_MB",
    100
)

MAX_PDF_PAGES = get_integer(
    "MAX_PDF_PAGES",
    2000
)


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

for limit_name, limit_value in (
    ("MAX_QUESTION_LENGTH", MAX_QUESTION_LENGTH),
    ("MAX_PDF_SIZE_MB", MAX_PDF_SIZE_MB),
    ("MAX_PDF_PAGES", MAX_PDF_PAGES)
):
    if limit_value <= 0:
        raise ValueError(
            f"{limit_name} must be greater than zero."
        )

# Ollama reads durations such as "30m", "1h30m" or "-1m" (forever).
if not re.fullmatch(
    r"0|-?(?:\d+(?:\.\d+)?(?:ms|s|m|h))+",
    KEEP_ALIVE
):
    raise ValueError(
        "KEEP_ALIVE must be a duration such as 30m, 1h or 0."
    )

if CHUNK_SIZE <= 0:
    raise ValueError(
        "CHUNK_SIZE must be greater than zero."
    )

if CHUNK_OVERLAP < 0:
    raise ValueError(
        "CHUNK_OVERLAP cannot be negative."
    )

if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError(
        "CHUNK_OVERLAP must be smaller than CHUNK_SIZE."
    )

if TOP_K <= 0:
    raise ValueError(
        "TOP_K must be greater than zero."
    )

if OLLAMA_TIMEOUT <= 0:
    raise ValueError(
        "OLLAMA_TIMEOUT must be greater than zero."
    )

if not 0 < MAX_ANSWER_TOKENS < CONTEXT_WINDOW:
    raise ValueError(
        "MAX_ANSWER_TOKENS must be greater than zero "
        "and smaller than CONTEXT_WINDOW."
    )

# Ollama silently cuts prompts that do not fit. Estimate three characters
# per token, 1500 tokens of instructions and the most passages a question
# with several parts can bring, plus the text around the best ones.
if (
    (CHUNK_SIZE * (
        max(TOP_K + 2, MAX_SEARCHED_TOPICS) + 2 * NEIGHBOUR_PASSAGES
    ) + MAX_QUESTION_LENGTH) / 3
    + 1500
    + MAX_ANSWER_TOKENS
    > CONTEXT_WINDOW
):
    raise ValueError(
        "TOP_K, CHUNK_SIZE, MAX_QUESTION_LENGTH and MAX_ANSWER_TOKENS "
        "do not fit into CONTEXT_WINDOW. Lower them or raise "
        "CONTEXT_WINDOW."
    )

if not 0.0 <= SIMILARITY_THRESHOLD <= 1.0:
    raise ValueError(
        "SIMILARITY_THRESHOLD must be between 0.0 and 1.0."
    )
