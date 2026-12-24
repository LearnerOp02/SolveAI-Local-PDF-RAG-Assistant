
import ollama

from config import EMBEDDING_MODEL


def _handle_ollama_error(error):
    """Convert common Ollama errors into readable messages."""

    message = str(error)

    if isinstance(error, ollama.ResponseError):
        if error.status_code == 404:
            return (
                f"Embedding model '{EMBEDDING_MODEL}' was not found. "
                f"Download it using: ollama pull {EMBEDDING_MODEL}"
            )

        return f"Ollama returned an error: {message}"

    if isinstance(error, (ConnectionError, OSError)):
        return (
            "Could not connect to Ollama. "
            "Make sure Ollama is running."
        )

    return f"Embedding generation failed: {message}"


def generate_embeddings(texts):
    """
    Generate embeddings for document chunks.
    """

    if not isinstance(texts, list):
        raise TypeError("Input must be a list of strings.")

    if not texts:
        return []

    if not all(
        isinstance(text, str) and text.strip()
        for text in texts
    ):
        raise ValueError(
            "All inputs must be non-empty strings."
        )

    prepared_texts = [
        f"search_document: {text}"
        for text in texts
    ]

    try:
        response = ollama.embed(
            model=EMBEDDING_MODEL,
            input=prepared_texts
        )

        embeddings = response.get("embeddings", [])

        if len(embeddings) != len(texts):
            raise RuntimeError(
                "Ollama returned an unexpected number of embeddings."
            )

        return embeddings

    except Exception as error:
        raise RuntimeError(
            _handle_ollama_error(error)
        ) from error


def generate_query_embedding(query):
    """
    Generate an embedding for a user's search question.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    try:
        response = ollama.embed(
            model=EMBEDDING_MODEL,
            input=f"search_query: {query.strip()}"
        )

        embeddings = response.get("embeddings", [])

        if not embeddings:
            raise RuntimeError(
                "Ollama did not return a query embedding."
            )

        return embeddings[0]

    except Exception as error:
        raise RuntimeError(
            _handle_ollama_error(error)
        ) from error
