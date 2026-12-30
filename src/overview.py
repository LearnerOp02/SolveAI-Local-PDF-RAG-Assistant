"""
Whole-document questions, such as "Summarize the key points".

Similarity search returns a few passages that resemble the question, which
says nothing about a document as a whole. These questions use passages
taken evenly from start to end instead.
"""

import re

from src.topics import find_heading

# Characters of each sampled passage that are given to the model.
EXCERPT_LENGTH = 500

# Shorter passages are title slides and dividers.
MINIMUM_WORDS = 25

OVERVIEW_PATTERN = re.compile(
    r"\b(?:summari[sz]e|summary|overview|tl;?dr|"
    r"(?:key|main|important|major|core|central)\s+"
    r"(?:points?|takeaways?|ideas?|concepts?|topics?|themes?|techniques?))\b",
    re.IGNORECASE
)

# Words that do not narrow a whole-document question to one subject.
OVERVIEW_WORDS = frozenset("""
a all an and are be brief briefly can chapter concept concepts content
contents core central could covered detail discussed document documents
easy explain file files give idea ideas important in is it key language
lecture main major me most notes of overview pdf pdfs plain please point
points provide quick short simple slides summarise summarize summary
takeaway takeaways technique techniques terms the theme themes this tldr
tl dr topic topics uploaded what whole words you
""".split())


def is_overview_question(question):
    """Check whether a question is about the documents as a whole."""

    if not OVERVIEW_PATTERN.search(question):
        return False

    return all(
        word in OVERVIEW_WORDS
        for word in re.findall(r"[a-z]+", question.lower())
    )


# Exercises ask about a document instead of saying what it teaches.
EXERCISE_PATTERN = re.compile(
    r"\b(?:previous year|practice|exercises?|examinations?|quiz|"
    r"\d+\s*marks?)\b|\[\d+M,",
    re.IGNORECASE
)


def _is_prose(text):
    """Skip title slides, diagrams, pages of numbers and exercises."""

    if EXERCISE_PATTERN.search(text):
        return False

    words = text.split()

    if len(words) < MINIMUM_WORDS:
        return False

    return sum(word[:1].isalpha() for word in words) / len(words) >= 0.7


def _spread(passages, count):
    """Pick passages evenly from the start of a document to its end."""

    count = min(count, len(passages))

    selected = []

    for number in range(count):
        segment = passages[
            number * len(passages) // count:
            (number + 1) * len(passages) // count
        ]

        # The most informative one: titled if possible, then longest.
        selected.append(max(
            segment,
            key=lambda item: (
                find_heading(item["text"]) is not None,
                len(item["text"])
            )
        ))

    return selected


def sample_passages(chunks, limit):
    """
    Choose up to ``limit`` passages that cover every document.

    ``chunks`` are dictionaries with text and metadata. Returns passages in
    the same form as retrieval does.
    """

    documents = {}

    for text, metadata in chunks:
        key = metadata.get("document_id") or metadata.get("source")
        documents.setdefault(key, []).append((text, metadata))

    if not documents:
        return []

    per_document = max(1, limit // len(documents))
    selected = []

    for items in documents.values():
        items.sort(key=lambda item: (
            item[1].get("page") or 0,
            item[1].get("chunk_index") or 0
        ))

        passages = []

        for text, metadata in items:
            passages.append({
                "text": text,
                "sources": [{
                    "source": metadata["source"],
                    "document_id": metadata.get("document_id"),
                    "page": metadata.get("page")
                }],
                "similarity": None
            })

        prose = [item for item in passages if _is_prose(item["text"])]

        for item in _spread(prose or passages, per_document):
            item["text"] = item["text"][:EXCERPT_LENGTH]
            selected.append(item)

    return selected[:limit]
