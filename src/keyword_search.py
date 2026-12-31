"""
Find passages by the exact words of a question.

Search by meaning misses rows of tables, course codes and names: a table of
credits does not "mean" much. This ranks passages by the words they share
with the question (BM25), and keeps only those that contain most of what
was asked for.
"""

import math
import re
import unicodedata
from collections import Counter

from src.question_analysis import STOPWORDS

# Words that shape a question without saying what to look for.
QUESTION_FILLER = frozenset("""
many much explain describe define tell give list name show please mean
means called about between
""".split())

# Share of the question's words, weighted by rarity, a passage must contain.
MINIMUM_COVERAGE = 0.65

# Extra score when two neighbouring question words are neighbours in the
# passage too: "data structures" rather than "data" and "structure".
PHRASE_BONUS = 0.5

# Usual BM25 settings.
SATURATION = 1.5
LENGTH_WEIGHT = 0.75


def tokenize(text):
    """Return the meaningful words of a text in order, lightly stemmed."""

    text = unicodedata.normalize("NFKC", text).lower()
    words = []

    for word in re.findall(r"[^\W_]+", text):
        if (
            len(word) < 2
            or word in STOPWORDS
            or word in QUESTION_FILLER
        ):
            continue

        # Codes such as 2413cec4t2 keep their exact form.
        if word.isalpha():
            word = re.sub(r"(?:ing|ed|es|s|e)$", "", word) or word

        words.append(word)

    return words


def _is_code(word):
    """Recognize identifiers made of letters and digits."""

    return (
        len(word) >= 5
        and any(c.isdigit() for c in word)
        and any(c.isalpha() for c in word)
    )


def keyword_ranking(question, texts, limit):
    """
    Return the positions of the best matching texts, best first.

    A text qualifies only if it covers most of the question, so that
    questions about something the documents never mention match nothing.
    """

    query = tokenize(question)
    wanted = set(query)

    # One ordinary word says too little. A code is specific on its own.
    if not wanted or (
        len(wanted) == 1 and not any(c.isdigit() for c in next(iter(wanted)))
    ):
        return []

    documents = [tokenize(text) for text in texts]

    if not documents:
        return []

    total = len(documents)
    average = sum(len(words) for words in documents) / total or 1
    frequency = Counter()

    for words in documents:
        frequency.update(wanted.intersection(words))

    # A word found nowhere weighs most, so it lowers every coverage.
    weight = {
        word: math.log(
            1 + (total - frequency[word] + 0.5) / (frequency[word] + 0.5)
        )
        for word in wanted
    }
    phrases = [pair for pair in zip(query, query[1:]) if pair[0] != pair[1]]
    scored = []

    for position, words in enumerate(documents):
        counts = Counter(words)
        present = [word for word in wanted if counts[word]]

        # A matching course or part code is enough by itself.
        if not any(_is_code(word) for word in present) and (
            sum(weight[word] for word in present)
            < MINIMUM_COVERAGE * sum(weight.values())
        ):
            continue

        length = 1 - LENGTH_WEIGHT + LENGTH_WEIGHT * len(words) / average
        score = sum(
            weight[word] * counts[word] * (SATURATION + 1)
            / (counts[word] + SATURATION * length)
            for word in present
        )

        neighbours = set(zip(words, words[1:]))
        score += sum(
            PHRASE_BONUS * (weight[first] + weight[second])
            for first, second in phrases
            if (first, second) in neighbours
        )

        coverage = (
            sum(weight[word] for word in present) / sum(weight.values())
        )

        # A passage with all the words should beat one that only repeats
        # some of them many times.
        scored.append((-score * coverage ** 2, position))

    return [position for _, position in sorted(scored)[:limit]]
