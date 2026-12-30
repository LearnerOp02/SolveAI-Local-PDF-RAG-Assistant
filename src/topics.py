"""
Work out what a passage is about from the text already stored for it.

Nothing here needs the original PDF or a new index: headings are read from
the passage text when a question is answered.
"""

import re

# Labels that head a part of a page but do not name its subject.
GENERIC_HEADINGS = frozenset("""
advantages disadvantages example examples solution problem problems note
notes figure table summary introduction index contents questions answer
""".split())

# Ordinary words that also name an algorithm. They only count as a name
# when written in capitals.
AMBIGUOUS_TERMS = frozenset({"look", "scan", "boot", "swap"})

MINOR_WORDS = frozenset("a an and at by for from in of on or the to vs".split())

COMPARISON_PATTERN = re.compile(
    r"\b(?:compare|comparison|differ|difference|different|versus|vs|than|"
    r"other|others)\b",
    re.IGNORECASE
)


def find_heading(text):
    """
    Return the title of a passage, or None.

    Slide PDFs often place the title after the body text, so both the
    first and the last lines are searched.
    """

    lines = [line.strip() for line in text.splitlines() if line.strip()]

    for line in lines[:3] + lines[-4:][::-1]:
        heading = line.rstrip(" :-–—")

        if _is_heading(heading):
            return heading

    return None


def _is_heading(line):
    """Check whether a line reads like a title rather than prose."""

    words = re.findall(r"[A-Za-z][\w-]*", line)

    if (
        not words
        or len(words) > 8
        or len(line) > 70
        or not line[0].isupper()
        or line[-1] in ".,;?!="
        # Rows of figures, and lines cut off in mid-phrase.
        or len(re.findall(r"\b\d+\b", line)) > 2
        or line.split()[-1].lower() in MINOR_WORDS
        or re.search(r"\b(?:lecture|unit|page)\b", line, re.IGNORECASE)
    ):
        return False

    major = [word for word in words if word.lower() not in MINOR_WORDS]

    if not major or all(
        word.lower() in GENERIC_HEADINGS for word in major
    ):
        return False

    capitalized = sum(word[0].isupper() for word in major)

    return capitalized / len(major) >= 0.6


def named_topics(heading):
    """Return the acronyms a heading names, such as SSTF or C-SCAN."""

    # A heading written entirely in capitals says nothing about which of
    # its words are names.
    if not heading or (heading.isupper() and len(heading.split()) > 1):
        return set()

    return set(re.findall(r"(?<![\w-])(?:[A-Z]-)?[A-Z]{3,}(?![\w-])", heading))


def _mentions(text, term):
    """Check whether a question names a topic."""

    flags = 0 if term.lower() in AMBIGUOUS_TERMS else re.IGNORECASE

    return bool(re.search(
        rf"(?<![\w-]){re.escape(term)}(?![\w-])", text, flags
    ))


def drop_other_topics(question, passages):
    """
    Remove passages titled for a different topic than the one asked about.

    A passage headed "SCAN" describes SCAN, however similar its wording is
    to a question about SSTF. Comparisons keep every passage, and nothing
    is removed unless a passage is headed by the topic asked about.
    """

    if COMPARISON_PATTERN.search(question):
        return passages

    topics = [
        named_topics(find_heading(passage["text"])) for passage in passages
    ]

    asked = {
        term
        for names in topics
        for term in names
        if _mentions(question, term)
    }

    if not asked:
        return passages

    return [
        passage
        for passage, names in zip(passages, topics)
        if not names or names & asked
    ]
