"""
Check an answer against the retrieved passages: citations, numbers and
unsupported statements. Plain text rules; no model is involved.
"""

import re
import unicodedata
from itertools import combinations

from src import claim_check
from src.question_analysis import (
    STOPWORDS
)

# Share of a sentence's content words found in the passages. Genuine
# paraphrases score above 0.4 and invented statements close to zero.
CITATION_SUPPORT = 0.6

MINIMUM_SUPPORT = 0.3

# Too few words to judge a sentence by.
MINIMUM_CLAIM_WORDS = 4

# Details a question may ask for that documents often do not contain. Each
# group lists ways of saying the same thing.
ASKABLE_DETAILS = (
    ("cost", ("cost", "price", "expensive", "cheap", "dollar", "rupee",
              "afford")),
    ("inventor", ("inventor", "invented", "founder", "creator", "author")),
    ("release date", ("released", "release", "launched", "invented in",
                      "introduced in"))
)

# Statements about missing evidence need no supporting passage.
LIMITATION_PATTERN = re.compile(
    r"\b(?:not|no|n't|cannot|lacks?|insufficient|unclear)\b.*"
    r"\b(?:document|passage|evidence|context|information|"
    r"provided|mention|specif|detail)",
    re.IGNORECASE
)

# Openings of sentences that comment on facts instead of stating them.
COMMENTARY_PATTERN = re.compile(
    r"(?:this|these|which|it) (?:\w+ )?(?:means?|suggests?|indicates?|"
    r"highlights?|implies|demonstrates?|underscores?)\b|"
    r"(?:in summary|in conclusion|overall|therefore|thus)\b|"
    r"for (?:a )?more (?:detailed )?(?:information|understanding|details?)",
    re.IGNORECASE
)


class EvidenceChecking:
    """Methods of RAGPipeline that compare an answer with its passages."""

    @staticmethod
    def _strip_source_references(text):
        """Remove citations, file names and page numbers."""

        return re.sub(
            r"\[C\d+\]|\S+\.pdf\b|\b(?:on )?pages? \d+",
            "",
            text,
            flags=re.IGNORECASE
        )

    @staticmethod
    def _content_words(text):
        """Return the meaningful words of a text, lightly stemmed."""

        # NFKC turns PDF ligatures such as "\ufb01" into plain letters.
        text = unicodedata.normalize("NFKC", text).lower()
        words = set()

        for word in re.findall(r"[a-z]+", text):
            if len(word) < 2 or word in STOPWORDS:
                continue

            words.add(re.sub(r"(?:ing|ed|es|s|e)$", "", word) or word)

        return words

    @staticmethod
    def _numbers(text):
        """Return the numbers in a text."""

        return {
            number.replace(",", "")
            for number in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)
        }

    @staticmethod
    def _find_uncited_sentences(answer, valid_citation_ids):
        """Find sentences without valid citations at the sentence end."""

        if not isinstance(answer, str) or not answer.strip():
            return []

        valid_citation_ids = set(valid_citation_ids or [])

        uncited_sentences = []

        for line in answer.splitlines():
            line = line.strip()

            if not line:
                continue

            # Ignore Markdown headings.
            if line.startswith("#"):
                continue

            # Ignore standalone list markers.
            if line in ("-", "*"):
                continue

            # Ignore lines containing only formatting.
            if not re.search(r"[A-Za-z0-9]", line):
                continue

            # Attach citations to the preceding sentence.
            line = re.sub(
                r"([.!?])\s+(\[C\d+\])",
                r"\2\1",
                line
            )

            # Split sentences while preserving punctuation.
            sentences = re.split(
                r"(?<=[.!?])\s+",
                line
            )

            for sentence in sentences:
                sentence = sentence.strip()

                if not sentence:
                    continue

                # Citations must appear at the end of the sentence.
                citation_match = re.search(
                    r"(?:\s*\[C\d+\])+(?:[.!?])?$",
                    sentence
                )

                if citation_match:
                    citation_ids = re.findall(
                        r"\[(C\d+)\]",
                        citation_match.group()
                    )

                    has_valid_citation = any(
                        citation_id in valid_citation_ids
                        for citation_id in citation_ids
                    )
                else:
                    has_valid_citation = False

                if not has_valid_citation:
                    uncited_sentences.append(sentence)

        return uncited_sentences

    @staticmethod
    def _normalize_citations(answer):
        """Rewrite variants such as "[C1, C2]" as "[C1][C2]"."""

        answer = re.sub(
            r"\[(?:Citations?\s+)?C\d+(?:(?:\s*[,;&]\s*|\s+and\s+)+"
            r"(?:Citation\s+)?C\d+)+\]",
            lambda match: "".join(
                f"[{citation_id}]"
                for citation_id in re.findall(r"C\d+", match.group())
            ),
            answer
        )

        answer = re.sub(r"\((C\d+)\)", r"[\1]", answer)

        return re.sub(
            r"[\[(]?\bCitation\s+\[?(C\d+)\b\]?[\])]?", r"[\1]", answer
        )

    @staticmethod
    def _remove_contradictions(answer, citations):
        """
        Remove sentences that say the opposite of the passage they cite,
        and say that this was done.
        """

        if not claim_check.available():
            return answer

        passages = {
            citation["citation_id"]: citation["excerpt"]
            for citation in citations
        }
        removed = 0
        lines = []

        for line in answer.splitlines():
            marker = re.match(r"\s*(?:(?:[-*+]|\d+[.)])\s+)?", line).group()

            # Citations written after the full stop belong to the sentence.
            body = re.sub(
                r"([.!?])\s*((?:\[C\d+\]\s*)+)",
                lambda match: f" {match.group(2).strip()}{match.group(1)} ",
                line[len(marker):]
            ).strip()

            sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z*\"(])", body)
            kept = []

            for sentence in sentences:
                cited = [
                    passages[citation_id]
                    for citation_id in re.findall(r"\[(C\d+)\]", sentence)
                    if citation_id in passages
                ]
                claim = re.sub(r"\s*\[C\d+\]|\*\*", "", sentence).strip()

                if (
                    len(claim.split()) >= MINIMUM_CLAIM_WORDS
                    and not LIMITATION_PATTERN.search(claim)
                    and claim_check.contradicts(claim, cited)
                ):
                    removed += 1
                else:
                    kept.append(sentence)

            if len(kept) == len(sentences):
                lines.append(line)
            elif kept:
                lines.append(marker + " ".join(kept))

        if not removed:
            return answer

        remaining = "\n".join(lines).strip()

        if not re.search(r"\[C\d+\]", remaining):
            return (
                "What was written disagreed with the sources, so it was "
                "removed. Please read the passages below."
            )

        subject = (
            "One statement was" if removed == 1
            else f"{removed} statements were"
        )

        return (
            f"{remaining}\n\n_{subject} removed for disagreeing with the "
            "cited source._"
        )

    @staticmethod
    def _missing_details(question, citations):
        """Return requested details that no passage says anything about."""

        def found(text, words):
            return any(
                re.search(rf"\b{word}s?\b", text, re.IGNORECASE)
                for word in words
            )

        evidence = " ".join(citation["excerpt"] for citation in citations)

        return [
            (name, words)
            for name, words in ASKABLE_DETAILS
            if found(question, words) and not found(evidence, words)
        ]

    @staticmethod
    def _remove_claims_about(answer, details):
        """
        Remove statements about details that the passages never mention,
        and say that the documents do not cover them.
        """

        if not details:
            return answer

        words = [word for _, group in details for word in group]
        claim = re.compile(
            rf"\b(?:{'|'.join(words)})s?\b", re.IGNORECASE
        )

        lines = []

        for line in answer.splitlines():
            kept = [
                sentence
                for sentence in re.split(r"(?<=[.!?\]])\s+(?=[A-Z])", line)
                if not claim.search(sentence)
                or LIMITATION_PATTERN.search(sentence)
            ]
            text = " ".join(kept).rstrip()

            if text.strip() or not line.strip():
                lines.append(text)

        names = " or ".join(name for name, _ in details)
        notice = f"The uploaded documents do not mention {names}."
        remaining = "\n".join(lines).strip()

        if not remaining:
            return notice

        if LIMITATION_PATTERN.search(remaining):
            return remaining

        return f"{notice}\n\n{remaining}"

    @classmethod
    def _check_evidence(cls, answer, citations):
        """
        Compare every sentence with the retrieved passages.

        Adds a missing citation, or replaces a wrong one, when a passage
        clearly supports the sentence. Returns the answer, the sentences
        that no passage appears to support and the number of sentences
        that were checked.
        """

        answer = cls._normalize_citations(answer)

        passages = {
            citation["citation_id"]: (
                cls._content_words(citation["excerpt"]),
                cls._numbers(citation["excerpt"])
            )
            for citation in citations
        }

        all_words = set().union(*(p[0] for p in passages.values()))
        all_numbers = set().union(*(p[1] for p in passages.values()))

        unsupported = []
        claims = 0
        lines = []
        in_code = False

        for line in answer.splitlines():
            stripped = line.strip()

            if stripped.startswith("```"):
                in_code = not in_code

            # Headings, tables, code and lead-ins are not claims.
            if (
                in_code
                or not stripped
                or stripped.startswith(("#", "|", "```"))
                or cls._is_lead_in(stripped)
            ):
                lines.append(line)
                continue

            marker = re.match(r"\s*(?:(?:[-*+]|\d+[.)])\s+)?", line).group()

            body = re.sub(
                r"([.!?])\s*((?:\[C\d+\]\s*)+)",
                lambda match: (
                    f" {match.group(2).strip()}{match.group(1)} "
                ),
                line[len(marker):]
            ).strip()

            sentences = []

            for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z*\"(])", body):
                claim = cls._strip_source_references(sentence)
                words = cls._content_words(claim)

                if not words or LIMITATION_PATTERN.search(sentence):
                    sentences.append(sentence)
                    continue

                claims += 1
                numbers = cls._numbers(claim)

                known_share = len(words & all_words) / len(words)

                if not numbers <= all_numbers or (
                    len(words) >= MINIMUM_CLAIM_WORDS
                    and known_share < MINIMUM_SUPPORT
                ) or (
                    COMMENTARY_PATTERN.match(sentence)
                    and "[C" not in sentence
                    and known_share < CITATION_SUPPORT
                ):
                    unsupported.append(sentence)
                    sentences.append(sentence)
                    continue

                sentences.append(
                    cls._repair_citation(sentence, words, numbers, passages)
                )

            lines.append(marker + " ".join(sentences))

        return "\n".join(lines), unsupported, claims

    @staticmethod
    def _repair_citation(sentence, words, numbers, passages):
        """Cite the best supporting passages if the sentence does not."""

        def support(citation_ids):
            """Share of the words found, or 0 if a number is missing."""

            found_words = set()
            found_numbers = set()

            for citation_id in citation_ids:
                found_words |= passages[citation_id][0]
                found_numbers |= passages[citation_id][1]

            if not numbers <= found_numbers:
                return 0

            return len(words & found_words) / len(words)

        cited = [
            citation_id
            for citation_id in re.findall(r"\[(C\d+)\]", sentence)
            if citation_id in passages
        ]

        # Several citations may support a sentence only together.
        if len(cited) > 1 or (cited and support(cited) >= MINIMUM_SUPPORT):
            return sentence

        # A comparison may take its numbers from two passages.
        candidates = [(citation_id,) for citation_id in passages]

        if len(numbers) > 1:
            candidates += combinations(passages, 2)

        # max() keeps the first of equals, so one passage beats a pair.
        best = max(candidates, key=support)

        if len(best) > 1 and max(map(support, candidates[:len(passages)])):
            best = max(candidates[:len(passages)], key=support)

        if support(best) < CITATION_SUPPORT:
            return sentence

        markers = "".join(f"[{citation_id}]" for citation_id in best)

        if cited:
            return sentence.replace(f"[{cited[0]}]", markers)

        text, ending = re.fullmatch(
            r"(.*?)([.!?]?)", sentence, re.DOTALL
        ).groups()

        return f"{text} {markers}{ending}"

    @staticmethod
    def _is_lead_in(line):
        """Recognize lines that only introduce or title what follows."""

        text = line.strip()

        return (
            text.rstrip("*").endswith(":")
            or bool(re.fullmatch(
                r"(?:(?:[-*+]|\d+[.)])\s+)?\*\*[^*]+\*\*:?", text
            ))
        )
