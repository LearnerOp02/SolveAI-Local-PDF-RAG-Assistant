"""
Work out what a question asks: its parts, and whether it depends on
earlier conversation. Plain text rules; no model is involved.
"""

import re

STOPWORDS = frozenset("""
a about after all also an and any are as at be because been before between
but by can could did do does doing during each for from had has have how i
if in into is it its just me my no nor not of on or our out over please
should so some such tell than that the their them then there these they
this those through to too under up us very was we were what when where
whether which while who whom why will with would you your
""".split())

# Words that say what kind of answer is wanted, but not about which topic.
GENERIC_WORDS = frozenset("""
advantage advantages algorithm algorithms another answer apply benefit
benefits best better briefly cause causes compare continue define describe
detail detailed details difference differences different disadvantage
disadvantages drawback drawbacks elaborate example examples explain fast
faster fastest first former further give happen happens important kind
kinds last latter limitation limitations list main mean means method
methods more need needed one ones other others point points previous pros
cons purpose question reason reasons second show simple simpler step steps
summarise summarize summary technique techniques term terms type types use
used uses work works worse worst both again above same
""".split())

QUESTION_WORDS = (
    "what|why|how|when|where|which|who|is|are|can|does|do|"
    "explain|describe|define|compare|list|give|summari[sz]e"
)


class QuestionAnalysis:
    """Methods of RAGPipeline that only read the question."""

    @staticmethod
    def _split_question(question):
        """Split a question into its separately answerable parts."""

        separator = r"\?\s+"

        # "When the disk spins, what happens?" is a single question.
        if not re.match(
            r"(?:when|if|while|after|before|given|suppose|consider|"
            r"since|because|assuming)\b(?!\s+(?:is|are|do|does|can)\b)",
            question,
            re.IGNORECASE
        ):
            separator += (
                rf"|;\s*|,?\s+and\s+(?=(?:{QUESTION_WORDS})\b)"
                rf"|,\s*(?=(?:{QUESTION_WORDS})\b)"
            )

        parts = re.split(separator, question.strip(), flags=re.IGNORECASE)

        return [
            part.strip(" ?.,;")
            for part in parts
            if re.search(r"\w", part)
        ]

    @staticmethod
    def _has_reference(text):
        """Check whether a text points at something outside itself."""

        return bool(re.search(
            r"\b(?:it|its|they|them|their|these|those|he|she|his|her|"
            r"former|latter|"
            # "Which one matters most?", "Is the second one faster?"
            r"(?:which|that|first|second|third|last|other|same|next|"
            r"previous)\s+ones?|which\s+of\s+(?:these|those|them)|"
            r"this(?!\s+(?:document|pdf|file|chapter|book|paper))|"
            # Not the relative pronoun of "an algorithm that sorts".
            r"(?:^|(?:about|of|is|was|does|did|do|with|in|for|to|by|from|"
            r"than|like|explain|describe|why|how)\s+)that)\b",
            text.strip(),
            re.IGNORECASE
        ))

    @classmethod
    def _names_a_topic(cls, text):
        """Check whether a text names a subject of its own."""

        return any(
            word not in STOPWORDS and word not in GENERIC_WORDS
            for word in re.findall(r"[a-z0-9]+", text.lower())
        )

    @classmethod
    def _needs_query_rewriting(cls, question):
        """
        Identify questions that likely depend on previous
        conversation context.
        """

        # Later parts may refer to the first one ("What is X and why is
        # it used?"), so only the first has to stand on its own.
        first_part = (cls._split_question(question) or [question])[0]

        if cls._has_reference(first_part):
            return True

        # Short conversational follow-ups: "And starvation?"
        if len(question.split()) <= 7 and re.match(
            r"(?:and|also|but|what about|how about)\b",
            question.strip(),
            re.IGNORECASE
        ):
            return True

        # "Why?", "Give some examples", "What are the disadvantages?"
        return not cls._names_a_topic(first_part)
