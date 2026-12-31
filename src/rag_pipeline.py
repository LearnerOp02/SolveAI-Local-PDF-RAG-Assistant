import hashlib
import re
from itertools import zip_longest
from pathlib import Path

import httpx
import ollama

from config import (
    CHUNK_OVERLAP,
    CONTEXT_WINDOW,
    KEEP_ALIVE,
    MAX_ANSWER_TOKENS,
    MAX_QUESTION_LENGTH,
    MAX_SEARCHED_TOPICS,
    NEIGHBOUR_PASSAGES,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT,
    SIMILARITY_THRESHOLD,
    TOP_K
)
from src import claim_check, model
from src.document_loader import load_pdf
from src.keyword_search import keyword_ranking
from src.text_splitter import split_text
from src.overview import (
    EXCERPT_LENGTH,
    is_overview_question,
    sample_passages
)
from src.topics import drop_other_topics
from src.embeddings import (
    generate_embeddings,
    generate_query_embedding
)
from src.vector_store import VectorStore
from src.evidence import EvidenceChecking, LIMITATION_PATTERN
from src.prompts import (
    ANSWER_SYSTEM_PROMPT,
    OVERVIEW_SECTION_PROMPT,
    ANSWER_REQUIREMENTS
)
from src.question_analysis import QuestionAnalysis


# --------------------------------------------------
# Retrieval and verification tuning
# --------------------------------------------------

# Drop passages this much less similar than the best match.
SIMILARITY_MARGIN = 0.15

# Extra passages allowed when a question covers several topics.
MULTI_PART_EXTRA_CHUNKS = 2

# Most passages sampled for a question about the documents as a whole.
OVERVIEW_PASSAGES = 14

# Passages added because they contain the words of the question, which
# search by meaning can miss, as with rows of a table.
KEYWORD_PASSAGES = 3

# An overview has one bullet for each pair of sampled passages, so that no
# part of a document is squeezed into a sentence about something else.
SECTION_PASSAGES = 2
SECTION_TOKENS = 90

# --------------------------------------------------
# Prompts
# --------------------------------------------------
# The system prompt never changes, so Ollama can reuse its processed form
# between questions. Keep anything question-specific out of it.

class RAGPipeline(QuestionAnalysis, EvidenceChecking):
    """
    Connects PDF loading, text splitting, embedding generation,
    vector retrieval and grounded answer generation.
    """

    def __init__(self):
        try:
            self.vector_store = VectorStore()
        except Exception as error:
            raise RuntimeError(
                f"Could not initialize the vector database: {error}"
            ) from error

    # --------------------------------------------------
    # Common error handling
    # --------------------------------------------------

    @staticmethod
    def _ollama_error_message(error):
        """Return a readable message for Ollama errors."""

        if isinstance(error, ollama.ResponseError):
            if error.status_code == 404:
                return (
                    f"Ollama model '{OLLAMA_MODEL}' was not found. "
                    f"Run: ollama pull {OLLAMA_MODEL}"
                )

            return f"Ollama error: {error}"

        if isinstance(error, httpx.TimeoutException):
            return (
                "The model did not respond within "
                f"{OLLAMA_TIMEOUT} seconds."
            )

        if isinstance(error, (ConnectionError, OSError)):
            return (
                "Could not connect to Ollama. "
                "Make sure Ollama is installed and running."
            )

        return f"Ollama request failed: {error}"

    @staticmethod
    def _chat(messages, temperature, max_tokens, on_text=None):
        """
        Send one bounded request to the language model.

        With on_text, the reply is streamed and on_text receives all the
        text written so far each time more arrives.
        """

        # A changed num_ctx makes Ollama reload the model, so every call
        # uses the same options for it.
        request = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "options": {
                "temperature": temperature,
                "num_ctx": CONTEXT_WINDOW,
                "num_predict": max_tokens
            },
            "keep_alive": KEEP_ALIVE
        }

        if on_text is None:
            return model.chat(**request)

        text = ""

        for chunk in model.chat(stream=True, **request):
            piece = chunk["message"]["content"]

            if piece:
                text += piece
                on_text(text)

        return {"message": {"content": text}}

    # --------------------------------------------------
    # Startup
    # --------------------------------------------------

    def warm_up(self):
        """
        Load both models, so the first question does not wait for them.

        The instructions are sent too, so Ollama has already processed
        them. Failures are ignored: the first question reports them.
        """

        try:
            generate_query_embedding("warm up")
            self._chat(
                [
                    {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                    {"role": "user", "content": "Ready?"}
                ],
                temperature=0,
                max_tokens=1
            )
            claim_check.contradicts("The model loads.", ["It is ready."])

        except Exception as error:
            print(f"Models were not preloaded: {error}")

    # --------------------------------------------------
    # Document identification
    # --------------------------------------------------

    def calculate_document_id(self, file_path):
        """Generate a SHA-256 ID using PDF file contents."""

        try:
            sha256 = hashlib.sha256()

            with open(file_path, "rb") as pdf_file:
                for block in iter(
                    lambda: pdf_file.read(65536),
                    b""
                ):
                    sha256.update(block)

            return sha256.hexdigest()

        except OSError as error:
            raise RuntimeError(
                f"Could not read PDF file for identification: {error}"
            ) from error

    # --------------------------------------------------
    # PDF ingestion
    # --------------------------------------------------

    def ingest_pdf(self, file_path):
        """Process a PDF and store its chunks in ChromaDB."""

        if not file_path:
            raise ValueError("No PDF file was provided.")

        pdf_path = Path(file_path)

        if not pdf_path.exists():
            raise FileNotFoundError(
                f"PDF not found: {file_path}"
            )

        if not pdf_path.is_file():
            raise ValueError("The provided path is not a file.")

        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError("Only PDF files are supported.")

        try:
            document_id = self.calculate_document_id(pdf_path)

            if self.vector_store.document_exists(document_id):
                return {
                    "source": pdf_path.name,
                    "document_id": document_id,
                    "pages_processed": 0,
                    "chunks_created": 0,
                    "status": "duplicate"
                }

            pages = load_pdf(pdf_path)

            if not pages:
                raise ValueError(
                    "No extractable text was found in this PDF."
                )

            all_chunks = []
            all_metadatas = []
            all_ids = []

            for page in pages:
                chunks = split_text(page["text"])

                for chunk_index, chunk in enumerate(chunks):
                    all_chunks.append(chunk)

                    all_metadatas.append({
                        "source": page["source"],
                        "document_id": document_id,
                        "page": page["page"],
                        "chunk_index": chunk_index
                    })

                    unique_text = (
                        f"{document_id}:"
                        f"{page['page']}:"
                        f"{chunk_index}"
                    )

                    chunk_id = hashlib.sha256(
                        unique_text.encode("utf-8")
                    ).hexdigest()

                    all_ids.append(chunk_id)

            if not all_chunks:
                raise ValueError(
                    "No text chunks were generated from this PDF."
                )

            embeddings = generate_embeddings(all_chunks)

            if len(embeddings) != len(all_chunks):
                raise RuntimeError(
                    "Embedding count does not match the number of chunks."
                )

            self.vector_store.add_documents(
                chunks=all_chunks,
                embeddings=embeddings,
                metadatas=all_metadatas,
                ids=all_ids
            )

            return {
                "source": pages[0]["source"],
                "document_id": document_id,
                "pages_processed": len(pages),
                "chunks_created": len(all_chunks),
                "status": "success"
            }

        except (ValueError, FileNotFoundError):
            raise

        except Exception as error:
            raise RuntimeError(
                f"Failed to process '{pdf_path.name}': {error}"
            ) from error

    # --------------------------------------------------
    # Follow-up query rewriting
    # --------------------------------------------------

    @staticmethod
    def _prepare_chat_history(chat_history, max_messages=6):
        """
        Validate and normalize conversation history.

        Retain the latest six valid messages and limit each
        message to 1000 characters. The reference list shown under
        answers is removed, as are citation IDs: they belong to the
        passages of an earlier question.
        """

        if not isinstance(chat_history, list):
            return []

        valid_history = []

        for message in chat_history:
            if not (
                isinstance(message, dict)
                and message.get("role") in ("user", "assistant")
                and isinstance(message.get("content"), str)
            ):
                continue

            content = message["content"]

            if message["role"] == "assistant":
                content = re.split(
                    r"\n+---\n+(?:## |\*\*)Supporting References",
                    content
                )[0]
                content = re.sub(r"\s*\[C\d+\]", "", content)

            content = content.strip()[:1000]

            if content:
                valid_history.append({
                    "role": message["role"],
                    "content": content
                })

        if max_messages is None:
            return valid_history

        return valid_history[-max_messages:]

    def rewrite_query(self, question, chat_history):
        """
        Rewrite contextual follow-up questions into standalone
        search queries while avoiding unnecessary LLM calls.
        """

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        question = question.strip()
        chat_history = self._prepare_chat_history(
            chat_history,
            max_messages=30
        )

        if not chat_history:
            return question

        if not self._needs_query_rewriting(question):
            return question

        # Keep older user questions as lightweight context.
        older_context = [
            message["content"]
            for message in chat_history[:-6]
            if message["role"] == "user"
        ][-4:]

        # Keep the latest six messages as detailed context.
        recent_history = chat_history[-6:]

        conversation = [
            f"{message['role']}: {message['content']}"
            for message in recent_history
        ]

        conversation_text = "\n".join(conversation)

        older_context_text = "\n".join(
            f"- {older_question}"
            for older_question in older_context
        )

        prompt = f"""
Rewrite the latest user question as one standalone question for searching
PDF documents. Do not answer it.

- Replace references and fill in omitted subjects using the conversation.
- Use the most recent relevant topic. Prefer explicit references in the latest messages.
- Preserve technical names, entities, conditions, and constraints.
- Ignore older topics that are unrelated. Do not combine unrelated topics.
- Never merge separate topics unless the user connects them.
- Do not add details that nobody mentioned.
- If the meaning cannot be resolved, return the question unchanged.
- Return only the question.

Example: after a discussion of paging, "What are the drawbacks?" becomes
"What are the drawbacks of paging?"

Earlier user questions (background context only):
{older_context_text}

Recent conversation history:
{conversation_text}

Latest user question:
{question}

Standalone search question:
"""

        try:
            response = self._chat(
                [{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=120
            )

            rewritten_query = (
                response.get("message", {}).get("content", "")
            )

            if not isinstance(rewritten_query, str):
                return question

            rewritten_query = rewritten_query.strip().strip('"').strip("'")

            # Reject empty or excessively long model responses.
            if (
                not rewritten_query
                or len(rewritten_query) > 2000
                or "\n" in rewritten_query
            ):
                return question

            return rewritten_query

        except Exception as error:
            print(
                "Warning: Query rewriting failed. "
                "Using the original question. "
                f"{self._ollama_error_message(error)}"
            )

            return question

    # --------------------------------------------------
    # Document retrieval
    # --------------------------------------------------

    def retrieve(self, question, top_k=TOP_K, document_id=None):
        """
        Retrieve relevant chunks, apply similarity filtering
        and remove duplicate text while preserving sources.
        """

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError(
                "top_k must be a positive integer."
            )

        # One embedding cannot represent several unrelated topics, so
        # each part that stands on its own is also searched separately.
        topics = [
            part
            for part in self._split_question(question)
            if self._names_a_topic(part) and not self._has_reference(part)
        ][:MAX_SEARCHED_TOPICS]

        queries = [question]
        limit = top_k

        if len(topics) > 1:
            queries = topics + [question]
            limit = max(top_k + MULTI_PART_EXTRA_CHUNKS, len(topics))

        # Restrict every search to one document when one is chosen.
        scope = {"document_id": document_id} if document_id else {}

        try:
            rankings = [
                self._search_passages(query, top_k * 3, **scope)
                for query in queries
            ]

        except Exception as error:
            raise RuntimeError(
                f"Document retrieval failed: {error}"
            ) from error

        # Take the best passage of every query, then the second best...
        merged = [
            item
            for rank in zip_longest(*rankings)
            for item in rank
            if item is not None
        ]

        try:
            chunks = list(self.vector_store.all_chunks(**scope))
            exact = self._search_words(queries, chunks)

        except Exception as error:
            raise RuntimeError(
                f"Document retrieval failed: {error}"
            ) from error

        unique_chunks = {}

        for item in exact + merged:
            normalized_text = " ".join(item["text"].split())

            new_source = {
                "source": item["source"],
                "document_id": item["document_id"],
                "page": item["page"]
            }

            if normalized_text not in unique_chunks:
                item["sources"] = [new_source]
                unique_chunks[normalized_text] = item
                continue

            existing = unique_chunks[normalized_text]

            if new_source not in existing["sources"]:
                existing["sources"].append(new_source)

        # Exact matches are added to the passages found by meaning, within
        # what fits in the prompt.
        limit = min(
            limit + len(exact), max(top_k + 2, MAX_SEARCHED_TOPICS)
        )

        passages = drop_other_topics(
            question, list(unique_chunks.values())
        )[:limit]

        self._add_surrounding_text(passages, chunks)

        return passages

    @staticmethod
    def _join(first, second):
        """Join two neighbouring chunks, dropping the text they share."""

        longest = min(len(first), len(second), CHUNK_OVERLAP + 40)

        for length in range(longest, 19, -1):
            if first.endswith(second[:length]):
                return first + second[length:]

        return f"{first}\n{second}"

    def _add_surrounding_text(self, passages, chunks):
        """
        Extend the best passages with the text before and after them on the
        same page, where a table or list may continue.
        """

        def place(document_id, page, index):
            return document_id, page, index

        stored = {
            place(
                metadata.get("document_id"), metadata.get("page"),
                metadata.get("chunk_index")
            ): text
            for text, metadata in chunks
            if metadata.get("chunk_index") is not None
        }
        included = {" ".join(item["text"].split()) for item in passages}

        for item in passages[:NEIGHBOUR_PASSAGES]:
            index = item.get("chunk_index")

            if index is None:
                continue

            for step in (-1, 1):
                text = stored.get(place(
                    item.get("document_id"), item.get("page"), index + step
                ))

                if not text or " ".join(text.split()) in included:
                    continue

                included.add(" ".join(text.split()))
                item["text"] = (
                    self._join(text, item["text"]) if step < 0
                    else self._join(item["text"], text)
                )

    def _search_words(self, queries, chunks):
        """Return the best passages containing the words of any query."""

        texts = [text for text, _ in chunks]
        rankings = [
            keyword_ranking(query, texts, KEYWORD_PASSAGES)
            for query in queries
        ]
        positions = dict.fromkeys(
            position
            for rank in zip_longest(*rankings)
            for position in rank
            if position is not None
        )

        passages = []

        for position in list(positions)[:KEYWORD_PASSAGES]:
            text, metadata = chunks[position]
            passages.append({
                "text": text,
                "source": metadata["source"],
                "document_id": metadata.get("document_id"),
                "page": metadata.get("page"),
                "chunk_index": metadata.get("chunk_index"),
                # Not found by meaning, so there is no similarity to show.
                "distance": None,
                "similarity": None
            })

        return passages

    def _search_passages(self, query, candidate_k, document_id=None):
        """Return the sufficiently similar passages for one query."""

        results = self.vector_store.search(
            query_embedding=generate_query_embedding(query),
            top_k=candidate_k,
            **({"document_id": document_id} if document_id else {})
        )

        if not results or not results.get("documents"):
            return []

        distances = results["distances"][0]

        if not distances:
            return []

        # Passages far behind the best match only distract the model.
        required_similarity = max(
            SIMILARITY_THRESHOLD,
            1 - min(distances) - SIMILARITY_MARGIN
        )

        passages = []

        for document, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            distances
        ):
            similarity = 1 - distance

            if similarity < required_similarity:
                continue

            passages.append({
                "text": document,
                "source": metadata["source"],
                "document_id": metadata.get("document_id"),
                "page": metadata.get("page"),
                # Missing from documents indexed by early versions.
                "chunk_index": metadata.get("chunk_index"),
                "distance": distance,
                "similarity": similarity
            })

        return passages

    def _apply_verification(
        self, question, answer, context, citations, on_check=None
    ):
        """
        Make sure the answer is supported by the retrieved passages.

        Comparing words and numbers takes milliseconds and settles most
        answers. The model is asked for a correction, which takes as long
        as writing the answer, only for wrong numbers or when most of the
        answer is in doubt.
        """

        answer, unsupported, claims = self._check_evidence(answer, citations)

        if not unsupported:
            return answer

        known_numbers = self._numbers(
            " ".join(citation["excerpt"] for citation in citations)
        )

        if len(unsupported) * 2 > claims or any(
            not self._numbers(
                self._strip_source_references(sentence)
            ) <= known_numbers
            for sentence in unsupported
        ):
            if on_check:
                on_check()

            corrected = self._verify_generated_answer(
                question=question,
                generated_answer=answer,
                context=context,
                valid_citation_ids={
                    citation["citation_id"] for citation in citations
                }
            )

            corrected, remaining, corrected_claims = self._check_evidence(
                corrected,
                citations
            )

            if corrected_claims and len(remaining) < len(unsupported):
                answer = corrected
                unsupported = remaining
                claims = corrected_claims

        # Word matching cannot judge an answer that shares little
        # vocabulary with the passages, such as one in another language.
        if len(unsupported) * 2 > claims:
            return answer

        for sentence in unsupported:
            answer = answer.replace(sentence, "", 1)

        lines = [
            re.sub(r"(?<=\S) {2,}", " ", line).rstrip()
            for line in answer.splitlines()
        ]

        return "\n".join(
            line for line in lines
            if not re.fullmatch(r"\s*(?:[-*+]|\d+[.)])", line)
        ).strip()

    @staticmethod
    def _verify_generated_answer(
        question,
        generated_answer,
        context,
        valid_citation_ids
    ):
        """
        Verify a generated answer against retrieved PDF evidence.

        Returns the verified answer or the original answer
        when verification fails.
        """

        if (
            not isinstance(generated_answer, str)
            or not generated_answer.strip()
        ):
            return generated_answer

        verification_prompt = f"""
RETRIEVED DOCUMENT EVIDENCE:
<context>
{context}
</context>

ORIGINAL QUESTION:
{question}

GENERATED ANSWER:
<answer>
{generated_answer}
</answer>

VALID CITATION IDS:
{", ".join(sorted(valid_citation_ids))}

Correct the generated answer so that it satisfies all of these:

RELEVANCE: it directly answers the original question.
COMPLETENESS: every part of the question is addressed.
CITATION CORRECTNESS: each citation is valid and supports its claim.
CONTEXT RELEVANCE: no unrelated conversation topics.
HALLUCINATION PREVENTION: remove or correct every fact, number and
conclusion that the evidence does not state.
OVERALL RESPONSE QUALITY: accurate, clear and concise.

Keep supported statements, their citations and the structure unchanged.
Never add outside knowledge. Return only the final answer, without
comments about the verification.
"""

        try:
            response = RAGPipeline._chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "You are a conservative evidence "
                            "verification assistant. Follow the "
                            "provided evidence strictly."
                        )
                    },
                    {
                        "role": "user",
                        "content": verification_prompt
                    }
                ],
                temperature=0,
                max_tokens=MAX_ANSWER_TOKENS
            )

            verified_answer = (
                re.sub(
                    r"</?answer>", "", response["message"]["content"]
                ).strip()
            )

            if not verified_answer:
                return generated_answer

            # Validate citation IDs introduced by verification.
            used_citation_ids = set(
                re.findall(r"\[(C\d+)\]", verified_answer)
            )

            invalid_citation_ids = (
                used_citation_ids - valid_citation_ids
            )

            if invalid_citation_ids:
                return generated_answer

            return verified_answer

        except Exception:
            return generated_answer

    # --------------------------------------------------
    # Answer generation
    # --------------------------------------------------

    def _sample_documents(self, document_id=None):
        """Return passages covering all documents, and their headings."""

        # Leave room for the instructions and the answer.
        available = CONTEXT_WINDOW - MAX_ANSWER_TOKENS - 1800
        limit = max(1, min(
            OVERVIEW_PASSAGES,
            available * 3 // (EXCERPT_LENGTH + 100)
        ))

        try:
            chunks = self.vector_store.all_chunks(
                **({"document_id": document_id} if document_id else {})
            )

        except Exception as error:
            raise RuntimeError(
                f"Document retrieval failed: {error}"
            ) from error

        return sample_passages(chunks, limit)

    def _write_overview(self, question, citations, on_text=None):
        """
        Summarise the documents one stretch at a time.

        Every part gets its own bullet, and the citations are attached
        here, so nothing is skipped or cited from somewhere else.
        """

        documents = {}

        for citation in citations:
            source = citation["sources"][0]
            key = source.get("document_id") or source["source"]
            documents.setdefault(key, []).append(citation)

        lines = []

        for items in documents.values():
            if len(documents) > 1:
                lines.append(f"**{items[0]['sources'][0]['source']}**")

            count = -(-len(items) // SECTION_PASSAGES)

            for number in range(count):
                group = items[
                    number * len(items) // count:
                    (number + 1) * len(items) // count
                ]
                sentence = self._summarize_section(
                    question,
                    group,
                    None if on_text is None else (
                        lambda text: on_text(
                            "\n".join(lines + [f"- {text}"])
                        )
                    )
                )

                if sentence:
                    marks = "".join(
                        f"[{item['citation_id']}]" for item in group[:3]
                    )
                    lines.append(f"- {sentence} {marks}.")

        if not any(line.startswith("- ") for line in lines):
            return "I couldn't write a summary of these documents."

        return "\n".join(lines)

    def _summarize_section(self, question, group, on_text):
        """Return one sentence about some passages, or "" if unusable."""

        passages = "\n\n".join(item["excerpt"] for item in group)

        try:
            response = self._chat(
                [
                    {"role": "system", "content": OVERVIEW_SECTION_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"<passages>\n{passages}\n</passages>\n\n"
                            f"Request: {question}"
                        )
                    }
                ],
                temperature=0.1,
                max_tokens=SECTION_TOKENS,
                on_text=on_text
            )

        except Exception as error:
            raise RuntimeError(
                "Answer generation failed: "
                f"{self._ollama_error_message(error)}"
            ) from error

        text = re.sub(
            r"\s*\[C\d+\]", "", response["message"]["content"]
        ).strip()
        text = text.split("\n")[0].lstrip("-*\u2022 ").strip()

        # A sentence cut off by the token limit is left out.
        sentences = re.findall(r".+?[.!?](?=\s|$)", text)
        sentence = sentences[0] if sentences else ""

        if (
            LIMITATION_PATTERN.search(sentence)
            or not self._numbers(sentence) <= self._numbers(passages)
        ):
            return ""

        return sentence.rstrip(".!?")

    def answer(
        self, question, chat_history=None, top_k=TOP_K,
        on_text=None, on_check=None, document_id=None
    ):
        """
        Generate an answer using retrieved PDF context
        and return structured citations.

        on_text receives the unchecked answer while it is being written.
        on_check is called if the model is asked to correct it, which
        takes as long again. The returned answer is the checked one.
        """

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        question = question.strip()

        if not re.search(r"\w", question):
            raise ValueError("Please type a question in words.")

        if len(question) > MAX_QUESTION_LENGTH:
            raise ValueError(
                f"Your question has {len(question):,} characters. "
                f"Please shorten it to {MAX_QUESTION_LENGTH:,} or fewer."
            )

        if chat_history is None:
            chat_history = []

        if not isinstance(chat_history, list):
            raise TypeError("Chat history must be a list.")

        full_history = self._prepare_chat_history(
            chat_history,
            max_messages=30
        )

        overview = is_overview_question(question)
        scope = {"document_id": document_id} if document_id else {}

        if overview:
            retrieval_query = question
            retrieved_chunks = self._sample_documents(**scope)

        else:
            retrieval_query = self.rewrite_query(
                question,
                full_history
            )

            retrieved_chunks = self.retrieve(
                retrieval_query,
                top_k=top_k,
                **scope
            )

        if not retrieved_chunks:
            return {
                "answer": (
                    "I couldn't find sufficiently relevant "
                    "information in the uploaded documents "
                    "to answer this question."
                ),
                "sources": [],
                "citations": []
            }

        context_parts = []
        citations = []

        for index, item in enumerate(retrieved_chunks, start=1):
            citation_id = f"C{index}"

            normalized_text = " ".join(
                item["text"].split()
            )

            citation_sources = []
            source_descriptions = []

            for source in item["sources"]:
                citation_sources.append({
                    "source": source["source"],
                    "document_id": source.get("document_id"),
                    "page": source["page"]
                })

                source_name = (
                    source.get("source")
                    or source.get("document_id")
                    or "Unknown document"
                )

                page = source.get("page")

                if page is not None:
                    source_descriptions.append(
                        f"{source_name} (page {page})"
                    )
                else:
                    source_descriptions.append(source_name)

            context_parts.append(
                f"[Citation {citation_id}]\n"
                f"Source references: "
                f"{'; '.join(source_descriptions)}\n"
                f"Document passage:\n"
                f"{normalized_text}"
            )

            citations.append({
                "citation_id": citation_id,
                "excerpt": normalized_text,
                "similarity": (
                    None if item["similarity"] is None
                    else round(item["similarity"] * 100, 2)
                ),
                "sources": citation_sources
            })

        context = "\n".join(context_parts)

        valid_citation_ids = {
            citation["citation_id"]
            for citation in citations
        }

        if overview:
            generated_answer = self._write_overview(
                question, citations, on_text
            )

        else:
            parts = self._split_question(question)

            question_text = question

            if retrieval_query != question:
                question_text += (
                    "\n(In this conversation, this means: "
                    f"{retrieval_query})"
                )

            if len(parts) > 1:
                question_text += (
                    "\n\nAnswer each of these parts briefly, in your own "
                    "words and without quoting:\n"
                    + "\n".join(
                        f"{number}. {part}"
                        for number, part in enumerate(parts, start=1)
                    )
                )

            user_prompt = (
                "RETRIEVED DOCUMENT EVIDENCE:\n\n"
                f"<document_context>\n{context}\n</document_context>\n\n"
                f"{ANSWER_REQUIREMENTS}\n\n"
                f"USER QUESTION:\n{question_text}"
            )

            messages = [
                {
                    "role": "system",
                    "content": ANSWER_SYSTEM_PROMPT
                }
            ]

            # The rewritten question already carries the context. The latest
            # exchange is only needed when a follow-up was not rewritten.
            if (
                retrieval_query == question
                and self._needs_query_rewriting(question)
            ):
                messages.extend(full_history[-2:])

            messages.append({
                "role": "user",
                "content": user_prompt
            })

            try:
                response = self._chat(
                    messages,
                    temperature=0.1,
                    max_tokens=MAX_ANSWER_TOKENS,
                    on_text=on_text
                )

                generated_answer = (
                    response["message"]["content"].strip()
                )

                if not generated_answer:
                    raise RuntimeError(
                        "Ollama returned an empty answer."
                    )

            except Exception as error:
                raise RuntimeError(
                    "Answer generation failed: "
                    f"{self._ollama_error_message(error)}"
                ) from error

            generated_answer = self._apply_verification(
                question=retrieval_query,
                answer=generated_answer,
                context=context,
                citations=citations,
                on_check=on_check
            )

            generated_answer = self._remove_claims_about(
                generated_answer,
                self._missing_details(retrieval_query, citations)
            )

        generated_answer = self._remove_contradictions(
            generated_answer, citations
        )

        used_citation_ids = set(
            re.findall(r"\[(C\d+)\]", generated_answer)
        )

        invalid_citation_ids = (
            used_citation_ids - valid_citation_ids
        )

        for citation_id in invalid_citation_ids:
            generated_answer = generated_answer.replace(
                f"[{citation_id}]",
                ""
            )

        # An overview samples many passages; list only those it relies on.
        if overview:
            used = set(re.findall(r"\[(C\d+)\]", generated_answer))
            citations = [
                citation for citation in citations
                if citation["citation_id"] in used
            ] or citations

        # Preserve source references.
        sources = []
        seen_sources = set()

        for citation in citations:
            for source in citation["sources"]:
                source_key = (
                    source.get("document_id") or source["source"],
                    source["page"]
                )

                if source_key not in seen_sources:
                    seen_sources.add(source_key)
                    sources.append(source)

        # Detect sentences without valid citation coverage.
        uncited_sentences = self._find_uncited_sentences(
            generated_answer,
            valid_citation_ids
        )

        return {
            "answer": generated_answer,
            "sources": sources,
            "citations": citations,
            "uncited_sentences": uncited_sentences
        }
