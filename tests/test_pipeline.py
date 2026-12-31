
import atexit
import io
import os
import re
import shutil
import socket
import subprocess
import sys
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

from pypdf import PdfReader, PdfWriter

# Importing the app opens the database. This has to be set before any
# project import, so that tests never touch the real one.
TEST_DATABASE = tempfile.mkdtemp(prefix="solveai_tests_")
os.environ["CHROMA_PATH"] = TEST_DATABASE
atexit.register(shutil.rmtree, TEST_DATABASE, ignore_errors=True)

from src.document_loader import load_pdf
from src.text_splitter import split_text
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline
from src import claim_check
from src.topics import drop_other_topics, find_heading, named_topics
from src.keyword_search import keyword_ranking
from src import model
import ollama
from src.overview import is_overview_question, sample_passages
from src.embeddings import (
    generate_embeddings,
    generate_query_embedding
)

from config import (
    CONTEXT_WINDOW,
    EMBEDDING_MODEL,
    KEEP_ALIVE,
    MAX_ANSWER_TOKENS,
    MAX_QUESTION_LENGTH,
    MAX_SEARCHED_TOPICS,
    NEIGHBOUR_PASSAGES,
    OLLAMA_TIMEOUT
)


class TestTextSplitter(unittest.TestCase):

    def test_empty_text(self):
        """Empty input should return an empty list."""

        result = split_text("")

        self.assertEqual(result, [])

    def test_normal_text(self):
        """Normal text should be split into chunks."""

        text = "A" * 2000

        result = split_text(text)

        self.assertGreater(len(result), 1)

        self.assertTrue(
            all(isinstance(chunk, str) for chunk in result)
        )

    def test_chunk_size(self):
        """Chunks should not exceed the configured size."""

        text = "A" * 2000

        result = split_text(
            text,
            chunk_size=800,
            chunk_overlap=120
        )

        for chunk in result:
            self.assertLessEqual(len(chunk), 800)

    def test_chunk_overlap(self):
        """Adjacent chunks should contain the expected overlap."""

        text = "A" * 2000

        result = split_text(
            text,
            chunk_size=800,
            chunk_overlap=120
        )

        self.assertEqual(
            result[0][-120:],
            result[1][:120]
        )

    def test_invalid_chunk_size(self):
        """Zero chunk size should raise ValueError."""

        with self.assertRaises(ValueError):
            split_text("Sample text", chunk_size=0)

    def test_negative_overlap(self):
        """Negative overlap should raise ValueError."""

        with self.assertRaises(ValueError):
            split_text(
                "Sample text",
                chunk_size=800,
                chunk_overlap=-1
            )

    def test_overlap_larger_than_chunk(self):
        """Overlap must be smaller than chunk size."""

        with self.assertRaises(ValueError):
            split_text(
                "Sample text",
                chunk_size=100,
                chunk_overlap=100
            )

    def test_invalid_input_type(self):
        """Input must be a string."""

        with self.assertRaises(TypeError):
            split_text(12345)

    def test_whitespace_only_text(self):
        """Whitespace-only input should return no chunks."""

        result = split_text("     ")

        self.assertEqual(result, [])

class TestDocumentLoader(unittest.TestCase):

    def test_missing_pdf(self):
        """Missing files should raise FileNotFoundError."""

        with self.assertRaises(FileNotFoundError):
            load_pdf("missing_document.pdf")

    def test_unsupported_file(self):
        """Non-PDF files should be rejected."""

        with tempfile.NamedTemporaryFile(
            suffix=".txt"
        ) as file:

            with self.assertRaises(ValueError):
                load_pdf(file.name)

    def test_empty_pdf(self):
        """Empty files should be rejected."""

        with tempfile.NamedTemporaryFile(
            suffix=".pdf"
        ) as file:

            with self.assertRaises(ValueError):
                load_pdf(file.name)

    @patch("src.document_loader.PdfReader")
    def test_successful_extraction(self, mock_reader):
        """Extracted pages should contain text and metadata."""

        mock_page = MagicMock()
        mock_page.extract_text.return_value = "SolveAI test content"

        mock_pdf = MagicMock()
        mock_pdf.is_encrypted = False
        mock_pdf.pages = [mock_page]

        mock_reader.return_value = mock_pdf

        with tempfile.NamedTemporaryFile(
            suffix=".pdf"
        ) as file:

            file.write(b"PDF test data")
            file.flush()

            result = load_pdf(file.name)

        self.assertEqual(len(result), 1)

        self.assertEqual(
            result[0]["text"],
            "SolveAI test content"
        )

        self.assertEqual(result[0]["page"], 1)

        self.assertEqual(
            result[0]["source"],
            Path(file.name).name
        )

    @patch("src.document_loader.PdfReader")
    def test_empty_pages_are_skipped(self, mock_reader):
        """Pages without text should not appear in results."""

        page_one = MagicMock()
        page_one.extract_text.return_value = "First page content"

        page_two = MagicMock()
        page_two.extract_text.return_value = ""

        page_three = MagicMock()
        page_three.extract_text.return_value = "Third page content"

        mock_pdf = MagicMock()
        mock_pdf.is_encrypted = False
        mock_pdf.pages = [
            page_one,
            page_two,
            page_three
        ]

        mock_reader.return_value = mock_pdf

        with tempfile.NamedTemporaryFile(
            suffix=".pdf"
        ) as file:

            file.write(b"PDF test data")
            file.flush()

            result = load_pdf(file.name)

        self.assertEqual(len(result), 2)

        self.assertEqual(
            [page["page"] for page in result],
            [1, 3]
        )

    @patch("src.document_loader.PdfReader")
    def test_no_extractable_text(self, mock_reader):
        """PDFs without readable text should raise ValueError."""

        mock_page = MagicMock()
        mock_page.extract_text.return_value = ""

        mock_pdf = MagicMock()
        mock_pdf.is_encrypted = False
        mock_pdf.pages = [mock_page]

        mock_reader.return_value = mock_pdf

        with tempfile.NamedTemporaryFile(
            suffix=".pdf"
        ) as file:

            file.write(b"PDF test data")
            file.flush()

            with self.assertRaises(ValueError):
                load_pdf(file.name)

class TestEmbeddings(unittest.TestCase):

    @patch("src.model.embed")
    def test_generate_embeddings(self, mock_embed):
        """Document embeddings should be generated successfully."""

        mock_embed.return_value = {
            "embeddings": [[0.1, 0.2, 0.3]]
        }

        result = generate_embeddings(["SolveAI test document"])

        self.assertEqual(result, [[0.1, 0.2, 0.3]])

        mock_embed.assert_called_once_with(
            model=EMBEDDING_MODEL,
            input=["search_document: SolveAI test document"]
        )


    @patch("src.model.embed")
    def test_generate_embeddings_in_batches(self, mock_embed):
        """More than 8 chunks should be processed in separate batches."""

        mock_embed.side_effect = [
            {
                "embeddings": [[float(i)] for i in range(8)]
            },
            {
                "embeddings": [[8.0], [9.0]]
            }
        ]

        texts = [f"Document chunk {i}" for i in range(10)]

        result = generate_embeddings(texts)

        self.assertEqual(len(result), 10)
        self.assertEqual(
            result,
            [[float(i)] for i in range(10)]
        )

        self.assertEqual(mock_embed.call_count, 2)

        first_batch = mock_embed.call_args_list[0].kwargs["input"]
        second_batch = mock_embed.call_args_list[1].kwargs["input"]

        self.assertEqual(len(first_batch), 8)
        self.assertEqual(len(second_batch), 2)

        self.assertEqual(
            first_batch[0],
            "search_document: Document chunk 0"
        )

        self.assertEqual(
            second_batch[-1],
            "search_document: Document chunk 9"
        )


    def test_empty_document_list(self):
        """An empty list should return an empty list."""

        self.assertEqual(generate_embeddings([]), [])

    def test_invalid_document_input_type(self):
        """Document input must be a list."""

        with self.assertRaises(TypeError):
            generate_embeddings("Invalid input")

    def test_empty_document_text(self):
        """Empty document text should be rejected."""

        with self.assertRaises(ValueError):
            generate_embeddings([""])

    def test_whitespace_document_text(self):
        """Whitespace-only document text should be rejected."""

        with self.assertRaises(ValueError):
            generate_embeddings(["   "])

    @patch("src.model.embed")
    def test_unexpected_embedding_count(self, mock_embed):
        """Incorrect embedding count should raise RuntimeError."""

        mock_embed.return_value = {
            "embeddings": []
        }

        with self.assertRaisesRegex(
            RuntimeError,
            "unexpected number of embeddings"
        ):
            generate_embeddings(["Test document"])

    @patch("src.model.embed")
    def test_generate_query_embedding(self, mock_embed):
        """Query embeddings should be generated successfully."""

        mock_embed.return_value = {
            "embeddings": [[0.4, 0.5, 0.6]]
        }

        result = generate_query_embedding("What is RAG?")

        self.assertEqual(result, [0.4, 0.5, 0.6])

        mock_embed.assert_called_once_with(
            model=EMBEDDING_MODEL,
            input="search_query: What is RAG?"
        )

    def test_empty_query(self):
        """An empty query should be rejected."""

        with self.assertRaises(ValueError):
            generate_query_embedding("")

    def test_whitespace_query(self):
        """A whitespace-only query should be rejected."""

        with self.assertRaises(ValueError):
            generate_query_embedding("   ")

    @patch("src.model.embed")
    def test_ollama_connection_error(self, mock_embed):
        """Ollama connection failures should show a readable error."""

        mock_embed.side_effect = ConnectionError(
            "Connection refused"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Could not connect to Ollama"
        ):
            generate_embeddings(["Test document"])

    @patch("src.model.embed")
    def test_missing_query_embedding(self, mock_embed):
        """Missing query embeddings should raise RuntimeError."""

        mock_embed.return_value = {
            "embeddings": []
        }

        with self.assertRaisesRegex(
            RuntimeError,
            "Ollama did not return a query embedding"
        ):
            generate_query_embedding("What is RAG?")

class TestVectorStore(unittest.TestCase):
    def test_list_documents_skips_empty_metadata(self):
        with patch.object(
            self.store.collection,
            "get",
            return_value={"metadatas": [None]}
        ):
            result = self.store.list_documents()

        self.assertEqual(result, [])

    def test_list_documents_skips_metadata_without_source(self):
        self.store.collection.add(
            ids=["chunk_1"],
            documents=["Test content"],
            embeddings=[[0.1, 0.2, 0.3]],
            metadatas=[{"page": 1}]
        )

        result = self.store.list_documents()

        self.assertEqual(result, [])

    def setUp(self):
        """Create an isolated temporary ChromaDB for every test."""

        self.temp_dir = tempfile.TemporaryDirectory()

        self.path_patcher = patch(
            "src.vector_store.CHROMA_PATH",
            self.temp_dir.name
        )

        self.collection_patcher = patch(
            "src.vector_store.COLLECTION_NAME",
            "solveai_test_collection"
        )

        self.path_patcher.start()
        self.collection_patcher.start()

        self.store = VectorStore()

    def tearDown(self):
        """Clean up the temporary database."""

        self.path_patcher.stop()
        self.collection_patcher.stop()

        self.temp_dir.cleanup()

    def test_add_documents_and_count(self):
        """Documents should be stored and counted correctly."""

        self.store.add_documents(
            chunks=["First document", "Second document"],
            embeddings=[
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6]
            ],
            metadatas=[
                {"source": "notes.pdf", "page": 1, "document_id": "doc1"},
                {"source": "notes.pdf", "page": 2, "document_id": "doc1"}
            ],
            ids=["chunk1", "chunk2"]
        )

        self.assertEqual(self.store.count_documents(), 2)

    def test_empty_collection_count(self):
        """A new collection should contain zero chunks."""

        self.assertEqual(self.store.count_documents(), 0)

    def test_empty_document_list(self):
        """Empty input should not add any documents."""

        self.store.add_documents([], [], [], [])

        self.assertEqual(self.store.count_documents(), 0)

    def test_mismatched_input_lengths(self):
        """Input lists with different lengths should be rejected."""

        with self.assertRaises(ValueError):
            self.store.add_documents(
                chunks=["Document"],
                embeddings=[],
                metadatas=[{"source": "test.pdf"}],
                ids=["chunk1"]
            )

    def test_duplicate_chunk_ids(self):
        """Duplicate chunk IDs should be rejected."""

        with self.assertRaisesRegex(ValueError, "must be unique"):
            self.store.add_documents(
                chunks=["First", "Second"],
                embeddings=[
                    [0.1, 0.2, 0.3],
                    [0.4, 0.5, 0.6]
                ],
                metadatas=[
                    {"source": "test.pdf"},
                    {"source": "test.pdf"}
                ],
                ids=["duplicate", "duplicate"]
            )

    def test_search_documents(self):
        """Search should return relevant stored chunks."""

        self.store.add_documents(
            chunks=["Distributed systems synchronization"],
            embeddings=[[0.1, 0.2, 0.3]],
            metadatas=[
                {
                    "source": "notes.pdf",
                    "page": 1,
                    "document_id": "doc1"
                }
            ],
            ids=["chunk1"]
        )

        results = self.store.search(
            query_embedding=[0.1, 0.2, 0.3],
            top_k=4
        )

        self.assertEqual(len(results["documents"][0]), 1)

        self.assertEqual(
            results["documents"][0][0],
            "Distributed systems synchronization"
        )

    def test_search_empty_collection(self):
        """Searching an empty collection should return an empty list."""

        result = self.store.search([0.1, 0.2, 0.3])

        self.assertEqual(result, [])

    def test_search_empty_query_embedding(self):
        """An empty query embedding should be rejected."""

        with self.assertRaises(ValueError):
            self.store.search([])

    def test_list_documents(self):
        """Documents should be grouped with correct page and chunk counts."""

        self.store.add_documents(
            chunks=["Page one chunk", "Page one second chunk", "Page two chunk"],
            embeddings=[
                [0.1, 0.2, 0.3],
                [0.2, 0.3, 0.4],
                [0.3, 0.4, 0.5]
            ],
            metadatas=[
                {"source": "notes.pdf", "page": 1, "document_id": "doc1"},
                {"source": "notes.pdf", "page": 1, "document_id": "doc1"},
                {"source": "notes.pdf", "page": 2, "document_id": "doc1"}
            ],
            ids=["chunk1", "chunk2", "chunk3"]
        )

        documents = self.store.list_documents()

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0]["source"], "notes.pdf")
        self.assertEqual(documents[0]["document_id"], "doc1")
        self.assertEqual(documents[0]["pages"], 2)
        self.assertEqual(documents[0]["chunks"], 3)

    def test_document_exists(self):
        """Existing document IDs should be detected."""

        self.store.add_documents(
            chunks=["Test content"],
            embeddings=[[0.1, 0.2, 0.3]],
            metadatas=[
                {"source": "test.pdf", "page": 1, "document_id": "doc1"}
            ],
            ids=["chunk1"]
        )

        self.assertTrue(self.store.document_exists("doc1"))
        self.assertFalse(self.store.document_exists("missing"))

    def test_delete_by_document_id(self):
        """Deleting a document ID should remove only its chunks."""

        self.store.add_documents(
            chunks=["First document", "Second document"],
            embeddings=[
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6]
            ],
            metadatas=[
                {"source": "first.pdf", "page": 1, "document_id": "doc1"},
                {"source": "second.pdf", "page": 1, "document_id": "doc2"}
            ],
            ids=["chunk1", "chunk2"]
        )

        deleted = self.store.delete_by_document_id("doc1")

        self.assertEqual(deleted, 1)
        self.assertEqual(self.store.count_documents(), 1)
        self.assertFalse(self.store.document_exists("doc1"))
        self.assertTrue(self.store.document_exists("doc2"))

    def test_delete_legacy_document(self):
        """Legacy documents should be deletable using legacy IDs."""

        self.store.add_documents(
            chunks=["Legacy document content"],
            embeddings=[[0.1, 0.2, 0.3]],
            metadatas=[
                {"source": "old_notes.pdf", "page": 1}
            ],
            ids=["legacy_chunk1"]
        )

        deleted = self.store.delete_by_document_id(
            "legacy:old_notes.pdf"
        )

        self.assertEqual(deleted, 1)
        self.assertEqual(self.store.count_documents(), 0)

    def test_delete_missing_document(self):
        """Deleting a nonexistent document should return zero."""

        deleted = self.store.delete_by_document_id("missing")

        self.assertEqual(deleted, 0)

    def test_delete_empty_document_id(self):
        """An empty document ID should be rejected."""

        with self.assertRaises(ValueError):
            self.store.delete_by_document_id("")

class TestRAGPipeline(unittest.TestCase):

    def setUp(self):
        """Create a pipeline without connecting to the real database."""

        self.pipeline = RAGPipeline.__new__(RAGPipeline)
        self.pipeline.vector_store = MagicMock()

    # --------------------------------------------------
    # Answer verification
    # --------------------------------------------------

    @patch("src.model.chat")
    def test_verification_returns_valid_answer(self, mock_chat):
        """A valid verification response should be returned."""

        original_answer = "The document describes machine learning [C1]."

        mock_chat.return_value = {
            "message": {
                "content": original_answer
            }
        }

        result = self.pipeline._verify_generated_answer(
            question="What does the document describe?",
            generated_answer=original_answer,
            context="[Citation C1]\nMachine learning is described.",
            valid_citation_ids={"C1"}
        )

        self.assertEqual(result, original_answer)
        mock_chat.assert_called_once()

    @patch("src.model.chat")
    def test_verification_returns_corrected_answer(self, mock_chat):
        """A corrected verification response should be returned."""

        original_answer = "The document describes deep learning [C1]."
        corrected_answer = "The document describes machine learning [C1]."

        mock_chat.return_value = {
            "message": {
                "content": corrected_answer
            }
        }

        result = self.pipeline._verify_generated_answer(
            question="What does the document describe?",
            generated_answer=original_answer,
            context="[Citation C1]\nMachine learning is described.",
            valid_citation_ids={"C1"}
        )

        self.assertEqual(result, corrected_answer)

    @patch("src.model.chat")
    def test_verification_removes_prompt_tags(self, mock_chat):
        """Tags copied from the prompt must not reach the user."""

        mock_chat.return_value = {
            "message": {
                "content": "<answer>\nPaging divides memory [C1].\n</answer>"
            }
        }

        result = self.pipeline._verify_generated_answer(
            question="What is paging?",
            generated_answer="Paging [C1].",
            context="[Citation C1]\nPaging divides memory.",
            valid_citation_ids={"C1"}
        )

        self.assertEqual(result, "Paging divides memory [C1].")

    @patch("src.model.chat")
    def test_verification_empty_response_fallback(self, mock_chat):
        """An empty verification response should preserve the original."""

        original_answer = "Machine learning is discussed [C1]."

        mock_chat.return_value = {
            "message": {
                "content": "   "
            }
        }

        result = self.pipeline._verify_generated_answer(
            question="What is discussed?",
            generated_answer=original_answer,
            context="[Citation C1]\nMachine learning.",
            valid_citation_ids={"C1"}
        )

        self.assertEqual(result, original_answer)

    @patch("src.model.chat")
    def test_verification_exception_fallback(self, mock_chat):
        """An Ollama error should preserve the original answer."""

        original_answer = "Machine learning is discussed [C1]."

        mock_chat.side_effect = Exception("Ollama unavailable")

        result = self.pipeline._verify_generated_answer(
            question="What is discussed?",
            generated_answer=original_answer,
            context="[Citation C1]\nMachine learning.",
            valid_citation_ids={"C1"}
        )

        self.assertEqual(result, original_answer)

    # --------------------------------------------------
    # Document identification
    # --------------------------------------------------

    def test_calculate_document_id(self):
        """The same PDF content should produce the same ID."""

        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "sample.pdf"
            pdf_path.write_bytes(b"sample PDF content")

            first_id = self.pipeline.calculate_document_id(pdf_path)
            second_id = self.pipeline.calculate_document_id(pdf_path)

            self.assertEqual(first_id, second_id)
            self.assertEqual(len(first_id), 64)

    def test_calculate_document_id_missing_file(self):
        """Missing files should raise a readable error."""

        with self.assertRaises(RuntimeError):
            self.pipeline.calculate_document_id("missing.pdf")

    # --------------------------------------------------
    # PDF ingestion
    # --------------------------------------------------

    def test_ingest_empty_path(self):
        """An empty path should be rejected."""

        with self.assertRaises(ValueError):
            self.pipeline.ingest_pdf("")

    def test_ingest_missing_pdf(self):
        """A missing PDF should raise FileNotFoundError."""

        with self.assertRaises(FileNotFoundError):
            self.pipeline.ingest_pdf("missing.pdf")

    def test_ingest_unsupported_file(self):
        """Non-PDF files should be rejected."""

        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "notes.txt"
            file_path.write_text("Sample text")

            with self.assertRaises(ValueError):
                self.pipeline.ingest_pdf(file_path)

    def test_ingest_duplicate_pdf(self):
        """Already indexed PDFs should not be processed again."""

        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "sample.pdf"
            pdf_path.write_bytes(b"sample PDF content")

            self.pipeline.vector_store.document_exists.return_value = True

            result = self.pipeline.ingest_pdf(pdf_path)

            self.assertEqual(result["status"], "duplicate")
            self.assertEqual(result["chunks_created"], 0)

    def test_ingest_successful_pdf(self):
        """A valid PDF should be embedded and stored."""

        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "sample.pdf"
            pdf_path.write_bytes(b"sample PDF content")

            self.pipeline.vector_store.document_exists.return_value = False

            pages = [
                {
                    "source": "sample.pdf",
                    "page": 1,
                    "text": "This is sample document content."
                }
            ]

            with patch(
                "src.rag_pipeline.load_pdf",
                return_value=pages
            ), patch(
                "src.rag_pipeline.split_text",
                return_value=["This is sample document content."]
            ), patch(
                "src.rag_pipeline.generate_embeddings",
                return_value=[[0.1, 0.2, 0.3]]
            ):
                result = self.pipeline.ingest_pdf(pdf_path)

            self.assertEqual(result["status"], "success")
            self.assertEqual(result["pages_processed"], 1)
            self.assertEqual(result["chunks_created"], 1)

            self.pipeline.vector_store.add_documents.assert_called_once()

    def test_ingest_pdf_without_extractable_text(self):
        """PDFs without extracted pages should be rejected."""

        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "empty.pdf"
            pdf_path.write_bytes(b"sample PDF content")

            self.pipeline.vector_store.document_exists.return_value = False

            with patch(
                "src.rag_pipeline.load_pdf",
                return_value=[]
            ):
                with self.assertRaises(ValueError):
                    self.pipeline.ingest_pdf(pdf_path)

    # --------------------------------------------------
    # Query rewriting
    # --------------------------------------------------

    def test_prepare_chat_history_keeps_latest_six_valid_messages(self):
        history = [
            {
                "role": "user",
                "content": f"Message {i}"
            }
            for i in range(8)
        ]

        result = self.pipeline._prepare_chat_history(history)

        self.assertEqual(len(result), 6)
        self.assertEqual(result[0]["content"], "Message 2")
        self.assertEqual(result[-1]["content"], "Message 7")

    def test_prepare_chat_history_ignores_invalid_messages(self):
        history = [
            {"role": "user", "content": "Valid message"},
            {"role": "system", "content": "Invalid role"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": None},
            "Invalid message",
            {"role": "assistant", "content": "Another valid message"}
        ]

        result = self.pipeline._prepare_chat_history(history)

        self.assertEqual(
            result,
            [
                {"role": "user", "content": "Valid message"},
                {"role": "assistant", "content": "Another valid message"}
            ]
        )

    def test_prepare_chat_history_limits_message_length(self):
        history = [
            {
                "role": "user",
                "content": "A" * 1500
            }
        ]

        result = self.pipeline._prepare_chat_history(history)

        self.assertEqual(len(result[0]["content"]), 1000)

    def test_prepare_chat_history_filters_before_applying_limit(self):
        history = [
            {"role": "user", "content": f"Valid {i}"}
            for i in range(6)
        ]

        history.extend([
            {"role": "system", "content": "Invalid message"},
            {"role": "system", "content": "Another invalid entry"}
        ])

        result = self.pipeline._prepare_chat_history(history)

        self.assertEqual(len(result), 6)
        self.assertEqual(result[0]["content"], "Valid 0")
        self.assertEqual(result[-1]["content"], "Valid 5")

    def test_prepare_chat_history_supports_custom_message_limit(self):
        history = [
            {"role": "user", "content": f"Message {i}"}
            for i in range(35)
        ]

        result = self.pipeline._prepare_chat_history(
            history,
            max_messages=30
        )

        self.assertEqual(len(result), 30)
        self.assertEqual(result[0]["content"], "Message 5")
        self.assertEqual(result[-1]["content"], "Message 34")

    def test_prepare_chat_history_supports_all_valid_messages(self):
        history = [
            {"role": "user", "content": f"Message {i}"}
            for i in range(10)
        ]

        result = self.pipeline._prepare_chat_history(
            history,
            max_messages=None
        )

        self.assertEqual(len(result), 10)
        self.assertEqual(result[0]["content"], "Message 0")

    def test_prepare_chat_history_preserves_message_order(self):
        history = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Follow-up question"}
        ]

        result = self.pipeline._prepare_chat_history(history)

        self.assertEqual(
            [message["role"] for message in result],
            ["user", "assistant", "user"]
        )

    def test_rewrite_query_without_history(self):
        """Standalone questions should not need rewriting."""

        question = "What is process synchronization?"

        result = self.pipeline.rewrite_query(question, [])

        self.assertEqual(result, question)

    def test_rewrite_query_successful(self):
        """Follow-up questions should be rewritten using history."""

        history = [
            {
                "role": "user",
                "content": "Explain process synchronization."
            },
            {
                "role": "assistant",
                "content": "It coordinates processes."
            }
        ]

        with patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "Explain process synchronization."
                }
            }
        ):
            result = self.pipeline.rewrite_query(
                "Why is it important?",
                history
            )

        self.assertEqual(
            result,
            "Explain process synchronization."
        )

    def test_rewrite_query_includes_older_user_context(self):
        """Older user questions should remain available as background context."""

        history = []

        for index in range(8):
            history.append({
                "role": "user",
                "content": f"Earlier topic {index}"
            })
            history.append({
                "role": "assistant",
                "content": f"Earlier response {index}"
            })

        with patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "Explain process synchronization."
                }
            }
        ) as mock_chat:
            result = self.pipeline.rewrite_query(
                "Why is it important?",
                history
            )

        prompt = mock_chat.call_args.kwargs["messages"][0]["content"]

        self.assertEqual(
            result,
            "Explain process synchronization."
        )

        self.assertIn(
            "Earlier topic 4",
            prompt
        )

        self.assertIn(
            "Earlier topic 7",
            prompt
        )

        self.assertIn(
            "Earlier topic 6",
            prompt
        )

        self.assertIn(
            "Earlier topic 7",
            prompt
        )

        self.assertIn(
            "Recent conversation history:",
            prompt
        )

        self.assertIn(
            "Earlier user questions (background context only):",
            prompt
        )

    def test_rewrite_query_prompt_prioritizes_recent_context(self):
        history = [
            {"role": "user", "content": "Explain database indexing."},
            {"role": "assistant", "content": "It improves data retrieval."},
            {"role": "user", "content": "Explain process synchronization."},
            {"role": "assistant", "content": "It coordinates processes."}
        ]

        with patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "Explain process synchronization."
                }
            }
        ) as mock_chat:
            self.pipeline.rewrite_query(
                "Why is it important?",
                history
            )

        prompt = mock_chat.call_args.kwargs["messages"][0]["content"]

        self.assertIn("most recent relevant topic", prompt)
        self.assertIn("Do not combine unrelated", prompt)

    def test_rewrite_query_prompt_preserves_technical_context(self):
        history = [
            {"role": "user", "content": "Explain database indexing."}
        ]

        with patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "Explain database indexing."
                }
            }
        ) as mock_chat:
            self.pipeline.rewrite_query(
                "How does it work?",
                history
            )

        prompt = mock_chat.call_args.kwargs["messages"][0]["content"]

        self.assertIn("technical names, entities", prompt)
        self.assertIn("conditions, and constraints", prompt)

    def test_rewrite_query_prompt_ignores_unrelated_old_topics(self):
        history = [
            {"role": "user", "content": "Explain database indexing."},
            {"role": "assistant", "content": "It improves retrieval."},
            {"role": "user", "content": "Explain process synchronization."},
            {"role": "assistant", "content": "It coordinates processes."}
        ]

        with patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "Explain process synchronization."
                }
            }
        ) as mock_chat:
            self.pipeline.rewrite_query(
                "Why is it important?",
                history
            )

        prompt = mock_chat.call_args.kwargs["messages"][0]["content"]

        self.assertIn("Ignore older topics", prompt)
        self.assertIn("Never merge separate topics", prompt)

    def test_rewrite_query_prompt_preserves_recent_references(self):
        history = [
            {"role": "user", "content": "Explain process synchronization."},
            {"role": "assistant", "content": "It coordinates processes."}
        ]

        with patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "Explain process synchronization."
                }
            }
        ) as mock_chat:
            self.pipeline.rewrite_query(
                "Why is it important?",
                history
            )

        prompt = mock_chat.call_args.kwargs["messages"][0]["content"]

        self.assertIn("explicit references in the latest messages", prompt)

    def test_rewrite_query_failure_fallback(self):
        """Failed rewriting should use the original question."""

        question = "Why is it important?"

        with patch(
            "src.model.chat",
            side_effect=ConnectionError("Ollama unavailable")
        ):
            result = self.pipeline.rewrite_query(
                question,
                [{"role": "user", "content": "Previous question"}]
            )

        self.assertEqual(result, question)

    def test_clear_chat_resets_conversation(self):
        from app import clear_chat

        result = clear_chat()

        self.assertEqual(result, ("", [], []))

    @patch("src.model.chat")
    def test_verification_prompt_includes_quality_evaluation(
        self,
        mock_chat
    ):
        mock_chat.return_value = {
            "message": {
                "content": "Verified answer [C1]"
            }
        }

        self.pipeline._verify_generated_answer(
            "What is Python?",
            "Python is a programming language [C1].",
            "Python is a programming language.",
            {"C1"}
        )

        prompt = mock_chat.call_args.kwargs["messages"][1]["content"]

        quality_dimensions = [
            "RELEVANCE:",
            "COMPLETENESS:",
            "CITATION CORRECTNESS:",
            "CONTEXT RELEVANCE:",
            "HALLUCINATION PREVENTION:",
            "OVERALL RESPONSE QUALITY:"
        ]

        for dimension in quality_dimensions:
            self.assertIn(dimension, prompt)

    def test_standalone_question_with_history_skips_rewriting(self):
        """Standalone questions should skip rewriting even with history."""

        question = "What is deadlock prevention?"

        history = [
            {
                "role": "user",
                "content": "Explain operating systems."
            }
        ]

        with patch("src.model.chat") as mock_chat:
            result = self.pipeline.rewrite_query(question, history)

        self.assertEqual(result, question)
        mock_chat.assert_not_called()

    def test_follow_up_question_detection(self):
        """Context-dependent questions should be identified."""

        self.assertTrue(
            self.pipeline._needs_query_rewriting("Why is it important?")
        )

        self.assertTrue(
            self.pipeline._needs_query_rewriting("What about starvation?")
        )

        self.assertFalse(
            self.pipeline._needs_query_rewriting(
                "Define deadlock prevention in operating systems."
            )
        )

    def test_rewrite_query_empty_response_fallback(self):
        """An empty model response should preserve the original question."""

        question = "Why is it important?"

        with patch(
            "src.model.chat",
            return_value={"message": {"content": ""}}
        ):
            result = self.pipeline.rewrite_query(
                question,
                [{"role": "user", "content": "Explain synchronization."}]
            )

        self.assertEqual(result, question)

    def test_find_uncited_sentences_detects_missing_citation_within_paragraph(self):
        answer = (
            "Python is a programming language. "
            "It supports object-oriented programming [C1]."
        )

        result = self.pipeline._find_uncited_sentences(
            answer,
            {"C1"}
        )

        self.assertEqual(
            result,
            ["Python is a programming language."]
        )

    def test_find_uncited_sentences_detects_missing_citations(self):
        answer = (
            "Python is a programming language.\n"
            "It supports object-oriented programming [C1]."
        )

        result = self.pipeline._find_uncited_sentences(
            answer,
            {"C1"}
        )

        self.assertEqual(
            result,
            ["Python is a programming language."]
        )

    def test_find_uncited_sentences_ignores_headings_and_blank_lines(self):
        answer = (
            "# Overview\n"
            "\n"
            "Python supports multiple programming paradigms [C1]."
        )

        result = self.pipeline._find_uncited_sentences(
            answer,
            {"C1"}
        )

        self.assertEqual(result, [])

    def test_find_uncited_sentences_handles_empty_answers(self):
        result = self.pipeline._find_uncited_sentences(
            "",
            {"C1"}
        )

        self.assertEqual(result, [])

    def test_find_uncited_sentences_ignores_invalid_citation_ids(self):
        answer = (
            "The system processes documents [C99].\n"
            "The system stores document metadata [C1]."
        )

        result = self.pipeline._find_uncited_sentences(
            answer,
            {"C1"}
        )

        self.assertEqual(
            result,
            ["The system processes documents [C99]."]
        )

    def test_find_uncited_sentences_detects_multiple_uncited_sentences(self):
        answer = (
            "Python is a programming language. "
            "Java supports object-oriented programming [C1]. "
            "JavaScript runs in web browsers."
        )

        result = self.pipeline._find_uncited_sentences(
            answer,
            {"C1"}
        )

        self.assertEqual(
            result,
            [
                "Python is a programming language.",
                "JavaScript runs in web browsers."
            ]
        )

    def test_find_uncited_sentences_accepts_multiple_valid_citations(self):
        answer = (
            "Python is widely used [C1]. "
            "Java supports object-oriented programming [C2]."
        )

        result = self.pipeline._find_uncited_sentences(
            answer,
            {"C1", "C2"}
        )

        self.assertEqual(result, [])

    def test_find_uncited_sentences_accepts_citations_after_punctuation(self):
        answer = "Python is widely used. [C1]"

        result = self.pipeline._find_uncited_sentences(
            answer,
            {"C1"}
        )

        self.assertEqual(result, [])

    def test_find_uncited_sentences_flags_citation_in_middle(self):
        answer = "Python [C1] is widely used."

        result = self.pipeline._find_uncited_sentences(
            answer,
            {"C1"}
        )

        self.assertEqual(
            result,
            ["Python [C1] is widely used."]
        )

    def test_find_uncited_sentences_accepts_multiple_citations_at_end(self):
        answer = "Python is widely used. [C1] [C2]"

        result = self.pipeline._find_uncited_sentences(
            answer,
            {"C1", "C2"}
        )

        self.assertEqual(result, [])

    def test_find_uncited_sentences_detects_invalid_citation(self):
        answer = (
            "Python is widely used [C99]. "
            "Java supports object-oriented programming [C1]."
        )

        result = self.pipeline._find_uncited_sentences(
            answer,
            {"C1"}
        )

        self.assertEqual(
            result,
            ["Python is widely used [C99]."]
        )

    def test_find_uncited_sentences_handles_mixed_paragraphs(self):
        answer = (
            "## Overview\n"
            "Python is a programming language [C1]. "
            "It supports multiple paradigms.\n"
            "Java is also object-oriented [C2]."
        )

        result = self.pipeline._find_uncited_sentences(
            answer,
            {"C1", "C2"}
        )

        self.assertEqual(
            result,
            ["It supports multiple paradigms."]
        )

    # --------------------------------------------------
    # Document retrieval
    # --------------------------------------------------

    def test_retrieve_empty_question(self):
        """Empty questions should be rejected."""

        with self.assertRaises(ValueError):
            self.pipeline.retrieve("")

    def test_retrieve_invalid_top_k(self):
        """Invalid top_k values should be rejected."""

        with self.assertRaises(ValueError):
            self.pipeline.retrieve("Sample question", top_k=0)

    def test_retrieve_empty_collection(self):
        """An empty vector database should return no results."""

        self.pipeline.vector_store.search.return_value = {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

        with patch(
            "src.rag_pipeline.generate_query_embedding",
            return_value=[0.1, 0.2, 0.3]
        ):
            result = self.pipeline.retrieve("Sample question")

        self.assertEqual(result, [])

    def test_retrieve_similarity_and_duplicate_filtering(self):
        """Low similarity chunks should be filtered and duplicates grouped."""

        results = {
            "documents": [[
                "Process synchronization coordinates processes.",
                "Process synchronization coordinates processes.",
                "Unrelated content."
            ]],
            "metadatas": [[
                {
                    "source": "sample.pdf",
                    "document_id": "doc1",
                    "page": 1,
                    "chunk_index": 0
                },
                {
                    "source": "copy.pdf",
                    "document_id": "doc2",
                    "page": 2,
                    "chunk_index": 0
                },
                {
                    "source": "other.pdf",
                    "document_id": "doc3",
                    "page": 3,
                    "chunk_index": 0
                }
            ]],
            "distances": [[0.1, 0.15, 0.8]]
        }

        self.pipeline.vector_store.search.return_value = results

        with patch(
            "src.rag_pipeline.generate_query_embedding",
            return_value=[0.1, 0.2, 0.3]
        ):
            retrieved = self.pipeline.retrieve("Process synchronization")

        self.assertEqual(len(retrieved), 1)
        self.assertEqual(
            len(retrieved[0]["sources"]),
            2
        )
        self.assertEqual(
            retrieved[0]["text"],
            "Process synchronization coordinates processes."
        )

    def test_retrieve_uses_three_times_candidate_limit(self):
        """Retrieval should request three times the desired top_k."""

        self.pipeline.vector_store.search.return_value = {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

        with patch(
            "src.rag_pipeline.generate_query_embedding",
            return_value=[0.1, 0.2, 0.3]
        ):
            self.pipeline.retrieve(
                "Sample question",
                top_k=4
            )

        self.pipeline.vector_store.search.assert_called_once_with(
            query_embedding=[0.1, 0.2, 0.3],
            top_k=12
        )

    def test_retrieve_limits_unique_chunks_to_top_k(self):
        """Retrieval should return at most top_k unique chunks."""

        documents = [
            f"Unique document content number {i}."
            for i in range(6)
        ]

        metadatas = [
            {
                "source": f"document_{i}.pdf",
                "document_id": f"doc{i}",
                "page": 1,
                "chunk_index": 0
            }
            for i in range(6)
        ]

        results = {
            "documents": [documents],
            "metadatas": [metadatas],
            "distances": [[0.1] * 6]
        }

        self.pipeline.vector_store.search.return_value = results

        with patch(
            "src.rag_pipeline.generate_query_embedding",
            return_value=[0.1, 0.2, 0.3]
        ):
            retrieved = self.pipeline.retrieve(
                "Sample question",
                top_k=4
            )

        self.assertEqual(len(retrieved), 4)

    # --------------------------------------------------
    # Answer generation
    # --------------------------------------------------

    def test_answer_empty_question(self):
        """Empty questions should be rejected."""

        with self.assertRaises(ValueError):
            self.pipeline.answer("")

    def test_answer_invalid_chat_history(self):
        """Chat history must be a list."""

        with self.assertRaises(TypeError):
            self.pipeline.answer(
                "Sample question",
                chat_history="invalid"
            )

    def test_answer_limits_chat_history_message_length(self):
        """Chat history messages should be limited to 1000 characters."""

        long_message = "A" * 1500

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Sample question"
        ) as mock_rewrite, patch.object(
            self.pipeline,
            "retrieve",
            return_value=[]
        ):
            self.pipeline.answer(
                "Sample question",
                chat_history=[
                    {
                        "role": "user",
                        "content": long_message
                    }
                ]
            )

        history = mock_rewrite.call_args[0][1]

        self.assertEqual(len(history), 1)
        self.assertEqual(len(history[0]["content"]), 1000)
        self.assertEqual(history[0]["content"], "A" * 1000)

    def test_answer_preserves_extended_history_for_rewriting(self):
        """Extended conversation history should reach query rewriting."""
        history = [
            {
                "role": "user",
                "content": f"Message {i}"
            }
            for i in range(8)
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Sample question"
        ) as mock_rewrite, patch.object(
            self.pipeline,
            "retrieve",
            return_value=[]
        ):
            self.pipeline.answer(
                "Sample question",
                chat_history=history
            )

        retained_history = mock_rewrite.call_args[0][1]

        self.assertEqual(len(retained_history), 8)

        self.assertEqual(
            retained_history[0]["content"],
            "Message 0"
        )

        self.assertEqual(
            retained_history[-1]["content"],
            "Message 7"
        )

    def test_answer_without_relevant_documents(self):
        """No relevant chunks should produce a fallback answer."""

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Sample question"
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=[]
        ):
            result = self.pipeline.answer("Sample question")

        self.assertEqual(result["sources"], [])
        self.assertEqual(result["citations"], [])
        self.assertIn("couldn't find", result["answer"])

    def test_answer_successful_with_citations(self):
        """Generated answers should contain structured citations."""

        retrieved_chunks = [
            {
                "text": "Synchronization coordinates processes.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="What is synchronization?"
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "Synchronization coordinates processes. [C1]"
                }
            }
        ):
            result = self.pipeline.answer(
                "What is synchronization?"
            )

        self.assertIn("[C1]", result["answer"])
        self.assertEqual(len(result["citations"]), 1)
        self.assertEqual(result["citations"][0]["citation_id"], "C1")
        self.assertEqual(result["citations"][0]["similarity"], 90.0)
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["source"], "sample.pdf")
        self.assertIn("uncited_sentences", result)
        self.assertEqual(result["uncited_sentences"], [])

    def test_answer_includes_source_metadata_in_context(self):
        """Generation prompt should include source names and page numbers."""

        retrieved_chunks = [
            {
                "text": "Synchronization coordinates processes.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="What is synchronization?"
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "Synchronization coordinates processes. [C1]"
                }
            }
        ) as mock_chat:
            self.pipeline.answer("What is synchronization?")

        generation_prompt = (
            mock_chat.call_args_list[0].kwargs["messages"][1]["content"]
        )

        self.assertIn("sample.pdf", generation_prompt)
        self.assertIn("page 10", generation_prompt)
        self.assertIn("[Citation C1]", generation_prompt)

    def test_answer_reports_uncited_sentences(self):
        """Verbatim evidence gets cited; other sentences are reported."""

        retrieved_chunks = [
            {
                "text": "Synchronization coordinates processes.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="What is synchronization?"
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": (
                        "Synchronization coordinates processes. "
                        "It manages shared resources."
                    )
                }
            }
        ):
            result = self.pipeline.answer(
                "What is synchronization?"
            )

        self.assertEqual(
            result["uncited_sentences"],
            ["It manages shared resources."]
        )

        self.assertIn(
            "Synchronization coordinates processes [C1].",
            result["answer"]
        )

    def test_answer_normalizes_retrieved_context(self):
        """Retrieved PDF context should be normalized before generation."""

        original_text = (
            "Synchronization   coordinates\n\n"
            "processes and manages shared resources."
        )

        retrieved_chunks = [
            {
                "text": original_text,
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="What is synchronization?"
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "Synchronization coordinates processes. [C1]"
                }
            }
        ) as mock_chat:

            result = self.pipeline.answer(
                "What is synchronization?"
            )

        sent_messages = mock_chat.call_args_list[0].kwargs["messages"]
        user_prompt = sent_messages[-1]["content"]

        normalized_text = (
            "Synchronization coordinates processes and manages shared resources."
        )

        self.assertIn(normalized_text, user_prompt)
        self.assertNotIn(original_text, user_prompt)

        self.assertEqual(
            result["citations"][0]["excerpt"],
            normalized_text
        )

        self.assertEqual(
            result["citations"][0]["sources"][0]["page"],
            10
        )

    def test_answer_uses_optimized_prompt_instructions(self):
        """Answer generation should use the optimized prompt structure."""

        retrieved_chunks = [
            {
                "text": "Synchronization coordinates processes.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="What is synchronization?"
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "Synchronization coordinates processes. [C1]"
                }
            }
        ) as mock_chat:

            self.pipeline.answer("What is synchronization?")

        messages = mock_chat.call_args_list[0].kwargs["messages"]

        system_prompt = messages[0]["content"]
        user_prompt = messages[-1]["content"]

        self.assertIn("EVIDENCE RULES", system_prompt)
        self.assertIn("CITATION RULES", system_prompt)
        self.assertIn("SECURITY RULES", system_prompt)

        self.assertIn("RETRIEVED DOCUMENT EVIDENCE", user_prompt)
        self.assertIn("USER QUESTION", user_prompt)
        self.assertIn("FINAL RESPONSE REQUIREMENTS", user_prompt)

    def test_answer_includes_multi_part_question_instructions(self):
        """Prompt should instruct the model to answer every question part."""

        retrieved_chunks = [
            {
                "text": "Synchronization coordinates processes.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="What is synchronization?"
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "Synchronization coordinates processes. [C1]"
                }
            }
        ) as mock_chat:

            self.pipeline.answer(
                "What is synchronization, why is it needed, and what are its advantages?"
            )

        messages = mock_chat.call_args_list[0].kwargs["messages"]

        system_prompt = messages[0]["content"]
        user_prompt = messages[-1]["content"]

        self.assertIn("MULTI-PART QUESTION HANDLING", system_prompt)
        self.assertIn(
    "Identify every distinct part of the user's question",
    system_prompt
)
        self.assertIn("individual requirements", user_prompt)
        self.assertIn("every part of the original question", user_prompt)

    def test_answer_includes_completeness_instructions(self):
        """Prompt should encourage complete, relevant answers."""

        retrieved_chunks = [
            {
                "text": "Synchronization coordinates processes.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="What is synchronization?"
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "Synchronization coordinates processes. [C1]"
                }
            }
        ) as mock_chat:

            self.pipeline.answer("Explain synchronization.")

        messages = mock_chat.call_args_list[0].kwargs["messages"]

        system_prompt = messages[0]["content"]
        user_prompt = messages[-1]["content"]

        self.assertIn("ANSWER COMPLETENESS", system_prompt)
        self.assertIn("Include all relevant information", system_prompt)
        self.assertIn("Cover all relevant evidence", user_prompt)
        self.assertIn("Avoid unnecessarily short", user_prompt)

    def test_answer_includes_technical_explanation_instructions(self):
        """Prompt should guide clear and accurate technical explanations."""

        retrieved_chunks = [
            {
                "text": "Synchronization coordinates processes.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Explain synchronization."
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "Synchronization coordinates processes. [C1]"
                }
            }
        ) as mock_chat:

            self.pipeline.answer("Explain synchronization.")

        messages = mock_chat.call_args_list[0].kwargs["messages"]

        system_prompt = messages[0]["content"]
        user_prompt = messages[-1]["content"]

        self.assertIn("TECHNICAL EXPLANATION", system_prompt)
        self.assertIn("Break complex processes into logical steps", system_prompt)
        self.assertIn(
    "Preserve important technical terms and their documented definitions",
    system_prompt
)
        self.assertIn("Explain technical concepts clearly", user_prompt)

    def test_answer_includes_structure_and_readability_instructions(self):
        """Prompt should guide clear and well-structured answers."""

        retrieved_chunks = [
            {
                "text": "Step one prepares the data. Step two processes it.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Explain the process."
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "1. Prepare the data. 2. Process it. [C1]"
                }
            }
        ) as mock_chat:

            self.pipeline.answer("Explain the process.")

        messages = mock_chat.call_args_list[0].kwargs["messages"]

        system_prompt = messages[0]["content"]
        user_prompt = messages[-1]["content"]

        self.assertIn(
            "ANSWER STRUCTURE AND READABILITY",
            system_prompt
        )
        self.assertIn(
            "Use numbered lists when explaining sequential steps",
            system_prompt
        )
        self.assertIn(
            "Use tables only when comparing multiple items",
            system_prompt
        )
        self.assertIn(
            "Organize multi-topic answers into clearly defined sections",
            user_prompt
        )
        self.assertIn(
            "Avoid excessive formatting",
            user_prompt
        )

    def test_answer_includes_redundancy_control_instructions(self):
        """Prompt should prevent repetition without losing details."""

        retrieved_chunks = [
            {
                "text": "The system stores documents. It also retrieves documents.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Explain the system."
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "The system stores and retrieves documents. [C1]"
                }
            }
        ) as mock_chat:

            self.pipeline.answer("Explain the system.")

        messages = mock_chat.call_args_list[0].kwargs["messages"]

        system_prompt = messages[0]["content"]
        user_prompt = messages[-1]["content"]

        self.assertIn(
            "REDUNDANCY CONTROL",
            system_prompt
        )
        self.assertIn(
            "Avoid repeating the same factual information",
            system_prompt
        )
        self.assertIn(
            "Preserve distinct details",
            system_prompt
        )
        self.assertIn(
            "Avoid repeating the same facts or explanations",
            user_prompt
        )
        self.assertIn(
            "Keep the answer complete, focused, and free from repetition",
            user_prompt
        )

    def test_answer_includes_answer_length_control_instructions(self):
        """Prompt should adjust answer length to question complexity."""

        retrieved_chunks = [
            {
                "text": "The system processes uploaded documents.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Explain the system."
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "The system processes uploaded documents. [C1]"
                }
            }
        ) as mock_chat:

            self.pipeline.answer("Explain the system.")

        messages = mock_chat.call_args_list[0].kwargs["messages"]

        system_prompt = messages[0]["content"]
        user_prompt = messages[-1]["content"]

        self.assertIn(
            "ANSWER LENGTH CONTROL",
            system_prompt
        )
        self.assertIn(
            "Adjust answer length according to the complexity of the question",
            system_prompt
        )
        self.assertIn(
            "Answer simple questions directly and concisely",
            system_prompt
        )
        self.assertIn(
            "Never omit important evidence just to shorten an answer",
            user_prompt
        )
        self.assertIn(
            "Prioritize clarity, completeness, and relevance over answer length",
            user_prompt
        )

    def test_answer_includes_evidence_based_examples_instructions(self):
        """Prompt should prevent unsupported or fabricated examples."""

        retrieved_chunks = [
            {
                "text": "The system processes uploaded documents.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Explain the system."
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "The system processes uploaded documents. [C1]"
                }
            }
        ) as mock_chat:

            self.pipeline.answer("Explain the system.")

        messages = mock_chat.call_args_list[0].kwargs["messages"]

        system_prompt = messages[0]["content"]
        user_prompt = messages[-1]["content"]

        self.assertIn(
            "EVIDENCE-BASED EXAMPLES",
            system_prompt
        )
        self.assertIn(
            "Use examples only when they are supported by retrieved passages",
            system_prompt
        )
        self.assertIn(
            "Never invent examples and present them as documented facts",
            system_prompt
        )
        self.assertIn(
            "Use examples only when supported by the retrieved documents",
            user_prompt
        )
        self.assertIn(
            "Do not fabricate examples when the documents provide none",
            user_prompt
        )

    def test_answer_includes_conflicting_information_instructions(self):
        """Prompt should handle contradictory document evidence accurately."""

        retrieved_chunks = [
            {
                "text": "The process takes 5 days.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            },
            {
                "text": "The process takes 7 days.",
                "similarity": 0.85,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 15
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="How long does the process take?"
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": (
                        "The document contains conflicting durations: "
                        "5 days [C1] and 7 days [C2]."
                    )
                }
            }
        ) as mock_chat:

            self.pipeline.answer("How long does the process take?")

        messages = mock_chat.call_args_list[0].kwargs["messages"]

        system_prompt = messages[0]["content"]
        user_prompt = messages[-1]["content"]

        self.assertIn(
            "CONFLICTING INFORMATION HANDLING",
            system_prompt
        )
        self.assertIn(
            "Identify contradictions between relevant retrieved passages",
            system_prompt
        )
        self.assertIn(
            "Do not arbitrarily choose one statement as correct",
            system_prompt
        )
        self.assertIn(
            "Present contradictory statements separately with their citations",
            user_prompt
        )
        self.assertIn(
            "Clearly acknowledge conflicts that cannot be resolved",
            user_prompt
        )

    def test_answer_includes_insufficient_evidence_instructions(self):
        """Prompt should handle incomplete document evidence correctly."""

        retrieved_chunks = [
            {
                "text": "The system supports document uploads.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Explain the system and its pricing."
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": (
                        "The system supports document uploads. "
                        "Its pricing is not established by the retrieved passage. [C1]"
                    )
                }
            }
        ) as mock_chat:

            self.pipeline.answer(
                "Explain the system and its pricing."
            )

        messages = mock_chat.call_args_list[0].kwargs["messages"]

        system_prompt = messages[0]["content"]
        user_prompt = messages[-1]["content"]

        self.assertIn(
            "INSUFFICIENT EVIDENCE HANDLING",
            system_prompt
        )
        self.assertIn(
            "Answer every part that is adequately supported",
            system_prompt
        )
        self.assertIn(
            "Do not guess, speculate, or fill information gaps",
            system_prompt
        )
        self.assertIn(
            "Answer all parts that are supported by retrieved evidence",
            user_prompt
        )
        self.assertIn(
            "Distinguish partial evidence from completely missing evidence",
            user_prompt
        )

    def test_answer_includes_final_answer_verification_instructions(self):
        """Prompt should verify answer accuracy before returning."""

        retrieved_chunks = [
            {
                "text": "The system processes uploaded documents.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Explain the system."
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "The system processes uploaded documents. [C1]"
                }
            }
        ) as mock_chat:

            self.pipeline.answer("Explain the system.")

        messages = mock_chat.call_args_list[0].kwargs["messages"]

        system_prompt = messages[0]["content"]
        user_prompt = messages[-1]["content"]

        self.assertIn(
            "FINAL ANSWER VERIFICATION",
            system_prompt
        )
        self.assertIn(
            "Every part of the original question has been addressed",
            system_prompt
        )
        self.assertIn(
            "Every factual claim is supported by retrieved passages",
            system_prompt
        )
        self.assertIn(
            "no citation IDs are fabricated",
            user_prompt
        )
        self.assertIn(
            "Correct identified issues before returning the answer",
            user_prompt
        )

    def test_answer_includes_strict_evidence_verification_instructions(self):
        """Prompt should enforce strict evidence-based answers."""

        retrieved_chunks = [
            {
                "text": "The system processes uploaded documents.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 10
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Explain the system."
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": "The system processes uploaded documents. [C1]"
                }
            }
        ) as mock_chat:

            self.pipeline.answer("Explain the system.")

        messages = mock_chat.call_args_list[0].kwargs["messages"]
        system_prompt = messages[0]["content"]

        self.assertIn(
            "STRICT EVIDENCE VERIFICATION",
            system_prompt
        )

        self.assertIn(
            "Verify that each factual statement is directly supported by retrieved passages",
            system_prompt
        )

        self.assertIn(
            "Never use general knowledge to complete missing document information",
            system_prompt
        )

        self.assertIn(
            "preserve that ambiguity",
            system_prompt
        )

    def test_answer_prevents_unsupported_conclusions(self):
        """Prompt should prevent conclusions beyond document evidence."""

        retrieved_chunks = [
            {
                "text": "The system is designed to reduce processing time.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 11
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Explain the system's results."
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": (
                        "The system is designed to reduce processing time. [C1]"
                    )
                }
            }
        ) as mock_chat:

            self.pipeline.answer("Explain the system's results.")

        messages = mock_chat.call_args_list[0].kwargs["messages"]
        system_prompt = messages[0]["content"]

        self.assertIn(
            "UNSUPPORTED CONCLUSION PREVENTION",
            system_prompt
        )

        self.assertIn(
            "Do not assume that two related facts prove a causal relationship",
            system_prompt
        )

        self.assertIn(
            "Do not assume that a stated objective was successfully achieved",
            system_prompt
        )

        self.assertIn(
            "Never present an unsupported conclusion as a documented fact",
            system_prompt
        )

    def test_answer_includes_confidence_and_uncertainty_instructions(self):
        """Prompt should communicate uncertainty accurately."""

        retrieved_chunks = [
            {
                "text": "The system may improve processing efficiency.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 12
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Does the system improve processing efficiency?"
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": (
                        "The document suggests that the system may "
                        "improve processing efficiency. [C1]"
                    )
                }
            }
        ) as mock_chat:

            self.pipeline.answer(
                "Does the system improve processing efficiency?"
            )

        messages = mock_chat.call_args_list[0].kwargs["messages"]
        system_prompt = messages[0]["content"]

        self.assertIn(
            "CONFIDENCE AND UNCERTAINTY HANDLING",
            system_prompt
        )

        self.assertIn(
            "Match the certainty of every statement to the strength",
            system_prompt
        )

        self.assertIn(
            "Do not invent confidence percentages or numerical certainty scores",
            system_prompt
        )

        self.assertIn(
            "Distinguish between confirmed facts, partially supported",
            system_prompt
        )

        self.assertIn(
            "Do not confuse the absence of retrieved evidence with proof",
            system_prompt
        )

    def test_answer_includes_technical_and_numerical_accuracy_instructions(self):
        """Prompt should prevent fabricated technical details."""

        retrieved_chunks = [
            {
                "text": "The system processes documents using an automated workflow.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 13
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Explain the system's technical specifications."
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": (
                        "The system processes documents using an "
                        "automated workflow. [C1]"
                    )
                }
            }
        ) as mock_chat:

            self.pipeline.answer(
                "Explain the system's technical specifications."
            )

        messages = mock_chat.call_args_list[0].kwargs["messages"]
        system_prompt = messages[0]["content"]

        self.assertIn(
            "TECHNICAL AND NUMERICAL ACCURACY",
            system_prompt
        )

        self.assertIn(
            "Never invent technical specifications, measurements, or numerical values",
            system_prompt
        )

        self.assertIn(
            "Preserve the units, ranges, conditions, and qualifications",
            system_prompt
        )

        self.assertIn(
            "Do not invent algorithms, implementation steps, configurations",
            system_prompt
        )

        self.assertIn(
            "Never present an assumed technical detail as a verified fact",
            system_prompt
        )

    def test_answer_includes_citation_evidence_verification(self):
        """Prompt should verify that citations support factual claims."""

        retrieved_chunks = [
            {
                "text": "The system processes uploaded documents.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 14
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Explain the document processing system."
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            return_value={
                "message": {
                    "content": (
                        "The system processes uploaded documents. [C1]"
                    )
                }
            }
        ) as mock_chat:

            self.pipeline.answer(
                "Explain the document processing system."
            )

        messages = mock_chat.call_args_list[0].kwargs["messages"]
        system_prompt = messages[0]["content"]

        self.assertIn(
            "CITATION EVIDENCE VERIFICATION",
            system_prompt
        )

        self.assertIn(
            "Verify that each citation directly supports the factual claim",
            system_prompt
        )

        self.assertIn(
            "Never assume that a valid citation ID automatically makes",
            system_prompt
        )

        self.assertIn(
            "If no retrieved passage supports a factual claim",
            system_prompt
        )

    @patch("src.model.chat")
    def test_verification_rejects_invalid_citation_ids(self, mock_chat):
        """An invented citation should reject the verified answer."""

        original_answer = "Machine learning is discussed [C1]."

        mock_chat.return_value = {
            "message": {
                "content": "Machine learning is discussed [C99]."
            }
        }

        result = self.pipeline._verify_generated_answer(
            question="What is discussed?",
            generated_answer=original_answer,
            context="[Citation C1]\nMachine learning.",
            valid_citation_ids={"C1"}
        )

        self.assertEqual(result, original_answer)

    def test_answer_ollama_failure(self):
        """Ollama failures should become readable pipeline errors."""

        retrieved_chunks = [
            {
                "text": "Sample supporting content.",
                "similarity": 0.90,
                "sources": [
                    {
                        "source": "sample.pdf",
                        "document_id": "doc1",
                        "page": 1
                    }
                ]
            }
        ]

        with patch.object(
            self.pipeline,
            "rewrite_query",
            return_value="Sample question"
        ), patch.object(
            self.pipeline,
            "retrieve",
            return_value=retrieved_chunks
        ), patch(
            "src.model.chat",
            side_effect=ConnectionError("Ollama unavailable")
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "Answer generation failed"
            ):
                self.pipeline.answer("Sample question")


def passage(text, similarity=0.9, page=1):
    """Build a retrieved passage as returned by retrieve()."""

    return {
        "text": text,
        "similarity": similarity,
        "sources": [{
            "source": "sample.pdf", "document_id": "doc1", "page": page
        }]
    }


def reply(content):
    return {"message": {"content": content}}


class TestResponseOptimization(unittest.TestCase):
    """Fewer model calls, better context and evidence checks."""

    def setUp(self):
        self.pipeline = RAGPipeline.__new__(RAGPipeline)
        self.pipeline.vector_store = MagicMock()

    def ask(self, question, passages, replies, history=None):
        """Answer with mocked retrieval; return the result and calls."""

        with patch.object(
            self.pipeline, "retrieve", return_value=passages
        ), patch(
            "src.model.chat",
            side_effect=[reply(text) for text in replies]
        ) as mock_chat:
            result = self.pipeline.answer(question, history)

        return result, mock_chat.call_args_list

    # ---------------- Model calls ----------------

    def test_supported_answer_needs_one_model_call(self):
        result, calls = self.ask(
            "What is seek time?",
            [passage("Seek time is the time to move the disk arm.")],
            ["Seek time is the time to move the disk arm [C1]."]
        )

        self.assertEqual(len(calls), 1)
        self.assertEqual(result["uncited_sentences"], [])

    def test_unsupported_answer_is_corrected(self):
        result, calls = self.ask(
            "What is seek time?",
            [passage("Seek time is the time to move the disk arm.")],
            [
                "Quantum computers entangle photons remarkably [C1].",
                "Seek time is the time to move the disk arm [C1]."
            ]
        )

        self.assertEqual(len(calls), 2)
        self.assertEqual(
            result["answer"],
            "Seek time is the time to move the disk arm [C1]."
        )

    def test_invented_number_triggers_verification(self):
        _, calls = self.ask(
            "How fast do drives spin?",
            [passage("Common drives spin at 7,200 RPM.")],
            [
                "Common drives spin at 9000 RPM [C1].",
                "Common drives spin at 7200 RPM [C1]."
            ]
        )

        self.assertEqual(len(calls), 2)

    def test_verification_that_does_not_help_is_discarded(self):
        original = "Quantum computers entangle photons remarkably [C1]."

        result, _ = self.ask(
            "What is seek time?",
            [passage("Seek time is the time to move the disk arm.")],
            [original, "Bananas ripen quickly in tropical sunshine [C1]."]
        )

        self.assertEqual(result["answer"], original)

    def test_model_requests_are_bounded_and_consistent(self):
        _, calls = self.ask(
            "What are its disadvantages?",
            [passage("Paging causes fragmentation.")],
            ["What are the disadvantages of paging?",
             "Quantum computers entangle photons remarkably [C1].",
             "Paging causes fragmentation [C1]."],
            [{"role": "user", "content": "What is paging?"}]
        )

        self.assertEqual(len(calls), 3)
        windows = {c.kwargs["options"]["num_ctx"] for c in calls}

        # Different windows would make Ollama reload the model.
        self.assertEqual(windows, {CONTEXT_WINDOW})

        for call in calls:
            self.assertGreater(call.kwargs["options"]["num_predict"], 0)
            self.assertEqual(call.kwargs["keep_alive"], KEEP_ALIVE)

    def test_prompt_leaves_room_for_the_answer(self):
        """A full prompt must fit, or Ollama silently truncates it."""

        _, calls = self.ask(
            "What is paging, and how does it work?",
            [passage(f"{index} " + "word " * 160) for index in range(6)],
            ["The documents do not provide this information."]
        )

        characters = sum(
            len(m["content"]) for m in calls[0].kwargs["messages"]
        )

        # Three characters per token is a pessimistic estimate.
        self.assertLess(
            characters / 3 + MAX_ANSWER_TOKENS, CONTEXT_WINDOW
        )

    def test_system_prompt_does_not_depend_on_the_question(self):
        """Ollama can only reuse a processed prompt that is identical."""

        prompts = [
            self.ask(
                question, [passage(text)], [f"{text} [C1]"]
            )[1][0].kwargs["messages"][0]["content"]
            for question, text in (
                ("What is paging?", "Paging divides memory."),
                ("What is RAID?", "RAID combines disks.")
            )
        ]

        self.assertEqual(prompts[0], prompts[1])

    # ---------------- Evidence checks ----------------

    def check(self, answer, *texts):
        """Return the checked answer and its unsupported sentences."""

        return self.pipeline._check_evidence(answer, [
            {"citation_id": f"C{index}", "excerpt": text}
            for index, text in enumerate(texts, start=1)
        ])[:2]

    def test_invented_sentence_is_removed_without_a_model_call(self):
        result, calls = self.ask(
            "Why does a head crash happen?",
            [passage("The head flies on a thin cushion of air. "
                     "The head may contact the disk surface.")],
            ["- The head flies on a thin cushion of air [C1].\n"
             "- The head may contact the disk surface [C1].\n"
             "- Environmental factors include temperature changes."]
        )

        self.assertEqual(len(calls), 1)
        self.assertEqual(
            result["answer"],
            "- The head flies on a thin cushion of air [C1].\n"
            "- The head may contact the disk surface [C1]."
        )

    def test_citation_variants_are_normalized(self):
        for variant in (
            "[C1, C2]", "[C1][C2]", "[Citation C1, Citation C2]",
            "[C1 and C2]"
        ):
            with self.subTest(variant):
                answer, _ = self.check(
                    f"The platter rotates {variant}.",
                    "The platter rotates.", "The platter rotates fast."
                )
                self.assertEqual(answer, "The platter rotates [C1][C2].")

        answer, _ = self.check(
            "According to Citation C1, the platter rotates.",
            "The platter rotates."
        )
        self.assertIn("According to [C1], the platter", answer)

    def test_missing_citation_is_added(self):
        answer, unsupported = self.check(
            "- SSTF may lead to starvation.",
            "FCFS is simple and fair.",
            "SSTF may lead to starvation of requests."
        )

        self.assertEqual(answer, "- SSTF may lead to starvation [C2].")
        self.assertEqual(unsupported, [])

    def test_wrong_citation_is_corrected(self):
        answer, _ = self.check(
            "SSTF needs 236 cylinders [C1].",
            "FCFS needs 640 cylinders.",
            "SSTF needs 236 cylinders."
        )

        self.assertEqual(answer, "SSTF needs 236 cylinders [C2].")

    def test_source_references_are_not_invented_numbers(self):
        _, unsupported = self.check(
            "The platter rotates, see WEEK-16-UNIT-6.pdf on page 24 [C1].",
            "The platter rotates."
        )

        self.assertEqual(unsupported, [])

    def test_comparison_cites_both_sources(self):
        answer, unsupported = self.check(
            "SSTF needs 236 cylinders compared with 640 for FCFS.",
            "FCFS needs 640 cylinders.",
            "SSTF needs 236 cylinders."
        )

        self.assertEqual(
            answer,
            "SSTF needs 236 cylinders compared with 640 for FCFS [C1][C2]."
        )
        self.assertEqual(unsupported, [])

    def test_uncited_commentary_is_flagged(self):
        comment = "This means that users might notice serious problems."

        _, unsupported = self.check(
            f"SSTF may cause starvation [C1]. {comment}",
            "SSTF may cause starvation."
        )

        self.assertEqual(unsupported, [comment])

    def test_answer_in_another_language_is_kept(self):
        original = "El tiempo de búsqueda mueve el brazo hasta el cilindro."

        result, _ = self.ask(
            "¿Qué es seek time?",
            [passage("Seek time is the time to move the disk arm.")],
            [original, original]
        )

        self.assertEqual(result["answer"], original)

    def test_correct_answer_is_unchanged(self):
        text = (
            "## Seek time\n\n"
            "Seek time moves the arm [C1].\n\n"
            "| A | B |\n"
            "1. **Rotation**:\n"
            "2. The platter rotates [C1][C2].\n"
            "```\nx = 99\n```"
        )

        answer, unsupported = self.check(
            text, "Seek time moves the arm.", "The platter rotates."
        )

        self.assertEqual(answer, text)
        self.assertEqual(unsupported, [])

    def test_limitation_statements_are_accepted(self):
        text = "The documents do not provide information about pricing."

        self.assertEqual(self.check(text, "RAID uses disks."), (text, []))

    def test_pdf_ligatures_match_plain_letters(self):
        _, unsupported = self.check(
            "The file system is defined first [C1].",
            "The \ufb01le system is de\ufb01ned \ufb01rst."
        )

        self.assertEqual(unsupported, [])

    # ---------------- Question analysis ----------------

    def test_split_question(self):
        cases = {
            "What is seek time?": 1,
            "What are the advantages and disadvantages of FCFS?": 1,
            "When the disk spins, what happens to the head?": 1,
            "What is RAID and why is it used?": 2,
            "What is RAID? How is it used?": 2,
            "What is a head crash, why does it happen, "
            "and can it be repaired?": 3,
            "Explain paging, what LOOK does, and what RAID is.": 3
        }

        for question, count in cases.items():
            with self.subTest(question):
                self.assertEqual(
                    len(self.pipeline._split_question(question)), count
                )

    def test_context_dependent_questions(self):
        for question in (
            "Why?", "Give some examples", "What are the disadvantages?",
            "Explain that in more detail", "Which one is faster?",
            "And starvation?", "How does it work and what is RAID?"
        ):
            with self.subTest(question):
                self.assertTrue(
                    self.pipeline._needs_query_rewriting(question)
                )

    def test_self_contained_questions(self):
        for question in (
            "How does paging work?",
            "What is RAID and why is it used?",
            "Name the algorithm that causes starvation",
            "What is this document about RAID?"
        ):
            with self.subTest(question):
                self.assertFalse(
                    self.pipeline._needs_query_rewriting(question)
                )

    def test_history_excludes_references_of_earlier_answers(self):
        from app import chat_with_documents

        with patch("app.rag.answer", return_value={
            "answer": "Paging divides memory [C1].",
            "citations": [{
                "citation_id": "C1", "excerpt": "Raw passage text",
                "similarity": 90.0,
                "sources": [{
                    "source": "a.pdf", "document_id": "d", "page": 1
                }]
            }]
        }):
            _, _, history = chat_with_documents("What is paging?", [])

        self.assertEqual(
            self.pipeline._prepare_chat_history(history)[-1]["content"],
            "Paging divides memory."
        )

    def test_unrelated_history_is_not_sent_for_a_new_topic(self):
        _, calls = self.ask(
            "What is RAID?",
            [passage("RAID combines disks.")],
            ["RAID combines disks [C1]."],
            [{"role": "user", "content": "Explain paging tables"}]
        )

        self.assertEqual(len(calls), 1)
        self.assertNotIn("paging", str(calls[0].kwargs["messages"]))

    def test_every_part_is_listed_for_the_model(self):
        _, calls = self.ask(
            "What is RAID and why is it used?",
            [passage("RAID combines disks.")],
            ["RAID combines disks [C1]."]
        )

        prompt = calls[0].kwargs["messages"][-1]["content"]
        self.assertIn("1. What is RAID\n2. why is it used", prompt)

    # ---------------- Retrieval ----------------

    def retrieve(self, question, results, top_k=4):
        """Retrieve with a fixed result list for every search."""

        self.pipeline.vector_store.search.side_effect = [
            {
                "documents": [[text for text, _, _ in result]],
                "metadatas": [[meta for _, meta, _ in result]],
                "distances": [[distance for _, _, distance in result]]
            }
            for result in results
        ]

        with patch(
            "src.rag_pipeline.generate_query_embedding",
            return_value=[0.1]
        ) as mock_embedding:
            chunks = self.pipeline.retrieve(question, top_k)

        return chunks, [c.args[0] for c in mock_embedding.call_args_list]

    def test_unrelated_topics_are_searched_separately(self):
        meta = {"source": "a.pdf", "page": 1, "chunk_index": 0}
        shared = [(f"filler {i}", meta, 0.1) for i in range(12)]

        chunks, queries = self.retrieve(
            "What is RAID and what is paging?",
            [
                [("RAID passage", meta, 0.2)],
                [("Paging passage", meta, 0.3)],
                shared
            ]
        )

        self.assertEqual(queries, [
            "What is RAID", "what is paging",
            "What is RAID and what is paging?"
        ])
        self.assertEqual(
            [chunk["text"] for chunk in chunks[:2]],
            ["RAID passage", "Paging passage"]
        )
        self.assertLessEqual(len(chunks), 6)

    def test_dependent_parts_use_one_search(self):
        _, queries = self.retrieve(
            "What is RAID and why is it used?", [[]]
        )

        self.assertEqual(len(queries), 1)

    def test_distant_passages_are_dropped(self):
        meta = {"source": "a.pdf", "page": 1, "chunk_index": 0}

        chunks, _ = self.retrieve("What is a head crash?", [[
            ("Head crash", meta, 0.10),
            ("Close", meta, 0.20),
            ("Distant", meta, 0.35)
        ]])

        self.assertEqual(
            [chunk["text"] for chunk in chunks], ["Head crash", "Close"]
        )

    def test_legacy_metadata_without_chunk_index(self):
        """Documents indexed by early versions must stay searchable."""

        chunks, _ = self.retrieve("What is Python?", [[
            ("Python is a language.", {"source": "old.pdf", "page": 1}, 0.2)
        ]])

        self.assertEqual(chunks[0]["sources"][0]["source"], "old.pdf")


class TestStreaming(unittest.TestCase):
    """Show the question at once and the answer as it is written."""

    def setUp(self):
        self.pipeline = RAGPipeline.__new__(RAGPipeline)
        self.pipeline.vector_store = MagicMock()

    def test_answer_is_reported_while_it_is_written(self):
        written = []
        chunks = ["Paging divides ", "", "memory [C1]."]

        with patch.object(
            self.pipeline, "retrieve",
            return_value=[passage("Paging divides memory.")]
        ), patch(
            "src.model.chat",
            return_value=iter([reply(chunk) for chunk in chunks])
        ) as mock_chat:
            result = self.pipeline.answer(
                "What is paging?", on_text=written.append
            )

        self.assertTrue(mock_chat.call_args.kwargs["stream"])
        self.assertEqual(
            written, ["Paging divides ", "Paging divides memory [C1]."]
        )
        self.assertEqual(result["answer"], "Paging divides memory [C1].")

    def test_warm_up_loads_both_models_with_the_same_settings(self):
        with patch(
            "src.rag_pipeline.generate_query_embedding"
        ) as mock_embed, patch(
            "src.model.chat", return_value=reply("")
        ) as mock_chat:
            self.pipeline.warm_up()

        mock_embed.assert_called_once()
        options = mock_chat.call_args.kwargs["options"]

        # Another context size would make Ollama load the model again.
        self.assertEqual(options["num_ctx"], CONTEXT_WINDOW)
        self.assertEqual(options["num_predict"], 1)
        self.assertIn(
            "You are SolveAI",
            mock_chat.call_args.kwargs["messages"][0]["content"]
        )

    def test_warm_up_without_ollama_does_not_fail(self):
        with patch(
            "src.rag_pipeline.generate_query_embedding",
            side_effect=RuntimeError("no Ollama")
        ):
            self.pipeline.warm_up()

    def test_a_correction_is_announced(self):
        checks = []

        with patch.object(
            self.pipeline, "retrieve",
            return_value=[passage("Seek time moves the disk arm.")]
        ), patch(
            "src.model.chat",
            side_effect=[
                iter([reply("Quantum computers entangle photons [C1].")]),
                reply("Seek time moves the disk arm [C1].")
            ]
        ):
            result = self.pipeline.answer(
                "What is seek time?",
                on_text=lambda text: None,
                on_check=lambda: checks.append(True)
            )

        self.assertEqual(checks, [True])
        self.assertEqual(
            result["answer"], "Seek time moves the disk arm [C1]."
        )

    def stream(self, question, history, answer):
        """Run the chat handler the interface uses with a fake pipeline."""

        import app

        with patch.object(app.rag, "answer", side_effect=answer), patch.object(
            app, "REDRAW_SECONDS", 0
        ):
            return list(app.chat_stream(question, history))

    def test_question_appears_first_and_checked_answer_last(self):
        earlier = [{"role": "user", "content": "Hi"}]

        def answer(question, chat_history, on_text, on_check):
            on_text("Draft <img src=x> ![a](y)")
            on_check()
            return {"answer": "Checked [C1].", "citations": []}

        updates = self.stream("  What is paging?  ", earlier, answer)
        first_box, first_chat, first_history = updates[0]

        self.assertEqual(first_box, "")
        self.assertEqual(first_chat[-2]["content"], "What is paging?")
        self.assertIn("Searching", first_chat[-1]["content"])
        self.assertEqual(first_history, earlier)

        for _, chat, history in updates[1:-1]:
            self.assertNotIn("<img", chat[-1]["content"])
            self.assertNotIn("![", chat[-1]["content"])
            self.assertEqual(history, earlier)

        _, chat, history = updates[-1]
        self.assertTrue(chat[-1]["content"].startswith("Checked [C1]."))
        self.assertEqual(history, chat)
        self.assertEqual(len(history), 3)

    def test_failure_gives_the_question_back(self):
        def answer(question, chat_history, on_text, on_check):
            on_text("Half an answ")
            raise RuntimeError("Could not connect to Ollama.")

        updates = self.stream("What is paging?", [], answer)
        box, chat, history = updates[-1]

        self.assertEqual(box, "What is paging?")
        self.assertIn("Ollama is not running", chat[-1]["content"])
        self.assertNotIn("Half an answ", chat[-1]["content"])
        self.assertEqual(history, [])

    def test_page_script_targets_the_chat(self):
        import app

        ids = [
            block.elem_id for block in app.demo.blocks.values()
            if type(block).__name__ == "Chatbot"
        ]

        self.assertEqual(ids, ["chatbot"])
        self.assertIn("#chatbot", app.PAGE_SCRIPT)

    def test_empty_question_changes_nothing(self):
        self.assertEqual(
            self.stream("  ", [], AssertionError), [("  ", [], [])]
        )


class TestInterface(unittest.TestCase):
    """References, citations and empty screens."""

    CITATION = {
        "citation_id": "C2",
        "excerpt": "Head <b>crash</b>\n\n$$x$$ ![a](http://evil/x.png)",
        "similarity": 78.6,
        "sources": [
            {"source": "os.pdf", "document_id": "abcdef123456", "page": 7},
            {"source": "copy.pdf", "page": 2}
        ]
    }

    def test_screen_readers_hear_results_once(self):
        import app

        announced = [
            block for block in app.demo.blocks.values()
            if "announce" in (getattr(block, "elem_classes", None) or [])
        ]

        self.assertEqual(len(announced), 1)

        for needed in (
            "setAttribute('aria-live', 'off')",
            "Show source ",
            "startsWith('common.')",
            ".announce, .confirm",
            "pointer: fine"
        ):
            self.assertIn(needed, app.PAGE_SCRIPT)

    def test_both_confirmations_offer_a_safe_choice(self):
        import app

        safe = {
            block.value for block in app.demo.blocks.values()
            if "safe" in (getattr(block, "elem_classes", None) or [])
        }

        self.assertEqual(safe, {"Keep conversation", "Keep document"})
        self.assertIn("button.safe", app.PAGE_SCRIPT)

    def test_each_source_is_a_closed_block(self):
        import app

        block = app.format_reference(self.CITATION)

        self.assertTrue(block.startswith('<details class="source">'))
        self.assertIn(
            "<summary>[C2] os.pdf, page 7 (+1 more)</summary>", block
        )
        self.assertIn("Search match: 79%", block)
        self.assertIn("os.pdf (ID abcdef12), page 7", block)
        self.assertIn("copy.pdf, page 2", block)

        # A blank line would end the HTML block and expose the rest.
        self.assertNotIn("\n\n", block)

        for unsafe in ("<b>", "![", "$$"):
            self.assertNotIn(unsafe, block)

    def test_unreadable_pdf_bullets_are_replaced(self):
        import app

        self.assertEqual(app.as_html("\uf0a7 Seek time"), "\u2022 Seek time")

    def test_references_stay_out_of_the_conversation_memory(self):
        import app

        reply_text = app.format_reply({
            "answer": "Heads can crash [C2].",
            "citations": [self.CITATION]
        })

        self.assertEqual(
            RAGPipeline._prepare_chat_history(
                [{"role": "assistant", "content": reply_text}]
            )[0]["content"],
            "Heads can crash."
        )

    def test_starter_questions_need_documents(self):
        import app

        for choices, shown in (([], False), ([("a.pdf", "d")], True)):
            with self.subTest(shown), patch.object(
                app, "get_document_choices", return_value=choices
            ):
                starters, notice, scope = app.chat_empty_state()
                self.assertEqual(starters["visible"], shown)
                self.assertEqual(notice["visible"], not shown)
                self.assertEqual(scope["visible"], shown)
                self.assertEqual(scope["value"], "")

    def test_enter_sends_and_the_page_has_a_heading(self):
        import app

        blocks = list(app.demo.blocks.values())
        question = [
            block for block in blocks
            if getattr(block, "placeholder", "") == "Ask about your PDFs..."
        ][0]

        # Gradio only submits on Enter when the box starts with one line.
        self.assertEqual(question.lines, 1)
        self.assertTrue(any(
            "<h1>SolveAI</h1>" in str(getattr(block, "value", ""))
            for block in blocks
        ))


PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Other tests must behave the same whether or not the model was downloaded.
REAL_MODEL_DIR = claim_check.MODEL_DIR
claim_check.MODEL_DIR = Path(TEST_DATABASE) / "no-model"


class TestLimits(unittest.TestCase):
    """Very large documents, very long questions and incomplete records."""

    def store(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)

        with patch("src.vector_store.CHROMA_PATH", folder.name):
            return VectorStore()

    def add(self, store, count):
        store.add_documents(
            [f"chunk {number}" for number in range(count)],
            [[1.0, 0.0]] * count,
            [{"source": "big.pdf", "document_id": "big", "page": 1}] * count,
            [str(number) for number in range(count)]
        )

    def test_document_larger_than_one_database_write(self):
        store = self.store()

        with patch.object(store.client, "get_max_batch_size", return_value=4):
            self.add(store, 11)

        self.assertEqual(store.count_documents(), 11)

    def test_failed_write_leaves_nothing_behind(self):
        store = self.store()
        collection = store.collection
        real_upsert = collection.upsert
        calls = []

        def failing(**batch):
            calls.append(batch)

            if len(calls) == 3:
                raise RuntimeError("disk full")

            real_upsert(**batch)

        with patch.object(
            store.client, "get_max_batch_size", return_value=4
        ), patch.object(collection, "upsert", side_effect=failing):
            with self.assertRaisesRegex(RuntimeError, "disk full"):
                self.add(store, 11)

        self.assertEqual(store.count_documents(), 0)
        self.assertFalse(store.document_exists("big"))

    def test_question_with_very_many_parts_is_bounded(self):
        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.vector_store = MagicMock()
        question = " ".join(f"What is topic{n}?" for n in range(60))

        with patch.object(
            pipeline, "_search_passages",
            side_effect=lambda query, count: [{
                "text": query, "source": "a.pdf", "document_id": "a",
                "page": 1, "similarity": 0.9
            }]
        ) as search:
            passages = pipeline.retrieve(question)

        self.assertEqual(search.call_count, MAX_SEARCHED_TOPICS + 1)
        self.assertLessEqual(len(passages), MAX_SEARCHED_TOPICS)

    def test_question_without_words_is_not_sent_to_the_model(self):
        pipeline = RAGPipeline.__new__(RAGPipeline)

        for question in ("???", "...", "!"):
            with self.subTest(question):
                with self.assertRaisesRegex(ValueError, "in words"):
                    pipeline.answer(question)

    def test_source_without_a_page_number(self):
        import app

        block = app.format_reference({
            "citation_id": "C1", "excerpt": "Old notes", "similarity": 70.0,
            "sources": [{"source": "old.pdf", "page": None}]
        })

        self.assertIn("<summary>[C1] old.pdf</summary>", block)
        self.assertNotIn("None", block)


class TestKeywordSearch(unittest.TestCase):
    """Passages found by their exact words, such as rows of a table."""

    PAGES = [
        "Course Name Teaching Hours Credits Assigned TH PR Total\n"
        "2413CEC4T2 Data Structures Essentials 3 -- 3",
        "Advanced data and structures of management, with many structures.",
        "A list of reference books about machine learning and machine "
        "learning algorithms for machine learning courses.",
        "Credits Assigned: 2413CEC6T1 Machine Learning 3 -- 3",
        "Paging divides memory into frames."
    ]

    def rank(self, question):
        return keyword_ranking(question, self.PAGES, 3)

    def test_table_row_is_found_first(self):
        self.assertEqual(self.rank("How many credits is Data Structures?")[0], 0)

    def test_all_the_words_beat_one_word_repeated(self):
        self.assertEqual(
            self.rank("How many credits is Machine Learning?")[0], 3
        )

    def test_a_code_is_enough_by_itself(self):
        self.assertEqual(self.rank("Which subject is 2413CEC4T2?"), [0])

    def test_questions_about_something_else_match_nothing(self):
        for question in (
            "What is the capital of France?",
            "How many credits is Quantum Gravity?",
            "What is paging?",
            "???"
        ):
            with self.subTest(question):
                self.assertEqual(self.rank(question), [])

    def test_no_documents(self):
        self.assertEqual(keyword_ranking("data structures", [], 3), [])

    def retrieve(self, question, semantic):
        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.vector_store = MagicMock()
        pipeline.vector_store.all_chunks.return_value = [
            (text, {"source": "s.pdf", "document_id": "d", "page": number})
            for number, text in enumerate(self.PAGES, start=1)
        ]

        with patch.object(
            pipeline, "_search_passages", return_value=semantic
        ):
            return pipeline.retrieve(question)

    def found_by_meaning(self, count):
        return [
            {
                "text": f"Related passage {number}", "source": "s.pdf",
                "document_id": "d", "page": 50 + number, "similarity": 0.8
            }
            for number in range(count)
        ]

    def test_exact_matches_are_added_without_losing_the_others(self):
        passages = self.retrieve(
            "How many credits is Data Structures?", self.found_by_meaning(4)
        )

        self.assertEqual(passages[0]["sources"][0]["page"], 1)
        self.assertIsNone(passages[0]["similarity"])
        self.assertEqual(
            [p["text"] for p in passages if p["similarity"]],
            [f"Related passage {number}" for number in range(4)]
        )
        self.assertLessEqual(len(passages), MAX_SEARCHED_TOPICS)

    def test_exact_match_is_used_when_meaning_finds_nothing(self):
        passages = self.retrieve("Which subject is 2413CEC4T2?", [])

        self.assertEqual(len(passages), 1)

    def test_a_passage_found_both_ways_appears_once(self):
        same = self.found_by_meaning(1)
        same[0].update(text=self.PAGES[0], page=1)

        passages = self.retrieve("How many credits is Data Structures?", same)

        texts = [p["text"] for p in passages]
        self.assertEqual(len(texts), len(set(texts)))
        self.assertEqual(len(passages[0]["sources"]), 1)


class TestStalledModel(unittest.TestCase):
    """A model that stops responding must not leave the user waiting."""

    def test_request_gives_up_with_a_clear_message(self):
        with socket.socket() as silent:
            silent.bind(("127.0.0.1", 0))
            silent.listen()
            client = ollama.Client(
                host=f"127.0.0.1:{silent.getsockname()[1]}", timeout=0.3
            )
            pipeline = RAGPipeline.__new__(RAGPipeline)

            with patch("src.model.chat", client.chat), patch.object(
                pipeline, "retrieve",
                return_value=[passage("Paging divides memory.")]
            ):
                for on_text in (None, lambda text: None):
                    with self.subTest(streaming=on_text is not None):
                        with self.assertRaisesRegex(
                            RuntimeError, "did not respond within"
                        ):
                            pipeline.answer("What is paging?", on_text=on_text)

    def test_the_real_client_has_a_limit(self):
        self.assertEqual(model.client._client.timeout.read, OLLAMA_TIMEOUT)

    def test_the_chat_explains_what_happened(self):
        import app

        message = app.get_user_error_message(RuntimeError(
            "Answer generation failed: The model did not respond within "
            "120 seconds."
        ))

        self.assertIn("did not respond in time", message)


class TestVagueFollowUps(unittest.TestCase):

    def test_questions_that_point_back_are_recognised(self):
        for question in (
            "Which one matters most?", "Is the second one faster?",
            "Which of these is best?", "What about the other one?"
        ):
            with self.subTest(question):
                self.assertTrue(
                    RAGPipeline._needs_query_rewriting(question)
                )

    def test_a_full_question_is_left_alone(self):
        self.assertFalse(
            RAGPipeline._needs_query_rewriting("What is one time pad?")
        )


class TestSurroundingText(unittest.TestCase):
    """Tables and lists split between two passages stay together."""

    CHUNKS = [
        (text, {"source": "a.pdf", "document_id": "d", "page": page,
                "chunk_index": index})
        for text, page, index in (
            ("Criterion Weight Outcome 25 percent and also the shared words "
             "here", 4, 0),
            ("and also the shared words here Reality test 5 percent", 4, 1),
            ("A different page altogether", 5, 0)
        )
    ]

    def extend(self, index):
        text, metadata = self.CHUNKS[index]
        passages = [{"text": text, **metadata}]
        RAGPipeline.__new__(RAGPipeline)._add_surrounding_text(
            passages, self.CHUNKS
        )
        return passages[0]["text"]

    def test_both_halves_are_given_without_repetition(self):
        whole = (
            "Criterion Weight Outcome 25 percent and also the shared words "
            "here Reality test 5 percent"
        )

        self.assertEqual(self.extend(0), whole)
        self.assertEqual(self.extend(1), whole)

    def test_other_pages_are_not_added(self):
        self.assertEqual(self.extend(2), "A different page altogether")

    def test_only_the_best_passages_are_extended(self):
        passages = [
            {"text": "x", "document_id": "d", "page": 9, "chunk_index": 0}
        ] * NEIGHBOUR_PASSAGES + [
            {"text": self.CHUNKS[0][0], **self.CHUNKS[0][1]}
        ]
        RAGPipeline.__new__(RAGPipeline)._add_surrounding_text(
            passages, self.CHUNKS
        )

        self.assertEqual(passages[-1]["text"], self.CHUNKS[0][0])


class TestDocumentChoice(unittest.TestCase):
    """Answering from one chosen document."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)

        with patch("src.vector_store.CHROMA_PATH", folder.name):
            self.pipeline = RAGPipeline.__new__(RAGPipeline)
            self.pipeline.vector_store = VectorStore()

        self.pipeline.vector_store.add_documents(
            ["Paging divides memory.", "Zebra crossings have stripes.",
             "Old notes about paging."],
            [[1.0, 0.0], [1.0, 0.1], [1.0, 0.2]],
            [
                {"source": "os.pdf", "document_id": "os", "page": 1},
                {"source": "road.pdf", "document_id": "road", "page": 1},
                {"source": "old.pdf", "page": 1}
            ],
            ["1", "2", "3"]
        )

    def retrieve(self, document_id):
        with patch(
            "src.rag_pipeline.generate_query_embedding",
            return_value=[1.0, 0.0]
        ):
            return {
                passage["source"]
                for passage in self.pipeline.retrieve(
                    "What is paging?", document_id=document_id
                )
            }

    def test_only_the_chosen_document_is_searched(self):
        self.assertEqual(len(self.retrieve(None)), 3)
        self.assertEqual(self.retrieve("road"), {"road.pdf"})
        self.assertEqual(self.retrieve("legacy:old.pdf"), {"old.pdf"})

    def test_summaries_respect_the_choice(self):
        store = self.pipeline.vector_store

        self.assertEqual(len(store.all_chunks("os")), 1)
        self.assertEqual(len(store.all_chunks()), 3)

    def test_the_choice_reaches_the_pipeline(self):
        import app

        with patch.object(app.rag, "answer", return_value={
            "answer": "Yes.", "citations": []
        }) as answer:
            list(app.chat_stream("What is paging?", [], "os"))

        self.assertEqual(answer.call_args.kwargs["document_id"], "os")

        with patch.object(app.rag, "answer", return_value={
            "answer": "Yes.", "citations": []
        }) as answer:
            list(app.chat_stream("What is paging?", [], ""))

        self.assertNotIn("document_id", answer.call_args.kwargs)


class TestSetup(unittest.TestCase):
    """The checks behind run.sh, and the files that pin versions."""

    def setUp(self):
        from scripts import check_setup

        self.check = check_setup
        self.pins = check_setup.pinned_packages(
            PROJECT_ROOT / "requirements.txt"
        )

    def test_every_requirement_is_locked_at_the_same_version(self):
        locked = {
            name.lower().replace("_", "-"): version
            for name, version in self.check.pinned_packages(
                PROJECT_ROOT / "constraints.txt"
            )
        }

        self.assertTrue(self.pins)

        for name, version in self.pins:
            with self.subTest(name):
                self.assertEqual(locked.get(name.lower()), version)

    def test_missing_and_different_packages_are_reported(self):
        problems = self.check.package_problems([
            ("gradio", "0.0.1"), ("no-such-package-solveai", "1.0")
        ])

        self.assertIn("needs 0.0.1", problems[0])
        self.assertIn("not installed", problems[1])
        self.assertEqual(self.check.package_problems(self.pins), [])

    def test_busy_port_is_noticed(self):
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            port = server.getsockname()[1]
            server.listen()
            self.assertTrue(self.check.port_in_use(port))

        self.assertFalse(self.check.port_in_use(port))

    def test_models_are_found_with_or_without_latest(self):
        self.assertEqual(
            self.check.missing_models(
                ["qwen2.5:3b", "nomic-embed-text:latest"],
                ["qwen2.5:3b", "nomic-embed-text", "other"]
            ),
            ["other"]
        )

    def test_missing_packages_give_a_readable_message(self):
        """What someone sees when they run app.py with the wrong Python."""

        result = subprocess.run(
            [
                sys.executable, "-c",
                "import sys; sys.modules['gradio'] = None; import app"
            ],
            cwd=PROJECT_ROOT, capture_output=True, text=True
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("./run.sh", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


class TestClaimCheck(unittest.TestCase):
    """Statements that reverse what their source says."""

    CITATIONS = [{
        "citation_id": "C1",
        "excerpt": (
            "SSTF may lead to starvation if a constant stream of requests "
            "arrives for the same area of the disk."
        )
    }]

    def remove(self, answer, wrong):
        with patch.object(claim_check, "available", return_value=True), \
                patch.object(
                    claim_check, "contradicts",
                    side_effect=lambda claim, passages: wrong in claim
                ):
            return RAGPipeline._remove_contradictions(answer, self.CITATIONS)

    def test_contradicted_sentence_is_removed_and_reported(self):
        answer = self.remove(
            "- SSTF may cause starvation [C1].\n"
            "- SSTF never makes requests wait [C1].", "never"
        )

        self.assertEqual(
            answer,
            "- SSTF may cause starvation [C1].\n\n_One statement was "
            "removed for disagreeing with the cited source._"
        )

    def test_nothing_left_says_so(self):
        answer = self.remove("SSTF never makes requests wait. [C1]", "never")

        self.assertIn("disagreed with the sources", answer)

    def test_untouched_answers_keep_their_layout(self):
        answer = "## SSTF\n\n- SSTF may cause starvation. [C1]"

        self.assertEqual(self.remove(answer, "never"), answer)

    def test_without_the_model_nothing_changes(self):
        answer = "SSTF never makes requests wait [C1]."

        self.assertFalse(claim_check.available())
        self.assertFalse(claim_check.contradicts(answer, ["x"]))
        self.assertEqual(
            RAGPipeline._remove_contradictions(answer, self.CITATIONS), answer
        )

    def test_download_rejects_an_unexpected_file(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
            claim_check, "MODEL_DIR", Path(folder)
        ), patch.object(
            claim_check.urllib.request, "urlopen",
            return_value=io.BytesIO(b"something else")
        ):
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                claim_check.download()

            self.assertFalse(claim_check.available())

    @unittest.skipUnless(
        all((REAL_MODEL_DIR / name).is_file() for name in claim_check.FILES),
        "checking model not downloaded"
    )
    def test_model_tells_a_reversed_statement_from_a_true_one(self):
        source = [self.CITATIONS[0]["excerpt"]]

        with patch.object(claim_check, "MODEL_DIR", REAL_MODEL_DIR):
            self.assertTrue(claim_check.contradicts(
                "SSTF does not lead to starvation.", source
            ))
            self.assertFalse(claim_check.contradicts(
                "SSTF may cause starvation.", source
            ))


SCAN_PAGE = (
    "Advantages-\nIt does not lead to starvation.\nDisadvantages-\n"
    "It causes long waiting time for cylinders just visited.\n"
    "SCAN Disk Scheduling Algorithm-\n40 Lecture: Disk Scheduling"
)
SSTF_PAGE = (
    "SSTF Disk Scheduling Algorithm-\n32\nDisadvantages-\n"
    "Requests far from the head might starve."
)
CSCAN_PAGE = (
    "It causes more seek movements than the SCAN Algorithm.\n"
    "C-SCAN Disk Scheduling Algorithm-\n47 Lecture: CSCAN"
)


class TestTopics(unittest.TestCase):
    """Titles of passages, and keeping similar topics apart."""

    def keep(self, question, *pages):
        passages = [{"text": page} for page in pages]

        return [item["text"] for item in drop_other_topics(question, passages)]

    def test_heading_at_the_top_or_bottom_of_a_page(self):
        cases = {
            SSTF_PAGE: "SSTF Disk Scheduling Algorithm",
            SCAN_PAGE: "SCAN Disk Scheduling Algorithm",
            "RAID(Con.)\n80\nSeveral disks work together.": "RAID(Con.)",
            "a sentence that just runs on and on.": None,
            "Head at 53 98 183 37 122": None,
            "Advantages-\nit is simple.": None
        }

        for text, heading in cases.items():
            with self.subTest(text[:30]):
                self.assertEqual(find_heading(text), heading)

    def test_named_topics(self):
        self.assertEqual(named_topics("C-SCAN Disk Scheduling"), {"C-SCAN"})
        self.assertEqual(named_topics("CHAPTER OBJECTIVES"), set())
        self.assertEqual(named_topics(None), set())

    def test_passages_about_other_topics_are_dropped(self):
        pages = (SSTF_PAGE, SCAN_PAGE, CSCAN_PAGE)

        self.assertEqual(
            self.keep("What are the disadvantages of sstf?", *pages),
            [SSTF_PAGE]
        )
        self.assertEqual(
            self.keep("What are the disadvantages of SCAN?", *pages),
            [SCAN_PAGE]
        )
        self.assertEqual(
            self.keep("What is C-SCAN?", *pages), [CSCAN_PAGE]
        )

    def test_comparisons_and_unknown_topics_keep_everything(self):
        pages = (SSTF_PAGE, SCAN_PAGE)

        for question in (
            "How does SSTF differ from SCAN?",
            "Is SSTF better than the other algorithms?",
            "What is paging?",
            # An ordinary word unless written as a name.
            "Why should we scan the disk?"
        ):
            with self.subTest(question):
                self.assertEqual(self.keep(question, *pages), list(pages))


class TestOverview(unittest.TestCase):
    """Questions about the documents as a whole."""

    def setUp(self):
        self.pipeline = RAGPipeline.__new__(RAGPipeline)
        self.pipeline.vector_store = MagicMock()
        self.pipeline.vector_store.all_chunks.return_value = [
            (
                f"Topic {page} explains one part of operating systems in "
                "enough words to count as a real passage of the notes, "
                "with several more words added to make it long enough.",
                {"source": "os.pdf", "document_id": "d", "page": page}
            )
            for page in range(1, 41)
        ]

    def test_which_questions_are_about_the_whole_document(self):
        for question in (
            "Summarize the key points.",
            "Explain the main concept in simple terms.",
            "What are the important techniques?",
            "Give me a summary of this PDF"
        ):
            with self.subTest(question):
                self.assertTrue(is_overview_question(question))

        for question in (
            "Summarize the SSTF algorithm",
            "What are the important techniques of RAID?",
            "What is seek time?"
        ):
            with self.subTest(question):
                self.assertFalse(is_overview_question(question))

    def test_samples_cover_every_part_of_every_document(self):
        chunks = self.pipeline.vector_store.all_chunks() + [
            (
                "A second file about networking with plenty of words so that "
                "it is treated as prose by the sampler and not a title, "
                "since short slides are skipped on purpose.",
                {"source": "net.pdf", "document_id": "e", "page": 1}
            )
        ]

        passages = sample_passages(chunks, 8)
        pages = [item["sources"][0]["page"] for item in passages[:-1]]

        self.assertEqual(passages[-1]["sources"][0]["source"], "net.pdf")
        self.assertLess(pages[0], 11)
        self.assertGreater(pages[-1], 30)

    def test_exercises_and_title_slides_are_not_sampled(self):
        passages = sample_passages([
            ("Previous Year Questions " + "explain this topic " * 20,
             {"source": "a.pdf", "page": 1}),
            ("Unit 6 Disk", {"source": "a.pdf", "page": 2}),
            ("Paging divides memory into frames " * 6,
             {"source": "a.pdf", "page": 3})
        ], 3)

        self.assertEqual(
            [item["sources"][0]["page"] for item in passages], [3]
        )

    def summarize(self, replies, **options):
        with patch.object(self.pipeline, "retrieve") as mock_retrieve, patch(
            "src.model.chat", side_effect=replies
        ) as mock_chat:
            result = self.pipeline.answer(
                "Summarize the key points.", **options
            )

        mock_retrieve.assert_not_called()
        return result, mock_chat.call_args_list

    def test_every_stretch_gets_its_own_cited_bullet(self):
        result, calls = self.summarize(
            [reply(f"- Part {word} teaches scheduling [C99].") for word in (
                "one", "two", "three", "four", "five", "six", "seven"
            )]
        )
        lines = result["answer"].splitlines()

        self.assertEqual(len(calls), 7)
        self.assertEqual(len(lines), 7)

        # The pipeline cites what each sentence was written from.
        self.assertEqual(lines[0], "- Part one teaches scheduling [C1][C2].")
        self.assertNotIn("[C99]", result["answer"])
        cited = set(re.findall(r"C\d+", result["answer"]))
        self.assertEqual(
            {item["citation_id"] for item in result["citations"]}, cited
        )
        self.assertIsNone(result["citations"][0]["similarity"])

    def test_unusable_section_sentences_are_left_out(self):
        result, _ = self.summarize([
            reply("It covers memory."),
            reply("It lists 999999 devices."),
            reply("The passages do not provide this information."),
            reply("This one was cut off before the"),
            reply("It covers files."),
            reply(""),
            reply("")
        ])

        self.assertEqual(len(result["answer"].splitlines()), 2)

    def test_summary_is_shown_without_a_similarity_score(self):
        import app

        with patch.object(app.rag, "answer", return_value={
            "answer": "Paging [C1].",
            "citations": [{
                "citation_id": "C1", "excerpt": "Paging", "similarity": None,
                "sources": [{"source": "a.pdf", "page": 1}]
            }]
        }):
            content = app.chat_with_documents("Summarize", [])[1][-1][
                "content"
            ]

        self.assertIn("<blockquote>Paging</blockquote>", content)
        self.assertNotIn("similarity", content)


class TestMissingDetails(unittest.TestCase):
    """Do not let the model make up a detail the documents never mention."""

    def test_claims_about_an_unmentioned_detail_are_removed(self):
        pipeline = RAGPipeline.__new__(RAGPipeline)
        citations = [{"excerpt": "RAID 5 uses less redundancy."}]
        details = pipeline._missing_details(
            "What is the cost of RAID?", citations
        )

        answer = pipeline._remove_claims_about(
            "RAID uses disks. This raises the initial cost [C1].", details
        )

        self.assertEqual(
            answer,
            "The uploaded documents do not mention cost.\n\nRAID uses disks."
        )
        self.assertEqual(
            pipeline._remove_claims_about("It is expensive.", details),
            "The uploaded documents do not mention cost."
        )

    def test_mentioned_details_are_left_alone(self):
        self.assertEqual(
            RAGPipeline._missing_details(
                "How much does it cost?", [{"excerpt": "Low price media."}]
            ),
            []
        )


def pdf_bytes(*page_texts):
    """Build a minimal PDF with one line of text per page."""

    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"
    ]
    page_ids = []

    for text in page_texts:
        content = f"BT /F1 12 Tf 40 700 Td ({text}) Tj ET".encode()
        objects.append(
            b"<</Length %d>>stream\n%s\nendstream" % (len(content), content)
        )
        objects.append(
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]"
            b"/Resources<</Font<</F1 3 0 R>>>>/Contents %d 0 R>>"
            % len(objects)
        )
        page_ids.append(len(objects))

    objects[1] = b"<</Type/Pages/Count %d/Kids[%s]>>" % (
        len(page_ids), b" ".join(b"%d 0 R" % number for number in page_ids)
    )

    result = b"%PDF-1.4\n"
    offsets = []

    for number, content in enumerate(objects, start=1):
        offsets.append(len(result))
        result += b"%d 0 obj\n%s\nendobj\n" % (number, content)

    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    size = len(objects) + 1

    return result + (
        b"xref\n0 %d\n0000000000 65535 f \n%s"
        b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF"
        % (size, table, size, len(result))
    )


class TestInputSafety(unittest.TestCase):
    """Uploads, limits and text that comes from untrusted PDFs."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def save(self, content, name="notes.pdf"):
        path = self.folder / name
        path.write_bytes(content)
        return path

    def encrypted(self, password, algorithm="RC4-128"):
        writer = PdfWriter(
            clone_from=PdfReader(io.BytesIO(pdf_bytes("Paging notes")))
        )
        writer.encrypt(password, "owner", algorithm=algorithm)
        output = io.BytesIO()
        writer.write(output)
        return output.getvalue()

    # ---------------- Reading PDFs ----------------

    def test_pdf_with_minor_format_errors_is_read(self):
        path = self.save(b"\n\n" + pdf_bytes("Paging notes"))

        self.assertEqual(load_pdf(path)[0]["text"], "Paging notes")

    def test_corrupted_pdf_is_still_rejected(self):
        for content in (
            b"not a pdf", pdf_bytes("Paging notes")[:150]
        ):
            with self.subTest(content[:9]), self.assertRaises(ValueError):
                load_pdf(self.save(content))

    def test_pdf_with_empty_password_is_read(self):
        path = self.save(self.encrypted(""))

        self.assertEqual(load_pdf(path)[0]["text"], "Paging notes")

    def test_aes_encrypted_pdfs_behave_the_same(self):
        for algorithm in ("AES-128", "AES-256"):
            with self.subTest(algorithm):
                path = self.save(self.encrypted("", algorithm))
                self.assertEqual(load_pdf(path)[0]["text"], "Paging notes")

                path = self.save(self.encrypted("secret", algorithm))

                with self.assertRaisesRegex(ValueError, "password-protected"):
                    load_pdf(path)

    def test_pdf_with_real_password_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "password-protected"):
            load_pdf(self.save(self.encrypted("secret")))

    def test_pdf_size_and_page_limits(self):
        path = self.save(pdf_bytes("One", "Two", "Three"))

        with patch("src.document_loader.MAX_PDF_PAGES", 2):
            with self.assertRaisesRegex(ValueError, "3 pages"):
                load_pdf(path)

        with patch("src.document_loader.MAX_PDF_SIZE_MB", 0.0001):
            with self.assertRaisesRegex(ValueError, "larger than"):
                load_pdf(path)

    # ---------------- Questions and settings ----------------

    def test_overlong_question_is_rejected_before_any_work(self):
        import app

        with patch.object(app.rag, "retrieve") as mock_retrieve:
            question, shown, history = app.chat_with_documents(
                "a" * (MAX_QUESTION_LENGTH + 1), []
            )

        mock_retrieve.assert_not_called()
        self.assertIn("Please shorten", shown[-1]["content"])
        self.assertEqual(len(question), MAX_QUESTION_LENGTH + 1)
        self.assertEqual(history, [])

    def test_settings_validation(self):
        cases = {
            ("KEEP_ALIVE", "1h30m"): True,
            ("KEEP_ALIVE", "-1m"): True,
            ("KEEP_ALIVE", "banana"): False,
            ("KEEP_ALIVE", "30"): False,
            ("TOP_K", "6"): True,
            ("TOP_K", "500"): False,
            ("MAX_PDF_PAGES", "0"): False
        }

        # Validation runs on import, so each case needs a new process.
        processes = {
            case: subprocess.Popen(
                [sys.executable, "-c", "import config"],
                cwd=PROJECT_ROOT,
                env={**os.environ, case[0]: case[1]},
                stderr=subprocess.PIPE
            )
            for case in cases
        }

        for case, process in processes.items():
            process.communicate()

            with self.subTest(case):
                self.assertEqual(process.returncode == 0, cases[case])

    # ---------------- Privacy ----------------

    def test_tests_do_not_use_the_real_database(self):
        import config

        self.assertEqual(
            Path(config.CHROMA_PATH), Path(TEST_DATABASE).resolve()
        )

    def test_browser_keeps_no_history_of_questions(self):
        import app

        self.assertFalse(app.LAUNCH_OPTIONS["run_history"])
        self.assertIn("Content-Security-Policy", app.LAUNCH_OPTIONS["head"])

    def test_database_runs_inside_the_app_not_as_a_server(self):
        """The known ChromaDB advisories concern its server."""

        source = (PROJECT_ROOT / "src" / "vector_store.py").read_text()

        self.assertIn("chromadb.PersistentClient(", source)
        self.assertNotIn("HttpClient", source)
        self.assertIn(
            'server_name="127.0.0.1"',
            (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        )

    def test_usage_reporting_is_disabled(self):
        import app
        from gradio.analytics import analytics_enabled

        self.assertFalse(analytics_enabled())
        self.assertFalse(app.demo.analytics_enabled)

    def test_pdf_text_and_answers_cannot_embed_images(self):
        import app

        attack = (
            "![x](http://evil.example/a.png) "
            "<img src=http://evil.example/b.png>"
        )

        with patch.object(app.rag, "answer", return_value={
            "answer": f"**Bold** fact [C1]. {attack}",
            "citations": [{
                "citation_id": "C1", "excerpt": attack, "similarity": 90.0,
                "sources": [{
                    "source": "![x](y).pdf", "document_id": "d", "page": 1
                }]
            }]
        }):
            content = app.chat_with_documents("Question?", [])[1][-1][
                "content"
            ]

        self.assertNotIn("<img", content)
        self.assertNotIn("![", content)
        self.assertIn("**Bold** fact [C1].", content)

    def test_escaped_text_still_reads_the_same(self):
        import app

        for text in (
            "5 * 3 < 20 & [a_b] costs $4 #1 `x` C:\\dir",
            "See http://a_b.example/x.png or www.example.com",
            "1. First", "- item", "# Heading"
        ):
            with self.subTest(text):
                shown = re.sub(r"\\(.)", r"\1", app.show_as_text(text))
                self.assertEqual(app.html.unescape(shown), text)

    def test_ordinary_text_is_not_cluttered_with_escapes(self):
        """The copy button copies the raw message."""

        import app

        text = "The head moves (slowly). It's a 3.5-inch disk, isn't it?"

        self.assertEqual(app.show_as_text(text), text)

    def upload(self, path, **ingest):
        """Process one file as if Gradio had stored it in self.folder."""

        import app

        with patch.object(app.rag, "ingest_pdf", **ingest), patch.object(
            app, "get_upload_folder", return_value=str(self.folder)
        ):
            return app.process_documents([str(path)])[0]

    def test_upload_copy_is_deleted_after_indexing(self):
        path = self.save(b"x")

        message = self.upload(path, return_value={
            "status": "success", "source": "notes.pdf",
            "pages_processed": 1, "chunks_created": 1, "document_id": "d"
        })

        self.assertIn("Successfully processed", message)
        self.assertFalse(path.exists())

    def test_failed_upload_is_kept_for_a_retry(self):
        import app

        path = self.save(b"x")
        message = self.upload(path, side_effect=ValueError("Broken"))

        self.assertIn("Failed", message)
        self.assertEqual(
            app.remaining_files([str(path), str(self.folder / "gone.pdf")])[
                "value"
            ],
            [str(path)]
        )

    def test_files_outside_the_upload_folder_are_never_deleted(self):
        import app

        path = self.save(b"x")

        with tempfile.TemporaryDirectory() as uploads, patch.object(
            app, "get_upload_folder", return_value=uploads
        ):
            app.discard_upload(path)

        self.assertTrue(path.exists())

    # ---------------- Documentation ----------------

    def test_readme_images_match_the_names_stored_in_git(self):
        """macOS ignores capitalization in file names; GitHub does not."""

        listing = subprocess.run(
            ["git", "ls-files", "docs"],
            cwd=PROJECT_ROOT, capture_output=True, text=True
        )

        if listing.returncode or not listing.stdout:
            self.skipTest("Not a Git checkout")

        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        images = re.findall(r"!\[[^\]]*\]\((docs/[^)]+)\)", readme)

        self.assertTrue(images)
        self.assertLessEqual(set(images), set(listing.stdout.split()))


if __name__ == "__main__":
    unittest.main()
