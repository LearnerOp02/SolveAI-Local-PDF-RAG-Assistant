
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.document_loader import load_pdf
from src.text_splitter import split_text
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline
from src.embeddings import (
    generate_embeddings,
    generate_query_embedding
)

from config import EMBEDDING_MODEL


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

    @patch("src.embeddings.ollama.embed")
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


    @patch("src.embeddings.ollama.embed")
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

    @patch("src.embeddings.ollama.embed")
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

    @patch("src.embeddings.ollama.embed")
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

    @patch("src.embeddings.ollama.embed")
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

    @patch("src.embeddings.ollama.embed")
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

    def test_delete_by_source(self):
        """Legacy deletion by filename should work."""

        self.store.add_documents(
            chunks=["Legacy content"],
            embeddings=[[0.1, 0.2, 0.3]],
            metadatas=[
                {"source": "legacy.pdf", "page": 1}
            ],
            ids=["legacy_chunk1"]
        )

        deleted = self.store.delete_by_source("legacy.pdf")

        self.assertEqual(deleted, 1)
        self.assertEqual(self.store.count_documents(), 0)


class TestRAGPipeline(unittest.TestCase):

    def setUp(self):
        """Create a pipeline without connecting to the real database."""

        self.pipeline = RAGPipeline.__new__(RAGPipeline)
        self.pipeline.vector_store = MagicMock()

    # --------------------------------------------------
    # Answer verification
    # --------------------------------------------------

    @patch("src.rag_pipeline.ollama.chat")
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

    @patch("src.rag_pipeline.ollama.chat")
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

    @patch("src.rag_pipeline.ollama.chat")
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

    @patch("src.rag_pipeline.ollama.chat")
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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

    @patch("src.rag_pipeline.ollama.chat")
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

        with patch("src.rag_pipeline.ollama.chat") as mock_chat:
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
        """Answer should report sentences without valid citations."""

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
            "src.rag_pipeline.ollama.chat",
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
            [
                "Synchronization coordinates processes.",
                "It manages shared resources."
            ]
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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
            "src.rag_pipeline.ollama.chat",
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

    @patch("src.rag_pipeline.ollama.chat")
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
            "src.rag_pipeline.ollama.chat",
            side_effect=ConnectionError("Ollama unavailable")
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "Answer generation failed"
            ):
                self.pipeline.answer("Sample question")


if __name__ == "__main__":
    unittest.main()
