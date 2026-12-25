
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
