

# SolveAI – Local PDF RAG Assistant

[![Tests](https://github.com/LearnerOp02/SolveAI-Local-PDF-RAG-Assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/LearnerOp02/SolveAI-Local-PDF-RAG-Assistant/actions/workflows/tests.yml)

**A private, locally running AI-powered document assistant built with Python, Ollama, ChromaDB and Gradio.**

SolveAI transforms your PDF documents into an intelligent, searchable knowledge base. Upload documents, ask questions in natural language, explore contextual information and receive evidence-based answers with supporting document references.

Powered by a Retrieval-Augmented Generation (RAG) pipeline, SolveAI combines local language models, semantic search, conversation memory and evidence verification to deliver a more useful document-question-answering experience.

The application features a premium, Apple-inspired dark interface designed for a clean, modern and responsive user experience.

---

## Demo

Asking a question, watching the answer being written and opening its source, using a short set of sample notes.

![SolveAI demo](docs/demo.gif)

---

## Application Preview

SolveAI features a redesigned interface with four main sections:

- **Dashboard** – Overview of your knowledge base and quick navigation.
- **Chat** – Conversational interaction with your indexed PDF documents.
- **Upload** – Upload, process and index PDF documents.
- **Manage** – Review, refresh and delete indexed documents.

### Application Screenshots

**1. Dashboard**

Your central workspace for accessing the knowledge base and navigating the application.

![SolveAI Dashboard](docs/screenshots/Dashboard.png)

**2. Chat with Documents**

Ask questions, explore concepts and receive AI-generated answers with supporting document citations.

![SolveAI Chat](docs/screenshots/chat-with-documents.png)

**3. Upload Documents**

Upload multiple PDFs and process them into searchable document embeddings.

![SolveAI Upload](docs/screenshots/upload-documents.png)

**4. Manage Documents**

Review indexed documents, inspect database information and safely delete selected documents.

![SolveAI Manage](docs/screenshots/manage-documents.png)

---

## Features

### 1. PDF Document Processing

- Upload multiple PDF documents.
- Extract text from individual PDF pages.
- Split extracted content into overlapping text chunks.
- Generate semantic embeddings using Ollama.
- Store document chunks and embeddings in persistent ChromaDB storage.
- Detect duplicate documents using SHA-256 content hashing.
- Support identical filenames with different document contents.
- Preserve indexed documents across application restarts.
- Handle invalid, corrupted, encrypted and text-free PDFs.

### 2. Advanced AI-Powered Question Answering

- Ask natural-language questions about indexed documents.
- Retrieve relevant passages using vector similarity search.
- Generate answers using a locally running Ollama language model.
- Rewrite contextual questions when necessary.
- Understand follow-up questions using conversation history.
- Preserve important conversational context.
- Prioritize recent discussion topics and avoid unrelated historical context.
- Handle multi-part questions and technical explanations.
- Provide evidence-based answers using retrieved document passages.

### 3. Intelligent Retrieval System

- Retrieve additional candidate passages before final selection.
- Apply configurable similarity filtering.
- Remove duplicate retrieved passages.
- Preserve multiple source references for shared passages.
- Optimize retrieved context before answer generation.
- Support contextual query rewriting for improved retrieval.
- Summarize whole documents from passages taken evenly from start to end.
- Keep similar topics apart using slide and section titles.

### 4. Hallucination Reduction and Evidence Verification

- Verify generated answers against retrieved PDF passages.
- Identify unsupported conclusions and assumptions.
- Validate citation IDs.
- Check citation-to-evidence relevance.
- Detect factual statements without valid citation coverage.
- Preserve uncertainty when document evidence is insufficient.
- Avoid introducing unsupported technical specifications or numerical values.
- Apply a final evidence-verification pass before displaying answers.

### 5. Source Citations and References

- Generate structured citation identifiers.
- Associate citations with retrieved document passages.
- Include source document names and page numbers.
- Display supporting excerpts alongside generated answers.
- Preserve source metadata for retrieved passages.
- Validate citation IDs and identify missing or invalid citations.
- Report sentences without valid citation coverage.

### 6. Document Management

- View all indexed documents.
- Display document names, page counts and chunk counts.
- View total indexed documents and database chunk statistics.
- Refresh document information.
- Delete selected documents.
- Confirm deletion before removing documents.
- Synchronize document information across application sections.

### 7. Premium User Interface

- Apple-inspired dark visual design.
- Deep-black and charcoal interface surfaces.
- Minimal, professional layouts.
- Refined typography and consistent spacing.
- Responsive layouts for desktop, MacBook, tablet and mobile screens.
- Smooth section transitions and subtle animations.
- Interactive buttons and polished controls.
- Dedicated chat interface with suggested question starters.
- Your question appears at once and the answer is shown while it is written.
- Sources are folded away; select a citation such as [C1] to open its passage.
- Press Enter to send, or Shift+Enter for a new line.
- Screen readers hear each finished answer once, and citations are named by source.
- Confirmations take keyboard focus, starting on the choice that keeps your data.
- The models are loaded when the app starts, so the first answer begins sooner.
- Copyable chat responses.
- Conversation clearing with confirmation.
- Clear loading and interaction states.
- Reduced-motion accessibility support.

### 8. Error Handling

- Detect invalid and unsupported PDF files.
- Handle corrupted and password-protected PDFs.
- Handle PDFs without extractable text.
- Display readable Ollama connection errors.
- Handle missing language models.
- Validate questions and configuration values.
- Provide safe database and document-management error handling.

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Gradio |
| Language Model | Ollama – `qwen2.5:3b` |
| Embedding Model | Ollama – `nomic-embed-text` |
| Vector Database | ChromaDB |
| PDF Processing | PyPDF |
| Embedding Generation | Ollama Embeddings |
| Configuration | python-dotenv |
| Testing | unittest |
| Code Coverage | coverage.py |
| Version Control | Git and GitHub |

---

## System Architecture

SolveAI follows a modular Retrieval-Augmented Generation architecture.

```text
                    USER
                      |
                      v
               GRADIO INTERFACE
                      |
             +--------+--------+
             |                 |
             v                 v
        PDF UPLOAD        USER QUESTION
             |                 |
             v                 v
       PDF EXTRACTION     QUERY ANALYSIS
             |                 |
             v                 v
       TEXT CHUNKING      QUERY REWRITING
             |                 |
             v                 v
    OLLAMA EMBEDDINGS    QUERY EMBEDDING
             |                 |
             v                 v
          CHROMADB <---- VECTOR SEARCH
             |                 |
             |                 v
             |          RELEVANT PASSAGES
             |                 |
             |                 v
             |          CONTEXT OPTIMIZATION
             |                 |
             |                 v
             |          OLLAMA LANGUAGE MODEL
             |                 |
             |                 v
             |          GENERATED ANSWER
             |                 |
             |                 v
             |         EVIDENCE VERIFICATION
             |                 |
             +-----------------+
                      |
                      v
             VALIDATED RESPONSE
                      |
                      v
             ANSWER WITH CITATIONS
```

---

## Project Structure

```text
SolveAI/
│
├── .github/
│   └── workflows/
│       └── tests.yml
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── models/              (downloaded, not in Git)
├── SECURITY.md
├── LICENSE
│
├── src/
│   ├── __init__.py
│   ├── claim_check.py
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── evidence.py
│   ├── overview.py
│   ├── prompts.py
│   ├── question_analysis.py
│   ├── rag_pipeline.py
│   ├── text_splitter.py
│   ├── topics.py
│   └── vector_store.py
│
├── tests/
│   ├── benchmark_rag.py
│   └── test_pipeline.py
│
├── docs/
│   ├── demo.gif
│   └── screenshots/
│       ├── Dashboard.png
│       ├── chat-with-documents.png
│       ├── upload-documents.png
│       └── manage-documents.png
│
├── data/
│
└── database/
    └── chroma_db/
```

**Important directories:**

- `app.py` – Gradio interface, UI styling and application event handlers.
- `config.py` – Application configuration and environment-variable handling.
- `src/` – Core RAG pipeline, document processing, embeddings and vector database implementation.
- `src/rag_pipeline.py` – Connects the steps and calls the language model.
- `src/evidence.py` and `src/question_analysis.py` – Text rules that check answers and read questions.
- `tests/` – Automated unit tests.
- `docs/screenshots/` – Application screenshots used in this README.
- `data/` – Local document storage.
- `database/chroma_db/` – Persistent ChromaDB storage.

The virtual environment, private environment configuration and local database files are excluded from Git.

---

## Requirements

Before installing SolveAI, ensure you have:

- Python 3.11 or later (tested with 3.12).
- Ollama installed.
- Git installed.
- Sufficient disk space for language models and indexed documents.
- A system capable of running the selected local AI models.

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/LearnerOp02/SolveAI-Local-PDF-RAG-Assistant.git
```

Navigate to the project directory:

```bash
cd SolveAI-Local-PDF-RAG-Assistant
```

### 2. Create a virtual environment

```bash
python3.12 -m venv .venv
```

Activate the environment.

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and configure Ollama

Download Ollama:

https://ollama.com/

Pull the required models:

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Ensure Ollama is running before launching SolveAI.

### Optional: catch reversed statements

Download a small model (about 84 MB, Apache 2.0) that spots answers saying the opposite of their source:

```bash
python -m src.claim_check
```

It runs on your computer. Without it, answers are checked by words and numbers only. In a test on 82 statements from real answers it flagged none of them wrongly and caught about half of the same statements with their meaning reversed. It does not catch swapped numbers. The downloaded file is the Arm (Apple silicon) version.

### 5. Configure environment variables

Create your local environment file:

```bash
cp .env.example .env
```

The `.env` file contains configuration for language models, embeddings, retrieval and persistent database storage.

### 6. Run the application

```bash
python app.py
```

Open the following address in your browser:

```text
http://127.0.0.1:7860
```

---

## Configuration

SolveAI uses environment variables defined in `.env`.

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:3b` | Language generation model |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Text embedding model |
| `CONTEXT_WINDOW` | `8192` | Tokens available for the prompt and answer together |
| `MAX_ANSWER_TOKENS` | `1024` | Upper limit for the length of an answer |
| `KEEP_ALIVE` | `30m` | How long Ollama keeps the language model in memory |
| `CHROMA_PATH` | `database/chroma_db` | Persistent database location |
| `COLLECTION_NAME` | `solveai_documents` | ChromaDB collection |
| `CHUNK_SIZE` | `800` | Maximum text chunk size |
| `CHUNK_OVERLAP` | `120` | Overlap between consecutive chunks |
| `TOP_K` | `4` | Number of final retrieval results |
| `SIMILARITY_THRESHOLD` | `0.60` | Minimum similarity threshold |
| `MAX_QUESTION_LENGTH` | `2000` | Longest accepted question, in characters |
| `MAX_PDF_SIZE_MB` | `100` | Largest accepted PDF |
| `MAX_PDF_PAGES` | `2000` | Most pages accepted in one PDF |

Configuration values are validated during application initialization.

---

## How SolveAI Works

1. The user uploads one or more PDF documents.
2. SolveAI extracts readable text from the PDF pages.
3. Extracted text is divided into overlapping chunks.
4. Ollama generates embeddings for the document chunks.
5. Chunks, embeddings and metadata are stored in ChromaDB.
6. The user submits a natural-language question.
7. SolveAI evaluates whether the question needs contextual rewriting.
8. Query embeddings are generated; unrelated parts of a question are searched separately.
9. ChromaDB retrieves relevant candidate passages.
10. Similarity filtering, relative to the best match, and deduplication optimize the retrieved results.
11. Relevant passages and the resolved question are provided to the language model.
12. Ollama generates an evidence-based response.
13. The verification stage compares every sentence with the retrieved evidence. It repairs citations and removes unsupported sentences, and asks the language model for a correction only for wrong numbers or a mostly unsupported answer.
14. Citation references are validated and associated with their source documents.
15. The answer appears in the chat while it is written, and is then replaced by the checked version with its supporting references.

---

## Running Tests

Run the complete automated test suite:

```bash
python -m unittest tests.test_pipeline -v
```

Run tests with code coverage:

```bash
coverage run -m unittest tests.test_pipeline
coverage report -m
```

GitHub Actions runs the same tests on every push to `master` and on every pull request. Ollama is not needed for them.

### Testing Status

The Step 14 backend and RAG pipeline test suite reached:

**202 passing tests.**

The suite includes tests covering:

- PDF processing and text extraction.
- Text chunking.
- Embedding generation.
- Vector database operations.
- Retrieval and similarity filtering.
- Contextual query rewriting.
- Conversation memory.
- Answer generation.
- Citation validation.
- Evidence verification.
- Error handling and fallback behavior.

### Speed and Quality Benchmark

With Ollama running, measure response time, fact coverage and citations on a copy of the database:

```bash
python tests/benchmark_rag.py
```

The questions expect the disk-management PDF to be indexed.

Run the tests again after making application changes to verify the current version.

---

## Important Notes

- SolveAI is designed for local execution. Gradio's usage reporting is switched off, and images linked in PDFs are never loaded.
- The app's temporary copy of an uploaded PDF is deleted once it is indexed. Your original file is not touched.
- SolveAI has no user accounts. Do not expose it to the internet.
- As of December 2026 a scan of the installed packages reports advisories in `chromadb`, `orjson` and `pillow` with no fixed release yet. SolveAI uses ChromaDB inside its own process rather than as a server, made no calls to `orjson` when tested, and does not load the affected Pillow module. Upgrade them when fixes appear. See [SECURITY.md](SECURITY.md).
- Ollama and the required models must be installed before use.
- PDF processing, embeddings and language generation use the configured local services.
- The ChromaDB database persists between application restarts.
- Duplicate detection uses document content rather than filenames.
- Chat history is maintained within the current Gradio session and is not permanently stored.
- Similarity scores represent retrieval similarity, not factual confidence.
- Summaries have one bullet for each stretch of a document, written from samples, so small details can be left out.
- Evidence verification reduces unsupported answers but cannot guarantee that every generated statement is correct.
- Always review important answers against the original cited PDF passages.

---

## Future Improvements

Potential areas for further development include:

- Advanced retrieval and reranking strategies.
- More comprehensive RAG evaluation metrics.
- Persistent conversation history.
- Support for additional document formats.
- Improved document preview and navigation.
- More advanced retrieval-quality benchmarking.
- Deployment and distribution options.

---

## License

SolveAI is released under the [MIT License](LICENSE). You may use, change and share it, provided the copyright and licence notice are kept.

---

**Built with Python, Ollama, ChromaDB and Gradio.**

