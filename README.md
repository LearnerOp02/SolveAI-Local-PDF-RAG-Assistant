

# SolveAI – Local PDF RAG Assistant

[![Tests](https://github.com/LearnerOp02/SolveAI-Local-PDF-RAG-Assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/LearnerOp02/SolveAI-Local-PDF-RAG-Assistant/actions/workflows/tests.yml)

**A private, locally running AI-powered document assistant built with Python, Ollama, ChromaDB and Gradio.**

SolveAI transforms your PDF documents into an intelligent, searchable knowledge base. Upload documents, ask questions in natural language, explore contextual information and receive evidence-based answers with supporting document references.

Powered by a Retrieval-Augmented Generation (RAG) pipeline, SolveAI combines local language models, semantic search, conversation memory and evidence verification to deliver a more useful document-question-answering experience.

The application features a premium, Apple-inspired dark interface designed for a clean, modern and responsive user experience.

**Quick start (macOS, with [Ollama](https://ollama.com/) and Python 3.12 installed):**

```bash
./setup.sh
./run.sh
```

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

Taken with a short set of sample notes.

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
- Retrieve relevant passages using vector similarity search and exact keyword search.
- Ask across all documents, or pick one with **Search in** above the chat.
- Include the text next to the best match, so a table split in two stays together.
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
- Check every sentence for citation coverage and add missing citations.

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
| Programming Language | Python 3.12 |
| User Interface | Gradio 6 |
| Language Model | Ollama – `qwen2.5:3b` |
| Embedding Model | Ollama – `nomic-embed-text` |
| Vector Database | ChromaDB |
| PDF Processing | PyPDF |
| Embedding Generation | Ollama Embeddings |
| Configuration | python-dotenv |
| Testing | unittest |
| Code Coverage | coverage.py |
| Linting | pyflakes |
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
│   ├── dependabot.yml
│   └── workflows/
│       └── tests.yml
│
├── setup.sh             first-time setup
├── run.sh               start the app
├── test.sh              lint and tests
├── app.py
├── config.py
├── requirements.txt     what SolveAI needs
├── requirements-dev.txt tools for development
├── constraints.txt      exact version of every package
├── .env.example
├── .gitignore
├── README.md
├── SECURITY.md
├── LICENSE
│
├── scripts/
│   └── check_setup.py   checks made by run.sh
│
├── src/
│   ├── __init__.py
│   ├── claim_check.py
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── evidence.py
│   ├── keyword_search.py
│   ├── model.py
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
│   Created on your computer and not in Git:
├── .venv/               Python environment
├── .env                 your settings
├── database/chroma_db/  indexed documents
└── models/              optional checking model
```

**Important directories:**

- `app.py` – Gradio interface, UI styling and application event handlers.
- `config.py` – Application configuration and environment-variable handling.
- `src/` – Core RAG pipeline, document processing, embeddings and vector database implementation.
- `src/rag_pipeline.py` – Connects the steps and calls the language model.
- `src/evidence.py` and `src/question_analysis.py` – Text rules that check answers and read questions.
- `tests/` – Automated unit tests.
- `docs/screenshots/` – Application screenshots used in this README.
- `database/chroma_db/` – Persistent ChromaDB storage.

The virtual environment, private environment configuration and local database files are excluded from Git.

---

## Prerequisites

- macOS. The setup and start scripts were tested on Apple silicon.
- [Python 3.12](https://www.python.org/): `brew install python@3.12`
- [Ollama](https://ollama.com/), running.
- Git.
- Disk space for the models (about 2.2 GB) and your documents.

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/LearnerOp02/SolveAI-Local-PDF-RAG-Assistant.git
cd SolveAI-Local-PDF-RAG-Assistant
```

### 2. Run the setup script

```bash
./setup.sh
```

It creates a virtual environment in `.venv`, installs the exact package versions from `constraints.txt` and copies `.env.example` to `.env` if you have none. It is safe to run again.

### 3. Download the models

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

### 4. Start SolveAI

```bash
./run.sh
```

The browser opens at `http://127.0.0.1:7860`. Stop the app with `Ctrl+C`.

`run.sh` uses the environment in `.venv` directly, so there is nothing to activate. Before starting, it checks that the installed packages match `requirements.txt`.

### Optional: catch reversed statements

```bash
./setup.sh --claim-check
```

This downloads a small model (about 84 MB, Apache 2.0) that spots answers saying the opposite of their source. It runs on your computer. Without it, answers are checked by words and numbers only. In a test on 82 statements from real answers it flagged none of them wrongly and caught about half of the same statements with their meaning reversed. It does not catch swapped numbers. The downloaded file is the Arm (Apple silicon) version.

### Manual setup, without the scripts

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -c constraints.txt
cp .env.example .env
python app.py
```

After `source .venv/bin/activate`, `python app.py` works in that terminal until you close it. On Windows or Linux use this manual route (on Windows, activate with `.venv\Scripts\activate`); it has not been tested there.

---

## Troubleshooting

| Message or problem | What to do |
|---|---|
| `command not found: python` | macOS has no `python` command by default. Use `./run.sh`. |
| `SolveAI's packages are not installed for this Python` | You ran `app.py` with another Python. Use `./run.sh`. |
| `SolveAI is not set up yet` | Run `./setup.sh`. |
| `The environment does not match requirements.txt` | Run `./setup.sh` again. |
| `.venv uses Python ..., not 3.12` | Delete the `.venv` folder and run `./setup.sh`. |
| `Port 7860 is busy` | SolveAI is probably already running. Open the address, or stop the other copy. |
| `Ollama is not running` | Open the Ollama app, then ask again. |
| `The model did not respond in time` | Restart the Ollama app. On a slow computer, raise `OLLAMA_TIMEOUT` in `.env`. |
| `Model '...' is missing` | Run the `ollama pull` command shown. |
| `permission denied: ./run.sh` | Run `chmod +x run.sh setup.sh test.sh`. |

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
| `OLLAMA_TIMEOUT` | `120` | Seconds to wait for the model before showing a message |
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
9. ChromaDB retrieves relevant candidate passages, and a keyword search adds passages that contain the words of the question, such as rows of a table or course codes.
10. Similarity filtering, relative to the best match, and deduplication optimize the retrieved results.
11. Relevant passages and the resolved question are provided to the language model.
12. Ollama generates an evidence-based response.
13. The verification stage compares every sentence with the retrieved evidence. It repairs citations and removes unsupported sentences, and asks the language model for a correction only for wrong numbers or a mostly unsupported answer.
14. Citation references are validated and associated with their source documents.
15. The answer appears in the chat while it is written, and is then replaced by the checked version with its supporting references.

---

## Running Tests

```bash
./test.sh
```

This lints the code and runs the unit tests with a coverage report. Ollama is not needed, and the tests use a temporary database. Add `-v` to see each test.

GitHub Actions runs the same checks on every push to `main` and on every pull request.

### Testing Status

**230 passing tests.**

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

---

## Development Workflow

`main` is the only long-lived branch.

```bash
git switch main
git pull
git switch -c my-change     # work on a short-lived branch
./test.sh
git add <files>
git commit -m "Describe the change"
git push -u origin my-change
```

Open a pull request on GitHub, merge it once the tests pass, then delete the branch.

**Changing a package version:** edit it in both `requirements.txt` and `constraints.txt`, run `./setup.sh`, then `./test.sh`. A test fails if the two files disagree.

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
- Tables in PDFs are read as plain text, so the model can misread which column a number belongs to. Check figures from tables against the source page.
- In a question with more than eight separate topics, only the first eight are searched individually.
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

