# SolveAI – Local PDF RAG Assistant

A locally running AI-powered PDF question-answering application built with Python, Ollama, ChromaDB and Gradio.

SolveAI allows users to upload PDF documents, build a searchable knowledge base, and ask questions about their documents using a Retrieval-Augmented Generation (RAG) pipeline.

The application runs locally and uses Ollama for language generation and text embeddings.

## Features

### PDF Document Processing
- Upload and process PDF documents.
- Extract text from PDF pages.
- Split extracted content into overlapping chunks.
- Generate embeddings using Ollama.
- Store document chunks in a persistent ChromaDB database.
- Detect duplicate documents using SHA-256 content hashing.
- Support documents with identical filenames but different contents.

### AI-Powered Question Answering
- Ask questions about indexed PDF documents.
- Retrieve relevant passages using vector similarity search.
- Generate answers using a locally running Ollama model.
- Use recent conversation history to understand follow-up questions.
- Rewrite contextual questions before retrieval when necessary.
- Display supporting document excerpts and page references.
- Filter retrieved passages using a configurable similarity threshold.

### Document Management
- View indexed documents.
- Display document information, including page and chunk counts.
- Refresh the knowledge base overview.
- Delete selected documents from the vector database.
- Preserve indexed documents across application restarts.

### User Interface
The Gradio interface contains three sections:

1. **Upload Documents** – Upload PDFs and view processing results.
2. **Chat with Documents** – Ask questions and view AI-generated answers with supporting sources.
3. **Manage Documents** – View, refresh and delete indexed documents.

### Error Handling
- Detect invalid, corrupted and encrypted PDFs.
- Handle PDFs without extractable text.
- Display readable error messages for common Ollama failures.
- Validate application configuration.
- Handle invalid questions and retrieval errors.

## Application Screenshots

### 1. Upload Documents

Upload PDF files, process documents and view the knowledge base.

![SolveAI Upload Documents](docs/screenshots/upload-documents.png)

### 2. Chat with Documents

Ask questions about indexed PDFs and receive answers with supporting citations.

![SolveAI Chat with Documents](docs/screenshots/chat-with-documents.png)

### 3. Manage Documents

View indexed documents, refresh the knowledge base and delete documents.

![SolveAI Manage Documents](docs/screenshots/manage-documents.png)

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Gradio |
| Language Model | Ollama – qwen2.5:3b |
| Embedding Model | Ollama – nomic-embed-text |
| Vector Database | ChromaDB |
| PDF Processing | PyPDF |
| Configuration | python-dotenv |
| Testing | unittest |
| Code Coverage | coverage.py |

## Architecture

```text
                 User
                   |
                   v
             Gradio Interface
                   |
          +--------+--------+
          |                 |
          v                 v
     PDF Upload        User Question
          |                 |
          v                 v
     PDF Extraction    Query Rewriting
          |                 |
          v                 v
     Text Chunking     Query Embedding
          |                 |
          v                 v
    Ollama Embeddings  ChromaDB Search
          |                 |
          v                 v
       ChromaDB        Relevant Chunks
          |                 |
          |                 v
          |          Context + History
          |                 |
          |                 v
          |          Ollama LLM
          |                 |
          |                 v
          |          Generated Answer
          |                 |
          +-----------------+
                            |
                            v
                  Answer with Citations
```

## Project Structure

```text
SolveAI/
│
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── rag_pipeline.py
│   ├── text_splitter.py
│   └── vector_store.py
│
├── tests/
│   └── test_pipeline.py
│
├── data/
│   └── documents/
│
└── database/
    └── chroma_db/
```

Generated folders such as the virtual environment, uploaded documents and ChromaDB database are excluded from Git.

## Requirements

- Python 3.9 or later (Python 3.9.6 was used for project testing).
- Ollama installed and running.
- Git.
- Sufficient disk space for downloaded AI models and indexed documents.

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd SolveAI
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

Activate it:

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and configure Ollama

Download and install Ollama from:

https://ollama.com/

Download the required models:

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Ensure Ollama is running before starting the application.

### 5. Configure environment variables

Create your local environment file:

```bash
cp .env.example .env
```

The `.env` file contains the model, database and retrieval configuration.

### 6. Run the application

```bash
python app.py
```

Open the application in your browser:

http://127.0.0.1:7860

## Configuration

SolveAI uses environment variables defined in `.env`.

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:3b` | Language generation model |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Text embedding model |
| `CHROMA_PATH` | `database/chroma_db` | Persistent vector database location |
| `COLLECTION_NAME` | `solveai_documents` | ChromaDB collection |
| `CHUNK_SIZE` | `800` | Maximum text chunk size |
| `CHUNK_OVERLAP` | `120` | Overlap between consecutive chunks |
| `TOP_K` | `4` | Number of initial retrieval results |
| `SIMILARITY_THRESHOLD` | `0.60` | Minimum similarity required for retrieval |

Configuration values are validated during application initialization.

## Running Tests

Run the automated test suite:

```bash
python -m unittest tests/test_pipeline.py -v
```

Run tests with code coverage:

```bash
coverage run -m unittest tests/test_pipeline.py
coverage report -m
```

### Current Testing Results

- **Automated tests:** 63
- **Overall code coverage:** 93%
- **Vector store coverage:** 100%
- **Text splitter coverage:** 100%

The tests use isolated temporary databases and mocked dependencies where appropriate, keeping the persistent application database separate.

## How It Works

1. A user uploads a PDF document.
2. SolveAI extracts text from the document.
3. The extracted text is divided into smaller overlapping chunks.
4. Ollama generates embeddings for the chunks.
5. Chunks, embeddings and document metadata are stored in ChromaDB.
6. A user submits a question.
7. Recent conversation history can be used to rewrite the question for better contextual retrieval.
8. SolveAI generates a query embedding and searches ChromaDB.
9. Relevant passages are selected using similarity filtering.
10. The retrieved context is passed to Ollama for answer generation.
11. The answer is displayed with supporting document excerpts and page references.

## Important Notes

- SolveAI is designed for local execution.
- Ollama models must be downloaded before use.
- The vector database persists between application restarts.
- Duplicate detection is based on PDF file content rather than filenames.
- Chat history is maintained in the current Gradio session and is not permanently stored.
- Similarity scores indicate retrieval similarity, not factual confidence.
- Generated answers should be checked against their cited PDF passages.

## Future Improvements

Potential areas for further development:

- Improved retrieval strategies and reranking.
- More advanced citation validation.
- Persistent chat history.
- Support for additional document formats.
- Better evaluation using RAG-specific metrics.
- Deployment options for hosted environments.

## License

This project is intended for educational and portfolio purposes. Add a suitable open-source license before distributing it publicly.
