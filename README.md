# RAG Project

A Retrieval-Augmented Generation (RAG) application that lets you ingest PDF documents and query them using natural language. Built with FastAPI, LangChain, OpenAI, and ChromaDB.

## Features

- **PDF Ingestion** — Upload PDF files, split them into chunks, and store embeddings in ChromaDB.
- **Natural Language Queries** — Ask questions against your ingested documents and get AI-generated answers grounded in the content.
- **Configurable** — Chunk size, overlap, embedding model, and LLM model are all configurable via environment variables.

## Tech Stack

- **Backend**: FastAPI, LangChain, OpenAI (embeddings + chat), ChromaDB
- **Frontend**: (Coming soon)

## Quickstart

### Prerequisites

- Python 3.10+
- An OpenAI API key

### Setup

```bash
# Clone the repo
git clone https://github.com/PHarshateja/RAG-Project.git
cd RAG-Project

# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r BackEnd/requirements.txt
```

### Environment Variables

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your-api-key-here
```

Optional variables (with defaults):

| Variable | Default | Description |
|---|---|---|
| `RAG_CHUNK_SIZE` | `500` | Text chunk size for splitting |
| `RAG_CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `RAG_EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `RAG_LLM_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `RAG_CHROMA_DIR` | `./chroma_db` | ChromaDB persist directory |
| `RAG_TOP_K` | `3` | Number of chunks to retrieve |

### Running

```bash
uvicorn BackEnd.main:app --reload
```

The API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

## API Endpoints

### `POST /ingest`

Upload a PDF file for ingestion.

- **Body**: `multipart/form-data` with `file` (PDF) and optional `force` (boolean)
- **Response**: `{ "message": "PDF ingested successfully", "filename": "..." }`

### `POST /query`

Query the ingested documents.

- **Body**: `{ "query": "your question", "top_k": 3 }`
- **Response**: `{ "answer": "...", "query": "..." }`

## Running Tests

```bash
pytest
```

## License

MIT
