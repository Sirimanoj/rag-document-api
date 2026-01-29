# RAG-Based Document Question Answering API

An API-based Retrieval-Augmented Generation (RAG) system that allows users to upload documents and ask grounded questions using semantic search and an open-source LLM.

## Features

- Upload PDF and TXT documents
- Asynchronous document ingestion
- Word-based chunking with overlap
- SentenceTransformers embeddings
- FAISS-based semantic retrieval
- Grounded answer generation using an open-source LLM
- Basic latency tracking

## Tech Stack

- Python
- FastAPI (API layer)
- SentenceTransformers (embeddings)
- FAISS (vector store)
- Hugging Face Transformers (LLM)

## API Endpoints

- `POST /upload`: Upload documents (PDF/TXT)
- `POST /query`: Ask questions over uploaded documents
- `GET /`: Health check

## System Architecture

1. Documents are uploaded via the `/upload` endpoint.
2. Document ingestion runs as a background task to avoid blocking requests.
3. Text is chunked into overlapping segments.
4. Chunks are embedded and stored in a FAISS vector index.
5. User queries are embedded and matched against stored vectors.
6. Top-k relevant chunks are passed to the LLM for grounded answer generation.

### Architecture Diagram

```mermaid
graph TD
    User -->|Upload/Query| API[FastAPI /upload, /query]
    API -->|Background Task| Ingestion[Background Ingestion]
    Ingestion --> Chunking
    Chunking --> Embeddings
    Embeddings --> FAISS[FAISS Vector Store]
    API -->|Query| Retrieval[Retrieval Top-3]
    Retrieval -->|Retrieve Context| FAISS
    Retrieval -->|Context| LLM[LLM Answer Generation]
    LLM -->|Response| User
```

## Chunking Strategy

Documents are split into chunks of approximately 600 words with an overlap of 100 words.

This size was chosen to balance semantic completeness and retrieval precision. 
Smaller chunks led to fragmented context, while larger chunks diluted semantic similarity.
Overlap ensures continuity across chunk boundaries and reduces information loss.

## Metric Tracked

End-to-end query latency was tracked to measure the time taken from receiving a query request to returning the generated answer.
This helped assess the performance impact of retrieval and generation steps.

## Observed Retrieval Failure

In some cases, answers that were distributed across multiple distant chunks were not fully retrieved.
Since the system retrieves only the top-3 most similar chunks, relevant information located further away in the document was missed, leading to incomplete answers.
Increasing the retrieval depth or using hierarchical chunking could mitigate this issue in future iterations.

## Why Antigravity

Antigravity was used as the execution and deployment layer to speed up backend setup, while all core RAG logic—including chunking, embeddings, retrieval, and metrics—was implemented manually to maintain transparency and control.

## Setup Instructions

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```
