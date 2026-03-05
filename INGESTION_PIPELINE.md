# RAG Ingestion Pipeline - Implementation Complete

## Overview
The complete end-to-end ingestion pipeline has been implemented with chunking, embedding generation, vector storage, and API endpoint.

## Components Implemented

### 1. Embedder (`app/pipeline/embedder.py`)
**Features:**
- Uses OpenAI `text-embedding-ada-002` model directly via `openai` library
- **Batching**: Processes up to 100 texts per API call
- **Retry Logic**: 3 retries with exponential backoff (2s, 4s, 8s max)
- **Logging**: Tracks token usage and time taken

**Key Function:**
```python
generate_embeddings(texts: list[str]) -> list[list[float]]
```

**Example:**
```python
from app.pipeline.embedder import generate_embeddings

texts = ["Hello world", "How are you?"]
embeddings = generate_embeddings(texts)
# Returns: [[0.1, 0.2, ...], [0.3, 0.4, ...]]  # 1536-dim vectors
```

### 2. Vector Store (`app/db/vector_store.py`)
**Features:**
- Uses ChromaDB as persistent local vector store
- Collection name: `knowledge_base`
- Storage location: `data/chroma_db/`
- Cosine similarity for search

**Key Functions:**

#### `initialize_store()`
Creates or loads the ChromaDB collection:
```python
from app.db import vector_store

vector_store.initialize_store()
```

#### `add_documents(chunks: list[dict])`
Takes chunks from chunker, generates embeddings, stores in ChromaDB:
```python
chunks = [
    {
        "chunk_id": "doc.txt_0",
        "text": "content...",
        "source": "/path/to/doc.txt",
        "metadata": {
            "file_name": "doc.txt",
            "chunk_index": 0,
            "total_chunks": 5
        }
    },
    ...
]

count = vector_store.add_documents(chunks)
# Returns: number of chunks added
```

#### `search(query: str, top_k: int = 5)`
Searches the vector store:
```python
results = vector_store.search("What is RAG?", top_k=3)

# Returns:
[
    {
        "text": "chunk content...",
        "source": "/path/to/file.txt",
        "score": 0.85,  # similarity score
        "metadata": {
            "file_name": "file.txt",
            "chunk_index": 0,
            "total_chunks": 5
        }
    },
    ...
]
```

#### `get_document_count()`
Returns total number of chunks in store:
```python
count = vector_store.get_document_count()
```

### 3. Admin Routes (`app/api/admin_routes.py`)

#### GET `/api/v1/health`
Health check endpoint:
```bash
curl http://localhost:8000/api/v1/health
```

**Response:**
```json
{
  "status": "healthy",
  "vector_store": "chromadb",
  "document_count": 42
}
```

#### POST `/api/v1/ingest`
Ingest all documents from a directory:
```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"directory": "data/raw"}'
```

**Request:**
```json
{
  "directory": "data/raw"  // default: "data/raw"
}
```

**Response:**
```json
{
  "status": "success",
  "documents_processed": 3,
  "chunks_created": 15,
  "message": "Successfully ingested 3 documents into vector store"
}
```

**Process:**
1. Calls `chunk_all_documents(directory)`
2. Initializes vector store with `initialize_store()`
3. Calls `add_documents(chunks)` which:
   - Extracts texts from chunks
   - Generates embeddings (batched, with retry)
   - Stores in ChromaDB with metadata

## End-to-End Workflow

### Step 1: Add Documents
Place your documents in `data/raw/`:
```bash
data/raw/
  ├── document1.pdf
  ├── document2.txt
  └── guide.md
```

### Step 2: Start the Server
```bash
python app/main.py
# or
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Step 3: Ingest Documents
```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"directory": "data/raw"}'
```

### Step 4: Check Health
```bash
curl http://localhost:8000/api/v1/health
```

### Alternative: Direct Python Usage
```python
from app.pipeline.chunker import chunk_all_documents
from app.db import vector_store

# Chunk documents
chunks = chunk_all_documents("data/raw")

# Initialize and add to vector store
vector_store.initialize_store()
vector_store.add_documents(chunks)

# Search
results = vector_store.search("your query here", top_k=5)
```

## Configuration

All settings in `app/config.py`:
```python
# RAG Pipeline
chunk_size: int = 500
chunk_overlap: int = 100
retrieval_top_k: int = 5

# OpenAI
openai_api_key: str  # from .env

# Vector Store
vector_store_type: str = "chromadb"
vector_store_path: str = "./data/vector_store"  # not used, hardcoded to data/chroma_db/
```

## Dependencies Added

```txt
tenacity>=9.0.0  # Retry logic with exponential backoff
```

Already included:
- `openai>=1.57.0` - OpenAI API client
- `chromadb>=0.5.0` - Vector database
- `pypdf>=5.1.0` - PDF support
- `python-docx>=1.1.0` - DOCX support

## Error Handling

### Embedder
- **Connection errors**: 3 retries with exponential backoff (2s, 4s, 8s)
- **Batch failures**: Logs error and raises exception
- **Token tracking**: Logs tokens used per batch

### Vector Store
- **Collection not initialized**: Auto-initializes on first use
- **Empty chunks**: Returns 0, logs warning
- **Metadata flattening**: Ensures ChromaDB compatibility

### API Endpoint
- **Directory not found**: Returns 404 error
- **Not a directory**: Returns 400 error
- **No documents found**: Returns success with 0 counts
- **Pipeline errors**: Returns 500 with error details

## Logging

All components use Python logging:
```python
import logging
logger = logging.getLogger(__name__)
```

Configured in `app/main.py`:
- Console output
- File output to `rag_agent.log`
- Format: `%(asctime)s - %(name)s - %(levelname)s - %(message)s`

## Testing

### Unit Test (No API calls)
```bash
pytest tests/test_pipeline.py -v
```

### Integration Test (Requires OpenAI API)
```bash
python test_ingestion.py
```

The test script:
1. Creates test document if none exist
2. Chunks documents
3. Initializes vector store
4. Generates embeddings and stores
5. Verifies storage
6. Tests search functionality

### Manual Testing with curl

1. **Health check:**
```bash
curl http://localhost:8000/api/v1/health
```

2. **Ingest documents:**
```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"directory": "data/raw"}'
```

3. **Check ingestion:**
```bash
curl http://localhost:8000/api/v1/health
```

## Network/Firewall Considerations

If you encounter SSL or connection errors:
1. Check firewall settings
2. Verify proxy configuration
3. Test OpenAI API access:
   ```bash
   curl https://api.openai.com/v1/models \
     -H "Authorization: Bearer $OPENAI_API_KEY"
   ```

For corporate networks, you may need to configure proxy settings in the OpenAI client.

## Next Steps

The pipeline is now complete! You can:

1. **Add documents** to `data/raw/`
2. **Call POST /api/v1/ingest** to index them
3. **Use the search** function for retrieval
4. **Integrate with RAG query** endpoint for question answering

The foundation is ready for the full RAG calling agent!
