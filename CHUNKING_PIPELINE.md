# RAG Chunking Pipeline

## Overview
The chunking pipeline has been successfully implemented in `app/pipeline/chunker.py` with full support for multiple file formats and batch processing.

## Features Implemented

### 1. File Format Support
- **Plain Text (.txt)**: Native support
- **Markdown (.md)**: Native support
- **PDF (.pdf)**: Using pypdf library
- **DOCX (.docx)**: Using python-docx library

### 2. Core Functions

#### `chunk_document(file_path: str) -> list[dict]`
Reads a single file and splits it into chunks.

**Returns:**
```python
[
  {
    "chunk_id": "filename.txt_0",
    "text": "chunk content...",
    "source": "/path/to/file.txt",
    "metadata": {
      "file_name": "filename.txt",
      "chunk_index": 0,
      "total_chunks": 4
    }
  },
  ...
]
```

#### `chunk_all_documents(directory: str) -> list[dict]`
Processes all supported files in a directory and saves to `data/processed/chunks.json`.

**Features:**
- Progress reporting: "Processing file X of Y: filename"
- Error handling with continue on failure
- Automatic JSON output to data/processed/chunks.json

### 3. Configuration
Chunk settings are loaded from `app/config.py`:
- `chunk_size`: 500 (default)
- `chunk_overlap`: 100 (default)

Uses LangChain's `RecursiveCharacterTextSplitter` with intelligent splitting at:
- Paragraph boundaries (\n\n)
- Line breaks (\n)
- Spaces ( )
- Character level (as fallback)

## Usage Examples

### Process a Single File
```python
from app.pipeline.chunker import chunk_document

chunks = chunk_document("data/raw/my_document.pdf")
print(f"Created {len(chunks)} chunks")
```

### Process All Files in Directory
```python
from app.pipeline.chunker import chunk_all_documents

chunks = chunk_all_documents("data/raw/")
# Automatically saves to data/processed/chunks.json
```

### Using the DocumentChunker Class
```python
from app.pipeline import DocumentChunker

chunker = DocumentChunker(chunk_size=500, chunk_overlap=100)
chunks = chunker.chunk_text("Your text here...", metadata={"source": "example"})
```

## Dependencies Added

Updated `requirements.txt` with:
- `pypdf>=5.1.0` - PDF support
- `python-docx>=1.1.0` - DOCX support
- `langchain-text-splitters>=0.3.0` - Text splitting
- `pytest>=8.0.0` - Testing framework

## Testing

New test added in `tests/test_pipeline.py`:

**`test_chunk_document_with_temp_file`**
- Creates a temporary .txt file with 3 paragraphs
- Runs chunk_document on it
- Validates chunk structure and metadata
- Verifies all required keys are present
- Tests sequential chunk indexing

Run tests:
```bash
pytest tests/test_pipeline.py -v
```

All 9 pipeline tests pass successfully ✓

## Sample Output

See `data/processed/chunks.json` for an example of processed chunks from the sample document in `data/raw/sample_document.txt`.

## Error Handling

- **FileNotFoundError**: Raised if file doesn't exist
- **ValueError**: Raised if file type is unsupported
- **ImportError**: Raised if required library (pypdf/python-docx) is not installed
- Batch processing continues on individual file errors

## Notes

- Chunk IDs follow format: `{filename}_{index}`
- All chunks maintain metadata about their position in the original document
- Text splitting respects semantic boundaries for better RAG performance
- Windows-compatible (uses ASCII progress indicators instead of Unicode)
