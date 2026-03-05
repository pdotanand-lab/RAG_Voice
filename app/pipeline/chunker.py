"""
Document chunking module.
Splits documents into smaller chunks for embedding and retrieval.
"""
import json
import os
from pathlib import Path
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config import settings


class DocumentChunker:
    """
    Splits documents into chunks for processing.
    Uses recursive character splitting for better semantic coherence.
    """

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None
    ):
        """
        Initialize the document chunker.

        Args:
            chunk_size: Size of each chunk in characters
            chunk_overlap: Overlap between chunks in characters
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    def chunk_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        """
        Split text into chunks.

        Args:
            text: Text to split
            metadata: Optional metadata to attach to each chunk

        Returns:
            List of dictionaries containing chunk text and metadata
        """
        chunks = self.text_splitter.split_text(text)

        result = []
        for i, chunk in enumerate(chunks):
            chunk_data = {
                "text": chunk,
                "chunk_index": i,
                "metadata": metadata or {}
            }
            result.append(chunk_data)

        return result

    def chunk_documents(self, documents: List[Dict]) -> List[Dict]:
        """
        Chunk multiple documents.

        Args:
            documents: List of documents with 'text' and 'metadata' fields

        Returns:
            List of chunked documents
        """
        all_chunks = []

        for doc in documents:
            text = doc.get("text", "")
            metadata = doc.get("metadata", {})
            chunks = self.chunk_text(text, metadata)
            all_chunks.extend(chunks)

        return all_chunks


def _read_text_file(file_path: str) -> str:
    """Read plain text or markdown file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def _read_pdf_file(file_path: str) -> str:
    """Read PDF file using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError("pypdf is required to read PDF files. Install it with: pip install pypdf")

    reader = PdfReader(file_path)
    text = []
    for page in reader.pages:
        text.append(page.extract_text())
    return "\n\n".join(text)


def _read_docx_file(file_path: str) -> str:
    """Read DOCX file using python-docx."""
    try:
        from docx import Document
    except ImportError:
        raise ImportError("python-docx is required to read DOCX files. Install it with: pip install python-docx")

    doc = Document(file_path)
    text = []
    for paragraph in doc.paragraphs:
        text.append(paragraph.text)
    return "\n\n".join(text)


def chunk_document(file_path: str) -> list[dict]:
    """
    Read a file and split it into chunks.

    Args:
        file_path: Path to the file (.txt, .md, .pdf, .docx)

    Returns:
        List of dictionaries with keys:
        - chunk_id: Unique identifier for the chunk
        - text: The chunk text content
        - source: Source file path
        - metadata: Dict with file_name, chunk_index, total_chunks

    Raises:
        ValueError: If file type is not supported
        FileNotFoundError: If file doesn't exist
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # Determine file type and read content
    file_ext = file_path.suffix.lower()

    if file_ext in ['.txt', '.md']:
        text = _read_text_file(str(file_path))
    elif file_ext == '.pdf':
        text = _read_pdf_file(str(file_path))
    elif file_ext == '.docx':
        text = _read_docx_file(str(file_path))
    else:
        raise ValueError(f"Unsupported file type: {file_ext}. Supported types: .txt, .md, .pdf, .docx")

    # Create chunker and split text
    chunker = DocumentChunker()
    chunks = chunker.text_splitter.split_text(text)

    # Format results
    total_chunks = len(chunks)
    result = []

    for i, chunk_text in enumerate(chunks):
        chunk_data = {
            "chunk_id": f"{file_path.name}_{i}",
            "text": chunk_text,
            "source": str(file_path),
            "metadata": {
                "file_name": file_path.name,
                "chunk_index": i,
                "total_chunks": total_chunks
            }
        }
        result.append(chunk_data)

    return result


def chunk_all_documents(directory: str) -> list[dict]:
    """
    Process all documents in a directory and save chunks to JSON.

    Args:
        directory: Path to directory containing documents (default: data/raw/)

    Returns:
        List of all chunks from all documents

    Saves:
        Chunks to data/processed/chunks.json
    """
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    # Supported file extensions
    supported_extensions = ['.txt', '.md', '.pdf', '.docx']

    # Find all supported files
    files = []
    for ext in supported_extensions:
        files.extend(directory.glob(f"*{ext}"))

    if not files:
        print(f"No supported files found in {directory}")
        return []

    # Process each file
    all_chunks = []
    total_files = len(files)

    for idx, file_path in enumerate(files, 1):
        print(f"Processing file {idx} of {total_files}: {file_path.name}")

        try:
            chunks = chunk_document(str(file_path))
            all_chunks.extend(chunks)
            print(f"  [OK] Generated {len(chunks)} chunks")
        except Exception as e:
            print(f"  [ERROR] Error processing {file_path.name}: {e}")
            continue

    # Save to JSON
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "chunks.json"

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"\n[SUCCESS] Saved {len(all_chunks)} chunks to {output_path}")

    return all_chunks
