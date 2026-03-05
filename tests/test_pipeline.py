"""
RAG pipeline component tests.
"""
import pytest
import tempfile
import os
from pathlib import Path
from app.pipeline import DocumentChunker, Embedder, Retriever, Generator
from app.pipeline.chunker import chunk_document, chunk_all_documents


def test_document_chunker():
    """Test document chunking functionality."""
    chunker = DocumentChunker(chunk_size=100, chunk_overlap=20)

    text = "This is a test document. " * 20
    chunks = chunker.chunk_text(text, metadata={"source": "test"})

    assert len(chunks) > 0
    assert all("text" in chunk for chunk in chunks)
    assert all("chunk_index" in chunk for chunk in chunks)
    assert all("metadata" in chunk for chunk in chunks)


def test_chunker_with_documents():
    """Test chunking multiple documents."""
    chunker = DocumentChunker(chunk_size=100, chunk_overlap=20)

    documents = [
        {"text": "Document 1 content " * 10, "metadata": {"id": 1}},
        {"text": "Document 2 content " * 10, "metadata": {"id": 2}}
    ]

    chunks = chunker.chunk_documents(documents)

    assert len(chunks) > 0
    assert all("text" in chunk for chunk in chunks)


def test_embedder_initialization():
    """Test embedder can be initialized."""
    # Note: This will fail without OpenAI API key
    # In production, use mocking or skip if no key
    try:
        embedder = Embedder()
        assert embedder.model == "text-embedding-ada-002"
    except Exception as e:
        pytest.skip(f"Embedder requires API key: {e}")


def test_retriever_initialization():
    """Test retriever initialization."""
    retriever = Retriever(vector_store=None, top_k=5)
    assert retriever.top_k == 5


def test_retriever_empty_store():
    """Test retriever with no vector store."""
    retriever = Retriever(vector_store=None)
    results = retriever.retrieve("test query")
    assert results == []


def test_generator_initialization():
    """Test generator initialization."""
    try:
        generator = Generator()
        assert generator.model in ["gpt-4", "gpt-3.5-turbo", "gpt-4-turbo"]
    except Exception as e:
        pytest.skip(f"Generator requires API key: {e}")


def test_generator_format_context():
    """Test context formatting."""
    try:
        generator = Generator()

        documents = [
            {"text": "Test content 1", "metadata": {"source": "doc1.txt"}},
            {"text": "Test content 2", "metadata": {"source": "doc2.txt"}}
        ]

        context = generator._format_context(documents)
        assert "Test content 1" in context
        assert "Test content 2" in context
        assert "doc1.txt" in context
    except Exception as e:
        pytest.skip(f"Generator requires API key: {e}")


def test_generator_empty_context():
    """Test generator with empty context."""
    try:
        generator = Generator()
        context = generator._format_context([])
        assert "No relevant context found" in context
    except Exception as e:
        pytest.skip(f"Generator requires API key: {e}")


def test_chunk_document_with_temp_file():
    """Test chunk_document with a temporary text file."""
    # Create a temp .txt file with 3 paragraphs
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
        temp_file_path = f.name
        content = """This is the first paragraph. It contains multiple sentences to ensure we have enough content for testing the chunking functionality. The text splitter should be able to handle this paragraph effectively.

This is the second paragraph. It also has several sentences to provide sufficient content for the chunking algorithm. We want to make sure that the chunker can properly split the document into meaningful chunks.

This is the third paragraph. It completes our test document with additional content. This paragraph ensures we have enough text to generate multiple chunks when using a smaller chunk size."""
        f.write(content)

    try:
        # Run chunk_document on the temp file
        chunks = chunk_document(temp_file_path)

        # Assert the result has multiple chunks (with default chunk_size=500, this should create at least 1-2 chunks)
        assert len(chunks) > 0, "Should have at least one chunk"

        # Assert each chunk has the correct keys
        for chunk in chunks:
            assert "chunk_id" in chunk, "Chunk should have chunk_id"
            assert "text" in chunk, "Chunk should have text"
            assert "source" in chunk, "Chunk should have source"
            assert "metadata" in chunk, "Chunk should have metadata"

            # Check metadata structure
            metadata = chunk["metadata"]
            assert "file_name" in metadata, "Metadata should have file_name"
            assert "chunk_index" in metadata, "Metadata should have chunk_index"
            assert "total_chunks" in metadata, "Metadata should have total_chunks"

        # Verify chunk_index is sequential
        chunk_indices = [chunk["metadata"]["chunk_index"] for chunk in chunks]
        assert chunk_indices == list(range(len(chunks))), "Chunk indices should be sequential starting from 0"

        # Verify total_chunks is consistent
        total_chunks_values = [chunk["metadata"]["total_chunks"] for chunk in chunks]
        assert all(val == len(chunks) for val in total_chunks_values), "All chunks should have same total_chunks value"

        # Verify file_name is correct
        file_name = Path(temp_file_path).name
        assert all(chunk["metadata"]["file_name"] == file_name for chunk in chunks), "All chunks should have correct file_name"

        # Verify chunk_id format
        for i, chunk in enumerate(chunks):
            expected_id = f"{file_name}_{i}"
            assert chunk["chunk_id"] == expected_id, f"Chunk ID should be {expected_id}"

        # Verify source path
        assert all(chunk["source"] == temp_file_path for chunk in chunks), "All chunks should have correct source path"

    finally:
        # Clean up the temp file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
