"""
Test script for document ingestion pipeline.
Tests the end-to-end flow: chunking -> embedding -> vector store.
"""
import logging
import sys
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def test_ingestion():
    """Test the complete ingestion pipeline."""
    from app.pipeline.chunker import chunk_all_documents
    from app.db import vector_store

    logger.info("=" * 60)
    logger.info("TESTING DOCUMENT INGESTION PIPELINE")
    logger.info("=" * 60)

    # Step 1: Check if data/raw directory has files
    raw_dir = Path("data/raw")
    if not raw_dir.exists():
        logger.error("data/raw directory not found!")
        return False

    files = list(raw_dir.glob("*.txt")) + list(raw_dir.glob("*.md")) + \
            list(raw_dir.glob("*.pdf")) + list(raw_dir.glob("*.docx"))

    if not files:
        logger.warning("No documents found in data/raw/")
        logger.info("Creating a test document...")

        test_file = raw_dir / "test_doc.txt"
        with open(test_file, "w", encoding="utf-8") as f:
            f.write("""
# Test Document for RAG Pipeline

This is a test document to verify the ingestion pipeline.

## Section 1: Introduction
The RAG (Retrieval Augmented Generation) system processes documents in three stages:
chunking, embedding, and storage in a vector database.

## Section 2: Chunking
Documents are split into smaller chunks using RecursiveCharacterTextSplitter.
This ensures that each chunk maintains semantic coherence.

## Section 3: Embedding
Each chunk is converted into a vector embedding using OpenAI's text-embedding-ada-002 model.
These embeddings capture the semantic meaning of the text.

## Section 4: Vector Storage
Embeddings are stored in ChromaDB, a persistent vector database that enables
efficient similarity search for retrieval.
            """)
        logger.info(f"Created test document: {test_file}")

    # Step 2: Chunk documents
    logger.info("\n" + "=" * 60)
    logger.info("STEP 1: CHUNKING DOCUMENTS")
    logger.info("=" * 60)

    try:
        chunks = chunk_all_documents("data/raw")
        logger.info(f"✓ Successfully chunked documents: {len(chunks)} chunks created")
    except Exception as e:
        logger.error(f"✗ Chunking failed: {e}", exc_info=True)
        return False

    if not chunks:
        logger.error("No chunks were created!")
        return False

    # Step 3: Initialize vector store
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: INITIALIZING VECTOR STORE")
    logger.info("=" * 60)

    try:
        vector_store.initialize_store()
        logger.info("✓ Vector store initialized successfully")
    except Exception as e:
        logger.error(f"✗ Vector store initialization failed: {e}", exc_info=True)
        return False

    # Step 4: Add documents (generate embeddings and store)
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: GENERATING EMBEDDINGS AND STORING")
    logger.info("=" * 60)

    try:
        chunks_added = vector_store.add_documents(chunks)
        logger.info(f"✓ Successfully added {chunks_added} chunks to vector store")
    except Exception as e:
        logger.error(f"✗ Failed to add documents: {e}", exc_info=True)
        return False

    # Step 5: Verify storage
    logger.info("\n" + "=" * 60)
    logger.info("STEP 4: VERIFYING STORAGE")
    logger.info("=" * 60)

    try:
        doc_count = vector_store.get_document_count()
        logger.info(f"✓ Vector store now contains {doc_count} documents")
    except Exception as e:
        logger.error(f"✗ Failed to get document count: {e}", exc_info=True)
        return False

    # Step 6: Test search
    logger.info("\n" + "=" * 60)
    logger.info("STEP 5: TESTING SEARCH")
    logger.info("=" * 60)

    try:
        test_query = "What is the RAG pipeline?"
        results = vector_store.search(test_query, top_k=3)

        logger.info(f"Query: '{test_query}'")
        logger.info(f"Found {len(results)} results:\n")

        for i, result in enumerate(results, 1):
            logger.info(f"Result {i}:")
            logger.info(f"  Score: {result['score']:.4f}")
            logger.info(f"  Source: {result['metadata'].get('file_name', 'unknown')}")
            logger.info(f"  Text preview: {result['text'][:100]}...")
            logger.info("")

        logger.info("✓ Search completed successfully")

    except Exception as e:
        logger.error(f"✗ Search failed: {e}", exc_info=True)
        return False

    # Success!
    logger.info("\n" + "=" * 60)
    logger.info("ALL TESTS PASSED!")
    logger.info("=" * 60)
    logger.info(f"Total documents processed: {len(set(c['source'] for c in chunks))}")
    logger.info(f"Total chunks created: {len(chunks)}")
    logger.info(f"Vector store size: {doc_count}")
    logger.info("\nThe ingestion pipeline is working correctly!")

    return True


if __name__ == "__main__":
    try:
        success = test_ingestion()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        logger.info("\nTest interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        sys.exit(1)
