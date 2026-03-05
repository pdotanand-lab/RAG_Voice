"""
Admin API routes for health check and document ingestion.
"""
import logging
from pathlib import Path
from fastapi import APIRouter, HTTPException
from app.models.schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse
)
from app.config import settings
from app.pipeline.chunker import chunk_all_documents
from app.db import vector_store

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.

    Returns:
    - Service status ('healthy' or 'unhealthy')
    - Vector store connection status ('connected' or 'disconnected')
    - Number of documents in the vector store
    """
    try:
        # Initialize vector store if not already initialized
        vector_store.initialize_store()

        # Get document count
        doc_count = vector_store.get_document_count()

        return HealthResponse(
            status="healthy",
            vector_store="connected",
            document_count=doc_count
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="unhealthy",
            vector_store="disconnected",
            document_count=0
        )


@router.post("/ingest", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest):
    """
    Ingest all documents from a directory into the vector store.

    Process:
    1. Load all supported documents from directory (default: data/raw)
    2. Chunk the documents using RecursiveCharacterTextSplitter
    3. Generate embeddings using Gemini text-embedding-004
    4. Store in ChromaDB vector database

    Supported formats: PDF, TXT, DOCX, MD

    Args:
        request: IngestRequest with directory path (default: "data/raw")

    Returns:
        IngestResponse with status, documents_processed, and chunks_created
    """
    try:
        directory = request.directory
        logger.info(f"Starting document ingestion from directory: {directory}")

        # Validate directory exists
        dir_path = Path(directory)
        if not dir_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Directory not found: {directory}"
            )

        if not dir_path.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"Path is not a directory: {directory}"
            )

        # Step 1: Chunk all documents in the directory
        logger.info("Step 1: Chunking documents...")
        chunks = chunk_all_documents(directory)

        if not chunks:
            return IngestResponse(
                status="success",
                documents_processed=0,
                chunks_created=0,
                message="No supported documents found in directory"
            )

        # Count unique source files
        unique_sources = set(chunk["source"] for chunk in chunks)
        documents_processed = len(unique_sources)

        logger.info(f"Chunked {documents_processed} documents into {len(chunks)} chunks")

        # Step 2: Initialize vector store
        logger.info("Step 2: Initializing vector store...")
        vector_store.initialize_store()

        # Step 3: Add documents (this will generate embeddings and store them)
        logger.info("Step 3: Generating embeddings and storing in vector database...")
        chunks_added = vector_store.add_documents(chunks)

        logger.info(
            f"Ingestion complete: {documents_processed} documents, "
            f"{chunks_added} chunks indexed"
        )

        return IngestResponse(
            status="success",
            documents_processed=documents_processed,
            chunks_created=chunks_added,
            message=f"Successfully ingested {documents_processed} documents into vector store"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ingestion failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Ingestion failed: {str(e)}"
        )
