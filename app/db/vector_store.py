"""
Vector store management for document embeddings.
Uses ChromaDB as persistent local vector store.
"""
import logging
from typing import List, Dict, Optional
from pathlib import Path
import chromadb
from chromadb.config import Settings as ChromaSettings
from app.config import settings
from app.pipeline.embedder import generate_embeddings

logger = logging.getLogger(__name__)

# Global collection instance
_collection = None
_client = None


def initialize_store(collection_name: str = "knowledge_base", persist_directory: str = None) -> chromadb.Collection:
    """
    Initialize or load the ChromaDB vector store.

    Args:
        collection_name: Name of the collection (default: 'knowledge_base')
        persist_directory: Directory to persist the vector store (default: data/chroma_db/)

    Returns:
        ChromaDB collection instance
    """
    global _collection, _client

    if persist_directory is None:
        persist_directory = "data/chroma_db"

    # Ensure persist directory exists
    Path(persist_directory).mkdir(parents=True, exist_ok=True)

    # Initialize ChromaDB client
    _client = chromadb.PersistentClient(
        path=persist_directory,
        settings=ChromaSettings(
            anonymized_telemetry=False,
            allow_reset=True
        )
    )

    # Get or create collection
    _collection = _client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    logger.info(f"Initialized ChromaDB collection '{collection_name}' at {persist_directory}")
    logger.info(f"Current document count: {_collection.count()}")

    return _collection


def add_documents(chunks: list[dict]) -> int:
    """
    Add chunked documents to the vector store.

    Args:
        chunks: List of chunk dictionaries from chunker.py with keys:
                {chunk_id, text, source, metadata}

    Returns:
        Number of documents added

    Process:
        1. Extracts texts from chunks
        2. Generates embeddings using Gemini
        3. Adds to ChromaDB with metadata
    """
    global _collection

    if _collection is None:
        initialize_store()

    if not chunks:
        logger.warning("No chunks provided to add_documents")
        return 0

    logger.info(f"Adding {len(chunks)} chunks to vector store...")

    # Extract data from chunks
    texts = [chunk["text"] for chunk in chunks]
    ids = [chunk["chunk_id"] for chunk in chunks]
    metadatas = []

    for chunk in chunks:
        # Flatten metadata for ChromaDB (must be primitive types)
        metadata = {
            "source": chunk["source"],
            "file_name": chunk["metadata"]["file_name"],
            "chunk_index": chunk["metadata"]["chunk_index"],
            "total_chunks": chunk["metadata"]["total_chunks"]
        }
        metadatas.append(metadata)

    # Generate embeddings
    logger.info("Generating embeddings...")
    embeddings = generate_embeddings(texts)

    # Add to collection
    logger.info("Adding documents to ChromaDB...")
    _collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    logger.info(f"Successfully added {len(chunks)} chunks to vector store")

    return len(chunks)


def search(query: str, top_k: int = 5) -> list[dict]:
    """
    Search the vector store for similar documents.

    Args:
        query: Search query string
        top_k: Number of results to return (default: 5)

    Returns:
        List of result dictionaries with keys:
        - text: Document text
        - source: Source file path
        - score: Similarity score (distance)
        - metadata: Original metadata dict

    Process:
        1. Generates embedding for query
        2. Searches ChromaDB collection
        3. Formats results
    """
    global _collection

    if _collection is None:
        initialize_store()

    logger.info(f"Searching for: '{query}' (top_k={top_k})")

    # Generate query embedding
    query_embedding = generate_embeddings([query])[0]

    # Query collection
    results = _collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    # Format results
    formatted_results = []

    if results["documents"] and results["documents"][0]:
        documents = results["documents"][0]
        distances = results["distances"][0]
        metadatas = results["metadatas"][0]

        for i in range(len(documents)):
            result = {
                "text": documents[i],
                "source": metadatas[i].get("source", "unknown"),
                "score": distances[i],
                "metadata": metadatas[i]
            }
            formatted_results.append(result)

    logger.info(f"Found {len(formatted_results)} results")

    return formatted_results


def get_document_count() -> int:
    """
    Get the number of documents in the vector store.

    Returns:
        Total document count
    """
    global _collection

    if _collection is None:
        initialize_store()

    count = _collection.count()
    logger.info(f"Vector store contains {count} documents")

    return count


def reset_store() -> None:
    """
    Clear all documents from the vector store.

    Warning: This will delete all stored documents and embeddings!
    """
    global _collection, _client

    if _client is None:
        initialize_store()

    logger.warning("Resetting vector store - all documents will be deleted!")

    _client.reset()

    # Reinitialize collection
    _collection = _client.get_or_create_collection(
        name="knowledge_base",
        metadata={"hnsw:space": "cosine"}
    )

    logger.info("Vector store reset complete")


# Legacy class wrapper for backward compatibility
class VectorStore:
    """
    Legacy vector database wrapper for storing and querying document embeddings.
    Use the module-level functions instead.
    """

    def __init__(
        self,
        store_type: str = None,
        persist_directory: str = None
    ):
        """
        Initialize the vector store.

        Args:
            store_type: Type of vector store (only 'chromadb' supported)
            persist_directory: Directory to persist the vector store
        """
        self.store_type = store_type or settings.vector_store_type
        self.persist_directory = persist_directory or settings.vector_store_path

        # Ensure persist directory exists
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

        # Initialize ChromaDB
        if self.store_type == "chromadb":
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            self.collection = self.client.get_or_create_collection(
                name="rag_documents",
                metadata={"hnsw:space": "cosine"}
            )
        else:
            self.client = None
            self.collection = None

    def count(self) -> int:
        """Get the number of documents in the store."""
        if self.store_type == "chromadb":
            return self.collection.count()
        return 0

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict] = None
    ) -> Dict:
        """Query the vector store for similar documents."""
        if self.store_type == "chromadb":
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filters
            )

            return {
                "documents": results["documents"][0] if results["documents"] else [],
                "distances": results["distances"][0] if results["distances"] else [],
                "metadatas": results["metadatas"][0] if results["metadatas"] else [],
                "ids": results["ids"][0] if results["ids"] else []
            }
        return {
            "documents": [],
            "distances": [],
            "metadatas": [],
            "ids": []
        }
