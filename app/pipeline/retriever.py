"""
Document retrieval module.
Performs similarity search on vector store to retrieve relevant documents.
"""
import time
import logging
from typing import List, Dict, Optional
from google import genai
from google.genai import types
from app.config import settings
from app.db import vector_store

logger = logging.getLogger(__name__)


def retrieve(
    query: str,
    top_k: int = 5,
    threshold: float = 0.7,
    query_expansion: bool = False
) -> list[dict]:
    """
    Retrieve relevant documents for a query from the vector store.

    Args:
        query: Search query string
        top_k: Number of top documents to retrieve (default: 5)
        threshold: Minimum similarity score threshold (0-1, default: 0.7)
        query_expansion: Whether to expand query using LLM (default: False)

    Returns:
        List of result dictionaries with keys:
        - text: Document text content
        - source: Source file path
        - score: Similarity score (0-1, higher is better)

    Process:
        1. Optionally expand query using Gemini
        2. Call vector_store.search() to get top_k results
        3. Convert distances to similarity scores (1 - distance)
        4. Filter results below threshold
        5. Sort by score (highest first)
        6. Log query details and performance metrics
    """
    start_time = time.time()

    # Expand query if requested
    original_query = query
    if query_expansion:
        query = _expand_query(query)
        logger.info(f"Query expansion: '{original_query}' -> '{query}'")

    logger.info(f"Retrieving documents for query: '{query}' (top_k={top_k}, threshold={threshold})")

    # Search vector store
    raw_results = vector_store.search(query, top_k=top_k)

    # Process results: convert distances to similarity scores and filter
    filtered_results = []
    for result in raw_results:
        # ChromaDB returns cosine distance (0 = identical, 2 = opposite)
        # Convert to similarity score: similarity = 1 - (distance / 2)
        # This maps [0, 2] distance to [1, 0] similarity
        distance = result["score"]
        similarity_score = 1.0 - (distance / 2.0)

        # Apply threshold filter
        if similarity_score >= threshold:
            filtered_results.append({
                "text": result["text"],
                "source": result["source"],
                "score": similarity_score
            })

    # Sort by score (highest first)
    filtered_results.sort(key=lambda x: x["score"], reverse=True)

    # Calculate metrics
    elapsed_time = time.time() - start_time
    num_results = len(filtered_results)
    top_score = filtered_results[0]["score"] if filtered_results else 0.0

    # Log results
    logger.info(
        f"Retrieved {num_results} documents (filtered from {len(raw_results)}) "
        f"for query: '{original_query}' | "
        f"Top score: {top_score:.4f} | "
        f"Time: {elapsed_time:.3f}s"
    )

    return filtered_results


def _expand_query(query: str) -> str:
    """
    Expand a short query into a more detailed version using Gemini.

    Args:
        query: Original short query

    Returns:
        Expanded, more detailed query

    Example:
        'return policy' -> 'What is the product return and refund policy
        including time limits, conditions, and process?'
    """
    try:
        client = genai.Client(api_key=settings.gemini_api_key)

        response = client.models.generate_content(
            model=settings.llm_model,
            contents=f"Expand this query: {query}",
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are a query expansion assistant. Convert short user queries "
                    "into detailed, comprehensive questions that will improve document retrieval. "
                    "Expand the query to include relevant context, details, and related terms. "
                    "Keep the expanded query under 100 words."
                ),
                temperature=0.3,
                max_output_tokens=150,
            ),
        )

        expanded_query = response.text.strip() if response.text else query
        return expanded_query

    except Exception as e:
        logger.warning(f"Query expansion failed: {e}. Using original query.")
        return query


class Retriever:
    """
    Legacy class-based retriever for backward compatibility.
    Prefer using the retrieve() function directly.
    """

    def __init__(
        self,
        vector_store=None,
        top_k: int = None
    ):
        """
        Initialize the retriever.

        Args:
            vector_store: Vector store instance (unused, kept for compatibility)
            top_k: Number of top documents to retrieve
        """
        self.vector_store = vector_store
        self.top_k = top_k or settings.retrieval_top_k

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Search query
            top_k: Number of documents to retrieve (overrides default)
            filters: Optional metadata filters (unused)

        Returns:
            List of relevant documents with scores
        """
        k = top_k or self.top_k
        return retrieve(query, top_k=k)

    def retrieve_with_scores(
        self,
        query: str,
        top_k: Optional[int] = None
    ) -> List[tuple[Dict, float]]:
        """
        Retrieve documents with similarity scores.

        Args:
            query: Search query
            top_k: Number of documents to retrieve

        Returns:
            List of tuples (document, score)
        """
        k = top_k or self.top_k
        results = retrieve(query, top_k=k)
        return [(result, result["score"]) for result in results]
