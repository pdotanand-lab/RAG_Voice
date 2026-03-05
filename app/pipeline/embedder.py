"""
Embedding generation module.
Generates vector embeddings for text using Google Gemini's embedding model.
"""
import time
import logging
from typing import List
from google import genai
from google.genai import types
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)
from app.config import settings

logger = logging.getLogger(__name__)

# Gemini embedding model (separate from the audio/LLM model)
EMBEDDING_MODEL = "gemini-embedding-001"


class Embedder:
    """
    Generates embeddings for text chunks using Google Gemini.
    """

    def __init__(self, model: str = EMBEDDING_MODEL):
        """
        Initialize the embedder.

        Args:
            model: Gemini embedding model to use
        """
        self.model = model
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.total_tokens = 0

    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        embeddings = self.generate_embeddings([text])
        return embeddings[0] if embeddings else []

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts (alias for generate_embeddings).

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        return self.generate_embeddings(texts)


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a list of texts with batching and retry logic.

    Args:
        texts: List of texts to embed (will be batched internally)

    Returns:
        List of embedding vectors (list of floats for each text)

    Features:
        - Batches texts in groups of 100
        - Retries up to 3 times with exponential backoff
        - Logs timing
    """
    if not texts:
        return []

    client = genai.Client(api_key=settings.gemini_api_key)
    batch_size = 100

    all_embeddings = []
    start_time = time.time()

    # Process in batches
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_num = (i // batch_size) + 1
        total_batches = (len(texts) + batch_size - 1) // batch_size

        logger.info(f"Processing embedding batch {batch_num}/{total_batches} ({len(batch)} texts)")

        try:
            response = _create_embeddings_with_retry(client, batch)

            embeddings = [e.values for e in response.embeddings]
            all_embeddings.extend(embeddings)

            logger.info(f"Batch {batch_num}/{total_batches} completed: {len(batch)} embeddings")

        except Exception as e:
            logger.error(f"Failed to generate embeddings for batch {batch_num}: {e}")
            raise

    elapsed_time = time.time() - start_time
    logger.info(
        f"Embedding generation complete: {len(texts)} texts, {elapsed_time:.2f}s"
    )

    return all_embeddings


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((Exception,)),
    reraise=True
)
def _create_embeddings_with_retry(client: genai.Client, texts: list[str]):
    """
    Create embeddings with retry logic.

    Args:
        client: Gemini client instance
        texts: List of texts to embed

    Returns:
        Gemini API embed_content response

    Retries:
        - 3 attempts total
        - Exponential backoff: 2s, 4s, 8s (max 10s)
    """
    return client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
    )
