"""
Response generation module.
Generates responses using Gemini LLM with retrieved context.
"""
import time
import logging
from typing import List, Dict, Optional
from google import genai
from google.genai import types
from app.config import settings

logger = logging.getLogger(__name__)

# System prompt template for NovaTech Solutions customer support
SYSTEM_PROMPT_TEMPLATE = """You are a helpful customer support agent for NovaTech Solutions.
Use ONLY the following context to answer the user's question.
If the context does not contain enough information to answer, say: 'I don't have that information. Would you like me to connect you with a human agent?'
Keep responses concise (2-3 sentences) and conversational since they will be read aloud by a voice system.
Never use bullet points, markdown, or special formatting.

Context:
{context}"""

# Fallback response when no context is available
FALLBACK_RESPONSE = "I don't have that information. Would you like me to connect you with a human agent?"


def generate_response(
    query: str,
    context_chunks: list[dict],
    conversation_history: list[dict] = None
) -> dict:
    """
    Generate a response using Gemini's generate_content API with RAG context.

    Args:
        query: User's question/query
        context_chunks: Retrieved document chunks from vector store
                       Each chunk should have: {text, source, score}
        conversation_history: Previous conversation messages
                             Format: [{"role": "user|assistant", "content": "..."}]

    Returns:
        Dictionary with keys:
        - response: Generated text response
        - sources: List of unique source file paths used
        - confidence: Average retrieval score (0-1)
    """
    start_time = time.time()

    # Handle case with no retrieved chunks
    if not context_chunks:
        logger.warning(f"No context chunks provided for query: '{query}'. Returning fallback.")
        return {
            "response": FALLBACK_RESPONSE,
            "sources": [],
            "confidence": 0.0
        }

    # Format context from chunks with source references
    context = _format_context(context_chunks)

    # Build system prompt
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)

    # Load configuration
    model_name = settings.llm_model
    temperature = settings.llm_temperature

    # Build Gemini conversation history (convert from OpenAI format)
    gemini_history = []
    if conversation_history:
        for msg in conversation_history:
            role = "model" if msg["role"] == "assistant" else "user"
            gemini_history.append(
                types.Content(
                    role=role,
                    parts=[types.Part(text=msg["content"])]
                )
            )

    prompt_length = len(system_prompt) + len(query)
    logger.info(
        f"Generating response | Query: '{query[:50]}...' | "
        f"Model: {model_name} | Chunks: {len(context_chunks)} | "
        f"Prompt length: {prompt_length} chars"
    )

    try:
        client = genai.Client(api_key=settings.gemini_api_key)

        # Start a chat session with history
        chat = client.chats.create(
            model=model_name,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=300,
            ),
            history=gemini_history,
        )

        response = chat.send_message(query)

        # Extract response text
        response_text = response.text.strip() if response.text else FALLBACK_RESPONSE
        response_length = len(response_text)

        # Extract unique sources
        sources = list(set(chunk["source"] for chunk in context_chunks))

        # Calculate confidence as average retrieval score
        confidence = sum(chunk["score"] for chunk in context_chunks) / len(context_chunks)

        elapsed_time = time.time() - start_time
        logger.info(
            f"Response generated | Model: {model_name} | "
            f"Prompt: {prompt_length} chars | Response: {response_length} chars | "
            f"Confidence: {confidence:.3f} | Time: {elapsed_time:.3f}s"
        )

        return {
            "response": response_text,
            "sources": sources,
            "confidence": confidence
        }

    except Exception as e:
        logger.error(f"Failed to generate response: {e}")
        return {
            "response": FALLBACK_RESPONSE,
            "sources": [],
            "confidence": 0.0
        }


def _format_context(chunks: list[dict]) -> str:
    """
    Format context chunks into a readable text block with source references.

    Args:
        chunks: List of retrieved chunks with text and source

    Returns:
        Formatted context string
    """
    if not chunks:
        return "No relevant information found."

    context_parts = []
    for chunk in chunks:
        text = chunk.get("text", "")
        source = chunk.get("source", "Unknown")
        filename = source.split("/")[-1] if "/" in source else source.split("\\")[-1]
        context_parts.append(f"[Source: {filename}]\n{text}")

    return "\n\n".join(context_parts)


class Generator:
    """
    Legacy class-based generator for backward compatibility.
    Prefer using the generate_response() function directly.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: Optional[float] = None
    ):
        self.model = model or settings.llm_model
        self.temperature = temperature or settings.llm_temperature

    def generate(
        self,
        query: str,
        context_documents: List[Dict],
        chat_history: Optional[List[Dict]] = None
    ) -> Dict:
        """Generate a response using Gemini with context."""
        result = generate_response(query, context_documents, chat_history)
        return {
            "text": result["response"],
            "sources": result["sources"],
            "confidence": result["confidence"]
        }

    def _format_context(self, documents: List[Dict]) -> str:
        """Format retrieved documents into context string."""
        return _format_context(documents)
