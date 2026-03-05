"""
RAG API routes for query and chat endpoints.
"""
import time
import logging
from fastapi import APIRouter, HTTPException
from app.models.schemas import QueryRequest, QueryResponse
from app.pipeline.retriever import retrieve
from app.pipeline.generator import generate_response
from app.db.session_store import get_history, add_message

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Process a single-turn RAG query and return a response with sources.

    This endpoint (stateless):
    1. Retrieves relevant documents from the vector store
    2. Generates a response using the LLM with context
    3. Returns the response with source citations and confidence

    No conversation history is used - each query is independent.

    Args:
        request: QueryRequest with session_id and message

    Returns:
        QueryResponse with response, sources, confidence, and latency_ms
    """
    start_time = time.time()

    try:
        logger.info(f"Processing query | Session: {request.session_id} | Message: '{request.message}'")

        # Step 1: Retrieve relevant documents from vector store
        context_chunks = retrieve(
            query=request.message,
            top_k=5,
            threshold=0.7
        )

        logger.info(f"Retrieved {len(context_chunks)} relevant chunks")

        # Step 2: Generate response using LLM (no conversation history)
        result = generate_response(
            query=request.message,
            context_chunks=context_chunks,
            conversation_history=[]  # Single-turn: no history
        )

        # Calculate latency
        latency_ms = (time.time() - start_time) * 1000

        logger.info(
            f"Query completed | Session: {request.session_id} | "
            f"Confidence: {result['confidence']:.3f} | "
            f"Latency: {latency_ms:.1f}ms"
        )

        return QueryResponse(
            response=result["response"],
            sources=result["sources"],
            confidence=result["confidence"],
            latency_ms=latency_ms
        )

    except Exception as e:
        logger.error(f"Query failed | Session: {request.session_id} | Error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Query processing failed: {str(e)}"
        )


@router.post("/chat", response_model=QueryResponse)
async def chat(request: QueryRequest):
    """
    Process a multi-turn conversational chat message with session context.

    This endpoint (stateful):
    1. Loads conversation history from session store using session_id
    2. Retrieves relevant documents from the vector store
    3. Generates a response using the LLM with context and history
    4. Saves the new user message and assistant response to session
    5. Maintains only the last 5 turns (10 messages) in history

    Args:
        request: QueryRequest with session_id and message

    Returns:
        QueryResponse with response, sources, confidence, and latency_ms
    """
    start_time = time.time()

    try:
        logger.info(f"Processing chat | Session: {request.session_id} | Message: '{request.message}'")

        # Step 1: Load conversation history from session store
        history = get_history(request.session_id)
        logger.info(f"Loaded {len(history)} messages from session history")

        # Step 2: Retrieve relevant documents from vector store
        context_chunks = retrieve(
            query=request.message,
            top_k=5,
            threshold=0.7
        )

        logger.info(f"Retrieved {len(context_chunks)} relevant chunks")

        # Step 3: Generate response using LLM with context and history
        result = generate_response(
            query=request.message,
            context_chunks=context_chunks,
            conversation_history=history
        )

        # Step 4: Save user message and assistant response to session
        add_message(request.session_id, "user", request.message)
        add_message(request.session_id, "assistant", result["response"])

        # Step 5: Trim history to keep only last 5 turns (10 messages)
        # Get updated history
        updated_history = get_history(request.session_id)
        if len(updated_history) > 10:
            # Clear session and re-add only the last 10 messages
            from app.db.session_store import clear_session
            clear_session(request.session_id)

            # Re-add last 10 messages
            for msg in updated_history[-10:]:
                add_message(request.session_id, msg["role"], msg["content"])

            logger.info(f"Trimmed session history to last 10 messages")

        # Calculate latency
        latency_ms = (time.time() - start_time) * 1000

        logger.info(
            f"Chat completed | Session: {request.session_id} | "
            f"Confidence: {result['confidence']:.3f} | "
            f"Latency: {latency_ms:.1f}ms"
        )

        return QueryResponse(
            response=result["response"],
            sources=result["sources"],
            confidence=result["confidence"],
            latency_ms=latency_ms
        )

    except Exception as e:
        logger.error(f"Chat failed | Session: {request.session_id} | Error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Chat processing failed: {str(e)}"
        )
