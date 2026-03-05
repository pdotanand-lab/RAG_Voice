"""
Pydantic models for request/response validation.
"""
from pydantic import BaseModel, Field
from typing import List, Optional


class QueryRequest(BaseModel):
    """Request model for RAG query."""
    session_id: str = Field(..., description="Unique session identifier")
    message: str = Field(..., description="User query message")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "session_id": "user-123-session-456",
                    "message": "What is the return policy?"
                }
            ]
        }
    }


class QueryResponse(BaseModel):
    """Response model for RAG query."""
    response: str = Field(..., description="Generated response text")
    sources: List[str] = Field(default_factory=list, description="Source documents used")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    latency_ms: float = Field(..., description="Response latency in milliseconds")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "response": "Our return policy allows returns within 30 days...",
                    "sources": ["policy_doc.pdf", "faq.txt"],
                    "confidence": 0.95,
                    "latency_ms": 342.5
                }
            ]
        }
    }


class IngestRequest(BaseModel):
    """Request model for document ingestion."""
    directory: str = Field(default="data/raw", description="Directory path containing documents to ingest")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "directory": "data/raw"
                }
            ]
        }
    }


class IngestResponse(BaseModel):
    """Response model for document ingestion."""
    status: str = Field(..., description="Ingestion status")
    documents_processed: int = Field(..., description="Number of documents processed")
    chunks_created: int = Field(..., description="Number of chunks created")
    message: Optional[str] = Field(None, description="Additional message or error details")


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str = Field(..., description="Service status")
    vector_store: str = Field(..., description="Vector store type")
    document_count: int = Field(..., description="Number of documents in vector store")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "status": "healthy",
                    "vector_store": "chromadb",
                    "document_count": 42
                }
            ]
        }
    }


class TranscribeRequest(BaseModel):
    """Request model for speech-to-text transcription."""
    session_id: str = Field(..., description="Unique session identifier")
    audio_data: Optional[str] = Field(None, description="Base64 encoded audio data")


class TranscribeResponse(BaseModel):
    """Response model for speech-to-text transcription."""
    text: str = Field(..., description="Transcribed text")
    session_id: str = Field(..., description="Session identifier")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Transcription confidence")
    language: str = Field(..., description="Detected language (e.g. 'english')")
    duration_ms: int = Field(..., description="Audio duration in milliseconds")


class SynthesizeRequest(BaseModel):
    """Request model for text-to-speech synthesis."""
    text: str = Field(..., description="Text to synthesize")
    voice: Optional[str] = Field(None, description="Voice to use for synthesis")


class SynthesizeResponse(BaseModel):
    """Response model for text-to-speech synthesis."""
    audio_url: str = Field(..., description="URL to synthesized audio")
    duration_ms: float = Field(..., description="Audio duration in milliseconds")
