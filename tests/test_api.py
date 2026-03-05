"""
API endpoint tests.
"""
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_root_endpoint():
    """Test root endpoint returns running status."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "running"}


def test_health_endpoint():
    """Test health check endpoint."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "vector_store" in data
    assert "document_count" in data


def test_query_endpoint():
    """Test RAG query endpoint."""
    response = client.post(
        "/api/v1/query",
        json={
            "session_id": "test-session",
            "message": "Test query"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "response" in data
    assert "sources" in data
    assert "confidence" in data
    assert "latency_ms" in data


def test_chat_endpoint():
    """Test chat endpoint."""
    response = client.post(
        "/api/v1/chat",
        json={
            "session_id": "test-session",
            "message": "Test message"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "response" in data


def test_ingest_endpoint():
    """Test document ingestion endpoint."""
    response = client.post(
        "/api/v1/ingest",
        json={
            "file_path": "./data/raw/test.txt"
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "chunks_created" in data
    assert "file_path" in data


def test_invalid_query():
    """Test query with missing fields."""
    response = client.post(
        "/api/v1/query",
        json={
            "session_id": "test-session"
            # Missing 'message' field
        }
    )
    assert response.status_code == 422  # Validation error
