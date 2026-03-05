#!/bin/bash
# Test script for RAG ingestion API endpoints
# Assumes the FastAPI server is running on http://localhost:8000

echo "=========================================="
echo "RAG INGESTION API TESTS"
echo "=========================================="
echo ""

# Check if server is running
echo "1. Testing root endpoint..."
curl -s http://localhost:8000/ | python -m json.tool
echo ""
echo ""

# Health check
echo "2. Testing health endpoint..."
curl -s http://localhost:8000/api/v1/health | python -m json.tool
echo ""
echo ""

# Ingest documents
echo "3. Ingesting documents from data/raw..."
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"directory": "data/raw"}' | python -m json.tool
echo ""
echo ""

# Check health again to see updated document count
echo "4. Checking health after ingestion..."
curl -s http://localhost:8000/api/v1/health | python -m json.tool
echo ""
echo ""

echo "=========================================="
echo "TESTS COMPLETE"
echo "=========================================="
