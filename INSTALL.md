# Installation Guide

## Quick Install

### 1. Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy the environment template
cp .env.example .env

# Edit .env and add your OpenAI API key
# OPENAI_API_KEY=your_actual_api_key_here
```

### 3. Run the Application

```bash
# Start the FastAPI server with auto-reload
uvicorn app.main:app --reload

# Or with custom host and port
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Access the API

Open your browser and navigate to:
- **API Documentation**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/api/v1/health

## Verify Installation

Once the server is running, test the endpoints:

```bash
# Test root endpoint
curl http://localhost:8000/

# Test health endpoint
curl http://localhost:8000/api/v1/health

# Test query endpoint
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"session_id": "test-123", "message": "Hello"}'
```

## Available Endpoints

You'll see these endpoints at http://localhost:8000/docs:

### RAG Endpoints
- `POST /api/v1/query` - Single RAG query
- `POST /api/v1/chat` - Conversational chat

### Voice Endpoints
- `POST /api/v1/voice/transcribe` - Speech-to-text
- `POST /api/v1/voice/synthesize` - Text-to-speech

### Admin Endpoints
- `GET /api/v1/health` - Health check
- `POST /api/v1/ingest` - Ingest documents

## Troubleshooting

### Issue: "ModuleNotFoundError"
**Solution**: Make sure you've installed all dependencies:
```bash
pip install -r requirements.txt
```

### Issue: "openai_api_key field required"
**Solution**: Set your OpenAI API key in the `.env` file:
```bash
OPENAI_API_KEY=your_actual_api_key_here
```

### Issue: "Address already in use"
**Solution**: Change the port in `.env`:
```bash
SERVER_PORT=8001
```

Or kill the process using port 8000:
```bash
# Windows
netstat -ano | findstr :8000
taskkill /PID <PID> /F

# Linux/Mac
lsof -ti:8000 | xargs kill -9
```

## Next Steps

1. Add your documents to `data/raw/`
2. Use the `/api/v1/ingest` endpoint to process them
3. Query your documents using `/api/v1/query`
4. Build your voice calling agent!

For full documentation, see [README.md](README.md)
