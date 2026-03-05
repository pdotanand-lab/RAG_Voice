# RAG Call Agent

An AI-powered voice assistant that answers questions over your own documents.
A caller speaks a question; the agent transcribes the speech, retrieves relevant
context from a vector database, generates a grounded response with an LLM, and
speaks the answer back — all in a single round-trip.

Built with **FastAPI**, **ChromaDB**, and the **Google Gemini API** (Gemini 2.5 Flash · Gemini Embedding · Gemini TTS).

---

## Recent Changes (2025-03-05)

Migrated the entire AI stack from OpenAI to **Google Gemini**:

| Component | Before | After |
|---|---|---|
| **LLM** | `gpt-4` (OpenAI) | `gemini-2.5-flash` (Google) |
| **STT** | `whisper-1` via OpenAI | `gemini-2.5-flash` via `generateContent` + inline audio |
| **TTS** | `tts-1` (OpenAI) / ElevenLabs | `gemini-2.5-flash-preview-tts` via `generateContent` |
| **Embeddings** | `text-embedding-ada-002` | `gemini-embedding-001` (3072 dims) |
| **Audio output format** | MP3 | WAV (24 kHz, 16-bit mono, RIFF header) |

### Bug fixes applied during migration

1. **TTS model 404** — `.env` had `TTS_MODEL=gemini-2.5-flash-tts` (non-existent); fixed to `gemini-2.5-flash-preview-tts`.
2. **STT endpoint 404** — `stt.py` used a non-existent `transcribeAudio` endpoint; replaced with `generateContent` with inline base64 audio.
3. **Audio playback in browser** — `test_voice.html` used `audio/mpeg` MIME type; fixed to `audio/wav` to match Gemini TTS output.
4. **Embedding model 404** — `embedder.py` used `models/text-embedding-004` (does not exist); fixed to `gemini-embedding-001`.

---

## Features

| Area | What's implemented |
|---|---|
| **RAG pipeline** | PDF / TXT / DOCX / MD ingestion → LangChain chunking → `gemini-embedding-001` embeddings (3072 dims) → ChromaDB vector store → cosine-similarity retrieval with optional query expansion |
| **Speech-to-Text** | Gemini 2.5 Flash via `generateContent` with inline audio; returns transcript text |
| **Text-to-Speech** | Gemini 2.5 Flash Preview TTS via `generateContent`; returns WAV (24 kHz, 16-bit mono) |
| **Unified voice call** | `POST /api/v1/voice/call` — STT → retrieval → generation → TTS in one request with per-stage latency |
| **Stateful chat** | Session store keeps the last 5 conversation turns (10 messages) per `session_id` |
| **Browser test UI** | `/voice-test` — record mic audio, send to the pipeline, hear and read the response |
| **Admin** | Health check + one-shot document ingestion endpoint |

---

## Project Structure

```
RAG_Call_Agent/
├── app/
│   ├── main.py               # FastAPI app, middleware, route registration
│   ├── config.py             # Pydantic Settings (loaded from .env)
│   ├── api/
│   │   ├── voice_routes.py   # /voice/transcribe  /voice/synthesize  /voice/call
│   │   ├── rag_routes.py     # /query  /chat
│   │   └── admin_routes.py   # /health  /ingest
│   ├── pipeline/
│   │   ├── chunker.py        # Document → chunks (LangChain splitter)
│   │   ├── embedder.py       # gemini-embedding-001 with batching + retry
│   │   ├── retriever.py      # ChromaDB search + optional LLM query expansion
│   │   └── generator.py      # Gemini 2.5 Flash completion with RAG context
│   ├── voice/
│   │   ├── stt.py            # transcribe() via Gemini generateContent + inline audio
│   │   └── tts.py            # synthesize() via Gemini TTS → WAV output
│   ├── db/
│   │   ├── vector_store.py   # ChromaDB wrapper
│   │   └── session_store.py  # In-memory session management (thread-safe, TTL 60 min)
│   ├── models/
│   │   └── schemas.py        # Pydantic request / response models
│   └── static/
│       └── test_voice.html   # Browser-based voice test console
├── data/
│   ├── raw/                  # Drop source documents here before ingestion
│   ├── processed/            # Saved chunk JSON (written by chunker)
│   └── chroma_db/            # Persistent ChromaDB storage
├── tests/
├── .env.example              # All supported environment variables
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- A [Google AI Studio API key](https://aistudio.google.com/app/apikey) (free tier available)

### 1 — Install

```bash
# Create and activate a virtual environment
python -m venv venv-ragcallagent
source venv-ragcallagent/Scripts/activate   # Windows (Git Bash / WSL)
# source venv-ragcallagent/bin/activate     # Linux / macOS

# Install dependencies
pip install -r requirements.txt
```

### 2 — Configure

```bash
cp .env.example .env
```

Open `.env` and set at minimum:

```env
GOOGLE_API_KEY=AIza...
```

See the [Configuration](#configuration) section for all available variables.

### 3 — Ingest documents

Drop your PDF, TXT, DOCX, or Markdown files into `data/raw/`, then call the
ingest endpoint (or run the server first and hit it via the Swagger UI):

```bash
curl -s -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"directory": "data/raw"}'
```

> **Note:** The vector store is empty by default. RAG responses will be generic
> until at least one document is ingested.

### 4 — Run

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

| URL | What's there |
|---|---|
| `http://localhost:8000/docs` | Interactive Swagger UI |
| `http://localhost:8000/redoc` | ReDoc documentation |
| `http://localhost:8000/voice-test` | Browser voice test console |

### 5 — Docker (optional)

```bash
docker-compose up -d          # build + start
docker-compose logs -f        # follow logs
docker-compose down           # stop
```

---

## API Reference

### Voice

#### `POST /api/v1/voice/call` — unified pipeline

The primary endpoint. Accepts a voice recording and returns the agent's spoken
response together with the full transcript and per-stage latency breakdown.

**Request** — `multipart/form-data`

| Field | Type | Required | Notes |
|---|---|---|---|
| `audio` | file | yes | WAV, MP3, WebM, M4A — max 25 MB |
| `session_id` | string | yes | Identifies the conversation; history is maintained across calls |

**Response** — `application/json`

```json
{
  "user_text":    "What are your business hours?",
  "agent_text":   "Our support team is available Monday through Friday, 9 AM to 6 PM EST.",
  "sources":      ["faq.pdf"],
  "confidence":   0.91,
  "audio_base64": "<base64-encoded WAV>",
  "latency": {
    "stt_ms":        620,
    "retrieval_ms":  210,
    "generation_ms": 1840,
    "tts_ms":        530,
    "total_ms":      3200
  }
}
```

> `audio_base64` decodes to a standard RIFF WAV file (24 kHz, 16-bit mono).

A server-side `WARNING` is logged when `total_ms` exceeds 5 000 ms.

```bash
curl -X POST http://localhost:8000/api/v1/voice/call \
  -F "audio=@question.webm" \
  -F "session_id=user-123"
```

---

#### `POST /api/v1/voice/transcribe` — speech-to-text only

**Request** — `multipart/form-data`: `audio` (file) + `session_id` (string, optional)

**Response**

```json
{
  "text":        "What is the return policy?",
  "session_id":  "user-123",
  "confidence":  0.94,
  "language":    "english",
  "duration_ms": 2350
}
```

> Gemini STT returns `[ Silence ]` for silent or tone-only audio — this is
> expected behaviour.

```bash
curl -X POST http://localhost:8000/api/v1/voice/transcribe \
  -F "audio=@recording.wav" \
  -F "session_id=user-123"
```

---

#### `POST /api/v1/voice/synthesize` — text-to-speech only

**Request** — `application/json`

```json
{ "text": "Hello, how can I help you today?" }
```

**Response** — `audio/wav` (WAV binary stream)

```bash
curl -X POST http://localhost:8000/api/v1/voice/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello!"}' \
  --output response.wav
```

---

### RAG / Chat

#### `POST /api/v1/query` — stateless single-turn

```json
{ "session_id": "user-123", "message": "What is the cancellation policy?" }
```

**Response**

```json
{
  "response":    "You can cancel within 30 days for a full refund.",
  "sources":     ["terms.pdf"],
  "confidence":  0.88,
  "latency_ms":  1240.5
}
```

#### `POST /api/v1/chat` — stateful multi-turn

Same request/response shape as `/query`. Session history (last 5 turns) is
automatically loaded and saved.

---

### Admin

#### `GET /api/v1/health`

```json
{ "status": "healthy", "vector_store": "chromadb", "document_count": 128 }
```

#### `POST /api/v1/ingest`

```json
{ "directory": "data/raw" }
```

Chunks all documents in the directory, generates embeddings with
`gemini-embedding-001`, and upserts them into ChromaDB.
Supported formats: PDF, TXT, DOCX, MD.

```json
{
  "status": "success",
  "documents_processed": 5,
  "chunks_created": 143,
  "message": null
}
```

---

## Browser Test Console

Open `http://localhost:8000/voice-test` in Chrome or Firefox.

1. Click the mic button and allow microphone access.
2. Speak your question, then click stop.
3. The recording is sent to `/api/v1/voice/call`.
4. The agent's response is played back automatically (WAV) and shown as text.
5. A latency breakdown table is shown below the conversation; the total row
   turns red if the pipeline exceeded 5 000 ms.

The page generates a unique `session_id` on load so conversation history is
maintained across multiple voice turns in the same browser session.

---

## Configuration

All variables are loaded from `.env` (see `.env.example` for the full template).

### Google Gemini

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | — | **Required.** Google AI Studio API key |
| `LLM_MODEL` | `gemini-2.5-flash` | Model used for response generation |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature (0 = deterministic) |
| `STT_MODEL` | `gemini-2.5-flash` | Gemini model for speech transcription |
| `TTS_MODEL` | `gemini-2.5-flash-preview-tts` | Gemini model for speech synthesis |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model (3072-dim output) |

### RAG Pipeline

| Variable | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | `500` | Characters per document chunk |
| `CHUNK_OVERLAP` | `100` | Overlap between consecutive chunks |
| `RETRIEVAL_TOP_K` | `5` | Documents retrieved per query |
| `VECTOR_STORE_TYPE` | `chromadb` | Vector store backend |
| `VECTOR_STORE_PATH` | `./data/chroma_db` | ChromaDB persistence directory |

### Server

| Variable | Default | Description |
|---|---|---|
| `SERVER_HOST` | `0.0.0.0` | Bind address |
| `SERVER_PORT` | `8000` | Bind port |

---

## Architecture

```
                     ┌─────────────────────────────────┐
  Browser /          │         FastAPI app               │
  cURL client        │                                   │
       │             │  POST /voice/call                 │
       │  audio +    │  ┌────────────────────────────┐  │
       │  session_id │  │ 1. STT  (Gemini 2.5 Flash) │  │
       └────────────►│  │ 2. Retrieve   (ChromaDB)   │  │
                     │  │ 3. Generate (Gemini 2.5 F) │  │
       ◄─────────────│  │ 4. TTS  (Gemini TTS → WAV) │  │
  JSON + audio_b64   │  └────────────────────────────┘  │
  (WAV, base64)      └─────────────────────────────────┘
                              │          ▲
                   embed &        similarity
                    upsert          search
                    (gemini-          │
                  embedding-001)      │
                              │          │
                     ┌────────▼──────────┴───────┐
                     │        ChromaDB             │
                     │    (data/chroma_db/)        │
                     └─────────────────────────────┘
```

The `/query` and `/chat` endpoints expose the retrieval + generation steps
directly for text-only integrations.

---

## Development

### Running Tests

```bash
pip install pytest pytest-asyncio httpx
pytest tests/ -v
```

### Adding Documents at Runtime

```bash
# Copy new files into data/raw/ then re-ingest
curl -s -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"directory": "data/raw"}'
```

### Python Client Example

```python
import requests, base64, sounddevice, soundfile, io

# Full voice round-trip
with open("question.webm", "rb") as f:
    resp = requests.post(
        "http://localhost:8000/api/v1/voice/call",
        files={"audio": ("question.webm", f, "audio/webm")},
        data={"session_id": "demo-session"},
    )

data = resp.json()
print("You said:", data["user_text"])
print("Agent:   ", data["agent_text"])
print("Latency: ", data["latency"])

# Play the response (WAV)
audio_bytes = base64.b64decode(data["audio_base64"])
audio, sr = soundfile.read(io.BytesIO(audio_bytes))
sounddevice.play(audio, sr, blocking=True)
```

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `google_api_key field required` | Missing env var | Set `GOOGLE_API_KEY` in `.env` |
| `ModuleNotFoundError: No module named 'app'` | Wrong working directory | Run `uvicorn` from the project root |
| `Address already in use` | Port 8000 taken | Set `SERVER_PORT=8001` in `.env` or free the port |
| Transcription returns `[ Silence ]` | Audio is silent or tone-only | Ensure the recording contains actual speech |
| Transcription returns empty text | Audio too short | Ensure the recording is > 0.5 s |
| Gemini API 404 on TTS | Wrong model name in `.env` | Use `gemini-2.5-flash-preview-tts` exactly |
| Gemini API 404 on embeddings | Wrong model name in `.env` | Use `gemini-embedding-001` exactly |
| ChromaDB empty after restart | Data path mismatch | Confirm `VECTOR_STORE_PATH` points to `data/chroma_db/` and re-ingest |
| No RAG results / generic answers | Vector store empty | Ingest at least one document via `POST /api/v1/ingest` |

---

## Performance Notes

- **Chunk size / overlap**: smaller chunks give more precise retrieval; larger chunks give more context per result.
- **Top-K**: increasing `RETRIEVAL_TOP_K` adds context but grows the LLM prompt and raises latency.
- **Embedding dimensions**: `gemini-embedding-001` produces 3072-dim vectors — ensure ChromaDB collection is created fresh when switching from a different embedding model.
- **Total latency**: the pipeline typically takes 3–6 s end-to-end (network and model load dependent). The server logs a warning and the browser UI highlights the total row in red when the call exceeds 5 000 ms.

---

## Security Notes

- Never commit `.env` with real API keys — it is listed in `.gitignore`.
- The API has no authentication by default. Add an API-key header or OAuth middleware before exposing it publicly.
- CORS is currently open (`allow_origins=["*"]`). Restrict origins in production.

---

## License

MIT
