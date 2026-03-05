"""
Voice API routes for speech-to-text and text-to-speech.
"""
import base64
import io
import logging
import os
import time

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

import app.voice.stt as stt
import app.voice.tts as tts
from app.config import settings
from app.db.session_store import add_message, clear_session, get_history
from app.models.schemas import SynthesizeRequest, TranscribeResponse
from app.pipeline.generator import generate_response
from app.pipeline.retriever import retrieve

logger = logging.getLogger(__name__)

router = APIRouter()

# Map common audio MIME types to the format strings Whisper expects
_CONTENT_TYPE_TO_FORMAT: dict[str, str] = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mp4": "m4a",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/webm": "webm",
}


def _detect_format(upload: UploadFile) -> str:
    """Return the audio format string inferred from filename extension or content-type."""
    if upload.filename:
        ext = os.path.splitext(upload.filename)[1].lstrip(".").lower()
        if ext in stt.SUPPORTED_FORMATS:
            return ext
    ct = (upload.content_type or "").lower()
    return _CONTENT_TYPE_TO_FORMAT.get(ct, "wav")


@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(
    audio: UploadFile = File(...),
    session_id: str = "default",
):
    """
    Transcribe an uploaded audio file to text using Gemini native audio.

    Accepts multipart/form-data with an ``audio`` field containing the file.
    Supported formats: WAV, MP3, WebM, M4A. Maximum size: 25 MB.

    Returns transcribed text, confidence score, detected language,
    and audio duration in milliseconds.
    """
    fmt = _detect_format(audio)
    audio_bytes = await audio.read()

    try:
        result = stt.transcribe_from_bytes(audio_bytes, format=fmt)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("STT transcription failed for session %s", session_id)
        raise HTTPException(
            status_code=500,
            detail=f"Transcription failed: {type(exc).__name__}: {exc}",
        ) from exc

    return TranscribeResponse(
        text=result["text"],
        session_id=session_id,
        confidence=result["confidence"],
        language=result["language"],
        duration_ms=result["duration_ms"],
    )


@router.post("/synthesize")
async def synthesize_speech(request: SynthesizeRequest):
    """
    Synthesize text to speech and stream the result as audio.

    Accepts a JSON body ``{"text": "...", "voice": "Aoede"}`` where
    ``voice`` is optional and falls back to the configured default.

    Gemini voices : Aoede | Charon | Fenrir | Kore | Puck
    ElevenLabs    : a voice_id string.

    Returns a streaming ``audio/wav`` response (Gemini) or ``audio/mpeg`` (ElevenLabs).
    """
    voice = request.voice or settings.tts_voice

    try:
        audio_bytes = tts.synthesize(request.text, voice=voice)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("TTS synthesis failed for voice '%s'", voice)
        raise HTTPException(
            status_code=500,
            detail="Speech synthesis failed. Please try again.",
        ) from exc

    def _iter_chunks(data: bytes, chunk_size: int = 4096):
        buf = io.BytesIO(data)
        while True:
            chunk = buf.read(chunk_size)
            if not chunk:
                break
            yield chunk

    provider = settings.tts_provider.lower()
    if provider == "elevenlabs":
        media_type = "audio/mpeg"
        filename = "speech.mp3"
    else:
        media_type = "audio/wav"
        filename = "speech.wav"

    return StreamingResponse(
        _iter_chunks(audio_bytes),
        media_type=media_type,
        headers={"Content-Disposition": f"inline; filename={filename}"},
    )


@router.post("/call")
async def voice_call(
    audio: UploadFile = File(...),
    session_id: str = Form(...),
):
    """
    Unified voice conversation endpoint: STT → RAG → TTS in a single call.

    Accepts multipart/form-data:
      - ``audio``      : audio file (WAV, MP3, WebM, M4A)
      - ``session_id`` : unique session identifier (maintains conversation history)

    Pipeline stages (each timed individually):
      1. Transcribe audio with Gemini native audio (STT)
      2. Retrieve relevant documents from the vector store
      3. Generate a response with Gemini using retrieved context + session history
      4. Synthesize the response to speech with Gemini native audio (TTS)

    Returns JSON:
      {
        user_text:    transcribed user speech,
        agent_text:   LLM-generated response,
        sources:      list of source document names,
        confidence:   retrieval confidence score (0-1),
        audio_base64: base64-encoded WAV audio of the response,
        latency: {
          stt_ms, retrieval_ms, generation_ms, tts_ms, total_ms
        }
      }

    Logs a WARNING when total latency exceeds 5 000 ms.
    """
    pipeline_start = time.time()

    # ── 1. STT ─────────────────────────────────────────────────────────────────
    fmt = _detect_format(audio)
    audio_bytes = await audio.read()

    stt_start = time.time()
    try:
        stt_result = stt.transcribe_from_bytes(audio_bytes, format=fmt)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("STT failed in /call for session %s", session_id)
        raise HTTPException(
            status_code=500,
            detail=f"Transcription failed: {type(exc).__name__}: {exc}",
        ) from exc

    stt_ms = int((time.time() - stt_start) * 1000)
    user_text = stt_result["text"]
    logger.info(
        "[call:%s] STT complete — %d ms | text: %.80s",
        session_id, stt_ms, user_text,
    )

    # ── 2. Retrieval ────────────────────────────────────────────────────────────
    history = get_history(session_id)

    retrieval_start = time.time()
    context_chunks = retrieve(
        query=user_text,
        top_k=settings.retrieval_top_k,
        threshold=0.7,
    )
    retrieval_ms = int((time.time() - retrieval_start) * 1000)
    logger.info(
        "[call:%s] Retrieval complete — %d ms | %d chunks",
        session_id, retrieval_ms, len(context_chunks),
    )

    # ── 3. Generation ───────────────────────────────────────────────────────────
    generation_start = time.time()
    gen_result = generate_response(
        query=user_text,
        context_chunks=context_chunks,
        conversation_history=history,
    )
    generation_ms = int((time.time() - generation_start) * 1000)
    agent_text = gen_result["response"]
    logger.info(
        "[call:%s] Generation complete — %d ms | confidence: %.3f | text: %.80s",
        session_id, generation_ms, gen_result["confidence"], agent_text,
    )

    # Persist turn to session (mirror the /chat endpoint's history-trim logic)
    add_message(session_id, "user", user_text)
    add_message(session_id, "assistant", agent_text)
    updated_history = get_history(session_id)
    if len(updated_history) > 10:
        clear_session(session_id)
        for msg in updated_history[-10:]:
            add_message(session_id, msg["role"], msg["content"])

    # ── 4. TTS ──────────────────────────────────────────────────────────────────
    tts_start = time.time()
    try:
        audio_out = tts.synthesize(agent_text, voice=settings.tts_voice)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("TTS failed in /call for session %s", session_id)
        raise HTTPException(status_code=500, detail="Speech synthesis failed.") from exc

    tts_ms = int((time.time() - tts_start) * 1000)
    logger.info(
        "[call:%s] TTS complete — %d ms | %d bytes",
        session_id, tts_ms, len(audio_out),
    )

    # ── Totals & latency warning ────────────────────────────────────────────────
    total_ms = int((time.time() - pipeline_start) * 1000)

    if total_ms > 5000:
        logger.warning(
            "[call:%s] Total latency exceeded 5000 ms — "
            "total: %d ms (STT: %d, retrieval: %d, generation: %d, TTS: %d)",
            session_id, total_ms, stt_ms, retrieval_ms, generation_ms, tts_ms,
        )
    else:
        logger.info(
            "[call:%s] Pipeline complete — total: %d ms "
            "(STT: %d, retrieval: %d, generation: %d, TTS: %d)",
            session_id, total_ms, stt_ms, retrieval_ms, generation_ms, tts_ms,
        )

    return {
        "user_text": user_text,
        "agent_text": agent_text,
        "sources": gen_result["sources"],
        "confidence": gen_result["confidence"],
        "audio_base64": base64.b64encode(audio_out).decode(),
        "latency": {
            "stt_ms": stt_ms,
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
            "tts_ms": tts_ms,
            "total_ms": total_ms,
        },
    }
