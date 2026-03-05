"""
Speech-to-Text module.
Transcribes audio to text using Google Gemini's generateContent API with inline audio.
"""
import logging
import os
import time
from typing import BinaryIO, Optional

from google import genai
from google.genai import types

from app.config import settings

logger = logging.getLogger(__name__)

# Formats accepted by the Gemini audio API
SUPPORTED_FORMATS = {"wav", "mp3", "webm", "m4a", "flac", "ogg", "mpeg", "mpga"}

_MIME_TYPES: dict[str, str] = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "mpeg": "audio/mpeg",
    "mpga": "audio/mpeg",
    "webm": "audio/webm",
    "m4a": "audio/mp4",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
}

# Module-level cached Gemini client
_gemini_client: Optional[genai.Client] = None


def _get_gemini_client() -> genai.Client:
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=settings.gemini_api_key)
    return _gemini_client


def _transcribe_with_gemini(audio_data: bytes, mime_type: str) -> dict:
    """
    Core transcription function using the Gemini generateContent API with inline audio.

    Args:
        audio_data: Raw audio bytes.
        mime_type:  MIME type string (e.g. 'audio/wav').

    Returns:
        {
            "text":        str   – transcribed text,
            "confidence":  float – fixed at 0.95 (Gemini doesn't expose confidence),
            "language":    str   – 'unknown' (Gemini detects but doesn't expose language code),
            "duration_ms": int   – 0 (not provided by Gemini),
        }

    Raises:
        ValueError: Empty audio data or empty transcription result.
    """
    if not audio_data:
        raise ValueError("audio_data must not be empty.")

    start_time = time.time()

    client = _get_gemini_client()
    response = client.models.generate_content(
        model=settings.stt_model,
        contents=[
            types.Part(inline_data=types.Blob(mime_type=mime_type, data=audio_data)),
            types.Part(text="Transcribe this audio accurately. Return ONLY the transcribed text, nothing else."),
        ],
    )

    elapsed_ms = (time.time() - start_time) * 1000
    text = (response.text or "").strip()

    if not text:
        raise ValueError(
            "Transcription returned empty text; audio may be silent or too short."
        )

    logger.info(
        "Transcription complete — transcription time: %.0f ms",
        elapsed_ms,
    )

    return {
        "text": text,
        "confidence": 0.95,
        "language": "unknown",
        "duration_ms": 0,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def transcribe(audio_file_path: str) -> dict:
    """
    Transcribe an audio file to text using the Gemini native audio model.

    Args:
        audio_file_path: Absolute or relative path to the audio file.

    Returns:
        {
            "text":        str   – transcribed text,
            "confidence":  float – 0.95 (fixed),
            "language":    str   – 'unknown',
            "duration_ms": int   – 0,
        }

    Raises:
        FileNotFoundError: The file does not exist at ``audio_file_path``.
        ValueError:        Unsupported format or empty/silent audio.
    """
    if not os.path.exists(audio_file_path):
        raise FileNotFoundError(f"Audio file not found: {audio_file_path}")

    ext = os.path.splitext(audio_file_path)[1].lstrip(".").lower()
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported audio format '{ext}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    mime_type = _MIME_TYPES.get(ext, f"audio/{ext}")
    logger.info("Starting transcription — file: %s (format: %s)", audio_file_path, ext)

    with open(audio_file_path, "rb") as f:
        audio_data = f.read()

    return _transcribe_with_gemini(audio_data, mime_type)


def transcribe_from_bytes(audio_bytes: bytes, format: str = "wav") -> dict:
    """
    Transcribe raw audio bytes to text using the Gemini native audio model.

    Args:
        audio_bytes: Raw audio data.
        format:      Audio format hint – one of 'wav', 'mp3', 'webm', 'm4a', etc.

    Returns:
        {
            "text":        str   – transcribed text,
            "confidence":  float – 0.95 (fixed),
            "language":    str   – 'unknown',
            "duration_ms": int   – 0,
        }

    Raises:
        ValueError: Unsupported format, empty bytes, or empty/silent audio.
    """
    fmt = format.lstrip(".").lower()
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported audio format '{fmt}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    if not audio_bytes:
        raise ValueError("audio_bytes must not be empty.")

    mime_type = _MIME_TYPES.get(fmt, f"audio/{fmt}")
    logger.info(
        "Starting transcription from bytes — size: %d bytes, format: %s",
        len(audio_bytes),
        fmt,
    )

    return _transcribe_with_gemini(audio_bytes, mime_type)


# ---------------------------------------------------------------------------
# Class-based wrapper (kept for backwards compatibility)
# ---------------------------------------------------------------------------

class SpeechToText:
    """
    Object-oriented wrapper around the Gemini transcription functions.
    Prefer the module-level ``transcribe`` / ``transcribe_from_bytes`` functions
    for new code.
    """

    def __init__(self, model: Optional[str] = None):
        self.model = model or settings.stt_model

    def transcribe(
        self,
        audio_file: BinaryIO,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> dict:
        """Transcribe a binary audio stream."""
        audio_bytes = audio_file.read()
        name = getattr(audio_file, "name", "audio.wav")
        ext = os.path.splitext(name)[1].lstrip(".").lower() or "wav"
        return transcribe_from_bytes(audio_bytes, format=ext)

    def transcribe_with_timestamps(
        self,
        audio_file: BinaryIO,
        language: Optional[str] = None,
    ) -> dict:
        """Transcribe audio; returns standard result dict plus an empty segments list."""
        audio_bytes = audio_file.read()
        name = getattr(audio_file, "name", "audio.wav")
        ext = os.path.splitext(name)[1].lstrip(".").lower() or "wav"
        result = transcribe_from_bytes(audio_bytes, format=ext)
        return {**result, "segments": []}
