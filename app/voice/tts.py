"""
Text-to-Speech module.
Synthesizes speech from text using Google Gemini native audio or ElevenLabs.

Active provider is selected via settings.tts_provider:
  'gemini'      – Gemini native audio TTS (WAV output, 24 kHz 16-bit mono)
  'elevenlabs'  – ElevenLabs REST API via httpx (mp3 output)
"""
import io
import logging
import time
import wave
from pathlib import Path
from typing import Optional

import httpx
from google import genai
from google.genai import types

from app.config import settings

logger = logging.getLogger(__name__)

# Gemini prebuilt voice names for TTS
_GEMINI_VOICES = {"Aoede", "Charon", "Fenrir", "Kore", "Puck"}
_DEFAULT_GEMINI_VOICE = "Aoede"

# Module-level cached Gemini client (initialised on first use)
_gemini_client: Optional[genai.Client] = None


def _get_gemini_client() -> genai.Client:
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=settings.gemini_api_key)
    return _gemini_client


# ---------------------------------------------------------------------------
# PCM → WAV helper
# ---------------------------------------------------------------------------

def _pcm_to_wav(pcm_data: bytes, sample_rate: int = 24000, channels: int = 1, bits: int = 16) -> bytes:
    """Wrap raw PCM samples in a WAV container and return bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(bits // 8)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Provider back-ends (private)
# ---------------------------------------------------------------------------

def _synthesize_gemini(text: str, voice: str) -> bytes:
    """
    Call Gemini native audio TTS and return WAV bytes (24 kHz, 16-bit, mono).

    Args:
        text:  Text to synthesize.
        voice: Gemini prebuilt voice name (e.g. 'Aoede', 'Charon', 'Fenrir').
               Unknown names fall back to the default voice.
    """
    effective_voice = voice if voice in _GEMINI_VOICES else _DEFAULT_GEMINI_VOICE

    response = _get_gemini_client().models.generate_content(
        model=settings.tts_model,
        contents=text,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=effective_voice,
                    )
                )
            ),
        ),
    )

    # Extract raw PCM audio from the response
    audio_part = response.candidates[0].content.parts[0]
    pcm_data: bytes = audio_part.inline_data.data

    # Wrap in WAV container (Gemini outputs 24 kHz 16-bit mono PCM)
    return _pcm_to_wav(pcm_data, sample_rate=24000, channels=1, bits=16)


def _synthesize_elevenlabs(text: str, voice_id: str) -> bytes:
    """
    Call ElevenLabs TTS REST API via httpx and return raw MP3 bytes.

    Raises:
        ValueError:      API key not configured or bad request.
        PermissionError: API key rejected (HTTP 401).
        httpx.HTTPStatusError: Any other 4xx/5xx error.
    """
    api_key = settings.elevenlabs_api_key
    if not api_key:
        raise ValueError(
            "TTS_PROVIDER is 'elevenlabs' but ELEVENLABS_API_KEY is not set."
        )

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    payload = {
        "text": text,
        "model_id": settings.elevenlabs_model,
        "voice_settings": {
            "stability": 0.5,
            "similarity_boost": 0.75,
        },
    }

    with httpx.Client(timeout=60.0) as client:
        resp = client.post(url, json=payload, headers=headers)

    if resp.status_code == 401:
        raise PermissionError("ElevenLabs API key is invalid or unauthorised.")
    if resp.status_code == 422:
        raise ValueError(f"ElevenLabs rejected the request: {resp.text}")
    resp.raise_for_status()

    return resp.content


def _resolve_voice(voice: str) -> str:
    """
    Return the effective voice identifier for the configured provider.

    Gemini    — voice is passed through (falls back to Aoede if unrecognised).
    ElevenLabs — treat the value as a raw voice_id; if a Gemini voice name is
                 given, substitute the configured ELEVENLABS_VOICE_ID default.
    """
    if settings.tts_provider.lower() == "elevenlabs":
        if voice in _GEMINI_VOICES:
            return settings.elevenlabs_voice_id
    return voice


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def synthesize(text: str, voice: str = "Aoede") -> bytes:
    """
    Synthesize text to speech and return raw audio bytes.

    The active provider (Gemini or ElevenLabs) is determined by
    ``settings.tts_provider``.

    Args:
        text:  Text to convert to speech.
        voice: Voice selector.
               Gemini     – Aoede | Charon | Fenrir | Kore | Puck
               ElevenLabs – a voice_id string.

    Returns:
        Audio bytes.
        Gemini provider  → WAV (24 kHz, 16-bit, mono).
        ElevenLabs       → MP3.

    Raises:
        ValueError:             Empty text, bad config, or provider rejected request.
        PermissionError:        ElevenLabs API key invalid.
        httpx.HTTPStatusError:  ElevenLabs network / HTTP errors.
    """
    if not text or not text.strip():
        raise ValueError("text must not be empty.")

    provider = settings.tts_provider.lower()
    effective_voice = _resolve_voice(voice)

    logger.info(
        "Starting TTS synthesis — provider: %s, voice: %s, text length: %d chars",
        provider,
        effective_voice,
        len(text),
    )
    start_time = time.time()

    if provider == "gemini":
        audio_bytes = _synthesize_gemini(text, effective_voice)
    elif provider == "elevenlabs":
        audio_bytes = _synthesize_elevenlabs(text, effective_voice)
    else:
        raise ValueError(
            f"Unknown TTS provider '{provider}'. "
            "Set TTS_PROVIDER to 'gemini' or 'elevenlabs'."
        )

    elapsed_ms = (time.time() - start_time) * 1000
    logger.info(
        "TTS synthesis complete — provider: %s, voice: %s, "
        "output: %d bytes, synthesis time: %.0f ms",
        provider,
        effective_voice,
        len(audio_bytes),
        elapsed_ms,
    )

    return audio_bytes


def synthesize_to_file(text: str, output_path: str, voice: str = "Aoede") -> str:
    """
    Synthesize text to speech and save the result to a file.

    Args:
        text:        Text to convert to speech.
        output_path: Destination file path (created or overwritten).
        voice:       Voice selector (see ``synthesize`` for valid values).

    Returns:
        Absolute path of the saved audio file.

    Raises:
        Same exceptions as ``synthesize``.
        OSError: If the file cannot be written.
    """
    audio_bytes = synthesize(text, voice=voice)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(audio_bytes)

    abs_path = str(path.resolve())
    logger.info("TTS audio saved — path: %s, size: %d bytes", abs_path, len(audio_bytes))
    return abs_path


# ---------------------------------------------------------------------------
# Class-based wrapper (kept for backwards compatibility)
# ---------------------------------------------------------------------------

class TextToSpeech:
    """
    Object-oriented wrapper around the TTS functions.
    Prefer the module-level ``synthesize`` / ``synthesize_to_file`` functions
    for new code.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        voice: Optional[str] = None,
    ):
        self.model = model or settings.tts_model
        self.voice = voice or settings.tts_voice

    def synthesize(
        self,
        text: str,
        output_path: Optional[str] = None,
        voice: Optional[str] = None,
        speed: float = 1.0,
    ) -> dict:
        """Synthesize speech and save to a file."""
        effective_voice = voice or self.voice
        dest = output_path or f"./data/tts_output_{abs(hash(text))}.wav"
        saved_path = synthesize_to_file(text, dest, voice=effective_voice)
        return {
            "audio_path": saved_path,
            "voice": effective_voice,
            "duration_ms": 0.0,
        }

    def synthesize_streaming(self, text: str, voice: Optional[str] = None):
        """Yield the full audio payload as a single chunk."""
        yield synthesize(text, voice=voice or self.voice)
