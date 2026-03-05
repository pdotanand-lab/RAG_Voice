"""
Configuration management using Pydantic Settings.
Loads environment variables from .env file.
"""
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Gemini Configuration
    gemini_api_key: str

    # RAG Pipeline Configuration
    chunk_size: int = 500
    chunk_overlap: int = 100
    retrieval_top_k: int = 5

    # LLM Configuration
    llm_model: str = "gemini-2.0-flash"
    llm_temperature: float = 0.2

    # Server Configuration
    server_port: int = 8000
    server_host: str = "0.0.0.0"

    # Vector Store Configuration
    vector_store_type: str = "chromadb"
    vector_store_path: str = "./data/vector_store"

    # Voice Configuration
    stt_model: str = "gemini-2.0-flash"
    tts_model: str = "gemini-2.5-flash-preview-tts"
    tts_voice: str = "Aoede"

    # TTS Provider: 'gemini' or 'elevenlabs'
    tts_provider: str = "gemini"

    # ElevenLabs (only required when tts_provider='elevenlabs')
    elevenlabs_api_key: Optional[str] = None
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"   # Rachel (default)
    elevenlabs_model: str = "eleven_monolingual_v1"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )


# Global settings instance
settings = Settings()
