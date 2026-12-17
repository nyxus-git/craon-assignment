"""Runtime configuration. Every value has a working default except the API key."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- infrastructure
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db: str = "craon"
    redis_url: str = "redis://localhost:6379/0"

    # --- where media lives (read-only from the app's point of view)
    ingest_dir: str = "/data/media"
    data_dir: str = "/data"

    # --- provider: "ollama" (local, no key), "openai" (any OpenAI-compatible
    # endpoint), or "fake" (deterministic, no model at all; used by tests/eval)
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "llama3.2:3b"
    vision_model: str = "moondream"
    embedding_model: str = "nomic-embed-text"

    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_vision_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # "ollama" | "openai" | "hashing". Empty = follow llm_provider.
    embeddings: str = ""

    # --- ingest
    frame_interval_s: float = 4.0
    max_frames_per_video: int = 12
    transcript_window_s: float = 8.0
    whisper_model: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    describe_frames: bool = True
    ingest_on_startup: bool = True

    # --- retrieval / agent
    top_k: int = 5
    min_score: float = 0.18
    history_turns: int = 6
    request_timeout_s: float = 120.0

    @property
    def effective_embeddings(self) -> str:
        if self.embeddings:
            return self.embeddings
        if self.llm_provider == "openai":
            return "openai"
        if self.llm_provider == "fake":
            return "hashing"
        return "ollama"


@lru_cache
def get_settings() -> Settings:
    return Settings()
