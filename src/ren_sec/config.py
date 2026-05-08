"""Runtime configuration for the ReN SEC Intelligence Engine.

Loaded from environment variables (and a local .env file in dev). Every
runtime knob lives here — modules import `settings`, never read os.environ
directly.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # SEC EDGAR requires a descriptive User-Agent on every request.
    sec_user_agent: str = Field(
        default="ReN SEC Intelligence Engine contact@example.com",
        description="Sent on every request to data.sec.gov / www.sec.gov",
    )

    # Ollama
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b-instruct-q4_K_M"

    # Embeddings & re-ranker
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"

    # Storage
    chroma_persist_dir: Path = Path("./data/chroma")
    filings_cache_dir: Path = Path("./data/filings")

    # Job status broker
    redis_url: str = "redis://localhost:6379/0"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Scope
    tickers: list[str] = ["AAPL", "TSLA", "NVDA", "AMZN", "MSFT"]
    fiscal_years_back: int = 3

    @field_validator("tickers", mode="before")
    @classmethod
    def _split_tickers(cls, v: object) -> object:
        if isinstance(v, str):
            return [t.strip().upper() for t in v.split(",") if t.strip()]
        return v

    def ensure_dirs(self) -> None:
        """Create cache directories on first use."""
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.filings_cache_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
