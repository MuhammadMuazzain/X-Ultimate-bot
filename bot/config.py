from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    # xAI Grok (OpenAI-compatible)
    xai_api_key: str
    xai_base_url: str = "https://api.x.ai/v1"
    xai_model: str = "grok-3-mini"

    # X (Twitter) API
    x_api_key: str = ""
    x_api_secret: str = ""
    x_access_token: str = ""
    x_access_secret: str = ""
    x_bearer_token: str = ""

    # App paths
    knowledge_base_dir: str = "knowledge_base"
    vectorstore_dir: str = "vectorstore"
    sqlite_path: str = "database/ai_golf_brain.sqlite3"

    # Models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    whisper_model: str = "small"

    # Polling
    poll_seconds: float = 6.0

    @staticmethod
    def from_env() -> "Settings":
        load_dotenv()

        xai_api_key = os.getenv("XAI_API_KEY", "").strip()
        if not xai_api_key:
            raise RuntimeError("Missing XAI_API_KEY in environment.")

        return Settings(
            xai_api_key=xai_api_key,
            xai_base_url=os.getenv("XAI_BASE_URL", "https://api.x.ai/v1").strip(),
            xai_model=os.getenv("XAI_MODEL", "grok-3-mini").strip(),
            x_api_key=os.getenv("X_API_KEY", "").strip(),
            x_api_secret=os.getenv("X_API_SECRET", "").strip(),
            x_access_token=os.getenv("X_ACCESS_TOKEN", "").strip(),
            x_access_secret=os.getenv("X_ACCESS_SECRET", "").strip(),
            x_bearer_token=os.getenv("X_BEARER_TOKEN", "").strip(),
            knowledge_base_dir=os.getenv("KNOWLEDGE_BASE_DIR", "knowledge_base").strip(),
            vectorstore_dir=os.getenv("VECTORSTORE_DIR", "vectorstore").strip(),
            sqlite_path=os.getenv("SQLITE_PATH", "database/ai_golf_brain.sqlite3").strip(),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ).strip(),
            whisper_model=os.getenv("WHISPER_MODEL", "small").strip(),
            poll_seconds=float(os.getenv("POLL_SECONDS", "6.0")),
        )

