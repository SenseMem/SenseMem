"""Configuration for the SenseMem Live real-time audio/video memory demo."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True, slots=True)
class LiveDemoConfig:
    """Runtime configuration for the SenseMem Live server."""

    host: str = "127.0.0.1"
    port: int = 8787
    data_dir: Path = Path(".sensemem/live-demo")
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "google/embeddinggemma-2"
    embedding_dimension: int = 768
    embedding_base_url: str = "http://127.0.0.1:8000/v1"
    embedding_api_key: str = "EMPTY"
    embedding_request_format: Literal["input", "messages"] = "messages"
    stt_model: str = ""
    use_local_hash_embedder: bool = False

    @property
    def has_llm(self) -> bool:
        return bool(self.api_key.strip())

    @classmethod
    def from_env(
        cls,
        *,
        host: str | None = None,
        port: int | None = None,
        data_dir: str | Path | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        chat_model: str | None = None,
        embedding_model: str | None = None,
        embedding_dimension: int | None = None,
        embedding_base_url: str | None = None,
        embedding_api_key: str | None = None,
        local_embedder: bool | None = None,
    ) -> LiveDemoConfig:
        resolved_api_key = (
            api_key
            if api_key is not None
            else os.environ.get("SENSEMEM_GENERATION_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
        resolved_base_url = (
            base_url
            if base_url is not None
            else os.environ.get("SENSEMEM_GENERATION_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        )
        resolved_chat_model = (
            chat_model
            if chat_model is not None
            else os.environ.get("SENSEMEM_CHAT_MODEL")
            or os.environ.get("OPENAI_CHAT_MODEL")
            or "gpt-4o-mini"
        )
        resolved_embed_model = (
            embedding_model
            if embedding_model is not None
            else os.environ.get("SENSEMEM_EMBEDDING_MODEL", "google/embeddinggemma-2")
        )
        raw_dim = os.environ.get("SENSEMEM_EMBEDDING_DIMENSION", "768")
        resolved_dim = (
            embedding_dimension
            if embedding_dimension is not None
            else (int(raw_dim) if raw_dim.isdigit() else 768)
        )
        resolved_embed_base = (
            embedding_base_url
            if embedding_base_url is not None
            else os.environ.get("SENSEMEM_EMBEDDING_BASE_URL", "http://127.0.0.1:8000/v1")
        )
        resolved_embed_key = (
            embedding_api_key
            if embedding_api_key is not None
            else os.environ.get("SENSEMEM_EMBEDDING_API_KEY", "EMPTY")
        )
        raw_format = os.environ.get("SENSEMEM_EMBEDDING_REQUEST_FORMAT", "messages").strip()
        resolved_format: Literal["input", "messages"] = (
            "input" if raw_format == "input" else "messages"
        )
        resolved_stt = os.environ.get("SENSEMEM_STT_MODEL", "")
        resolved_local_embed = (
            local_embedder
            if local_embedder is not None
            else os.environ.get("SENSEMEM_LOCAL_EMBEDDER", "").lower() in {"1", "true", "yes"}
        )
        return cls(
            host=host or os.environ.get("SENSEMEM_LIVE_HOST", "127.0.0.1"),
            port=port if port is not None else int(os.environ.get("SENSEMEM_LIVE_PORT", "8787")),
            data_dir=Path(data_dir or os.environ.get("SENSEMEM_DATA_DIR", ".sensemem/live-demo")),
            api_key=resolved_api_key,
            base_url=resolved_base_url,
            chat_model=resolved_chat_model,
            embedding_model=resolved_embed_model,
            embedding_dimension=resolved_dim,
            embedding_base_url=resolved_embed_base,
            embedding_api_key=resolved_embed_key,
            embedding_request_format=resolved_format,
            stt_model=resolved_stt,
            use_local_hash_embedder=resolved_local_embed,
        )
