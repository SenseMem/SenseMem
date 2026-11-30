"""CLI entry point for running the SenseMem Live real-time AV demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from examples.live.app import create_app
from examples.live.config import LiveDemoConfig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SenseMem Live: real-time audio/video streaming memory demo."
    )
    parser.add_argument("--host", default=None, help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default: 8787)")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="SenseMem local data directory (default: .sensemem/live-demo)",
    )
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL")
    parser.add_argument("--api-key", default=None, help="OpenAI-compatible API key")
    parser.add_argument("--chat-model", default=None, help="Multimodal chat model name")
    parser.add_argument(
        "--embedding-base-url",
        default=None,
        help="vLLM OpenAI-compatible embedding base URL (default: http://127.0.0.1:8000/v1)",
    )
    parser.add_argument(
        "--embedding-api-key",
        default=None,
        help="Embedding API key (default: EMPTY)",
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Embedding model name (default: google/embeddinggemma-2)",
    )
    parser.add_argument(
        "--embedding-dimension",
        type=int,
        default=None,
        help="Embedding vector dimension (default: 768)",
    )
    parser.add_argument(
        "--local-embedder",
        action="store_true",
        default=None,
        help="Use sub-10ms local hash embedder for offline testing instead of vLLM",
    )
    args = parser.parse_args()

    config = LiveDemoConfig.from_env(
        host=args.host,
        port=args.port,
        data_dir=args.data_dir,
        api_key=args.api_key,
        base_url=args.base_url,
        chat_model=args.chat_model,
        embedding_model=args.embedding_model,
        embedding_dimension=args.embedding_dimension,
        embedding_base_url=args.embedding_base_url,
        embedding_api_key=args.embedding_api_key,
        local_embedder=args.local_embedder,
    )
    app = create_app(config)
    uvicorn.run(app, host=config.host, port=config.port, log_level="info")


if __name__ == "__main__":
    main()
