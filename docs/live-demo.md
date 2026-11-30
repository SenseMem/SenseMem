# Continuous audio and video demo

`examples/live` connects a browser microphone and camera directly to SenseMem's `LiveWindow`, async `capture()`/`settle()` pipeline, and speculative recall loop, backed by vLLM-served `google/embeddinggemma-2` and an OpenAI-compatible multimodal chat API.

## Run locally

Install the required extras:

```bash
uv sync --locked --default-index https://pypi.org/simple \
  --all-groups --extra openai --extra server
```

Start your vLLM `google/embeddinggemma-2` server (see [EmbeddingGemma 2 through vLLM](configuration/models.md#embeddinggemma-2-through-vllm)), then run the demo from the repository root:

```bash
export SENSEMEM_GENERATION_BASE_URL="https://api.example.com/v1"
export SENSEMEM_GENERATION_API_KEY="replace-with-your-key"
export SENSEMEM_CHAT_MODEL="gpt-4o-mini"
export SENSEMEM_EMBEDDING_BASE_URL="http://127.0.0.1:8000/v1"

uv run --frozen python -m examples.live --data-dir .sensemem/live-demo
```

Open `http://127.0.0.1:8787`, grant microphone and camera permissions, and click **开启音视频**.

For offline UI testing without a vLLM endpoint, pass `--local-embedder`.

## How it works

1. **Streaming video pre-warming:** Camera frames enter `LiveWindow` immediately via `ingest_chunk()`. When visual change is detected, the multimodal model summarizes the scene, writes an `EPISODIC` memory with the original JPEG via `capture()`, and pre-warms speculative recall before the user speaks.
2. **Mid-speech speculative recall:** Local browser VAD (`vad_start`) and streaming interim speech (`speech_partial`) trigger latest-wins coalesced `search_events(..., include_live=True)` calls, displaying retrieval latency in milliseconds.
3. **Zero-wait cache-hit reply:** When speech finishes (`speech_final`), a fresh matching speculative recall is reused at `0 ms` to ground the streamed multimodal reply, while background tasks asynchronously capture and `settle()` new memories.
4. **Local application surface:**
   - `GET /api/config`: Active model and embedding configuration without credentials.
   - `GET /api/memories`: Current persisted memories, `LiveWindow` chunk counts, and pending `settle()` queue depth.
   - `POST /api/compact`: Trigger `compact_events()`.
   - `GET /api/assets/{memory_id}/{asset_id}`: Serve stored original image assets.
   - `WebSocket /ws/live`: Bidirectional stream for video frames, VAD/ASR updates, speculative recall telemetry, and streamed replies.
