# Continuous audio and video demo

`examples/live` connects a browser microphone and camera via `MediaRecorder` continuous video clips directly to SenseMem's `LiveWindow`, async `capture()`/`settle()` pipeline, native video indexing (`google/embeddinggemma-2` through vLLM), speculative recall, and PyAV `zoom_in()` high-FPS inspection.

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

Open `http://127.0.0.1:8787`, grant microphone and camera permissions, and click **开启音视频流**. For remote servers, forward the port (`ssh -L 8787:127.0.0.1:8787 user@host`) and open `http://localhost:8787` so the browser allows camera and microphone access.

For offline UI testing without a vLLM endpoint, pass `--local-embedder`.

## How it works

1. **Continuous AV stream (`MediaRecorder` → H264/AAC MP4):** The browser records continuous 3-second self-contained video+audio clips. The server normalizes WebM/Opus clips to H264/AAC MP4 via PyAV, ingests every clip into `LiveWindow` without blocking, and runs coalesced multimodal video action understanding.
2. **Native video embedding & pre-warming:** Meaningful action or scene events persist with their original MP4 via `capture()` and settle asynchronously into `google/embeddinggemma-2` (`text` + `video`), pre-warming related historical memories before the user speaks.
3. **Mid-speech speculative recall & 0ms cache hit:** Browser VAD (`vad_start`) and interim speech (`speech_partial`) drive latest-wins `search_events(..., include_live=True)` calls. Matching final speech reuses the warm cache at `0 ms` and passes both the latest 3-second video clip and top recalled historical video evidence into the streamed reply.
4. **Native playback & `zoom_in()`:** Every video memory card supports inline `<video>` playback and one-click **Zoom-In** (`POST /api/events/{event_id}/zoom`), calling `AsyncMemory.zoom_in(..., resolution=ZoomResolution.HIGH_FPS_FRAMES)` to extract high-FPS frames on demand.
5. **Local application surface:**
   - `GET /api/config`: Active model and embedding configuration without credentials.
   - `GET /api/memories`, `DELETE /api/memories`: Inspect or reset stored memories and `LiveWindow` state.
   - `POST /api/compact`: Trigger `compact_events()`.
   - `POST /api/events/{event_id}/zoom`: Run SenseMem `zoom_in()` high-FPS frame extraction.
   - `GET /api/assets/{memory_id}/{asset_id}`: Serve stored original video/image assets.
   - `WebSocket /ws/live`: Bidirectional stream for continuous video clips, VAD/ASR updates, speculative recall telemetry, and streamed replies.
