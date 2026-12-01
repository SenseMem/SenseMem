"""End-to-end progressive recall tests via Memory and tool_adapters.memory_tools."""

from __future__ import annotations

import hashlib
import io
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

import av
import numpy as np

from sensemem import (
    AnswerResult,
    EmbedTask,
    EventLevel,
    Memory,
    MemorySettings,
    Modality,
    ModelInput,
    SearchHit,
    StreamChunk,
    ZoomResolution,
)
from sensemem.content import Blob
from sensemem.tool_adapters import memory_tools

T0 = datetime(2026, 6, 4, 14, 0, 0, tzinfo=timezone.utc)


class _DeterministicEmbedder:
    embedding_capabilities = frozenset(
        {Modality.TEXT, Modality.IMAGE, Modality.VIDEO, Modality.AUDIO}
    )
    embedding_model = "recall-embed"
    embedding_space = "recall-embed:4:l2-v1"
    embedding_dimension = 4

    def embed(
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        del task
        vectors: list[tuple[float, ...]] = []
        for item in inputs:
            material = item.text.encode() + b"".join(asset.id.encode() for asset in item.assets)
            digest = hashlib.sha256(material).digest()
            raw = tuple(1.0 + digest[i] / 255.0 for i in range(4))
            norm = math.sqrt(sum(val * val for val in raw))
            vectors.append(tuple(val / norm for val in raw))
        return tuple(vectors)

    def close(self) -> None:
        pass


def _synthetic_mp4_blob(name: str) -> Blob:
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        vstream = container.add_stream("libx264", rate=10)
        vstream.width = 48
        vstream.height = 48
        vstream.pix_fmt = "yuv420p"
        for idx in range(10):
            arr = np.full((48, 48, 3), (idx * 25) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in vstream.encode(frame):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)
    return Blob(buf.getvalue(), "video/mp4", name)


def test_progressive_recall_unifies_live_closed_zoom_and_operate(tmp_path: Path) -> None:
    settings = MemorySettings(
        boundary_min_event_seconds=30.0,
        boundary_max_event_seconds=120.0,
        minimum_relevance=0.0,
    )
    with Memory(tmp_path / "prog", embedder=_DeterministicEmbedder(), settings=settings) as mem:
        # Closed event with video asset.
        mem.ingest_chunk(
            StreamChunk(
                stream_id="cam-front",
                occurred_at=T0,
                occurred_end=T0 + timedelta(seconds=12),
                text="blue mug placed near kettle",
                media=(_synthetic_mp4_blob("front.mp4"),),
                metadata={"source_id": "src-front"},
            )
        )
        closed_rec = mem.flush_stream("cam-front")
        assert closed_rec is not None

        # Open live event in a second stream.
        live_snap, sealed = mem.ingest_chunk(
            StreamChunk(
                stream_id="cam-live",
                occurred_at=T0 + timedelta(seconds=20),
                occurred_end=T0 + timedelta(seconds=25),
                text="blue mug moved to shelf",
                media=(_synthetic_mp4_blob("live.mp4"),),
            )
        )
        assert sealed is None

        # live_window
        snapshots = mem.live_window()
        assert [snap.open_event_id for snap in snapshots] == [live_snap.open_event_id]

        # browse_timeline across live + closed
        timeline = mem.browse_timeline(include_live=True)
        assert [entry.id for entry in timeline] == [closed_rec.id, live_snap.open_event_id]
        assert timeline[0].is_live is False
        assert timeline[1].is_live is True

        # search_events unifies live + closed
        unified = mem.search_events("blue mug", include_live=True)
        hit_ids = {hit.id for hit in unified.hits}
        assert {closed_rec.id, live_snap.open_event_id} <= hit_ids

        closed_only = mem.search_events("blue mug", include_live=False)
        assert {hit.id for hit in closed_only.hits} == {closed_rec.id}

        # zoom_in on both live and closed events
        live_zoom = mem.zoom_in(
            live_snap.open_event_id,
            resolution=ZoomResolution.HIGH_FPS_FRAMES,
            max_frames=2,
        )
        assert live_zoom.degraded is False
        assert len(live_zoom.assets) >= 1

        closed_zoom = mem.zoom_in(closed_rec.id, resolution=ZoomResolution.CLIP)
        assert closed_zoom.degraded is False
        assert any(
            isinstance(asset, Blob) and asset.media_type == "video/mp4"
            for asset in closed_zoom.assets
        )

        # operate: select_sources (filter), count, duration_delta
        question_filter = "Which events mention blue mug?"
        filter_payload = {
            "operation": "select_sources",
            "member_unit": "source",
            "quantifier": "confirmed_subset",
            "measure": None,
            "format": "source_ids",
            "scope": {
                "kind": "explicit_source_set",
                "basis": "model_assessed",
                "status": "adequate",
                "question_quote": "Which events mention blue mug?",
                "evidence_labels": ["E1"],
                "reason": "Single matching closed record.",
            },
            "predicates": [
                {"id": "p1", "question_quote": "mention blue mug"},
            ],
            "inventory": {"status": "complete", "anchors": []},
            "members": [
                {
                    "id": "m1",
                    "anchor": {
                        "evidence_label": "E1",
                        "quote": "blue mug placed near kettle",
                        "attachment": None,
                        "observation": None,
                    },
                    "conditions": [
                        {
                            "predicate_id": "p1",
                            "verdict": "true",
                            "anchors": [
                                {
                                    "evidence_label": "E1",
                                    "quote": "blue mug",
                                    "attachment": None,
                                    "observation": None,
                                }
                            ],
                        }
                    ],
                    "identity": None,
                }
            ],
            "identities": [],
            "values": [],
            "contributions": [],
        }
        filtered = mem.operate(filter_payload, evidence_ids=[closed_rec.id], query=question_filter)
        assert filtered.status == "executed"
        assert filtered.answer == "src-front"

        count_payload = {**filter_payload, "operation": "count", "format": "number"}
        counted = mem.operate(count_payload, evidence_ids=[closed_rec.id], query=question_filter)
        assert counted.status == "executed"
        assert counted.answer == "1"

        duration_payload = {
            **filter_payload,
            "operation": "duration_delta",
            "format": "with_unit",
        }
        duration = mem.operate(
            duration_payload, evidence_ids=[closed_rec.id], query=question_filter
        )
        assert duration.status == "executed"
        assert duration.answer == "12 s"

        # tool_adapters.memory_tools surface
        tools = {tool.definition.name: tool for tool in memory_tools(mem)}
        assert {
            "browse_timeline",
            "search_events",
            "live_window",
            "zoom_in",
            "operate",
        } <= set(tools)
        live_res = tools["live_window"].call({})
        assert live_res.output is not None
        snapshots_out = live_res.output["snapshots"]
        assert isinstance(snapshots_out, tuple)
        assert isinstance(snapshots_out[0], Mapping)
        assert snapshots_out[0]["open_event_id"] == live_snap.open_event_id

        timeline_res = tools["browse_timeline"].call({"include_live": True})
        assert timeline_res.output is not None
        entries_out = timeline_res.output["entries"]
        assert isinstance(entries_out, tuple)
        assert len(entries_out) == 2

        zoom_res = tools["zoom_in"].call({"event_id": closed_rec.id, "resolution": "clip"})
        assert zoom_res.output is not None
        assert zoom_res.output["event_id"] == closed_rec.id
        assert zoom_res.output["degraded"] is False


def test_live_vector_search_compacted_zoom_and_ask_video_zoom(tmp_path: Path) -> None:
    from PIL import Image

    class _UnitVectorEmbedder:
        embedding_capabilities = frozenset(
            {Modality.TEXT, Modality.IMAGE, Modality.VIDEO, Modality.AUDIO}
        )
        embedding_model = "vec-embed"
        embedding_space = "vec-embed:4:l2-v1"
        embedding_dimension = 4

        def embed(
            self,
            inputs: Sequence[ModelInput],
            task: EmbedTask = EmbedTask.DOCUMENT,
        ) -> tuple[tuple[float, ...], ...]:
            del task
            out: list[tuple[float, ...]] = []
            for item in inputs:
                if item.assets:
                    out.append((0.0, 1.0, 0.0, 0.0))
                else:
                    out.append((1.0, 0.0, 0.0, 0.0))
            return tuple(out)

        def close(self) -> None:
            pass

    asked_modalities: list[tuple[tuple[Modality, ...], bool]] = []

    class _RecordingImageVLM:
        generation_capabilities = frozenset({Modality.TEXT, Modality.IMAGE})
        generation_model = "image-only-vlm"

        def answer(
            self,
            question: ModelInput,
            hits: Sequence[SearchHit],
            *,
            answer_policy: str = "strict",
            exhaustive: bool = False,
        ) -> AnswerResult:
            del question, answer_policy, exhaustive
            for hit in hits:
                asked_modalities.append(
                    (
                        tuple(asset.modality for asset in hit.assets if asset.modality is not None),
                        hit.is_live,
                    )
                )
            return AnswerResult("Found video frames and live event.", tuple(hits))

        def close(self) -> None:
            pass

    img_path = tmp_path / "query.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(img_path, format="PNG")

    settings = MemorySettings(
        boundary_min_event_seconds=30.0,
        boundary_max_event_seconds=120.0,
        minimum_relevance=0.0,
    )
    with Memory(
        tmp_path / "omni",
        embedder=_UnitVectorEmbedder(),
        answerer=_RecordingImageVLM(),
        settings=settings,
    ) as mem:
        # 1. Closed events compacted into an EPISODE + DAY hierarchy.
        mem.ingest_chunk(
            StreamChunk(
                stream_id="cam-a",
                occurred_at=T0,
                occurred_end=T0 + timedelta(seconds=5),
                text="Part one kettle clip",
                media=(_synthetic_mp4_blob("a1.mp4"),),
            )
        )
        a1 = mem.flush_stream("cam-a")
        assert a1 is not None
        mem.ingest_chunk(
            StreamChunk(
                stream_id="cam-a",
                occurred_at=T0 + timedelta(seconds=10),
                occurred_end=T0 + timedelta(seconds=15),
                text="Part two kettle clip",
                media=(_synthetic_mp4_blob("a2.mp4"),),
            )
        )
        a2 = mem.flush_stream("cam-a")
        assert a2 is not None
        mem.compact_events(stream_id="cam-a", episode_gap_seconds=60.0, min_atomic_per_episode=2)
        episodes = mem.browse_timeline(
            level=EventLevel.EPISODE, stream_id="cam-a", include_live=False
        )
        days = mem.browse_timeline(level=EventLevel.DAY, stream_id="cam-a", include_live=False)
        assert len(episodes) == 1 and len(days) == 1

        # Hierarchical zoom_in on EPISODE & DAY returns child frames + frame_timestamps_ms.
        ep_zoom = mem.zoom_in(
            episodes[0].id, resolution=ZoomResolution.HIGH_FPS_FRAMES, max_frames=4
        )
        assert ep_zoom.degraded is False
        assert len(ep_zoom.assets) >= 1
        assert ep_zoom.metadata.get("frame_timestamps_ms")
        day_zoom = mem.zoom_in(days[0].id, resolution=ZoomResolution.HIGH_FPS_FRAMES, max_frames=4)
        assert day_zoom.degraded is False
        assert len(day_zoom.assets) >= 1

        # 2. Open live chunk searchable by pure image query vector (no lexical text!).
        live_snap, _ = mem.ingest_chunk(
            StreamChunk(
                stream_id="cam-live",
                occurred_at=T0 + timedelta(seconds=30),
                occurred_end=T0 + timedelta(seconds=35),
                media=(_synthetic_mp4_blob("live.mp4"),),
                embedding=(0.0, 1.0, 0.0, 0.0),
            )
        )
        image_search = mem.search_events(img_path, include_live=True)
        live_hits = [hit for hit in image_search.hits if hit.id == live_snap.open_event_id]
        assert len(live_hits) == 1
        assert live_hits[0].metadata.get("live_modalities") == ["video"]

        # 3. Memory.ask() reaches both live event and zoomed HOT video frames for {TEXT, IMAGE} VLM.
        answer = mem.ask(img_path, limit=5)
        assert answer.answer == "Found video frames and live event."
        assert any(
            mods and all(m is Modality.IMAGE for m in mods) for mods, _is_live in asked_modalities
        )
        assert any(is_live and Modality.IMAGE in mods for mods, is_live in asked_modalities)
