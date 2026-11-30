"""Unit tests for TieredRetention (Hot -> Warm -> Cold) and SQLite-before-CAS order."""

from __future__ import annotations

import hashlib
import io
import math
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

import av
import numpy as np
import pytest

from sensemem import (
    EmbedTask,
    Memory,
    Modality,
    ModelInput,
    RetentionPolicy,
    RetentionReport,
    RetentionTier,
    ZoomResolution,
)
from sensemem.content import Blob
from sensemem.infrastructure.local.store.rows import StoredAsset

T0 = datetime(2026, 6, 3, 8, 0, 0, tzinfo=timezone.utc)


class _DeterministicEmbedder:
    embedding_capabilities = frozenset(
        {Modality.TEXT, Modality.IMAGE, Modality.VIDEO, Modality.AUDIO}
    )
    embedding_model = "ret-embed"
    embedding_space = "ret-embed:4:l2-v1"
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
        vstream.width = 64
        vstream.height = 64
        vstream.pix_fmt = "yuv420p"
        vstream.options = {"g": "5", "keyint_min": "5"}
        astream = container.add_stream("aac", rate=16_000)

        for idx in range(15):
            arr = np.full((64, 64, 3), (idx * 17) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in vstream.encode(frame):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)

        t = np.arange(16_000, dtype=np.float32) / 16_000.0
        tone = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).reshape(1, -1)
        for offset in range(0, 16_000, 1024):
            aframe = av.AudioFrame.from_ndarray(
                tone[:, offset : offset + 1024], format="fltp", layout="mono"
            )
            aframe.sample_rate = 16_000
            for pkt in astream.encode(aframe):
                container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)
    return Blob(buf.getvalue(), "video/mp4", name)


def test_tiered_retention_hot_to_warm_to_cold_and_budget_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with Memory(tmp_path / "ret", embedder=_DeterministicEmbedder()) as mem:
        rec = mem.add(
            ["Kitchen patrol recording", _synthetic_mp4_blob("patrol.mp4")],
            occurred_at=T0,
            occurred_end=T0 + timedelta(seconds=2),
        )
        assert rec.retention_tier is RetentionTier.HOT
        stored_mem = mem._store.records.read_memory(rec.id)
        assert stored_mem is not None
        hot_asset = stored_mem.assets[0]
        hot_path = mem._storage.assets.resolve(hot_asset)
        assert hot_path.exists()

        order: list[str] = []
        orig_transition_warm = mem._store.media.transition_memory_to_warm
        orig_delete = mem._storage.assets.delete_if_unleased

        def wrapped_warm(
            memory_id: str, warm_assets: Sequence[StoredAsset]
        ) -> tuple[StoredAsset, ...]:
            order.append("sqlite_warm")
            return orig_transition_warm(memory_id, warm_assets)

        def wrapped_delete(asset: StoredAsset) -> bool:
            order.append(f"cas_delete:{asset.retention_tier}")
            return orig_delete(asset)

        monkeypatch.setattr(mem._store.media, "transition_memory_to_warm", wrapped_warm)
        monkeypatch.setattr(mem._storage.assets, "delete_if_unleased", wrapped_delete)

        # Enforce zero hot budget -> demotes Hot -> Warm.
        report_warm = mem.apply_retention(
            RetentionPolicy(max_hot_bytes=0, max_warm_bytes=None),
            now=T0 + timedelta(minutes=10),
        )
        assert isinstance(report_warm, RetentionReport)
        assert report_warm.demoted_to_warm == 1
        assert report_warm.demoted_to_cold == 0
        assert report_warm.hot_bytes == 0
        assert report_warm.warm_bytes > 0
        assert order.index("sqlite_warm") < order.index("cas_delete:hot")
        assert not hot_path.exists()

        warm_record = mem.get(rec.id)
        assert warm_record.retention_tier is RetentionTier.WARM
        assert len(warm_record.assets) >= 1
        warm_zoom = mem.zoom_in(rec.id, resolution=ZoomResolution.CLIP)
        assert warm_zoom.degraded is True
        assert warm_zoom.retention_tier is RetentionTier.WARM

        # Enforce zero warm budget -> demotes Warm -> Cold while keeping text & search.
        report_cold = mem.apply_retention(
            RetentionPolicy(max_hot_bytes=0, max_warm_bytes=0),
            now=T0 + timedelta(days=2),
        )
        assert report_cold.demoted_to_cold == 1
        assert report_cold.warm_bytes == 0

        cold_record = mem.get(rec.id)
        assert cold_record.retention_tier is RetentionTier.COLD
        assert cold_record.assets == ()
        assert "Kitchen patrol" in cold_record.content

        cold_zoom = mem.zoom_in(rec.id, resolution=ZoomResolution.CLIP)
        assert cold_zoom.degraded is True
        assert cold_zoom.assets == ()
        assert "Kitchen patrol" in cold_zoom.transcript

        hits = mem.search_events("Kitchen patrol", include_live=False).hits
        assert any(hit.id == rec.id for hit in hits)
