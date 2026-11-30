"""Multi-resolution Hot -> Warm -> Cold tiered retention over stored media."""

from __future__ import annotations

import hashlib
import io
import wave
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from opentelemetry.trace import Tracer

from sensemem._validation import require_aware
from sensemem.content import Blob
from sensemem.exceptions import ValidationError
from sensemem.infrastructure.local.media_codec import (
    extract_audio_wav,
    extract_sparse_keyframes,
)
from sensemem.infrastructure.local.store.rows import StoredAsset, StoredMemory
from sensemem.kernel.lifecycle import Lifecycle, OperationLease
from sensemem.kernel.runtime import Storage, translate_storage_errors
from sensemem.kernel.settings import ResolvedSettings
from sensemem.kernel.tracing import Traced
from sensemem.records import RetentionPolicy, RetentionReport

_RETENTION_BATCH_LIMIT = 500
_WARM_KEYFRAME_LIMIT = 4
_WARM_IMAGE_MAX_DIM = 512
_WARM_IMAGE_QUALITY = 70


class TieredRetention(Traced):
    """Apply Hot -> Warm -> Cold disk-budget and TTL retention policies."""

    def __init__(
        self,
        tracer: Tracer,
        storage: Storage,
        lifecycle: Lifecycle,
        settings: ResolvedSettings,
    ) -> None:
        super().__init__(tracer)
        self._store = storage.store
        self._assets = storage.assets
        self._write_lock = storage.write_lock
        self._lifecycle = lifecycle
        self._settings = settings

    def apply(
        self,
        policy: RetentionPolicy | None = None,
        *,
        now: datetime | None = None,
    ) -> RetentionReport:
        """Demote expired or over-budget hot/warm assets while preserving text and vectors."""
        active_policy = self._settings.retention if policy is None else policy
        if not isinstance(active_policy, RetentionPolicy):
            raise ValidationError("policy must be a RetentionPolicy value")
        if now is None:
            current_time = datetime.now(timezone.utc)
        else:
            require_aware(now, "now")
            current_time = now

        with (
            self._trace("sensemem.apply_retention", kind="operation"),
            self._lifecycle.operation() as operation,
            self._write_lock,
        ):
            with translate_storage_errors("read initial tier byte totals"):
                initial_totals = self._store.media.tier_byte_totals()
            demoted_to_warm = self._demote_hot_to_warm(active_policy, current_time, operation)
            demoted_to_cold = self._demote_warm_to_cold(active_policy, current_time)
            with translate_storage_errors("read final tier byte totals"):
                final_totals = self._store.media.tier_byte_totals()

        before_bytes = sum(initial_totals.values())
        after_bytes = sum(final_totals.values())
        return RetentionReport(
            demoted_to_warm=demoted_to_warm,
            demoted_to_cold=demoted_to_cold,
            bytes_reclaimed=max(0, before_bytes - after_bytes),
            hot_bytes=final_totals["hot"],
            warm_bytes=final_totals["warm"],
        )

    def _demote_hot_to_warm(
        self,
        policy: RetentionPolicy,
        now: datetime,
        operation: OperationLease,
    ) -> int:
        visited_assets: set[str] = set()
        demoted_memories: set[str] = set()
        demoted = 0

        def demote(asset: StoredAsset) -> int:
            return self._demote_hot_asset(
                asset, operation=operation, demoted_memories=demoted_memories
            )

        if policy.hot_ttl_seconds is not None:
            cutoff = now - timedelta(seconds=policy.hot_ttl_seconds)
            demoted += self._demote_expired("hot", cutoff, visited_assets, demote)
        if policy.max_hot_bytes is not None:
            demoted += self._demote_over_budget("hot", policy.max_hot_bytes, visited_assets, demote)
        return demoted

    def _demote_warm_to_cold(
        self,
        policy: RetentionPolicy,
        now: datetime,
    ) -> int:
        visited_assets: set[str] = set()
        demoted_memories: set[str] = set()
        demoted = 0

        def demote(asset: StoredAsset) -> int:
            return self._demote_warm_asset(asset, demoted_memories=demoted_memories)

        if policy.warm_ttl_seconds is not None:
            cutoff = now - timedelta(seconds=policy.warm_ttl_seconds)
            demoted += self._demote_expired("warm", cutoff, visited_assets, demote)
        if policy.max_warm_bytes is not None:
            demoted += self._demote_over_budget(
                "warm", policy.max_warm_bytes, visited_assets, demote
            )
        return demoted

    def _demote_expired(
        self,
        tier: str,
        cutoff: datetime,
        visited_assets: set[str],
        demote: Callable[[StoredAsset], int],
    ) -> int:
        demoted = 0
        while True:
            with translate_storage_errors(f"list expired {tier} assets"):
                batch = self._store.media.list_assets_by_tier(
                    tier, created_before=cutoff, limit=_RETENTION_BATCH_LIMIT
                )
            pending = [asset for asset in batch if asset.asset_id not in visited_assets]
            if not pending:
                return demoted
            for asset in pending:
                visited_assets.add(asset.asset_id)
                demoted += demote(asset)

    def _demote_over_budget(
        self,
        tier: str,
        max_bytes: int,
        visited_assets: set[str],
        demote: Callable[[StoredAsset], int],
    ) -> int:
        demoted = 0
        while self._tier_bytes(tier) > max_bytes:
            with translate_storage_errors(f"list oldest {tier} assets"):
                batch = self._store.media.list_assets_by_tier(tier, limit=_RETENTION_BATCH_LIMIT)
            pending = [asset for asset in batch if asset.asset_id not in visited_assets]
            if not pending:
                return demoted
            for asset in pending:
                visited_assets.add(asset.asset_id)
                demoted += demote(asset)
                if self._tier_bytes(tier) <= max_bytes:
                    return demoted
        return demoted

    def _tier_bytes(self, tier: str) -> int:
        with translate_storage_errors("read tier byte totals"):
            return self._store.media.tier_byte_totals()[tier]

    def _demote_hot_asset(
        self,
        asset: StoredAsset,
        *,
        operation: OperationLease,
        demoted_memories: set[str],
    ) -> int:
        with translate_storage_errors("list memories referencing hot asset"):
            memory_ids = self._store.media.asset_memory_ids((asset.asset_id,))
        if not memory_ids:
            self._reclaim_unreferenced((asset,))
            return 0
        demoted = 0
        for memory_id in memory_ids:
            if memory_id in demoted_memories:
                continue
            demoted_memories.add(memory_id)
            with translate_storage_errors("read memory for warm transition"):
                memory = self._store.records.read_memory(memory_id)
            if memory is None:
                continue
            warm_assets = self._build_warm_assets(memory, operation=operation)
            with translate_storage_errors("transition memory to warm"):
                unreferenced = self._store.media.transition_memory_to_warm(memory_id, warm_assets)
            if memory.retention_tier != "warm":
                demoted += 1
            self._reclaim_unreferenced(unreferenced)
        return demoted

    def _demote_warm_asset(
        self,
        asset: StoredAsset,
        *,
        demoted_memories: set[str],
    ) -> int:
        with translate_storage_errors("list memories referencing warm asset"):
            memory_ids = self._store.media.asset_memory_ids((asset.asset_id,))
        if not memory_ids:
            self._reclaim_unreferenced((asset,))
            return 0
        demoted = 0
        for memory_id in memory_ids:
            if memory_id in demoted_memories:
                continue
            demoted_memories.add(memory_id)
            with translate_storage_errors("read memory for cold transition"):
                memory = self._store.records.read_memory(memory_id)
            if memory is None:
                continue
            with translate_storage_errors("transition memory to cold"):
                unreferenced = self._store.media.transition_memory_to_cold(memory_id)
            if memory.retention_tier != "cold":
                demoted += 1
            self._reclaim_unreferenced(unreferenced)
        return demoted

    def _build_warm_assets(
        self,
        memory: StoredMemory,
        *,
        operation: OperationLease,
    ) -> tuple[StoredAsset, ...]:
        warm_assets: list[StoredAsset] = []
        has_text = bool(memory.content.strip())
        for asset in memory.assets:
            if asset.retention_tier != "hot":
                warm_assets.append(asset)
                continue
            warm_assets.extend(
                self._warm_proxies_for(asset, has_text=has_text, operation=operation)
            )
        return tuple(warm_assets)

    def _warm_proxies_for(
        self,
        hot_asset: StoredAsset,
        *,
        has_text: bool,
        operation: OperationLease,
    ) -> tuple[StoredAsset, ...]:
        with translate_storage_errors("resolve hot media"):
            path = self._assets.resolve(hot_asset)
        if hot_asset.modality == "video":
            proxies = self._video_warm_proxies(hot_asset, path, operation=operation)
            if proxies or has_text:
                return proxies
            return (replace(hot_asset, retention_tier="warm"),)
        if hot_asset.modality == "audio":
            return (self._audio_warm_proxy(hot_asset, path, operation=operation),)
        return (self._image_warm_proxy(hot_asset, path, operation=operation),)

    def _video_warm_proxies(
        self,
        hot_asset: StoredAsset,
        path: Path,
        *,
        operation: OperationLease,
    ) -> tuple[StoredAsset, ...]:
        proxies: list[StoredAsset] = []
        for frame in extract_sparse_keyframes(path, max_frames=_WARM_KEYFRAME_LIMIT):
            proxies.append(
                self._materialize_warm_blob(
                    frame,
                    parent_asset_id=hot_asset.asset_id,
                    created_at=hot_asset.created_at,
                    transcript=None,
                    operation=operation,
                )
            )
        audio = extract_audio_wav(path)
        if audio is not None:
            proxies.append(
                self._materialize_warm_blob(
                    audio,
                    parent_asset_id=hot_asset.asset_id,
                    created_at=hot_asset.created_at,
                    transcript=hot_asset.transcript,
                    operation=operation,
                )
            )
        return tuple(proxies)

    def _audio_warm_proxy(
        self,
        hot_asset: StoredAsset,
        path: Path,
        *,
        operation: OperationLease,
    ) -> StoredAsset:
        audio = extract_audio_wav(path)
        if audio is None:
            return replace(hot_asset, retention_tier="warm")
        candidate = audio
        if hashlib.sha256(candidate.data).hexdigest() == hot_asset.sha256:
            downsampled = _downsample_wav_half(candidate.data)
            if downsampled is None:
                return replace(hot_asset, retention_tier="warm")
            candidate = Blob(
                data=downsampled,
                media_type="audio/wav",
                name=_proxy_name(hot_asset.name, suffix="-warm.wav", default="warm-audio.wav"),
            )
        return self._materialize_warm_blob(
            candidate,
            parent_asset_id=hot_asset.asset_id,
            created_at=hot_asset.created_at,
            transcript=hot_asset.transcript,
            operation=operation,
        )

    def _image_warm_proxy(
        self,
        hot_asset: StoredAsset,
        path: Path,
        *,
        operation: OperationLease,
    ) -> StoredAsset:
        proxy = _downsample_image_proxy(path, hot_asset.name)
        if proxy is None or hashlib.sha256(proxy.data).hexdigest() == hot_asset.sha256:
            return replace(hot_asset, retention_tier="warm")
        return self._materialize_warm_blob(
            proxy,
            parent_asset_id=hot_asset.asset_id,
            created_at=hot_asset.created_at,
            transcript=hot_asset.transcript,
            operation=operation,
        )

    def _materialize_warm_blob(
        self,
        blob: Blob,
        *,
        parent_asset_id: str,
        created_at: datetime,
        transcript: str | None,
        operation: OperationLease,
    ) -> StoredAsset:
        modality = blob.media_type.split("/", 1)[0]
        with translate_storage_errors("materialize warm proxy media"):
            stored = self._assets.materialize_bytes(
                blob.data,
                modality=modality,
                mime_type=blob.media_type,
                name=blob.name,
                created_at=created_at,
                lease=False,
            )
        warm = replace(
            stored,
            retention_tier="warm",
            parent_asset_id=parent_asset_id,
            transcript=transcript,
        )
        operation.cleanup.append(warm)
        return warm

    def _reclaim_unreferenced(self, assets: Sequence[StoredAsset]) -> None:
        for asset in assets:
            with translate_storage_errors("reclaim retained media"):
                deleted = self._assets.delete_if_unleased(asset)
            if not deleted:
                self._lifecycle.queue_asset_cleanup((asset,))
                continue
            with translate_storage_errors("delete unreferenced media metadata"):
                self._store.media.delete_asset_if_unreferenced(asset.asset_id)


def _proxy_name(original: str | None, *, suffix: str, default: str) -> str:
    if original is None:
        return default
    stem = Path(original).stem or "media"
    max_stem_bytes = max(1, 255 - len(suffix.encode("utf-8")))
    trimmed = stem.encode("utf-8")[:max_stem_bytes].decode("utf-8", errors="ignore")
    return f"{trimmed or 'media'}{suffix}"


def _downsample_wav_half(wav_bytes: bytes) -> bytes | None:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as reader:
            channels = reader.getnchannels()
            sample_width = reader.getsampwidth()
            frame_rate = reader.getframerate()
            raw_frames = reader.readframes(reader.getnframes())
    except (wave.Error, EOFError):
        return None
    if sample_width != 2 or channels != 1 or frame_rate < 16_000 or len(raw_frames) < 4:
        return None
    samples = np.frombuffer(raw_frames, dtype=np.int16)[::2]
    if samples.size == 0:
        return None
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(frame_rate // 2)
        writer.writeframes(samples.tobytes())
    return output.getvalue()


def _downsample_image_proxy(path: Path, original_name: str | None) -> Blob | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(path) as opened:
            width, height = opened.size
            max_dim = max(width, height)
            if max_dim > _WARM_IMAGE_MAX_DIM:
                target = (_WARM_IMAGE_MAX_DIM, _WARM_IMAGE_MAX_DIM)
            elif max_dim > 32:
                target = (max(1, width // 2), max(1, height // 2))
            else:
                target = (width, height)
            frame = opened.convert("RGB")
            if target != (width, height):
                frame.thumbnail(target, Image.Resampling.LANCZOS)
            encoded = io.BytesIO()
            frame.save(encoded, format="JPEG", quality=_WARM_IMAGE_QUALITY, optimize=True)
    except (OSError, ValueError):
        return None
    data = encoded.getvalue()
    if not data:
        return None
    return Blob(
        data=data,
        media_type="image/jpeg",
        name=_proxy_name(original_name, suffix="-warm.jpg", default="warm-frame.jpg"),
    )
