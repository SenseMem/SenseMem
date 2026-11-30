"""Hydrating stored rows into public SenseMem 2.0 record and hit values."""

from __future__ import annotations

from sensemem.content import AssetRef
from sensemem.infrastructure.local.store.rows import StoredAsset, StoredMemory
from sensemem.kernel.content import PreparedContent, decode_metadata
from sensemem.kernel.runtime import Storage, translate_storage_errors
from sensemem.models.base import ModelInput
from sensemem.ranking_policy import RankingMemory
from sensemem.records import MemoryRecord, SearchHit
from sensemem.types import EventLevel, MemoryCategory, Modality, RetentionTier


class Hydrator:
    """Hydrate public records, assets, and ranking projections."""

    def __init__(self, *, storage: Storage) -> None:
        self._assets = storage.assets
        self._store = storage.store

    def memory_record(self, memory: StoredMemory) -> MemoryRecord:
        return MemoryRecord(
            id=memory.memory_id,
            content=memory.content,
            created_at=memory.created_at,
            occurred_at=memory.occurred_at,
            occurred_end=memory.occurred_end,
            metadata=decode_metadata(memory.metadata_json),
            assets=tuple(self.asset_ref(asset) for asset in memory.assets),
            modality=Modality(memory.modality),
            memory_type=MemoryCategory(memory.memory_type),
            event_level=EventLevel(memory.event_level),
            stream_id=memory.stream_id,
            source_event_ids=memory.source_event_ids,
            retention_tier=RetentionTier(memory.retention_tier),
            forgotten_at=memory.forgotten_at,
            place_id=memory.place_id,
            parts=memory.parts,
        )

    def search_hit(self, memory: StoredMemory, relevance: float) -> SearchHit:
        return SearchHit(
            id=memory.memory_id,
            content=memory.content,
            score=max(0.0, min(1.0, relevance)),
            created_at=memory.created_at,
            occurred_at=memory.occurred_at,
            occurred_end=memory.occurred_end,
            metadata=decode_metadata(memory.metadata_json),
            assets=tuple(self.asset_ref(asset) for asset in memory.assets),
            modality=Modality(memory.modality),
            memory_type=MemoryCategory(memory.memory_type),
            event_level=EventLevel(memory.event_level),
            stream_id=memory.stream_id,
            source_event_ids=memory.source_event_ids,
            retention_tier=RetentionTier(memory.retention_tier),
            forgotten_at=memory.forgotten_at,
            place_id=memory.place_id,
            parts=memory.parts,
        )

    def ranking_memory(self, memory: StoredMemory) -> RankingMemory:
        """Expose SQLite metadata without validating files for provisional candidates."""
        return RankingMemory(
            id=memory.memory_id,
            content=memory.content,
            created_at=memory.created_at,
            occurred_at=memory.occurred_at,
            occurred_end=memory.occurred_end,
            metadata=decode_metadata(memory.metadata_json),
            assets=tuple(
                AssetRef(
                    id=asset.asset_id,
                    modality=Modality(asset.modality),
                    media_type=asset.mime_type,
                    size_bytes=asset.size_bytes,
                    sha256=asset.sha256,
                    name=asset.name,
                )
                for asset in memory.assets
            ),
            modality=Modality(memory.modality),
            memory_type=MemoryCategory(memory.memory_type),
            event_level=EventLevel(memory.event_level),
            retention_tier=RetentionTier(memory.retention_tier),
            place_id=memory.place_id,
            parts=memory.parts,
            updated_at=memory.updated_at,
        )

    def asset_ref(self, asset: StoredAsset) -> AssetRef:
        with translate_storage_errors("resolve local media"):
            path = self._assets.resolve(asset)
        return AssetRef(
            id=asset.asset_id,
            modality=Modality(asset.modality),
            media_type=asset.mime_type,
            size_bytes=asset.size_bytes,
            sha256=asset.sha256,
            name=asset.name,
            path=path,
        )

    def model_input(self, prepared: PreparedContent) -> ModelInput:
        return ModelInput(
            text=prepared.text,
            assets=tuple(self.asset_ref(asset) for asset in prepared.assets),
            parts=prepared.parts,
        )
