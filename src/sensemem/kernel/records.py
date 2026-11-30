"""Record-level reads and physical deletion."""

from __future__ import annotations

import hashlib

from opentelemetry.trace import Tracer

from sensemem.content import Blob
from sensemem.exceptions import (
    MemoryNotFoundError,
    StorageError,
    ValidationError,
)
from sensemem.kernel.hydration import Hydrator
from sensemem.kernel.lifecycle import Lifecycle
from sensemem.kernel.projection import Projection
from sensemem.kernel.runtime import Storage, translate_storage_errors
from sensemem.kernel.tracing import Traced
from sensemem.kernel.validation import (
    decode_cursor,
    encode_cursor,
    validate_limit,
    validated_identifier,
)
from sensemem.records import MemoryRecord, Page


class Records(Traced):
    """Record reads and physical deletion."""

    def __init__(
        self,
        *,
        tracer: Tracer,
        storage: Storage,
        lifecycle: Lifecycle,
        hydrator: Hydrator,
        projection: Projection,
    ) -> None:
        super().__init__(tracer)
        self._store = storage.store
        self._assets = storage.assets
        self._write_lock = storage.write_lock
        self._lifecycle = lifecycle
        self._hydrator = hydrator
        self._projection = projection

    def get(self, memory_id: str) -> MemoryRecord:
        with (
            self._trace("sensemem.get", kind="operation"),
            self._lifecycle.operation() as assets,
            self._write_lock,
        ):
            normalized_id = validated_identifier(memory_id, "memory_id")
            with translate_storage_errors("read memory"):
                memory = self._store.records.read_memory(normalized_id)
            if memory is None:
                raise MemoryNotFoundError(f"memory does not exist: {normalized_id}")
            self._lifecycle.lease_assets(memory.assets, assets.leased)
            return self._hydrator.memory_record(memory)

    def read_asset(self, memory_id: str, asset_id: str) -> Blob:
        with (
            self._trace("sensemem.read_asset", kind="operation"),
            self._lifecycle.operation() as operation,
        ):
            normalized_memory = validated_identifier(memory_id, "memory_id")
            normalized_asset = validated_identifier(asset_id, "asset_id")
            with self._write_lock, translate_storage_errors("read source media"):
                memory = self._store.records.read_memory(normalized_memory)
                if memory is None:
                    raise MemoryNotFoundError(f"memory does not exist: {normalized_memory}")
                asset = next(
                    (value for value in memory.assets if value.asset_id == normalized_asset), None
                )
                if asset is None:
                    raise ValidationError(
                        "asset does not belong to this memory", subject="asset_id"
                    )
                self._lifecycle.lease_assets((asset,), operation.leased)
                self._lifecycle.reserve_payload(operation, asset.size_bytes)
                path = self._assets.resolve(asset)
            with translate_storage_errors("read source media"):
                data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != asset.sha256:
                raise StorageError(
                    "source media failed integrity verification", reason="asset_changed"
                )
            return Blob(data, asset.mime_type, asset.name)

    def list(self, *, limit: int = 100, cursor: str | None = None) -> Page:
        with (
            self._trace("sensemem.list", kind="operation"),
            self._lifecycle.operation() as assets,
            self._write_lock,
        ):
            validate_limit(limit, maximum=100)
            after = None if cursor is None else decode_cursor(cursor)
            with translate_storage_errors("list memories"):
                memories = self._store.records.list_memories(limit=limit + 1, after=after)
            has_next = len(memories) > limit
            visible = memories[:limit]
            self._lifecycle.lease_assets(
                tuple(asset for memory in visible for asset in memory.assets),
                assets.leased,
            )
            next_cursor = encode_cursor(visible[-1]) if has_next else None
            return Page(
                items=tuple(self._hydrator.memory_record(memory) for memory in visible),
                next_cursor=next_cursor,
            )

    def delete(self, memory_id: str) -> bool:
        with (
            self._trace("sensemem.delete", kind="operation"),
            self._lifecycle.operation(),
        ):
            normalized_id = validated_identifier(memory_id, "memory_id")
            with self._write_lock:
                with translate_storage_errors("delete memory"):
                    deleted, orphaned = self._store.records.delete_memory_with_assets(normalized_id)
                self._lifecycle.queue_asset_cleanup(orphaned)
                self._projection.drain()
                return deleted
