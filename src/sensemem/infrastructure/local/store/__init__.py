"""SQLite source of truth for the local SenseMem runtime."""

from sensemem.infrastructure.local.store._codec import datetime_text, optional_datetime_text
from sensemem.infrastructure.local.store._schema import SCHEMA_VERSION
from sensemem.infrastructure.local.store.claim_graph import ClaimGraphStore
from sensemem.infrastructure.local.store.embeddings import EmbeddingProjectionStore
from sensemem.infrastructure.local.store.errors import (
    LocalStoreCapacityError,
    LocalStoreClosedError,
    StaleOperationError,
    StoredDataError,
    UnsupportedSchemaError,
)
from sensemem.infrastructure.local.store.evidence_axis import EvidenceAxisStore
from sensemem.infrastructure.local.store.local_store import LocalStore
from sensemem.infrastructure.local.store.rows import (
    IndexDocument,
    StoredAsset,
    StoredEmbedding,
    validate_asset_name,
)
from sensemem.infrastructure.local.store.salience_scheduler import SalienceSchedulerStore

__all__ = [
    "SCHEMA_VERSION",
    "ClaimGraphStore",
    "EmbeddingProjectionStore",
    "EvidenceAxisStore",
    "IndexDocument",
    "LocalStore",
    "LocalStoreCapacityError",
    "LocalStoreClosedError",
    "SalienceSchedulerStore",
    "StaleOperationError",
    "StoredAsset",
    "StoredDataError",
    "StoredEmbedding",
    "UnsupportedSchemaError",
    "datetime_text",
    "optional_datetime_text",
    "validate_asset_name",
]
