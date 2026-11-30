"""SQLite source of truth for the local SenseMem runtime."""

from sensemem.infrastructure.local.store._codec import datetime_text, optional_datetime_text
from sensemem.infrastructure.local.store._schema import SCHEMA_VERSION
from sensemem.infrastructure.local.store.errors import (
    LocalStoreCapacityError,
    LocalStoreClosedError,
    StaleOperationError,
    StoredDataError,
    UnsupportedSchemaError,
)
from sensemem.infrastructure.local.store.local_store import LocalStore
from sensemem.infrastructure.local.store.rows import (
    IndexCandidate,
    IndexDocument,
    IndexOperation,
    RecallDigest,
    RecallRead,
    SpeechPlan,
    StoredAsset,
    StoredEmbedding,
    StoredEntity,
    StoredMemory,
    StoredTextSelector,
    StoredTextSpanPiece,
    validate_asset_name,
)

__all__ = [
    "SCHEMA_VERSION",
    "IndexCandidate",
    "IndexDocument",
    "IndexOperation",
    "LocalStore",
    "LocalStoreCapacityError",
    "LocalStoreClosedError",
    "RecallDigest",
    "RecallRead",
    "SpeechPlan",
    "StaleOperationError",
    "StoredAsset",
    "StoredDataError",
    "StoredEmbedding",
    "StoredEntity",
    "StoredMemory",
    "StoredTextSelector",
    "StoredTextSpanPiece",
    "UnsupportedSchemaError",
    "datetime_text",
    "optional_datetime_text",
    "validate_asset_name",
]
