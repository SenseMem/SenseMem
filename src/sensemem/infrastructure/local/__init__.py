"""Local persistence primitives used by the embedded SenseMem runtime."""

from sensemem.infrastructure.local._lock import DataDirectoryInUseError
from sensemem.infrastructure.local.store import (
    EmbeddingProjectionStore,
    IndexDocument,
    LocalStore,
    LocalStoreClosedError,
    StoredAsset,
    StoredEmbedding,
    UnsupportedSchemaError,
)
from sensemem.infrastructure.local.zvec_index import IndexHit, ZvecIndex

__all__ = [
    "DataDirectoryInUseError",
    "EmbeddingProjectionStore",
    "IndexDocument",
    "IndexHit",
    "LocalStore",
    "LocalStoreClosedError",
    "StoredAsset",
    "StoredEmbedding",
    "UnsupportedSchemaError",
    "ZvecIndex",
]
