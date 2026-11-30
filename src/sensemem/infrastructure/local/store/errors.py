"""Errors the local store raises across its own boundary."""

from __future__ import annotations


class StoredDataError(RuntimeError):
    """Raised when decoding persisted data detects an invalid representation."""


class LocalStoreClosedError(RuntimeError):
    """Raised when a closed local store is used."""


class LocalStoreCapacityError(RuntimeError):
    """Raised before opening a connection beyond the instance's capacity."""


class UnsupportedSchemaError(RuntimeError):
    """Raised when the data directory has an unknown or incomplete schema."""


class StaleOperationError(RuntimeError):
    """Raised when concurrent state changed before a commit transaction completed."""
