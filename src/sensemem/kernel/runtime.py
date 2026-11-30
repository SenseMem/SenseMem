"""Shared runtime references and boundary error translation for the kernel planes."""

from __future__ import annotations

import errno
import sqlite3
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import Protocol, TypeVar

from sensemem.exceptions import IndexUnavailableError, StorageError
from sensemem.infrastructure.local._lock import DataDirectoryInUseError
from sensemem.infrastructure.local.assets import AssetStore, AssetStoreError
from sensemem.infrastructure.local.scoring import InvalidVectorError
from sensemem.infrastructure.local.store import (
    NamingDocuments,
    NamingPreparationRequired,
    NamingProjection,
)
from sensemem.infrastructure.local.store.errors import (
    LocalStoreCapacityError,
    StaleOperationError,
    StoredDataError,
    UnsupportedSchemaError,
)
from sensemem.infrastructure.local.store.local_store import LocalStore
from sensemem.infrastructure.local.store.rows import IndexDocument
from sensemem.infrastructure.local.zvec_index import IndexHit

_T = TypeVar("_T")


class Index(Protocol):
    def upsert(self, documents: Sequence[IndexDocument]) -> None: ...

    def delete(self, ids: Sequence[str]) -> None: ...

    def search(
        self,
        values: Sequence[float],
        *,
        limit: int = 10,
        space_id: str | None = None,
        task: str | None = None,
        memory_type: str | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
        ef: int | None = None,
        exact: bool = False,
    ) -> tuple[IndexHit, ...]: ...

    def lexical_search(
        self,
        text: str,
        *,
        limit: int = 10,
        space_id: str | None = None,
        task: str | None = None,
        memory_type: str | None = None,
        occurred_from: datetime | None = None,
        occurred_until: datetime | None = None,
        place_id: str | None = None,
        identity_id: str | None = None,
    ) -> tuple[IndexHit, ...]: ...

    def flush(self) -> None: ...

    def optimize(self, *, concurrency: int = 0) -> None: ...

    def optimize_if_needed(
        self, *, minimum_unindexed: int = 100_000, minimum_flushes: int = 64
    ) -> bool: ...

    def rebuild(
        self,
        documents: Iterable[IndexDocument],
        *,
        batch_size: int = 1_024,
        optimize_concurrency: int = 0,
    ) -> int: ...

    def close(self) -> None: ...


def open_store(data_dir: Path) -> LocalStore:
    try:
        return LocalStore(data_dir)
    except DataDirectoryInUseError as error:
        # The path is the caller's own configuration, but it is server state to every transport,
        # so it travels in subject instead of the message every surface forwards.
        raise StorageError(
            "the data directory is already in use by another live SenseMem instance",
            reason="data_dir_in_use",
            stage="open",
            subject=str(data_dir),
        ) from error
    except UnsupportedSchemaError as error:
        raise StorageError(str(error), reason="schema_unsupported", stage="open") from error
    except LocalStoreCapacityError as error:
        raise StorageError(
            "local storage capacity exceeded", reason="capacity_exceeded", stage="open"
        ) from error
    except OSError as error:
        if error.errno in {errno.EMFILE, errno.ENFILE}:
            raise StorageError(
                "local file descriptor capacity exceeded", reason="capacity_exceeded", stage="open"
            ) from error
        raise StorageError(
            "failed to open the local memory store", reason="io_failed", stage="open"
        ) from error
    except (sqlite3.Error, AssetStoreError, StoredDataError) as error:
        raise StorageError(
            "failed to open the local memory store", reason="io_failed", stage="open"
        ) from error


@contextmanager
def translate_storage_errors(action: str) -> Iterator[None]:
    try:
        yield
    except LocalStoreCapacityError as error:
        raise StorageError(
            "local SQLite connection capacity exceeded",
            reason="capacity_exceeded",
            stage="admission",
        ) from error
    except OSError as error:
        if error.errno in {errno.EMFILE, errno.ENFILE}:
            raise StorageError(
                "local file descriptor capacity exceeded",
                reason="capacity_exceeded",
                stage="admission",
            ) from error
        raise StorageError(f"failed to {action}", reason="io_failed") from error
    except (sqlite3.Error, AssetStoreError, StoredDataError, InvalidVectorError) as error:
        # Query vectors have crossed model validation before score completion. Only persisted
        # vectors can fail this representation check; programming ValueErrors stay visible.
        raise StorageError(f"failed to {action}", reason="io_failed") from error


@contextmanager
def translate_index_errors(action: str) -> Iterator[None]:
    try:
        yield
    except (OSError, RuntimeError) as error:
        if isinstance(error, OSError) and error.errno in {errno.EMFILE, errno.ENFILE}:
            raise StorageError(
                f"local file descriptor capacity exceeded: {error.strerror}",
                reason="capacity_exceeded",
                stage="index",
            ) from error
        raise IndexUnavailableError(f"failed to {action}") from error


@dataclass(frozen=True, slots=True)
class Storage:
    """The authoritative store, the media store, and the process-local locks over them.

    SQLite serializes its own writers; these locks order what SQLite cannot see. write_lock
    protects outbox application, destructive operations, index replacement, final record and
    asset hydration, and add-time speaker identity updates, whose identity changes must roll
    back with a failed add. formation_lock serializes the formation backend's proposals per
    source. Settlement and formation claim their own individual source IDs.
    """

    store: LocalStore
    assets: AssetStore
    write_lock: RLock
    formation_lock: RLock


def commit_with_naming(
    commit: Callable[..., _T],
    *,
    write_lock: RLock,
    prepare: Callable[[NamingDocuments], NamingProjection],
    error_action: str,
) -> _T:
    """Commit under `write_lock`, preparing naming vectors outside it if SQLite requests them."""
    try:
        with write_lock, translate_storage_errors(error_action):
            return commit()
    except NamingPreparationRequired as pending_naming:
        prepared_naming = prepare(pending_naming.documents)
        with write_lock, translate_storage_errors(error_action):
            return commit(naming_projection=prepared_naming)


def retry_stale_operation(
    action: Callable[[], _T],
    *,
    busy_message: str,
    on_retry: Callable[[], None] | None = None,
    attempts: int = 4,
) -> _T:
    """Retry a bounded optimistic transaction when concurrent identity state moves under it."""
    for attempt in range(attempts):
        try:
            return action()
        except StaleOperationError:
            if on_retry is not None:
                on_retry()
            if attempt + 1 == attempts:
                raise StorageError(
                    busy_message,
                    reason="capacity_exceeded",
                    stage="admission",
                ) from None
    raise AssertionError("unreachable")
