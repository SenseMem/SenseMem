"""Crash-safe content-addressed media files for the embedded runtime."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
import threading
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from sensemem.infrastructure.local.store.rows import (
    StoredAsset,
    validate_asset_name,
    validated_mime_type,
    validated_modality,
    validated_sha256,
)

_CHUNK_BYTES = 1024 * 1024
_DEFAULT_MAX_BYTES = 512 * 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class AssetStoreError(RuntimeError):
    """Base error raised by local media materialization."""


class AssetTooLargeError(AssetStoreError):
    """Raised before an asset can exceed the configured local byte limit."""


class AssetStore:
    """Materialize immutable media beneath data_dir/assets by SHA-256."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        max_bytes: int = _DEFAULT_MAX_BYTES,
    ) -> None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.assets_dir = self.data_dir / "assets"
        self._staging_dir = self.data_dir / ".asset-staging"
        self.max_bytes = max_bytes
        self._write_lock = threading.Lock()
        self._leases: Counter[str] = Counter()
        for directory in (self.data_dir, self.assets_dir, self._staging_dir):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            _secure_directory(directory)
        self._remove_stale_parts()

    def materialize_bytes(
        self,
        content: bytes | bytearray | memoryview,
        *,
        modality: str,
        mime_type: str,
        name: str | None = None,
        created_at: datetime | None = None,
        lease: bool = False,
    ) -> StoredAsset:
        """Durably materialize inline bytes and return their immutable descriptor."""
        _validate_media(modality, mime_type)
        view = memoryview(content)
        return self._materialize_chunks(
            (view[offset : offset + _CHUNK_BYTES] for offset in range(0, len(view), _CHUNK_BYTES)),
            modality=modality,
            mime_type=mime_type,
            name=name,
            created_at=created_at,
            lease=lease,
        )

    def materialize_path(
        self,
        path: str | Path,
        *,
        modality: str,
        mime_type: str,
        name: str | None = None,
        created_at: datetime | None = None,
        lease: bool = False,
    ) -> StoredAsset:
        """Stream a regular local file into the CAS without following a final symlink."""
        _validate_media(modality, mime_type)
        source = Path(path).expanduser()
        flags = os.O_RDONLY
        if hasattr(os, "O_NONBLOCK"):
            flags |= os.O_NONBLOCK
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(source, flags)
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("asset path must refer to a regular file")
            if info.st_size > self.max_bytes:
                raise AssetTooLargeError(
                    f"asset exceeds the configured {self.max_bytes}-byte limit"
                )
            with os.fdopen(descriptor, "rb", closefd=False) as stream:
                return self._materialize_chunks(
                    _read_chunks(stream),
                    modality=modality,
                    mime_type=mime_type,
                    name=source.name if name is None else name,
                    created_at=created_at,
                    lease=lease,
                )
        finally:
            os.close(descriptor)

    def resolve(self, asset: StoredAsset) -> Path:
        """Resolve a validated descriptor to its regular CAS file."""
        path = self.data_dir / asset.relative_path
        try:
            info = path.lstat()
        except FileNotFoundError:
            raise AssetStoreError(f"asset {asset.asset_id} is missing from local storage") from None
        if not stat.S_ISREG(info.st_mode) or info.st_size != asset.size_bytes:
            raise AssetStoreError(f"asset {asset.asset_id} is not a valid local file")
        return path

    def acquire(self, assets: Iterable[StoredAsset], *, validate: bool = True) -> None:
        """Protect CAS files; provisional candidates defer validation until selection."""
        supplied = tuple(assets)
        with self._write_lock:
            if validate:
                for asset in supplied:
                    self.resolve(asset)
            self._leases.update(asset.asset_id for asset in supplied)

    def release(self, assets: Iterable[StoredAsset]) -> None:
        """Release leases acquired while one public operation was using media."""
        supplied = tuple(assets)
        with self._write_lock:
            counts = Counter(asset.asset_id for asset in supplied)
            if any(self._leases[asset_id] < count for asset_id, count in counts.items()):
                raise AssetStoreError("asset lease accounting is inconsistent")
            self._leases.subtract(counts)
            self._leases += Counter()

    def delete_if_unleased(self, asset: StoredAsset) -> bool:
        """Remove one CAS file only when no active operation holds a lease."""
        with self._write_lock:
            if self._leases[asset.asset_id]:
                return False
            self._delete_path(self.data_dir / asset.relative_path)
        return True

    def delete(self, asset: StoredAsset) -> None:
        """Idempotently remove an unreferenced CAS file described by SQLite."""
        with self._write_lock:
            self._delete_path(self.data_dir / asset.relative_path)

    def list_ids(self) -> tuple[str, ...]:
        """List strictly laid-out regular CAS objects without following links."""
        return tuple(sorted(name for name, _size in self._iter_objects()))

    def total_bytes(self) -> int:
        """Return total physical bytes occupied by regular CAS objects under assets/."""
        return sum(size for _name, size in self._iter_objects())

    def _iter_objects(self) -> Iterator[tuple[str, int]]:
        try:
            for bucket in self.assets_dir.iterdir():
                info = bucket.lstat()
                if (
                    not stat.S_ISDIR(info.st_mode)
                    or re.fullmatch(r"[0-9a-f]{2}", bucket.name) is None
                ):
                    raise AssetStoreError("asset store contains an invalid bucket")
                for path in bucket.iterdir():
                    info = path.lstat()
                    if (
                        not stat.S_ISREG(info.st_mode)
                        or _SHA256.fullmatch(path.name) is None
                        or not path.name.startswith(bucket.name)
                    ):
                        raise AssetStoreError("asset store contains an invalid object")
                    yield path.name, info.st_size
        except AssetStoreError:
            raise
        except OSError as error:
            raise AssetStoreError("failed to scan the asset store") from error

    def delete_id(self, asset_id: str) -> None:
        """Idempotently remove one validated CAS ID without SQLite metadata."""
        try:
            validated_sha256(asset_id)
        except ValueError:
            raise AssetStoreError("asset id is invalid") from None
        with self._write_lock:
            self._delete_path(self.assets_dir / asset_id[:2] / asset_id)

    @staticmethod
    def _delete_path(path: Path) -> None:
        try:
            path.unlink()
            _fsync_directory(path.parent)
        except FileNotFoundError:
            return
        except OSError as error:
            raise AssetStoreError("failed to delete local media") from error

    def _materialize_chunks(
        self,
        chunks: Iterable[bytes | bytearray | memoryview],
        *,
        modality: str,
        mime_type: str,
        name: str | None,
        created_at: datetime | None,
        lease: bool,
    ) -> StoredAsset:
        try:
            return self._materialize_chunks_unchecked(
                chunks,
                modality=modality,
                mime_type=mime_type,
                name=name,
                created_at=created_at,
                lease=lease,
            )
        except AssetStoreError:
            raise
        except OSError as error:
            raise AssetStoreError("failed to materialize local media") from error

    def _materialize_chunks_unchecked(
        self,
        chunks: Iterable[bytes | bytearray | memoryview],
        *,
        modality: str,
        mime_type: str,
        name: str | None,
        created_at: datetime | None,
        lease: bool,
    ) -> StoredAsset:
        if name is not None:
            name = validate_asset_name(name)
        descriptor, temporary_name = tempfile.mkstemp(
            dir=self._staging_dir,
            prefix="asset-",
            suffix=".part",
        )
        temporary_path = Path(temporary_name)
        digest = hashlib.sha256()
        size_bytes = 0
        try:
            with os.fdopen(descriptor, "wb") as output:
                for chunk in chunks:
                    size_bytes += len(chunk)
                    if size_bytes > self.max_bytes:
                        raise AssetTooLargeError(
                            f"asset exceeds the configured {self.max_bytes}-byte limit"
                        )
                    digest.update(chunk)
                    output.write(chunk)
                if size_bytes == 0:
                    raise AssetStoreError("asset must not be empty")
                output.flush()
                os.fsync(output.fileno())
            digest_text = digest.hexdigest()
            destination = self.assets_dir / digest_text[:2] / digest_text
            with self._write_lock:
                bucket_existed = destination.parent.exists()
                destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                _secure_directory(destination.parent)
                if not bucket_existed:
                    _fsync_directory(self.assets_dir)
                if destination.exists():
                    info = destination.lstat()
                    if not stat.S_ISREG(info.st_mode) or info.st_size != size_bytes:
                        raise AssetStoreError(f"content-addressed asset {digest_text} is corrupt")
                    temporary_path.unlink()
                else:
                    os.chmod(temporary_path, 0o600)
                    os.replace(temporary_path, destination)
                    _fsync_directory(destination.parent)
                asset = StoredAsset(
                    asset_id=digest_text,
                    modality=modality,
                    mime_type=mime_type,
                    size_bytes=size_bytes,
                    sha256=digest_text,
                    relative_path=f"assets/{digest_text[:2]}/{digest_text}",
                    name=name,
                    created_at=created_at or datetime.now(timezone.utc),
                )
                if lease:
                    self._leases[asset.asset_id] += 1
                return asset
        finally:
            with suppress(FileNotFoundError):
                temporary_path.unlink()

    def _remove_stale_parts(self) -> None:
        for path in self._staging_dir.glob("asset-*.part"):
            with suppress(FileNotFoundError):
                path.unlink()


def _read_chunks(stream: BinaryIO) -> Iterable[bytes]:
    while chunk := stream.read(_CHUNK_BYTES):
        yield chunk


def _validate_media(modality: str, mime_type: str) -> None:
    validated_modality(modality, asset=True)
    if not isinstance(mime_type, str) or mime_type != mime_type.strip().casefold():
        raise ValueError("mime_type must be canonical and match asset modality")
    validated_mime_type(mime_type, modality)


def _secure_directory(path: Path) -> None:
    if os.name != "nt":
        os.chmod(path, 0o700)


def _fsync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
