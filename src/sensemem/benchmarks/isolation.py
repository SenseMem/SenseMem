"""Filesystem isolation for embedded benchmark runs."""

from __future__ import annotations

import base64
import errno
import os
import shutil
from pathlib import Path

_MAX_COMPONENT_BYTES = 240


class DirectoryInUseError(RuntimeError):
    """Raised when another benchmark process already owns a locked directory."""


class DirectoryLock:
    """Hold an operating-system file lock for the lifetime of a benchmark directory."""

    def __init__(self, directory: Path) -> None:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name != "nt":
            os.chmod(directory, 0o700)
        self._path = directory / ".sensemem.lock"
        self._descriptor: int | None = None
        self._acquire()

    def _acquire(self) -> None:
        descriptor = os.open(self._path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if os.fstat(descriptor).st_size == 0:
                os.write(descriptor, b"\0")
            os.lseek(descriptor, 0, os.SEEK_SET)
            _lock_descriptor(descriptor)
        except OSError as error:
            os.close(descriptor)
            if error.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise DirectoryInUseError(
                    f"benchmark directory is already in use: {self._path.parent}"
                ) from None
            raise
        self._descriptor = descriptor
        if os.name != "nt":
            os.fchmod(descriptor, 0o600)

    def close(self) -> None:
        """Release ownership; repeated calls are harmless."""
        descriptor = self._descriptor
        if descriptor is None:
            return
        self._descriptor = None
        try:
            _unlock_descriptor(descriptor)
        finally:
            os.close(descriptor)


if os.name == "nt":

    def _lock_descriptor(descriptor: int) -> None:
        import msvcrt

        msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]

    def _unlock_descriptor(descriptor: int) -> None:
        import msvcrt

        os.lseek(descriptor, 0, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]

else:

    def _lock_descriptor(descriptor: int) -> None:
        import fcntl

        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock_descriptor(descriptor: int) -> None:
        import fcntl

        fcntl.flock(descriptor, fcntl.LOCK_UN)


class BenchmarkRun:
    """Allocate one physical data directory per benchmark unit."""

    def __init__(
        self,
        data_root: str | Path,
        benchmark: str,
        run_id: str,
        *,
        resume: bool = False,
    ) -> None:
        self.data_root = Path(data_root).resolve()
        self.benchmark = benchmark
        self.run_id = run_id
        self.resume = resume
        self.path = self.path_for(self.data_root, benchmark, run_id)
        self.relative_layout = self.path.relative_to(self.data_root)

        self.data_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path.parent.mkdir(mode=0o700, exist_ok=True)
        try:
            self.path.mkdir(mode=0o700)
        except FileExistsError:
            if not self.path.is_dir():
                raise NotADirectoryError(
                    f"benchmark run path is not a directory: {self.path}"
                ) from None
            if not resume and any(self.path.iterdir()):
                raise FileExistsError(
                    f"benchmark run directory is not empty; pass resume=True to reuse it: {self.path}"
                ) from None

    @staticmethod
    def path_for(data_root: str | Path, benchmark: str, run_id: str) -> Path:
        """Return one run path without creating it, for scoped measurement and preflight."""
        return (
            Path(data_root).resolve()
            / _safe_component(benchmark, "benchmark")
            / _safe_component(run_id, "run")
        )

    def checkpoint_path(self, unit_id: str) -> Path:
        """Return the note recording how much of one unit is already in its store.

        The note lives beside the unit directories instead of inside one: a store directory has a
        single owner, and a file that owner did not write is an orphan to it.
        """
        return self.path / "checkpoints" / f"{_safe_component(unit_id, 'unit')}.json"

    def unit_path(self, unit_id: str) -> Path:
        """Return one unit directory without creating or claiming it."""
        return self.path / _safe_component(unit_id, "unit")

    def reset_unit(self, unit_id: str) -> Path:
        """Empty and recreate one unit directory whose contents cannot be trusted.

        A wipe that fails has to raise: ingesting into a directory that still holds the previous
        attempt's prefix duplicates every memory it kept.
        """
        path = self.unit_path(unit_id)
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(mode=0o700)
        return path

    def unit_dir(self, unit_id: str) -> Path:
        """Atomically create and return one isolated unit data directory."""
        path = self.unit_path(unit_id)
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            if self.resume and path.is_dir():
                return path
            raise FileExistsError(f"benchmark unit directory already exists: {path}") from None
        return path


def _safe_component(value: str, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} identifier must be non-empty and trimmed")
    encoded = base64.b32encode(value.encode("utf-8")).decode("ascii").rstrip("=").lower()
    component = f"{label}-{encoded}"
    if len(component.encode("ascii")) > _MAX_COMPONENT_BYTES:
        raise ValueError(f"{label} identifier is too long for a filesystem directory")
    return component
