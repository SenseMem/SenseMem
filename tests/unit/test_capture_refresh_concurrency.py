"""A capture refresh remains pending when an older settlement finishes or fails."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fixtures.events import CaptureCountingEmbedder as CountingEmbedder

from sensemem import EmbedTask, Memory, ModelInput, StreamInput


class PausedEmbedder(CountingEmbedder):
    def __init__(self, *, fail: bool = False) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()
        self.fail = fail
        self._pause = True

    def embed(
        self,
        inputs: Sequence[ModelInput],
        task: EmbedTask = EmbedTask.DOCUMENT,
    ) -> tuple[tuple[float, ...], ...]:
        if self._pause:
            self._pause = False
            self.started.set()
            assert self.release.wait(10), "capture refresh did not release embedding"
            if self.fail:
                raise RuntimeError("obsolete embedding failed")
        return super().embed(inputs, task)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_refresh_during_embedding_keeps_new_content_and_queue(
    tmp_path: Path, batch_size: int
) -> None:
    embedder = PausedEmbedder()
    with Memory(tmp_path, embedder=embedder) as memory:
        original = memory.capture("source observation")
        if batch_size == 2:
            memory.capture("independent observation")
        with ThreadPoolExecutor(max_workers=1) as pool:
            settlement = pool.submit(memory.settle)
            try:
                assert embedder.started.wait(10)
                refreshed = next(
                    memory.add_stream(
                        [StreamInput("source observation", interpretation="fresh interpretation")],
                        capture=True,
                    )
                )
                pending = memory.pending_captures(memory_ids=(original.id,))
            finally:
                embedder.release.set()
            assert settlement.result(timeout=10) == batch_size - 1

        assert refreshed.id == original.id
        assert memory.get(original.id).content == refreshed.content
        assert memory.pending_captures() == pending
        assert pending[0].attempts == 0 and pending[0].last_error is None
        assert memory.settle() == 1
        assert memory.pending_captures() == ()
        assert memory.get(original.id).content == refreshed.content


def test_refresh_during_a_failing_embedding_does_not_fail_the_new_capture(tmp_path: Path) -> None:
    embedder = PausedEmbedder(fail=True)
    with Memory(tmp_path, embedder=embedder) as memory:
        original = memory.capture("source observation")
        with ThreadPoolExecutor(max_workers=1) as pool:
            settlement = pool.submit(memory.settle)
            try:
                assert embedder.started.wait(10)
                refreshed = next(
                    memory.add_stream(
                        [StreamInput("source observation", interpretation="fresh interpretation")],
                        capture=True,
                    )
                )
                pending = memory.pending_captures()
            finally:
                embedder.release.set()
            assert settlement.result(timeout=10) == 0

        assert memory.get(original.id).content == refreshed.content
        assert memory.pending_captures() == pending
        assert pending[0].attempts == 0 and pending[0].last_error is None
        assert memory.settle() == 1
        assert memory.pending_captures() == ()
