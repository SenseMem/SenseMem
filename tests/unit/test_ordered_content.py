"""Text/media positions survive ingestion, deferred enrichment, reopening and model delivery."""

from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

from _feature_support import TinyEmbedder
from PIL import Image

from sensemem import (
    Blob,
    ContentPart,
    EmbedTask,
    Memory,
    MemorySettings,
    ModelInput,
)
from sensemem.models._openai_media import _input_parts
from sensemem.models._openai_requests import _ordered_content_payload


class _RecordingEmbedder(TinyEmbedder):
    def __init__(self) -> None:
        self.calls: list[ModelInput] = []

    def embed(
        self, inputs: Sequence[ModelInput], task: EmbedTask = EmbedTask.DOCUMENT
    ) -> tuple[tuple[float, ...], ...]:
        self.calls.extend(inputs)
        return super().embed(inputs, task)


def _image(color: str) -> Blob:
    output = BytesIO()
    Image.new("RGB", (1, 1), color=color).save(output, format="PNG")
    return Blob(output.getvalue(), "image/png", f"{color}.png")


def test_interleaved_source_positions_survive_settlement_and_reopening(
    tmp_path: Path,
) -> None:
    embedder = _RecordingEmbedder()
    red, blue = _image("red"), _image("blue")
    with Memory(
        tmp_path, embedder=embedder, settings=MemorySettings(minimum_relevance=0)
    ) as memory:
        record = memory.add(("Repair before:", red, "Repair after:", blue))
        combined = next(value for value in embedder.calls if len(value.assets) == 2)
        assert combined.text == "Repair before:\n\nRepair after:"
        assert len(combined.assets) == 2
        wire, _ = _input_parts(combined, {})
        assert [part["type"] for part in wire] == ["text", "image_url", "image_url"]
        expected = (
            ContentPart("text", "Repair before:"),
            ContentPart("asset", record.assets[0].id),
            ContentPart("text", "Repair after:"),
            ContentPart("asset", record.assets[1].id),
        )
        assert memory.get(record.id).parts == expected
    with Memory(
        tmp_path, embedder=TinyEmbedder(), settings=MemorySettings(minimum_relevance=0)
    ) as memory:
        assert memory.get(record.id).parts == expected
        hits = memory.search("repair").hits
        assert hits[0].parts == expected
        assert _ordered_content_payload(
            hits[0], {record.assets[0].id: "A1", record.assets[1].id: "A2"}
        ) == {
            "content_parts": [
                {"kind": "text", "text": "Repair before:"},
                {"kind": "asset", "media": "A1"},
                {"kind": "text", "text": "Repair after:"},
                {"kind": "asset", "media": "A2"},
            ]
        }
