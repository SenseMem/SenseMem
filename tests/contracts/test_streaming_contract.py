"""Streaming content parts, commit acknowledgements, and stream chunk contracts."""

from __future__ import annotations

import pytest
from pydantic import TypeAdapter

from sensemem import ContentPart, ValidationError


def test_ordered_parts_round_trip_without_flattening_their_positions() -> None:
    adapter = TypeAdapter(tuple[ContentPart, ...])
    parts = (
        ContentPart("text", "before"),
        ContentPart("asset", "image-id"),
        ContentPart("model_interpretation", "A lossy model summary"),
    )
    assert adapter.validate_json(adapter.dump_json(parts)) == parts


def test_content_parts_reject_an_unknown_kind() -> None:
    with pytest.raises(ValidationError):
        ContentPart("video", "image-id")  # type: ignore[arg-type]
