"""Pure half-open validity-interval comparisons shared by storage and kernel."""

from __future__ import annotations

from datetime import datetime


def intervals_overlap(
    left_from: datetime | None,
    left_until: datetime | None,
    right_from: datetime | None,
    right_until: datetime | None,
) -> bool:
    """Compare half-open validity intervals; a missing bound is unbounded."""
    return not (
        (left_until is not None and right_from is not None and left_until <= right_from)
        or (right_until is not None and left_from is not None and right_until <= left_from)
    )
