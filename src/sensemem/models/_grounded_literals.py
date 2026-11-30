"""Pure literal-grounding and numeric formatting helpers shared by answer renderers."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Annotated

from pydantic import StringConstraints

from sensemem.records import SearchHit

Label = Annotated[str, StringConstraints(pattern=r"^E[1-9][0-9]*$")]
NumberLiteral = Annotated[
    str,
    StringConstraints(
        pattern=r"^[+-]?(?:[0-9]{1,64}|[0-9]{1,3}(?:,[0-9]{3}){1,21})(?:\.[0-9]{1,32})?$"
    ),
]


def unique_quote_offset(content: str, quote: str) -> int | None:
    """Return the unique start offset of ``quote`` in ``content``, or ``None``."""
    start = content.find(quote)
    if start < 0 or content.find(quote, start + 1) >= 0:
        return None
    return start


def number_spans(value: str, text: str, unit: str) -> tuple[tuple[int, int], ...]:
    """Return value spans for ``value`` in ``text`` preserving sign/digit/unit boundaries."""
    # A literal unit can touch a number (GBP12.50 or 1280m). Keep the numeric boundary
    # inside that optional unit too: a model cannot call the last digit or a minus sign a unit.
    pattern = (
        r"(?<![\w.,+\-\u2212])(?:"
        + re.escape(unit)
        + r"\s*)?(?<![0-9.,+\-\u2212])(?P<value>"
        + re.escape(value)
        + r")(?![0-9]|[.,][0-9])(?:\s*"
        + re.escape(unit)
        + r")?(?!\w|[.,][0-9])"
    )
    return tuple(match.span("value") for match in re.finditer(pattern, text))


def unit_attached(text: str, left: int, right: int, unit: str) -> bool:
    """Return whether ``unit`` sits immediately before or after ``text[left:right]``."""
    before, after = text[:left].rstrip(), text[right:].lstrip()
    return (
        after.startswith(unit)
        and (len(after) == len(unit) or not (after[len(unit)].isalnum() or after[len(unit)] == "_"))
    ) or (
        before.endswith(unit)
        and (
            len(before) == len(unit)
            or not (before[-len(unit) - 1].isalnum() or before[-len(unit) - 1] == "_")
        )
    )


def decimal_text(value: Decimal) -> str:
    """Format a Decimal without trailing fractional zeros or negative zero."""
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if Decimal(text) == 0 else text


def source_metadata_value(hit: SearchHit, key: str) -> str | None:
    """Return a non-empty string application source identifier from hit metadata, or ``None``."""
    source = hit.metadata.get(key)
    if not isinstance(source, str) or not source.strip():
        return None
    return source
