"""Compact, source-qualified evidence for answer generation."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from sensemem.records import SearchHit


def evidence_aliases(hits: Sequence[SearchHit]) -> dict[str, str]:
    """Assign one answer-local E label to each record in first-occurrence order."""
    aliases: dict[str, str] = {}
    for hit in hits:
        if hit.id not in aliases:
            aliases[hit.id] = f"E{len(aliases) + 1}"
    return aliases


def evidence_identity_ids(content: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the speaker and face entity IDs one memory's stored evidence names."""
    speakers: dict[str, None] = {}
    faces: dict[str, None] = {}
    for section in content.split("\n\n"):
        marker, separator, body = section.partition("\n")
        if not separator:
            continue
        if marker.startswith("[speech identities:"):
            found, group, field = speakers, "segments", "speaker_id"
        elif marker.startswith("[face identities:"):
            found, group, field = faces, "identities", "identity_id"
        else:
            continue
        try:
            parsed = json.loads(body)
        except (json.JSONDecodeError, RecursionError):
            continue
        items = parsed.get(group) if isinstance(parsed, dict) else None
        for item in items if isinstance(items, list) else ():
            value = item.get(field) if isinstance(item, dict) else None
            if isinstance(value, str) and value.strip():
                found[value] = None
    return tuple(speakers), tuple(faces)


def retain_source_complete_hits(
    hits: Sequence[SearchHit], sources: Sequence[SearchHit]
) -> tuple[SearchHit, ...]:
    """Withhold derived hits whose supplied source events lost media in packing."""
    original = {hit.id: hit for hit in sources}
    unavailable = original.keys() - {hit.id for hit in hits}
    for hit in hits:
        source = original.get(hit.id)
        if source is not None and {asset.id for asset in source.assets} - {
            asset.id for asset in hit.assets
        }:
            unavailable.add(hit.id)
    withheld: set[str] = set()
    while True:
        rejected = {
            hit.id
            for hit in hits
            if any(source_id in unavailable for source_id in hit.source_event_ids)
        } - withheld
        if not rejected:
            break
        withheld.update(rejected)
        unavailable.update(rejected)
    return tuple(hit for hit in hits if hit.id not in withheld)


def answer_evidence_payloads(
    hits: Sequence[SearchHit],
    *,
    omitted_media: Mapping[str, Mapping[str, int]] | None = None,
) -> list[dict[str, object]]:
    """Project selected records without inventing source content."""
    selected = evidence_aliases(hits)
    external_labels: dict[str, str] = {}

    def source_label(source_id: str) -> str:
        if source_id in selected:
            return selected[source_id]
        if source_id not in external_labels:
            external_labels[source_id] = f"S{len(external_labels) + 1}"
        return external_labels[source_id]

    payloads: list[dict[str, object]] = []
    for hit in hits:
        payload = _record_payload(hit, selected[hit.id])
        if omitted_media is not None and (media_counts := omitted_media.get(hit.id)):
            payload["media_omitted"] = dict(media_counts)
        if hit.source_event_ids:
            payload["source_event_labels"] = [source_label(sid) for sid in hit.source_event_ids]
        payloads.append(payload)
    return payloads


def _record_payload(hit: SearchHit, label: str) -> dict[str, object]:
    payload: dict[str, object] = {
        "evidence_label": label,
        "content": hit.content,
        "memory_type": hit.memory_type.value,
        "event_level": hit.event_level.value,
        "retention_tier": hit.retention_tier.value,
    }
    if hit.modality.value != "text":
        payload["source_modality"] = hit.modality.value
    if hit.stream_id is not None:
        payload["stream_id"] = hit.stream_id
    if hit.is_live:
        payload["is_live"] = True
    if hit.occurred_at is not None:
        payload["occurred_at"] = hit.occurred_at.isoformat()
    else:
        payload["created_at"] = hit.created_at.isoformat()
    if hit.occurred_end is not None:
        payload["occurred_end"] = hit.occurred_end.isoformat()
    payload["metadata"] = dict(hit.metadata)
    if hit.place_id is not None:
        payload["place_id"] = hit.place_id
    return payload
