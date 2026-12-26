"""Canonical biometric redaction and remote-endpoint checks for SenseMem."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable, Mapping
from urllib.parse import urlparse

REDACTED_PERSON = "[person_redacted]"

BIOMETRIC_VECTOR_KEYS: frozenset[str] = frozenset(
    {
        "descriptor",
        "embedding",
        "face_embedding",
        "face_vector",
        "speaker_embedding",
        "voice_embedding",
        "voice_vector",
    }
)

# Spatial/DoA geometry and acoustic prosody are preserved even under opt-in redaction.
SPATIAL_PROSODIC_FIELD_KEYS: frozenset[str] = frozenset(
    {
        "azimuth_deg",
        "bbox",
        "bounding_box",
        "f0_hz",
        "landmarks",
        "mouth_activity",
        "pitch",
        "pitch_hz",
        "visual_azimuth_deg",
    }
)

BIOMETRIC_FIELD_KEYS: frozenset[str] = frozenset(
    {
        *BIOMETRIC_VECTOR_KEYS,
        "display_name",
        "entity_id",
        "face_cluster_id",
        "face_id",
        "identity_id",
        "label",
        "name",
        "person_id",
        "person_name",
        "speaker_id",
        "speaker_name",
        "track_id",
        "voice_cluster_id",
        "voice_id",
    }
)

_LOCAL_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_BIOMETRIC_ID_PATTERN = re.compile(
    r"(?:doa_[0-9]+(?:\.[0-9]+)?|doa_[A-Za-z0-9_.-]+|"
    r"\b(?:face|voice|speaker|person|entity|cluster|identity)[_:-][A-Za-z0-9_.:-]+\b)"
)


def is_biometric_identifier(value: str) -> bool:
    """Return True when ``value`` matches a biometric/identity cluster identifier pattern."""
    return bool(value) and _BIOMETRIC_ID_PATTERN.search(value) is not None


def is_remote_endpoint(url: str | None) -> bool:
    """Return True when ``url`` points to a non-loopback host."""
    if url is None:
        return False
    stripped = url.strip()
    if not stripped:
        return False
    parsed = urlparse(stripped if "://" in stripped else f"http://{stripped}")
    host = (parsed.hostname or "").strip().casefold()
    if not host:
        return False
    if host in _LOCAL_HOSTS or host.endswith(".localhost"):
        return False
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return True
    return not (addr.is_loopback or addr.is_unspecified)


def _push_wrapped_children(current: object, stack: list[object]) -> None:
    for wrapper_attr in (
        "_backend",
        "_sdk",
        "_plugin",
        "_inner",
        "_transport",
        "_client",
        "_config",
        "config",
        "_selector",
    ):
        inner = getattr(current, wrapper_attr, None)
        if inner is not None and inner is not current:
            stack.append(inner)
    for seq_attr in ("routes", "_backends", "backends"):
        seq = getattr(current, seq_attr, None)
        if isinstance(seq, tuple | list):
            stack.extend(seq)


def _has_remote_url(current: object) -> bool:
    for attr in ("base_url", "_url", "url", "endpoint"):
        raw_url = getattr(current, attr, None)
        if raw_url is not None and is_remote_endpoint(str(raw_url).strip()):
            return True
    return False


def is_remote_plugin(obj: object) -> bool:
    """Determine whether a backend or plugin sends payloads to a remote host.

    Honors an explicit ``is_remote`` boolean attribute first, then checks URL attributes
    (``base_url``, ``_url``, ``url``) via :func:`is_remote_endpoint`. Unwraps simple
    ``_backend``/``_sdk``/``_plugin`` wrappers without hardcoding vendor class names.
    """
    seen: set[int] = set()
    stack: list[object] = [obj]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        explicit = getattr(current, "is_remote", None)
        if isinstance(explicit, bool):
            return explicit
        if _has_remote_url(current):
            return True
        _push_wrapped_children(current, stack)
    return False


def redact_biometric_text(
    text: str,
    aliases: Iterable[str] = (),
    *,
    pseudonym_map: dict[str, str] | None = None,
) -> str:
    """Replace biometric IDs and known person aliases in ``text``.

    When ``pseudonym_map`` is ``None`` (default), all matches collapse to ``[person_redacted]``.
    When a dict is provided, BioVeil assigns stable typed pseudonyms (``[PERSON_1]``, ...)
    preserving multi-party coreference without leaking raw identities.
    """
    if not text:
        return text

    def _token(raw: str) -> str:
        if pseudonym_map is None:
            return REDACTED_PERSON
        key = raw.strip().casefold()
        existing = pseudonym_map.get(key)
        if existing is not None:
            return existing
        assigned = f"[PERSON_{len(pseudonym_map) + 1}]"
        pseudonym_map[key] = assigned
        return assigned

    cleaned = _BIOMETRIC_ID_PATTERN.sub(lambda m: _token(m.group(0)), text)
    alias_list = sorted(
        {a.strip() for a in aliases if isinstance(a, str) and len(a.strip()) >= 2},
        key=len,
        reverse=True,
    )
    for alias in alias_list:
        pattern = (
            re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.IGNORECASE)
            if alias.isascii()
            else re.compile(re.escape(alias), re.IGNORECASE)
        )

        def _replace_alias(_match: re.Match[str], *, _alias: str = alias) -> str:
            return _token(_alias)

        cleaned = pattern.sub(_replace_alias, cleaned)
    return cleaned


def redact_biometric_value(value: object, aliases: Iterable[str] = ()) -> object:
    """Recursively redact biometric fields and IDs, replacing values with ``[person_redacted]``."""
    alias_tuple = tuple(aliases)
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for key, item in value.items():
            key_str = str(key)
            if key_str.casefold() in BIOMETRIC_FIELD_KEYS:
                result[key_str] = REDACTED_PERSON
            else:
                result[key_str] = redact_biometric_value(item, alias_tuple)
        return result
    if isinstance(value, list):
        return [redact_biometric_value(item, alias_tuple) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_biometric_value(item, alias_tuple) for item in value)
    if isinstance(value, str):
        return redact_biometric_text(value, alias_tuple)
    return value


def redact_biometric_mapping(
    mapping: Mapping[str, object],
    aliases: Iterable[str] = (),
) -> dict[str, object]:
    """Return a shallow-copied mapping with biometric values replaced by ``[person_redacted]``."""
    redacted = redact_biometric_value(mapping, aliases)
    assert isinstance(redacted, dict)
    return redacted
