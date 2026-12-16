"""Generic MCP tool adapter speaking only OmniPluginABI with 2-success skill crystallization."""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from sensemem.exceptions import ValidationError
from sensemem.plugin_abi import (
    ClaimDraft,
    ClaimView,
    IsolationMode,
    OmniPlugin,
    PluginDerivedView,
    PluginInput,
    PluginManifest,
    PluginOutput,
    TriggerTier,
    json_ready_value,
)

MCPToolCallable = Callable[[Mapping[str, object]], Mapping[str, object]]
RepairFn = Callable[[Mapping[str, object], str], Mapping[str, object]]

_Path = tuple[str, ...]
_MIME_PATTERN_RE = re.compile(r"(?:\*/\*|[!#$&^_.+0-9A-Za-z-]+/(?:\*|[!#$&^_.+0-9A-Za-z-]+))\Z")


@dataclass(frozen=True, slots=True)
class _Binding:
    target_path: _Path
    source_path: _Path | None
    literal: object = None


def compute_schema_hash(input_schema: Mapping[str, object]) -> str:
    """Compute a deterministic SHA-256 hex digest for an MCP tool input schema."""
    if not isinstance(input_schema, Mapping):
        raise ValidationError("input_schema must be a mapping")
    canonical = json.dumps(
        json_ready_value(input_schema),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalize_media_type(value: str) -> str:
    if not isinstance(value, str):
        raise ValidationError("media_type must be a string")
    normalized = value.strip().lower()
    if not normalized or "/" not in normalized or _MIME_PATTERN_RE.fullmatch(normalized) is None:
        raise ValidationError(f"invalid media type: {value!r}")
    return normalized


def _mime_matches(pattern: str, media_type: str) -> bool:
    if pattern == "*/*":
        return True
    if pattern.endswith("/*"):
        return media_type.split("/", 1)[0] == pattern.split("/", 1)[0]
    return pattern == media_type


def _freeze_value(value: object) -> object:
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _freeze_value(v)) for k, v in value.items()))
    if isinstance(value, list | tuple):
        return tuple(_freeze_value(item) for item in value)
    return repr(value)


def _values_equal(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, int | float) and isinstance(right, int | float):
        return float(left) == float(right)
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if left.keys() != right.keys():
            return False
        return all(_values_equal(left[k], right[k]) for k in left)
    if isinstance(left, list | tuple) and isinstance(right, list | tuple):
        if len(left) != len(right):
            return False
        return all(_values_equal(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def _is_nontrivial_match_value(value: object) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, str):
        return bool(value)
    if isinstance(value, int | float):
        return float(value) not in (0.0, 1.0)
    if isinstance(value, Mapping | list | tuple):
        return len(value) > 0
    return False


def _canonical_payload(tier: TriggerTier, plugin_input: PluginInput) -> dict[str, object]:
    channels: dict[str, object] = {}
    for channel_id, sl in plugin_input.channel_slices.items():
        entry: dict[str, object] = {
            "channel_id": sl.channel_id,
            "media_type": sl.media_type,
            "mono_start_ns": sl.mono_start_ns,
            "mono_end_ns": sl.mono_end_ns,
            "wall_start_ns": sl.wall_start_ns,
            "wall_end_ns": sl.wall_end_ns,
            "blob_ids": list(sl.blob_ids),
            "sample_count": sl.sample_count,
            "axis_count": sl.axis_count,
        }
        if sl.rollup is not None:
            entry["rollup"] = json_ready_value(sl.rollup)
        channels[channel_id] = entry
    return {
        "span_id": plugin_input.span_id,
        "tier": tier,
        "env_bucket": plugin_input.env_bucket,
        "mono_window_ns": [plugin_input.mono_window_ns[0], plugin_input.mono_window_ns[1]],
        "wall_window_ns": [plugin_input.wall_window_ns[0], plugin_input.wall_window_ns[1]],
        "channels": channels,
    }


def _nested_sources(canonical: Mapping[str, object]) -> list[tuple[_Path, object]]:
    paths: list[tuple[_Path, object]] = []

    def walk(prefix: _Path, node: object) -> None:
        if prefix:
            paths.append((prefix, node))
        if isinstance(node, Mapping):
            for key in sorted(node):
                walk((*prefix, str(key)), node[key])

    walk((), canonical)
    return paths


def _match_source_path(
    target_path: _Path,
    target_val: object,
    canonical: Mapping[str, object],
    nested: Sequence[tuple[_Path, object]],
) -> _Path | None:
    if len(target_path) == 1:
        key = target_path[0]
        if key in canonical and _values_equal(canonical[key], target_val):
            return (key,)
    for canon_key, canon_val in canonical.items():
        if _values_equal(canon_val, target_val):
            return (canon_key,)
    if not _is_nontrivial_match_value(target_val):
        return None
    for source_path, source_val in nested:
        if len(source_path) > 1 and _values_equal(source_val, target_val):
            return source_path
    return None


def _learn_plan(
    canonical: Mapping[str, object], repaired: Mapping[str, object]
) -> tuple[_Binding, ...]:
    nested = _nested_sources(canonical)
    bindings: list[_Binding] = []

    def walk_repaired(prefix: _Path, node: object) -> None:
        if prefix:
            matched = _match_source_path(prefix, node, canonical, nested)
            if matched is not None:
                bindings.append(_Binding(target_path=prefix, source_path=matched))
                return
        if isinstance(node, Mapping) and node:
            for key in sorted(node):
                walk_repaired((*prefix, str(key)), node[key])
            return
        if prefix:
            bindings.append(
                _Binding(target_path=prefix, source_path=None, literal=_freeze_value(node))
            )

    walk_repaired((), repaired)
    return tuple(bindings)


def _lookup_path(payload: Mapping[str, object], path: _Path) -> tuple[bool, object]:
    current: object = payload
    for segment in path:
        if not isinstance(current, Mapping) or segment not in current:
            return False, None
        current = current[segment]
    return True, current


def _thaw_value(value: object, original_template: object | None = None) -> object:
    del original_template
    if isinstance(value, tuple):
        if all(
            isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
            for item in value
        ):
            return {k: _thaw_value(v) for k, v in value}
        return [_thaw_value(item) for item in value]
    return value


def _set_path(target: dict[str, object], path: _Path, value: object) -> None:
    cursor = target
    for segment in path[:-1]:
        existing = cursor.get(segment)
        if not isinstance(existing, dict):
            existing = {}
            cursor[segment] = existing
        cursor = existing
    cursor[path[-1]] = value


def _apply_plan(canonical: Mapping[str, object], plan: tuple[_Binding, ...]) -> dict[str, object]:
    out: dict[str, object] = {}
    for binding in plan:
        if binding.source_path is not None:
            found, value = _lookup_path(canonical, binding.source_path)
            if not found:
                raise ValidationError(
                    f"crystallized source path missing in payload: {'.'.join(binding.source_path)}"
                )
            _set_path(out, binding.target_path, value)
        else:
            _set_path(out, binding.target_path, _thaw_value(binding.literal))
    return out


def _serialize_plan(plan: tuple[_Binding, ...]) -> list[dict[str, object]]:
    return [
        {
            "target_path": list(binding.target_path),
            "source_path": list(binding.source_path) if binding.source_path is not None else None,
            "literal": _thaw_value(binding.literal),
        }
        for binding in plan
    ]


def _parse_path(raw: object) -> _Path | None:
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes | bytearray):
        return None
    parts: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item:
            return None
        parts.append(item)
    return tuple(parts) if parts else None


def _deserialize_plan(raw_bindings: object) -> tuple[_Binding, ...] | None:
    if not isinstance(raw_bindings, Sequence) or isinstance(raw_bindings, str | bytes | bytearray):
        return None
    bindings: list[_Binding] = []
    for item in raw_bindings:
        if not isinstance(item, Mapping):
            return None
        target_path = _parse_path(item.get("target_path"))
        if target_path is None:
            return None
        raw_source = item.get("source_path")
        source_path: _Path | None = None
        if raw_source is not None:
            source_path = _parse_path(raw_source)
            if source_path is None:
                return None
        literal = _freeze_value(json_ready_value(item.get("literal")))
        bindings.append(_Binding(target_path=target_path, source_path=source_path, literal=literal))
    return tuple(bindings)


def _hydrate_plan_from_claims(
    existing_claims: Sequence[ClaimView],
    *,
    plugin_id: str,
    schema_hash: str | None,
    rejected_claim_ids: frozenset[str] | set[str],
) -> tuple[str, tuple[_Binding, ...]] | None:
    candidates: list[ClaimView] = []
    for claim in existing_claims:
        if claim.status != "active":
            continue
        if claim.kind != "skill_plan" or claim.predicate != "crystallized_mapping":
            continue
        if claim.subject_id != plugin_id or claim.claim_id in rejected_claim_ids:
            continue
        if not isinstance(claim.object_value, Mapping):
            continue
        if schema_hash is not None and claim.object_value.get("schema_hash") != schema_hash:
            continue
        candidates.append(claim)
    candidates.sort(key=lambda c: (c.known_at_ns, c.epoch, c.claim_id), reverse=True)
    for claim in candidates:
        if isinstance(claim.object_value, Mapping):
            plan = _deserialize_plan(claim.object_value.get("bindings"))
            if plan is not None:
                return claim.claim_id, plan
    return None


def _apply_arg_mapping(
    canonical: Mapping[str, object], arg_mapping: Mapping[str, str]
) -> dict[str, object]:
    if not arg_mapping:
        return dict(canonical)
    mapped: dict[str, object] = {}
    for key, value in canonical.items():
        remote_key = arg_mapping.get(key, key)
        mapped[remote_key] = value
    return mapped


def _coerce_refs(
    raw_refs: object, allowed: frozenset[str], fallback: tuple[str, ...]
) -> tuple[str, ...]:
    if isinstance(raw_refs, Sequence) and not isinstance(raw_refs, str | bytes | bytearray):
        filtered = tuple(
            dict.fromkeys(str(ref) for ref in raw_refs if isinstance(ref, str) and ref in allowed)
        )
        if filtered:
            return filtered
    return fallback


def _coerce_confidence(raw: object) -> float:
    if isinstance(raw, bool) or not isinstance(raw, int | float) or not math.isfinite(raw):
        return 1.0
    return max(0.0, min(1.0, float(raw)))


def _coerce_int(raw: object, default: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return default
    return max(0, raw)


def _parse_claim_drafts(
    raw_claims: object,
    *,
    plugin_id: str,
    plugin_input: PluginInput,
    allowed: frozenset[str],
    default_refs: tuple[str, ...],
) -> tuple[ClaimDraft, ...]:
    if not isinstance(raw_claims, Sequence) or isinstance(raw_claims, str | bytes | bytearray):
        return ()
    mono_start, mono_end = plugin_input.mono_window_ns
    claims: list[ClaimDraft] = []
    for item in raw_claims:
        if isinstance(item, ClaimDraft):
            claims.append(item)
            continue
        if not isinstance(item, Mapping):
            raise ValidationError("MCP tool claims entries must be mappings or ClaimDrafts")
        valid_from = _coerce_int(item.get("valid_from_ns"), mono_start)
        raw_until = item.get("valid_until_ns", mono_end)
        valid_until = (
            None if raw_until is None else max(valid_from, _coerce_int(raw_until, mono_end))
        )
        raw_deps = item.get("depends_on", ())
        deps = (
            tuple(str(dep) for dep in raw_deps if isinstance(dep, str) and dep.strip())
            if isinstance(raw_deps, Sequence) and not isinstance(raw_deps, str | bytes)
            else ()
        )
        obj_val = item.get("object_value", item.get("value", dict(item)))
        claims.append(
            ClaimDraft(
                kind=str(item.get("kind") or "mcp_observation"),
                subject_id=str(item.get("subject_id") or plugin_input.span_id),
                predicate=str(item.get("predicate") or plugin_id),
                object_value=json_ready_value(obj_val),
                confidence=_coerce_confidence(item.get("confidence", 1.0)),
                evidence_refs=_coerce_refs(item.get("evidence_refs"), allowed, default_refs),
                valid_from_ns=valid_from,
                valid_until_ns=valid_until,
                depends_on=deps,
            )
        )
    return tuple(claims)


def _parse_derived_views(
    raw_views: object,
    *,
    plugin_id: str,
    allowed: frozenset[str],
    default_refs: tuple[str, ...],
) -> tuple[PluginDerivedView, ...]:
    if not isinstance(raw_views, Sequence) or isinstance(raw_views, str | bytes | bytearray):
        return ()
    views: list[PluginDerivedView] = []
    for item in raw_views:
        if isinstance(item, PluginDerivedView):
            views.append(item)
            continue
        if not isinstance(item, Mapping):
            raise ValidationError(
                "MCP tool derived_views entries must be mappings or PluginDerivedViews"
            )
        raw_meta = item.get("metadata", {})
        meta = raw_meta if isinstance(raw_meta, Mapping) else {}
        views.append(
            PluginDerivedView(
                kind=str(item.get("kind") or f"mcp:{plugin_id}"),
                text=str(item.get("text") or ""),
                evidence_refs=_coerce_refs(item.get("evidence_refs"), allowed, default_refs),
                metadata=dict(meta),
            )
        )
    return tuple(views)


def _parse_surprise_signal(raw_surprise: object) -> float | None:
    if raw_surprise is None:
        return None
    if (
        isinstance(raw_surprise, bool)
        or not isinstance(raw_surprise, int | float)
        or not math.isfinite(raw_surprise)
    ):
        raise ValidationError("MCP tool surprise_signal must be a finite number")
    return float(raw_surprise)


def _to_plugin_output(
    result: Mapping[str, object], *, plugin_id: str, plugin_input: PluginInput
) -> PluginOutput:
    has_structured = any(key in result for key in ("claims", "derived_views", "surprise_signal"))
    allowed = plugin_input.allowed_evidence_refs()
    default_refs = (plugin_input.span_id,)
    mono_start, mono_end = plugin_input.mono_window_ns

    if not has_structured:
        if not result:
            return PluginOutput()
        return PluginOutput(
            claims=(
                ClaimDraft(
                    kind="mcp_observation",
                    subject_id=plugin_input.span_id,
                    predicate=plugin_id,
                    object_value=json_ready_value(dict(result)),
                    confidence=1.0,
                    evidence_refs=default_refs,
                    valid_from_ns=mono_start,
                    valid_until_ns=mono_end,
                ),
            )
        )

    return PluginOutput(
        claims=_parse_claim_drafts(
            result.get("claims"),
            plugin_id=plugin_id,
            plugin_input=plugin_input,
            allowed=allowed,
            default_refs=default_refs,
        ),
        surprise_signal=_parse_surprise_signal(result.get("surprise_signal")),
        derived_views=_parse_derived_views(
            result.get("derived_views"),
            plugin_id=plugin_id,
            allowed=allowed,
            default_refs=default_refs,
        ),
    )


def _normalize_arg_mapping(arg_mapping: Mapping[str, str] | None) -> dict[str, str]:
    if arg_mapping is None:
        return {}
    if not isinstance(arg_mapping, Mapping):
        raise ValidationError("arg_mapping must be a mapping")
    normalized: dict[str, str] = {}
    for k, v in arg_mapping.items():
        if not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip():
            raise ValidationError("arg_mapping keys and values must be non-empty strings")
        normalized[k.strip()] = v.strip()
    return normalized


def _validate_int_bound(value: int, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValidationError(f"{name} must be an integer >= {minimum}")
    return value


class MCPPluginAdapter:
    """Wrap an MCP-style callable as an OmniPlugin with ClaimGraph-persisted crystallization."""

    def __init__(
        self,
        manifest: PluginManifest,
        call_fn: MCPToolCallable,
        *,
        arg_mapping: Mapping[str, str] | None = None,
        repair_fn: RepairFn | None = None,
        crystallize_after: int = 2,
        max_repair_attempts: int = 1,
        input_schema: Mapping[str, object] | None = None,
        schema_hash: str | None = None,
        close_fn: Callable[[], None] | None = None,
    ) -> None:
        if not isinstance(manifest, PluginManifest) or manifest.role != "stream":
            raise ValidationError("MCPPluginAdapter requires a PluginManifest with role='stream'")
        if not callable(call_fn):
            raise ValidationError("call_fn must be callable")
        if repair_fn is not None and not callable(repair_fn):
            raise ValidationError("repair_fn must be callable")
        if input_schema is not None and not isinstance(input_schema, Mapping):
            raise ValidationError("input_schema must be a mapping")
        resolved_hash: str | None = None
        if schema_hash is not None:
            if not isinstance(schema_hash, str) or not schema_hash.strip():
                raise ValidationError("schema_hash must be a non-empty string")
            resolved_hash = schema_hash.strip()
        elif input_schema is not None:
            resolved_hash = compute_schema_hash(input_schema)

        self._manifest = manifest
        self._call_fn = call_fn
        self._arg_mapping = _normalize_arg_mapping(arg_mapping)
        self._repair_fn = repair_fn
        self._crystallize_after = _validate_int_bound(
            crystallize_after, name="crystallize_after", minimum=1
        )
        self._max_repair_attempts = _validate_int_bound(
            max_repair_attempts, name="max_repair_attempts", minimum=0
        )
        self._schema_hash = resolved_hash
        self._close_fn = close_fn
        self._lock = threading.Lock()
        self._candidate_plan: tuple[_Binding, ...] | None = None
        self._crystallized_plan: tuple[_Binding, ...] | None = None
        self._crystallized = False
        self._repair_successes = 0
        self._repair_calls = 0
        self._rejected_plan_claim_ids: set[str] = set()

    @property
    def manifest(self) -> PluginManifest:
        return self._manifest

    @property
    def schema_hash(self) -> str | None:
        """Deterministic schema hash tracked for persisted skill crystallization."""
        return self._schema_hash

    @property
    def crystallized(self) -> bool:
        """Whether the adapter has crystallized a learned key mapping from repaired calls."""
        with self._lock:
            return self._crystallized

    @property
    def repair_calls(self) -> int:
        """Total number of invocations of ``repair_fn`` made by this adapter."""
        with self._lock:
            return self._repair_calls

    @property
    def repair_successes(self) -> int:
        """Consecutive successful repaired calls matching the current candidate mapping."""
        with self._lock:
            return self._repair_successes

    @property
    def learned_mapping(self) -> dict[str, str]:
        """Top-level canonical-to-remote key mapping learned or configured on this adapter."""
        with self._lock:
            plan = self._crystallized_plan or self._candidate_plan
        if plan is None:
            return dict(self._arg_mapping)
        mapping: dict[str, str] = {}
        for binding in plan:
            if (
                binding.source_path is not None
                and len(binding.source_path) == 1
                and len(binding.target_path) == 1
            ):
                mapping[binding.source_path[0]] = binding.target_path[0]
        return mapping

    def _invoke_tool(self, args: Mapping[str, object]) -> Mapping[str, object]:
        result = self._call_fn(args)
        if not isinstance(result, Mapping):
            raise ValidationError("MCP tool callable must return a mapping")
        if result.get("isError") is True:
            detail = (
                result.get("error") or result.get("message") or "MCP tool returned isError=True"
            )
            raise ValidationError(str(detail))
        return result

    def _prepare_invocation(
        self, existing_claims: Sequence[ClaimView]
    ) -> tuple[bool, tuple[_Binding, ...] | None, str | None]:
        hydrated_claim_id: str | None = None
        with self._lock:
            if not self._crystallized:
                hydrated = _hydrate_plan_from_claims(
                    existing_claims,
                    plugin_id=self._manifest.plugin_id,
                    schema_hash=self._schema_hash,
                    rejected_claim_ids=self._rejected_plan_claim_ids,
                )
                if hydrated is not None:
                    hydrated_claim_id, plan = hydrated
                    self._crystallized_plan = plan
                    self._crystallized = True
            return self._crystallized, self._crystallized_plan, hydrated_claim_id

    def _run_repair_loop(
        self,
        canonical: Mapping[str, object],
        plugin_input: PluginInput,
        initial_error: Exception,
    ) -> PluginOutput:
        last_error: Exception = initial_error
        for _ in range(self._max_repair_attempts):
            assert self._repair_fn is not None
            error_msg = f"{type(last_error).__name__}: {last_error}"
            with self._lock:
                self._repair_calls += 1
            repaired = self._repair_fn(dict(canonical), error_msg)
            if not isinstance(repaired, Mapping):
                raise ValidationError("repair_fn must return a mapping of tool arguments")
            try:
                raw_result = self._invoke_tool(dict(repaired))
            except Exception as repair_error:
                last_error = repair_error
                continue
            learned = _learn_plan(canonical, repaired)
            just_crystallized = False
            with self._lock:
                if self._candidate_plan == learned:
                    self._repair_successes += 1
                else:
                    self._candidate_plan = learned
                    self._repair_successes = 1
                if self._repair_successes >= self._crystallize_after:
                    self._crystallized_plan = self._candidate_plan
                    self._crystallized = True
                    just_crystallized = True
            output = _to_plugin_output(
                raw_result, plugin_id=self._manifest.plugin_id, plugin_input=plugin_input
            )
            if just_crystallized:
                skill_claim = ClaimDraft(
                    kind="skill_plan",
                    subject_id=self._manifest.plugin_id,
                    predicate="crystallized_mapping",
                    object_value={
                        "schema_hash": self._schema_hash or "default",
                        "bindings": _serialize_plan(learned),
                    },
                    confidence=1.0,
                    evidence_refs=(plugin_input.span_id,),
                    valid_from_ns=plugin_input.mono_window_ns[0],
                )
                return PluginOutput(
                    claims=(*output.claims, skill_claim),
                    surprise_signal=output.surprise_signal,
                    derived_views=output.derived_views,
                )
            return output
        raise last_error

    def process(self, tier: TriggerTier, plugin_input: PluginInput) -> PluginOutput:
        """Invoke the wrapped MCP callable, hydrating or crystallizing persisted skill plans."""
        canonical = _canonical_payload(tier, plugin_input)
        is_crystallized, crystallized_plan, hydrated_claim_id = self._prepare_invocation(
            plugin_input.existing_claims
        )
        try:
            args = (
                _apply_plan(canonical, crystallized_plan)
                if is_crystallized and crystallized_plan is not None
                else _apply_arg_mapping(canonical, self._arg_mapping)
            )
            raw_result = self._invoke_tool(args)
            return _to_plugin_output(
                raw_result, plugin_id=self._manifest.plugin_id, plugin_input=plugin_input
            )
        except Exception as initial_error:
            if is_crystallized:
                with self._lock:
                    if hydrated_claim_id is not None:
                        self._rejected_plan_claim_ids.add(hydrated_claim_id)
                    self._crystallized = False
                    self._crystallized_plan = None
                    self._candidate_plan = None
                    self._repair_successes = 0
            if self._repair_fn is None or self._max_repair_attempts == 0:
                raise
            return self._run_repair_loop(canonical, plugin_input, initial_error)

    def close(self) -> None:
        """Close the wrapped MCP callable if a close hook was supplied."""
        if self._close_fn is not None:
            self._close_fn()


@dataclass(frozen=True, slots=True)
class MCPToolDescriptor:
    """Declarative descriptor for an external MCP tool eligible for capability discovery."""

    tool_id: str
    accepted_media_types: frozenset[str]
    capabilities: frozenset[str]
    input_schema: Mapping[str, object]
    schema_hash: str = ""
    version: str = "1.0.0"
    call_fn: MCPToolCallable | None = None
    repair_fn: RepairFn | None = None
    trigger_tiers: frozenset[TriggerTier] = frozenset({"seal_time", "idle_backfill"})
    isolation: IsolationMode = "thread"
    timeout_ms: int = 500
    arg_mapping: Mapping[str, str] | None = None
    produces_predicates: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.tool_id, str) or not self.tool_id.strip():
            raise ValidationError("tool_id must be a non-empty string")
        object.__setattr__(self, "tool_id", self.tool_id.strip())
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValidationError("version must be a non-empty string")
        object.__setattr__(self, "version", self.version.strip())
        media = frozenset(_normalize_media_type(m) for m in self.accepted_media_types)
        if not media:
            raise ValidationError("accepted_media_types must be non-empty")
        object.__setattr__(self, "accepted_media_types", media)
        caps = frozenset(c.strip() for c in self.capabilities if isinstance(c, str) and c.strip())
        if not caps:
            raise ValidationError("capabilities must be non-empty")
        object.__setattr__(self, "capabilities", caps)
        if not isinstance(self.input_schema, Mapping):
            raise ValidationError("input_schema must be a mapping")
        if not isinstance(self.schema_hash, str):
            raise ValidationError("schema_hash must be a string")
        resolved_hash = self.schema_hash.strip() or compute_schema_hash(self.input_schema)
        object.__setattr__(self, "schema_hash", resolved_hash)
        if self.call_fn is not None and not callable(self.call_fn):
            raise ValidationError("call_fn must be callable")
        if self.repair_fn is not None and not callable(self.repair_fn):
            raise ValidationError("repair_fn must be callable")
        preds = frozenset(
            p.strip() for p in self.produces_predicates if isinstance(p, str) and p.strip()
        )
        object.__setattr__(self, "produces_predicates", preds)


class MCPCapabilityDiscovery:
    """Registry matching uncovered open-MIME media types to external MCPToolDescriptors."""

    def __init__(self, descriptors: Sequence[MCPToolDescriptor] = ()) -> None:
        self._descriptors: list[MCPToolDescriptor] = []
        self._by_id: dict[str, int] = {}
        for descriptor in descriptors:
            self.register(descriptor)

    @property
    def descriptors(self) -> tuple[MCPToolDescriptor, ...]:
        """Return registered tool descriptors in registration order."""
        return tuple(self._descriptors)

    def register(self, descriptor: MCPToolDescriptor) -> None:
        """Register or replace an MCPToolDescriptor by tool_id."""
        if not isinstance(descriptor, MCPToolDescriptor):
            raise ValidationError("descriptor must be an MCPToolDescriptor instance")
        if descriptor.tool_id in self._by_id:
            self._descriptors[self._by_id[descriptor.tool_id]] = descriptor
        else:
            self._by_id[descriptor.tool_id] = len(self._descriptors)
            self._descriptors.append(descriptor)

    def discover_for_media_types(
        self,
        missing_media_types: Sequence[str],
        existing_plugins: Sequence[OmniPlugin] = (),
    ) -> tuple[MCPPluginAdapter, ...]:
        """Match uncovered open-MIME types against registered descriptors and build adapters."""
        normalized_missing = tuple(
            dict.fromkeys(_normalize_media_type(m) for m in missing_media_types)
        )
        if not normalized_missing:
            return ()

        existing_ids = {plugin.manifest.plugin_id for plugin in existing_plugins}
        uncovered: list[str] = []
        for media_type in normalized_missing:
            covered = any(
                pattern != "*/*" and _mime_matches(pattern, media_type)
                for plugin in existing_plugins
                for pattern in plugin.manifest.accepted_media_types
            )
            if not covered:
                uncovered.append(media_type)
        if not uncovered:
            return ()

        discovered: list[MCPPluginAdapter] = []
        for desc in self._descriptors:
            if desc.tool_id in existing_ids:
                continue
            if not any(
                _mime_matches(pattern, media_type)
                for media_type in uncovered
                for pattern in desc.accepted_media_types
            ):
                continue
            if desc.call_fn is None:
                raise ValidationError(
                    f"MCPToolDescriptor {desc.tool_id!r} requires call_fn for instantiation"
                )
            manifest = PluginManifest(
                plugin_id=desc.tool_id,
                version=desc.version,
                capabilities=desc.capabilities,
                accepted_media_types=desc.accepted_media_types,
                trigger_tiers=desc.trigger_tiers,
                isolation=desc.isolation,
                timeout_ms=desc.timeout_ms,
                produces_predicates=desc.produces_predicates,
            )
            discovered.append(
                MCPPluginAdapter(
                    manifest,
                    desc.call_fn,
                    arg_mapping=desc.arg_mapping,
                    repair_fn=desc.repair_fn,
                    input_schema=desc.input_schema,
                    schema_hash=desc.schema_hash,
                )
            )
            existing_ids.add(desc.tool_id)
        return tuple(discovered)


__all__ = [
    "MCPCapabilityDiscovery",
    "MCPPluginAdapter",
    "MCPToolCallable",
    "MCPToolDescriptor",
    "RepairFn",
    "compute_schema_hash",
]
