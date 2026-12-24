"""PluginToolProjector: project PluginRuntime ToolSpecs into duplex/agentic tool definitions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from sensemem.kernel.plugin_runtime import PluginRuntime
from sensemem.plugin_abi import (
    AgentToolContext,
    AgentToolMemoryView,
    AgentToolPlugin,
    PluginManifest,
    ToolPhase,
    ToolSpec,
    json_ready_value,
)

DISCOVER_TOOLS_NAME = "sensemem_discover_tools"
INVOKE_PLUGIN_NAME = "sensemem_invoke_plugin"


@dataclass(frozen=True, slots=True)
class ProjectedTool:
    """One projected tool binding mapping an exposed tool name to its owning plugin."""

    plugin_id: str
    spec: ToolSpec

    def to_definition(self) -> dict[str, object]:
        schema = json_ready_value(self.spec.input_schema)
        return {
            "name": self.spec.name,
            "description": self.spec.description,
            "parameters": schema if isinstance(schema, dict) else {"type": "object"},
        }


def _meta_discover_definition() -> dict[str, object]:
    return {
        "name": DISCOVER_TOOLS_NAME,
        "description": (
            "Search available SenseMem plugin tools by keyword or capability "
            "when progressive disclosure is active."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keyword or capability filter."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 30, "default": 10},
                "include_schema": {
                    "type": "boolean",
                    "description": "Set true (or query exact tool name) to load full JSON schema.",
                    "default": False,
                },
            },
        },
    }


def _meta_invoke_definition() -> dict[str, object]:
    return {
        "name": INVOKE_PLUGIN_NAME,
        "description": "Invoke any discovered SenseMem plugin tool by name and arguments.",
        "parameters": {
            "type": "object",
            "properties": {
                "tool_name": {"type": "string", "description": "Target plugin tool name."},
                "arguments": {"type": "object", "description": "JSON arguments for the tool."},
            },
            "required": ["tool_name"],
        },
    }


def _matches_json_type(value: object, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "object":
        return isinstance(value, Mapping)
    if expected == "array":
        return isinstance(value, list | tuple)
    if expected == "null":
        return value is None
    return True


def _validate_tool_arguments(
    arguments: Mapping[str, object], schema: Mapping[str, object]
) -> str | None:
    required = schema.get("required")
    if isinstance(required, list | tuple):
        for req_key in required:
            if isinstance(req_key, str) and req_key not in arguments:
                return f"missing required argument: {req_key}"
    props = schema.get("properties")
    if isinstance(props, Mapping):
        for arg_name, arg_val in arguments.items():
            prop_schema = props.get(arg_name)
            if not isinstance(prop_schema, Mapping):
                continue
            expected_type = prop_schema.get("type")
            if isinstance(expected_type, str) and not _matches_json_type(arg_val, expected_type):
                return f"argument {arg_name!r} must be of type {expected_type}"
            if isinstance(expected_type, list | tuple) and not any(
                isinstance(t, str) and _matches_json_type(arg_val, t) for t in expected_type
            ):
                return f"argument {arg_name!r} has invalid type"
    return None


class PluginToolProjector:
    """Projects registered PluginRuntime tools with KV-prefix-stable progressive disclosure."""

    def __init__(
        self,
        plugin_runtime: PluginRuntime,
        *,
        local_plugins: Sequence[AgentToolPlugin] = (),
        progressive_disclosure_threshold: int = 12,
        always_visible_prefixes: tuple[str, ...] = (),
        always_expose_discovery: bool = False,
    ) -> None:
        self._runtime = plugin_runtime
        self._local_plugins: dict[str, AgentToolPlugin] = {
            plugin.manifest.plugin_id: plugin for plugin in local_plugins
        }
        self._threshold = max(1, progressive_disclosure_threshold)
        self._prefixes = always_visible_prefixes
        self._always_expose_discovery = bool(always_expose_discovery)
        self._progressive_disclosure_active = False

    def _collect_bindings(
        self,
        *,
        active_media_types: frozenset[str] | None = None,
        phase: ToolPhase | None = None,
    ) -> tuple[ProjectedTool, ...]:
        candidates: list[ProjectedTool] = []
        for plugin in self._local_plugins.values():
            manifest = plugin.manifest
            for spec in manifest.tool_specs:
                if phase is not None and phase not in spec.allowed_phases:
                    continue
                candidates.append(ProjectedTool(plugin_id=manifest.plugin_id, spec=spec))
        pairs = self._runtime.list_tool_specs(
            active_media_types=active_media_types,
            phase=phase,
        )
        for manifest, spec in pairs:
            candidates.append(ProjectedTool(plugin_id=manifest.plugin_id, spec=spec))
        # Sort by (plugin_id, spec.name) BEFORE deduplicating so collision resolution
        # and tool-prefix ordering are deterministic regardless of registration order.
        candidates.sort(key=lambda b: (b.plugin_id, b.spec.name))
        bindings: list[ProjectedTool] = []
        seen_names: set[str] = set()
        for item in candidates:
            if item.spec.name in seen_names:
                continue
            seen_names.add(item.spec.name)
            bindings.append(item)
        return tuple(bindings)

    def should_defer(self, tool_name: str, phase: ToolPhase) -> bool:
        """Return True when ``tool_name`` must be deferred during ``phase``."""
        binding = self.resolve_binding(tool_name)
        if binding is None:
            return False
        if phase not in binding.spec.allowed_phases:
            return True
        return phase == "speaking" and binding.spec.mutates_state

    def resolve_binding(self, tool_name: str) -> ProjectedTool | None:
        """Resolve an exposed tool name to its owning `(plugin_id, ToolSpec)`."""
        for binding in self._collect_bindings():
            if binding.spec.name == tool_name:
                return binding
        return None

    def project_definitions(
        self,
        *,
        active_media_types: frozenset[str] | None = None,
        phase: ToolPhase | None = None,
        freeze_prefix: bool = True,
    ) -> tuple[dict[str, object], ...]:
        """Return canonically sorted OpenAI-schema tool definitions preserving KV prefix stability."""
        bindings = self._collect_bindings(
            active_media_types=None if freeze_prefix else active_media_types,
            phase=None if freeze_prefix else phase,
        )
        ordered = sorted(
            bindings,
            key=lambda b: (0 if b.spec.name.startswith(self._prefixes) else 1, b.spec.name),
        )
        if len(ordered) > self._threshold:
            self._progressive_disclosure_active = True
        if not self._progressive_disclosure_active and not self._always_expose_discovery:
            return tuple(b.to_definition() for b in ordered)
        if not self._progressive_disclosure_active:
            defs = [b.to_definition() for b in ordered]
            defs.append(_meta_discover_definition())
            defs.append(_meta_invoke_definition())
            return tuple(defs)
        core = [
            b
            for b in ordered
            if b.spec.always_visible or (self._prefixes and b.spec.name.startswith(self._prefixes))
        ]
        # Keep the exposed tool list bounded and stable for KV prefix cache reuse.
        visible = core[: self._threshold]
        defs = [b.to_definition() for b in visible]
        defs.append(_meta_discover_definition())
        defs.append(_meta_invoke_definition())
        return tuple(defs)

    def discover_tools(
        self, query: str = "", *, limit: int = 10, include_schema: bool = False
    ) -> dict[str, object]:
        """Return compact catalog entries matching `query` (lazy schema load on demand)."""
        q = query.strip().casefold()
        matches: list[dict[str, object]] = []
        manifests: dict[str, PluginManifest] = {
            m.plugin_id: m for m in self._runtime.list_plugins()
        }
        for pid, lp in self._local_plugins.items():
            manifests.setdefault(pid, lp.manifest)
        for binding in self._collect_bindings():
            manifest = manifests.get(binding.plugin_id)
            haystack = " ".join(
                (
                    binding.spec.name,
                    binding.spec.description,
                    binding.plugin_id,
                    " ".join(sorted(manifest.capabilities)) if manifest is not None else "",
                )
            ).casefold()
            if q and q not in haystack:
                continue
            entry: dict[str, object] = {
                "tool_name": binding.spec.name,
                "plugin_id": binding.plugin_id,
                "description": binding.spec.description,
                "allowed_phases": sorted(binding.spec.allowed_phases),
                "mutates_state": binding.spec.mutates_state,
                "latency_sla_ms": binding.spec.latency_sla_ms,
            }
            if include_schema or (q and q == binding.spec.name.casefold()):
                entry["parameters"] = json_ready_value(binding.spec.input_schema)
            matches.append(entry)
            if len(matches) >= max(1, limit):
                break
        return {"tools": matches, "count": len(matches)}

    def _execute_local_tool(
        self,
        local_plugin: AgentToolPlugin,
        plugin_id: str,
        tool_name: str,
        arguments: Mapping[str, object],
        context: AgentToolContext,
    ) -> tuple[bool, dict[str, object]]:
        raw_mem = (
            object.__getattribute__(context.memory, "_memory")
            if isinstance(context.memory, AgentToolMemoryView)
            else context.memory
        )
        bound_ctx = (
            AgentToolContext(
                memory=AgentToolMemoryView(
                    raw_mem,
                    caller_plugin_id=plugin_id,
                    caller_plugin_version=local_plugin.manifest.version,
                ),
                stream_id=context.stream_id,
                active_unit_index=context.active_unit_index,
                span_lookup=context.span_lookup,
                phase=context.phase,
                metadata=context.metadata,
                cancel_event=context.cancel_event,
            )
            if raw_mem is not None
            else context
        )
        try:
            raw_out = local_plugin.invoke_tool(tool_name, arguments, bound_ctx)
        except Exception:
            return False, {
                "status": "error",
                "code": "execution_failed",
                "message": "plugin tool execution failed",
            }
        return True, {str(k): json_ready_value(v) for k, v in raw_out.items()}

    def execute_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
        context: AgentToolContext,
    ) -> tuple[bool, dict[str, object]]:
        """Execute a direct or meta-invoked plugin tool through local or PluginRuntime isolation."""
        if tool_name == DISCOVER_TOOLS_NAME:
            raw_q = arguments.get("query", "")
            raw_limit = arguments.get("limit", 10)
            limit = (
                int(raw_limit)
                if isinstance(raw_limit, int) and not isinstance(raw_limit, bool)
                else 10
            )
            include_schema = bool(arguments.get("include_schema", False))
            return True, self.discover_tools(str(raw_q), limit=limit, include_schema=include_schema)

        target_name = tool_name
        target_args: Mapping[str, object] = arguments
        if tool_name == INVOKE_PLUGIN_NAME:
            raw_name = arguments.get("tool_name")
            if not isinstance(raw_name, str) or not raw_name.strip():
                return False, {
                    "status": "error",
                    "code": "invalid_input",
                    "message": "tool_name is required",
                }
            raw_args = arguments.get("arguments", {})
            if not isinstance(raw_args, Mapping):
                return False, {
                    "status": "error",
                    "code": "invalid_input",
                    "message": "arguments must be an object",
                }
            target_name = raw_name.strip()
            target_args = raw_args

        binding = self.resolve_binding(target_name)
        if binding is None:
            return False, {
                "status": "error",
                "code": "unknown_tool",
                "message": f"unknown tool: {target_name}",
            }
        # Runtime phase guard applies uniformly to direct calls AND meta-invoked plugin tools.
        if context.phase not in binding.spec.allowed_phases or (
            context.phase == "speaking" and binding.spec.mutates_state
        ):
            return False, {
                "status": "deferred",
                "code": "phase_deferred",
                "reason": "phase_restricted",
                "tool_name": target_name,
                "phase": context.phase,
                "message": f"tool {target_name!r} is deferred during {context.phase!r} phase",
            }
        schema_error = _validate_tool_arguments(target_args, binding.spec.input_schema)
        if schema_error is not None:
            return False, {
                "status": "error",
                "code": "invalid_input",
                "message": schema_error,
            }

        local_plugin = self._local_plugins.get(binding.plugin_id)
        if local_plugin is not None:
            return self._execute_local_tool(
                local_plugin, binding.plugin_id, target_name, target_args, context
            )

        ok, output, exec_res = self._runtime.invoke_tool(
            binding.plugin_id,
            target_name,
            target_args,
            context,
        )
        if not ok or output is None:
            return False, {
                "status": "error",
                "code": exec_res.error_code or "execution_failed",
                "message": exec_res.error_detail or "plugin tool execution failed",
                "breaker_state": exec_res.breaker_state,
            }
        return True, {str(k): json_ready_value(v) for k, v in output.items()}
