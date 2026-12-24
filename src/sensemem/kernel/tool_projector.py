"""PluginToolProjector: project PluginRuntime ToolSpecs into duplex/agentic tool definitions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from sensemem.kernel.plugin_runtime import PluginRuntime
from sensemem.plugin_abi import (
    AgentToolContext,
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


class PluginToolProjector:
    """Projects registered PluginRuntime tools with KV-prefix-stable progressive disclosure."""

    def __init__(
        self,
        plugin_runtime: PluginRuntime,
        *,
        progressive_disclosure_threshold: int = 12,
        always_visible_prefixes: tuple[str, ...] = ("sensemem_", "identity_", "doa_"),
    ) -> None:
        self._runtime = plugin_runtime
        self._threshold = max(1, progressive_disclosure_threshold)
        self._prefixes = always_visible_prefixes

    def _collect_bindings(
        self,
        *,
        active_media_types: frozenset[str] | None = None,
        phase: ToolPhase | None = None,
    ) -> tuple[ProjectedTool, ...]:
        pairs = self._runtime.list_tool_specs(
            active_media_types=active_media_types,
            phase=phase,
        )
        bindings: list[ProjectedTool] = []
        seen_names: set[str] = set()
        for manifest, spec in pairs:
            if spec.name in seen_names:
                continue
            seen_names.add(spec.name)
            bindings.append(ProjectedTool(plugin_id=manifest.plugin_id, spec=spec))
        return tuple(bindings)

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
        # Canonical deterministic order guarantees byte-identical Token-0 KV prefix across turns.
        ordered = sorted(
            bindings,
            key=lambda b: (0 if b.spec.name.startswith(self._prefixes) else 1, b.spec.name),
        )
        if len(ordered) <= self._threshold:
            return tuple(b.to_definition() for b in ordered)
        core = [b for b in ordered if b.spec.name.startswith(self._prefixes)]
        visible = core[: self._threshold]
        defs = [b.to_definition() for b in visible]
        defs.append(_meta_discover_definition())
        defs.append(_meta_invoke_definition())
        return tuple(defs)

    def discover_tools(self, query: str = "", *, limit: int = 10) -> dict[str, object]:
        """Return compact catalog entries matching `query` across all registered plugin tools."""
        q = query.strip().casefold()
        matches: list[dict[str, object]] = []
        manifests: dict[str, PluginManifest] = {
            m.plugin_id: m for m in self._runtime.list_plugins()
        }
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
            matches.append(
                {
                    "tool_name": binding.spec.name,
                    "plugin_id": binding.plugin_id,
                    "description": binding.spec.description,
                    "parameters": json_ready_value(binding.spec.input_schema),
                    "allowed_phases": sorted(binding.spec.allowed_phases),
                    "mutates_state": binding.spec.mutates_state,
                    "latency_sla_ms": binding.spec.latency_sla_ms,
                }
            )
            if len(matches) >= max(1, limit):
                break
        return {"tools": matches, "count": len(matches)}

    def execute_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, object],
        context: AgentToolContext,
    ) -> tuple[bool, dict[str, object]]:
        """Execute a direct or meta-invoked plugin tool through PluginRuntime isolation."""
        if tool_name == DISCOVER_TOOLS_NAME:
            raw_q = arguments.get("query", "")
            raw_limit = arguments.get("limit", 10)
            limit = (
                int(raw_limit)
                if isinstance(raw_limit, int) and not isinstance(raw_limit, bool)
                else 10
            )
            return True, self.discover_tools(str(raw_q), limit=limit)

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
        if context.phase not in binding.spec.allowed_phases:
            return False, {
                "status": "deferred",
                "reason": "phase_restricted",
                "tool_name": target_name,
                "phase": context.phase,
            }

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
