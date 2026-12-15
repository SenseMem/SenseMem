"""Enforceable architecture invariants for the SenseMem package DAG."""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src" / "sensemem"
SUBPACKAGES = frozenset({"api", "benchmarks", "infrastructure", "kernel", "models", "prompts"})
PURE_LEAVES = frozenset(
    {
        "sensemem.events",
        "sensemem.plugin_abi",
        "sensemem._grounded_literals",
        "sensemem.evidence_ops",
        "sensemem.spatial",
        "sensemem.perception",
        "sensemem.records",
        "sensemem.types",
        "sensemem.exceptions",
        "sensemem._intervals",
        "sensemem._media_metadata",
        "sensemem._validation",
    }
)
FORBIDDEN_BY_PACKAGE: dict[str, frozenset[str]] = {
    "prompts": frozenset({"api", "benchmarks", "infrastructure", "kernel", "models"}),
    "infrastructure": frozenset({"api", "benchmarks", "kernel", "models", "prompts"}),
    "models": frozenset({"api", "benchmarks", "infrastructure", "kernel"}),
    "kernel": frozenset({"api", "benchmarks"}),
    "api": frozenset({"benchmarks", "infrastructure", "kernel"}),
}
KERNEL_ALLOWED_MODELS = frozenset({"sensemem.models.base", "sensemem.models.reranking"})
BENCHMARK_FORBIDDEN_ROOT = frozenset({"sensemem._validation"})
OPENAI_FACADES = frozenset(
    {
        "sensemem.models.openai_agent",
        "sensemem.models.openai_completion",
        "sensemem.models.openai_embedding",
        "sensemem.models.openai_speech",
    }
)


@dataclass(frozen=True, slots=True)
class _Edge:
    source: str
    target: str
    line: int
    type_checking: bool


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SOURCE.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _package_of(module: str) -> str:
    parts = module.split(".")
    return parts[1] if len(parts) > 1 and parts[1] in SUBPACKAGES else "root"


def _resolve_relative(current: str, *, is_init: bool, level: int, module: str | None) -> str:
    base = current.split(".")
    if not is_init:
        base.pop()
    if level > 1:
        base = base[: -(level - 1)]
    return ".".join([*base, module] if module else base)


def _dynamic_target(node: ast.Call) -> str | None:
    callee = node.func
    name = (
        callee.attr
        if isinstance(callee, ast.Attribute)
        else (callee.id if isinstance(callee, ast.Name) else None)
    )
    if (
        name in {"import_module", "find_spec"}
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        return node.args[0].value
    return None


def _file_targets(
    node: ast.AST,
    source: str,
    *,
    is_init: bool,
    known: frozenset[str],
    in_tc: bool,
) -> list[tuple[str, int, bool]]:
    if isinstance(node, ast.If):
        branch_tc = in_tc or "TYPE_CHECKING" in ast.unparse(node.test)
        found: list[tuple[str, int, bool]] = []
        for stmt in node.body:
            found.extend(_file_targets(stmt, source, is_init=is_init, known=known, in_tc=branch_tc))
        for stmt in node.orelse:
            found.extend(_file_targets(stmt, source, is_init=is_init, known=known, in_tc=in_tc))
        return found

    found = []
    if isinstance(node, ast.Import):
        found.extend((alias.name, node.lineno, in_tc) for alias in node.names)
    elif isinstance(node, ast.ImportFrom):
        base = (
            _resolve_relative(source, is_init=is_init, level=node.level, module=node.module)
            if node.level
            else (node.module or "")
        )
        if base:
            found.append((base, node.lineno, in_tc))
            found.extend(
                (f"{base}.{alias.name}", node.lineno, in_tc)
                for alias in node.names
                if f"{base}.{alias.name}" in known
            )
    elif isinstance(node, ast.Call) and (target := _dynamic_target(node)) is not None:
        found.append((target, node.lineno, in_tc))

    for child in ast.iter_child_nodes(node):
        found.extend(_file_targets(child, source, is_init=is_init, known=known, in_tc=in_tc))
    return found


def _collect_edges() -> tuple[frozenset[str], tuple[_Edge, ...]]:
    modules = {_module_name(path): path for path in sorted(SOURCE.rglob("*.py"))}
    known = frozenset(modules)
    edges: list[_Edge] = []
    for source, path in modules.items():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        raw = _file_targets(
            tree, source, is_init=path.name == "__init__.py", known=known, in_tc=False
        )
        for target, line, type_checking in raw:
            if target not in {"sensemem", "benchmarks"} and not target.startswith(
                ("sensemem.", "benchmarks.")
            ):
                continue
            parent = target.rsplit(".", 1)[0] if "." in target else target
            resolved = target if target in known else (parent if parent in known else target)
            if resolved != source:
                edges.append(_Edge(source, resolved, line, type_checking))
    return known, tuple(edges)


def _pop_component(stack: list[str], on_stack: set[str], root: str) -> list[str]:
    component: list[str] = []
    while True:
        member = stack.pop()
        on_stack.remove(member)
        component.append(member)
        if member == root:
            return component


def _find_cycles(nodes: frozenset[str], adjacency: dict[str, set[str]]) -> list[list[str]]:
    counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal counter
        indices[node] = lowlink[node] = counter
        counter += 1
        stack.append(node)
        on_stack.add(node)
        for neighbor in sorted(adjacency.get(node, set()) & nodes):
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])
        if lowlink[node] == indices[node]:
            component = _pop_component(stack, on_stack, node)
            if len(component) > 1:
                cycles.append(sorted(component))

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)
    return cycles


def _is_layer_violation(edge: _Edge) -> bool:
    src_pkg = _package_of(edge.source)
    dst_pkg = (
        "benchmarks"
        if edge.target == "benchmarks" or edge.target.startswith("benchmarks.")
        else _package_of(edge.target)
    )
    return (
        (
            edge.source in PURE_LEAVES
            and (dst_pkg in SUBPACKAGES or edge.target in {"sensemem.memory", "sensemem.cli"})
        )
        or (src_pkg != "benchmarks" and dst_pkg == "benchmarks")
        or (dst_pkg in FORBIDDEN_BY_PACKAGE.get(src_pkg, ()))
        or (
            src_pkg in {"prompts", "infrastructure", "models", "kernel"}
            and edge.target == "sensemem.memory"
        )
        or (
            edge.source in {"sensemem.prompts.generation", "sensemem.prompts.recall"}
            and not edge.type_checking
            and dst_pkg == "root"
        )
        or (
            src_pkg == "kernel" and dst_pkg == "models" and edge.target not in KERNEL_ALLOWED_MODELS
        )
        or (src_pkg == "api" and dst_pkg == "models" and edge.target != "sensemem.models.base")
        or (
            src_pkg == "benchmarks"
            and (
                dst_pkg in {"api", "kernel"}
                or (
                    dst_pkg == "infrastructure"
                    and edge.source != "sensemem.benchmarks.local_index_benchmark"
                )
                or edge.target in BENCHMARK_FORBIDDEN_ROOT
            )
        )
    )


def _format(edges: list[_Edge]) -> list[str]:
    return [f"{edge.source}:{edge.line} -> {edge.target}" for edge in edges]


def test_directed_layer_boundaries_hold() -> None:
    _, edges = _collect_edges()
    assert _format([edge for edge in edges if _is_layer_violation(edge)]) == []


def test_no_module_or_package_import_cycles() -> None:
    known, edges = _collect_edges()
    runtime_modules: dict[str, set[str]] = defaultdict(set)
    all_modules: dict[str, set[str]] = defaultdict(set)
    runtime_packages: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        all_modules[edge.source].add(edge.target)
        if not edge.type_checking:
            runtime_modules[edge.source].add(edge.target)
            src_pkg, dst_pkg = _package_of(edge.source), _package_of(edge.target)
            if src_pkg in SUBPACKAGES and dst_pkg in SUBPACKAGES and src_pkg != dst_pkg:
                runtime_packages[src_pkg].add(dst_pkg)
    assert _find_cycles(known, runtime_modules) == []
    assert _find_cycles(known, all_modules) == []
    assert _find_cycles(SUBPACKAGES, runtime_packages) == []


def test_openai_components_do_not_import_composing_sdk_facades() -> None:
    _, edges = _collect_edges()
    violations = [
        edge
        for edge in edges
        if edge.source.startswith("sensemem.models._openai_") and edge.target in OPENAI_FACADES
    ]
    assert _format(violations) == []


def _top_level_imported_roots(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: list[str] = []
    stack: list[ast.stmt] = list(tree.body)
    while stack:
        stmt = stack.pop()
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(stmt, ast.If):
            if "TYPE_CHECKING" not in ast.unparse(stmt.test):
                stack.extend(stmt.body)
            stack.extend(stmt.orelse)
        elif isinstance(stmt, ast.Try):
            stack.extend(stmt.body)
            stack.extend(stmt.orelse)
            stack.extend(stmt.finalbody)
            for handler in stmt.handlers:
                stack.extend(handler.body)
        elif isinstance(stmt, ast.Import):
            roots.extend(alias.name.split(".", 1)[0] for alias in stmt.names)
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            roots.append(stmt.module.split(".", 1)[0])
    return roots


def _all_imported_targets(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    targets: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            targets.append(node.module)
    return targets


def test_microkernel_modules_have_no_model_sdks_or_api_imports() -> None:
    forbidden_prefixes = (
        "sensemem.api",
        "sensemem.benchmarks",
        "sensemem.models.openai_agent",
        "sensemem.models.openai_completion",
        "sensemem.models.openai_embedding",
        "sensemem.models.openai_speech",
        "sensemem.models.sentence_transformers",
        "sensemem.models.qwen3_vl_reranking",
        "sensemem.models.vllm_reranking",
        "sensemem.models.funasr",
        "sensemem.models.opencv_face",
        "openai",
        "torch",
        "torchaudio",
        "torchvision",
        "transformers",
        "sentence_transformers",
        "vllm",
        "funasr",
        "librosa",
        "soundfile",
    )
    for rel in (
        "kernel/evidence_axis.py",
        "kernel/claim_graph.py",
        "kernel/plugin_runtime.py",
        "kernel/salience_scheduler.py",
        "kernel/unified_recall.py",
        "kernel/memory_bridge.py",
    ):
        targets = _all_imported_targets(SOURCE / rel)
        bad = [
            target
            for target in targets
            if any(
                target == prefix or target.startswith(f"{prefix}.") for prefix in forbidden_prefixes
            )
        ]
        assert bad == [], f"{rel} imported forbidden modules: {bad}"


def test_media_codec_keeps_av_and_pil_lazy() -> None:
    roots = _top_level_imported_roots(SOURCE / "infrastructure/local/media_codec.py")
    assert "av" not in roots
    assert "PIL" not in roots
