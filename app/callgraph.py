"""Build a conservative 1-hop Python call graph using Tree-sitter (no Neo4j)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from tree_sitter import Node

from app.parse import PARSER


def _node_text(node: Node, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8")


def _extract_same_file_bases(class_node: Node, source_bytes: bytes) -> list[str]:
    """Return simple base-class names (e.g. SessionRedirectMixin) from a class header."""
    supers = class_node.child_by_field_name("superclasses")
    if supers is None:
        return []
    bases: list[str] = []
    for child in supers.named_children:
        if child.type == "identifier":
            bases.append(_node_text(child, source_bytes))
    return bases


def _collect_calls_in_body(body: Node) -> list[Node]:
    """Collect call nodes inside a body without entering nested defs/classes."""
    calls: list[Node] = []
    stack = list(reversed(body.named_children))
    while stack:
        node = stack.pop()
        if node.type in ("function_definition", "class_definition", "decorated_definition"):
            continue
        if node.type == "call":
            calls.append(node)
        stack.extend(reversed(node.named_children))
    return calls


def _collect_definitions_and_calls(
    root: Node,
    file_path: str,
    source_bytes: bytes,
) -> tuple[dict[str, list[str]], list[tuple[str, str | None, list[Node]]]]:
    """Walk one module and collect class bases + (caller_id, class_name, call_nodes)."""
    class_bases: dict[str, list[str]] = {}
    items: list[tuple[str, str | None, list[Node]]] = []

    def walk(block: Node, scope: tuple[str, ...], current_class: str | None) -> None:
        for child in block.named_children:
            def_node = (
                child.child_by_field_name("definition")
                if child.type == "decorated_definition"
                else child
            )
            if def_node is None:
                continue

            if def_node.type == "class_definition":
                name_node = def_node.child_by_field_name("name")
                body = def_node.child_by_field_name("body")
                if name_node is None or body is None:
                    continue
                cls_name = _node_text(name_node, source_bytes)
                class_bases[cls_name] = _extract_same_file_bases(def_node, source_bytes)
                walk(body, (*scope, cls_name), current_class=cls_name)

            elif def_node.type == "function_definition":
                name_node = def_node.child_by_field_name("name")
                body = def_node.child_by_field_name("body")
                if name_node is None or body is None:
                    continue
                fn_name = _node_text(name_node, source_bytes)
                qualname = ".".join((*scope, fn_name))
                caller_id = f"{file_path}::{qualname}"
                items.append((caller_id, current_class, _collect_calls_in_body(body)))
                # Recurse so nested helper functions record their own calls cleanly.
                walk(body, (*scope, fn_name), current_class=None)

    walk(root, scope=(), current_class=None)
    return class_bases, items


def build_callgraph_from_sources(
    sources: dict[str, str],
    chunks: list[dict[str, Any]],
    commit: str = "",
) -> dict[str, Any]:
    """Build a bidirectional call graph from file_path -> source mappings and chunks."""
    # Only functions and methods participate as call targets (skip huge class chunks).
    callable_ids: set[str] = set()
    file_funcs: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    repo_top_funcs: dict[str, list[str]] = defaultdict(list)
    file_classes: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    repo_classes: dict[str, list[str]] = defaultdict(list)
    class_methods: dict[str, dict[str, dict[str, str]]] = defaultdict(
        lambda: defaultdict(dict)
    )

    for chunk in chunks:
        kind = chunk.get("kind")
        cid: str = chunk["id"]
        fp: str = chunk["file_path"]
        name: str = chunk["name"]
        qualname: str = chunk["qualname"]

        if kind == "class":
            # Track non-exception classes for conservative constructor-call linking.
            # Skipping exceptions.py prevents noisy edges like HTTPAdapter.send -> ConnectTimeout.
            if fp.endswith("exceptions.py"):
                continue
            file_classes[fp][name].append(cid)
            repo_classes[name].append(cid)
            continue
        if kind not in ("function", "method"):
            continue
        callable_ids.add(cid)

        # Track top-level functions and methods for unique direct-call matching.
        if kind == "function" and "." not in qualname:
            file_funcs[fp][name].append(cid)
            repo_top_funcs[name].append(cid)
        elif kind == "method" and "." in qualname:
            cls_name, method_name = qualname.rsplit(".", 1)
            class_methods[fp][cls_name][method_name] = cid

    calls_map: dict[str, set[str]] = defaultdict(set)
    called_by_map: dict[str, set[str]] = defaultdict(set)
    stats = {
        "resolved_direct": 0,
        "resolved_self": 0,
        "resolved_ctor": 0,
        "skipped_ambiguous": 0,
        "skipped_unknown": 0,
        "skipped_other_attr": 0,
        "skipped_exception_ctor": 0,
    }

    exception_class_names = {
        chunk["name"]
        for chunk in chunks
        if chunk.get("kind") == "class" and chunk["file_path"].endswith("exceptions.py")
    }

    def resolve_ctor_target(cls_chunk_id: str) -> str:
        """Prefer Class.__init__ when defined in the same file, else return the class ID."""
        fp_part, cls_part = cls_chunk_id.split("::", 1)
        init_id = class_methods[fp_part].get(cls_part, {}).get("__init__")
        return init_id if init_id is not None else cls_chunk_id

    def resolve_self_method(fp: str, start_cls: str, method_name: str, bases: dict[str, list[str]]) -> str | None:
        """Look up self.method on the current class and same-file base classes."""
        queue: deque[str] = deque([start_cls])
        visited: set[str] = set()
        while queue:
            cls = queue.popleft()
            if cls in visited:
                continue
            visited.add(cls)
            found = class_methods[fp].get(cls, {}).get(method_name)
            if found is not None:
                return found
            for base in bases.get(cls, []):
                if base in class_methods[fp] or base in bases:
                    queue.append(base)
        return None

    for fp, source in sorted(sources.items()):
        source_bytes = source.encode("utf-8")
        tree = PARSER.parse(source_bytes)
        class_bases, items = _collect_definitions_and_calls(tree.root_node, fp, source_bytes)

        for caller_id, current_class, call_nodes in items:
            if caller_id not in callable_ids:
                continue

            for call_node in call_nodes:
                fn_node = call_node.child_by_field_name("function")
                if fn_node is None:
                    continue

                target_id: str | None = None

                if fn_node.type == "identifier":
                    name = _node_text(fn_node, source_bytes)
                    local_matches = file_funcs[fp].get(name, [])
                    if len(local_matches) == 1:
                        target_id = local_matches[0]
                        stats["resolved_direct"] += 1
                    elif len(local_matches) > 1:
                        stats["skipped_ambiguous"] += 1
                    else:
                        global_matches = repo_top_funcs.get(name, [])
                        if len(global_matches) == 1:
                            target_id = global_matches[0]
                            stats["resolved_direct"] += 1
                        elif len(global_matches) > 1:
                            stats["skipped_ambiguous"] += 1
                        else:
                            local_ctors = file_classes[fp].get(name, [])
                            global_ctors = repo_classes.get(name, [])
                            if len(local_ctors) == 1:
                                target_id = resolve_ctor_target(local_ctors[0])
                                stats["resolved_ctor"] += 1
                            elif len(local_ctors) > 1:
                                stats["skipped_ambiguous"] += 1
                            elif len(global_ctors) == 1:
                                target_id = resolve_ctor_target(global_ctors[0])
                                stats["resolved_ctor"] += 1
                            elif len(global_ctors) > 1:
                                stats["skipped_ambiguous"] += 1
                            elif name in exception_class_names:
                                stats["skipped_exception_ctor"] += 1
                            else:
                                stats["skipped_unknown"] += 1

                elif fn_node.type == "attribute":
                    obj_node = fn_node.child_by_field_name("object")
                    attr_node = fn_node.child_by_field_name("attribute")
                    if obj_node is None or attr_node is None:
                        continue
                    obj_name = _node_text(obj_node, source_bytes)
                    attr_name = _node_text(attr_node, source_bytes)
                    if obj_name == "self" and current_class is not None:
                        found = resolve_self_method(fp, current_class, attr_name, class_bases)
                        if found is not None:
                            target_id = found
                            stats["resolved_self"] += 1
                        else:
                            stats["skipped_unknown"] += 1
                    else:
                        # Skip obj.method() when obj's runtime type isn't guaranteed.
                        stats["skipped_other_attr"] += 1
                else:
                    stats["skipped_other_attr"] += 1

                if target_id is not None and target_id != caller_id:
                    calls_map[caller_id].add(target_id)
                    called_by_map[target_id].add(caller_id)

    calls_sorted = {k: sorted(v) for k, v in sorted(calls_map.items())}
    called_by_sorted = {k: sorted(v) for k, v in sorted(called_by_map.items())}
    edge_count = sum(len(v) for v in calls_sorted.values())

    return {
        "commit": commit,
        "stats": {
            "caller_count": len(calls_sorted),
            "callee_count": len(called_by_sorted),
            "edge_count": edge_count,
            **stats,
        },
        "calls": calls_sorted,
        "called_by": called_by_sorted,
    }


def build_callgraph_from_chunks_file(chunks_path: Path) -> dict[str, Any]:
    """Load data/chunks.json, read the corresponding source files, and build the graph."""
    data = json.loads(chunks_path.read_text(encoding="utf-8"))
    source_root = Path(data["repo"]) / data["source_dir"]
    rel_files = sorted({chunk["file_path"] for chunk in data["chunks"]})
    sources = {
        rel: (source_root / rel).read_text(encoding="utf-8")
        for rel in rel_files
    }
    return build_callgraph_from_sources(
        sources=sources,
        chunks=data["chunks"],
        commit=data.get("commit", ""),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RepoMind call graph JSON.")
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks.json"))
    parser.add_argument("--out", type=Path, default=Path("data/callgraph.json"))
    args = parser.parse_args()

    graph = build_callgraph_from_chunks_file(args.chunks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(graph, indent=2), encoding="utf-8")

    s = graph["stats"]
    print(
        f"Built call graph -> {s['edge_count']} unique edges "
        f"(direct={s['resolved_direct']}, self={s['resolved_self']}, ctor={s['resolved_ctor']}, "
        f"skipped_exception_ctor={s['skipped_exception_ctor']}, "
        f"skipped_ambiguous={s['skipped_ambiguous']}, "
        f"skipped_other_attr={s['skipped_other_attr']}, "
        f"skipped_unknown={s['skipped_unknown']}) saved to {args.out}"
    )


if __name__ == "__main__":
    main()
