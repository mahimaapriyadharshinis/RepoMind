"""Parse Python source files into function, method, and class chunks using Tree-sitter."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

ChunkKind = Literal["function", "method", "class"]

PY_LANGUAGE = Language(tspython.language())
PARSER = Parser(PY_LANGUAGE)


@dataclass(frozen=True)
class Chunk:
    """One retrievable unit of Python code with exact 1-indexed line bounds."""

    id: str
    file_path: str
    kind: ChunkKind
    name: str
    qualname: str
    start_line: int
    end_line: int
    docstring: str
    code: str


def _is_overload(span_node: Node, source_bytes: bytes) -> bool:
    """Return True if a decorated definition is a typing @overload stub."""
    if span_node.type != "decorated_definition":
        return False
    for child in span_node.named_children:
        if child.type != "decorator":
            continue
        expr = source_bytes[child.start_byte : child.end_byte].decode("utf-8")
        name = expr.lstrip("@").strip().split("(", 1)[0].strip()
        if name == "overload" or name.endswith(".overload"):
            return True
    return False


def _extract_docstring(def_node: Node, source_bytes: bytes) -> str:
    """Return the docstring of a function/class node, or an empty string."""
    body = def_node.child_by_field_name("body")
    if body is None or not body.named_children:
        return ""

    first_stmt = body.named_children[0]
    if first_stmt.type != "expression_statement" or not first_stmt.named_children:
        return ""

    expr = first_stmt.named_children[0]
    if expr.type != "string":
        return ""

    raw = source_bytes[expr.start_byte : expr.end_byte].decode("utf-8")
    try:
        value = ast.literal_eval(raw)
        return value.strip() if isinstance(value, str) else ""
    except (SyntaxError, ValueError):
        return raw.strip()


def _make_chunk(
    span_node: Node,
    def_node: Node,
    file_path: str,
    kind: ChunkKind,
    scope: tuple[str, ...],
    source_bytes: bytes,
    source_lines: list[str],
) -> Chunk | None:
    """Build a Chunk from a Tree-sitter definition node (and optional decorators)."""
    name_node = def_node.child_by_field_name("name")
    if name_node is None:
        return None

    name = source_bytes[name_node.start_byte : name_node.end_byte].decode("utf-8")
    qualname = ".".join((*scope, name))

    # Tree-sitter rows are 0-indexed; human editors and citations are 1-indexed.
    start_line = span_node.start_point.row + 1
    end_line = span_node.end_point.row + 1

    # Slice full lines so chunk.code matches the source file line-for-line.
    code = "".join(source_lines[start_line - 1 : end_line]).rstrip("\n")
    docstring = _extract_docstring(def_node, source_bytes)

    return Chunk(
        id=f"{file_path}::{qualname}",
        file_path=file_path,
        kind=kind,
        name=name,
        qualname=qualname,
        start_line=start_line,
        end_line=end_line,
        docstring=docstring,
        code=code,
    )


def _walk_block(
    block: Node,
    file_path: str,
    scope: tuple[str, ...],
    in_class: bool,
    source_bytes: bytes,
    source_lines: list[str],
    out: list[Chunk],
) -> None:
    """Recursively collect class, method, and function definitions from a block."""
    for child in block.named_children:
        if child.type == "decorated_definition":
            if _is_overload(child, source_bytes):
                continue
            span_node = child
            def_node = child.child_by_field_name("definition")
            if def_node is None:
                continue
        else:
            span_node = child
            def_node = child

        if def_node.type == "class_definition":
            chunk = _make_chunk(
                span_node, def_node, file_path, "class", scope, source_bytes, source_lines
            )
            if chunk is None:
                continue
            out.append(chunk)
            body = def_node.child_by_field_name("body")
            if body is not None:
                _walk_block(
                    body,
                    file_path,
                    (*scope, chunk.name),
                    in_class=True,
                    source_bytes=source_bytes,
                    source_lines=source_lines,
                    out=out,
                )

        elif def_node.type == "function_definition":
            kind: ChunkKind = "method" if in_class else "function"
            chunk = _make_chunk(
                span_node, def_node, file_path, kind, scope, source_bytes, source_lines
            )
            if chunk is None:
                continue
            out.append(chunk)
            body = def_node.child_by_field_name("body")
            if body is not None:
                _walk_block(
                    body,
                    file_path,
                    (*scope, chunk.name),
                    in_class=False,
                    source_bytes=source_bytes,
                    source_lines=source_lines,
                    out=out,
                )


def parse_source(source: str, file_path: str) -> list[Chunk]:
    """Parse a single Python source string into ordered Chunk objects."""
    source_bytes = source.encode("utf-8")
    source_lines = source.splitlines(keepends=True)
    tree = PARSER.parse(source_bytes)

    chunks: list[Chunk] = []
    _walk_block(
        tree.root_node,
        file_path=file_path,
        scope=(),
        in_class=False,
        source_bytes=source_bytes,
        source_lines=source_lines,
        out=chunks,
    )
    return chunks


def get_git_commit(repo_path: Path) -> str:
    """Return the current HEAD commit hash for reproducibility."""
    result = subprocess.run(
        ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def parse_repo(repo_path: Path, source_subdir: str = "src/requests") -> dict[str, object]:
    """Parse all .py files under repo_path/source_subdir and return JSON-ready metadata."""
    source_dir = repo_path / source_subdir if source_subdir else repo_path
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    all_chunks: list[Chunk] = []
    py_files = sorted(source_dir.rglob("*.py"))
    for py_file in py_files:
        rel_path = py_file.relative_to(source_dir).as_posix()
        source = py_file.read_text(encoding="utf-8")
        all_chunks.extend(parse_source(source, file_path=rel_path))

    return {
        "repo": repo_path.as_posix(),
        "source_dir": source_subdir,
        "commit": get_git_commit(repo_path),
        "file_count": len(py_files),
        "chunk_count": len(all_chunks),
        "chunks": [asdict(chunk) for chunk in all_chunks],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse a Python repo into AST chunks.")
    parser.add_argument("--repo", type=Path, default=Path("data/requests"))
    parser.add_argument("--source-subdir", type=str, default="src/requests")
    parser.add_argument("--out", type=Path, default=Path("data/chunks.json"))
    args = parser.parse_args()

    payload = parse_repo(args.repo, source_subdir=args.source_subdir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"Parsed {payload['file_count']} files -> {payload['chunk_count']} chunks "
        f"(commit {str(payload['commit'])[:12]}) saved to {args.out}"
    )


if __name__ == "__main__":
    main()
