"""Build BM25 and local Qdrant vector indexes from parsed code chunks."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
# BGE models expect this prefix on queries (not on indexed documents).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
COLLECTION_NAME = "repomind_chunks"

_IDENT_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+")


def tokenize_code(text: str) -> list[str]:
    """Tokenize code/text for BM25: keep full identifiers plus snake/Camel parts."""
    tokens: list[str] = []
    for raw in _IDENT_RE.findall(text):
        lowered = raw.lower()
        tokens.append(lowered)

        # Split snake_case and CamelCase so partial words also match (e.g. HTTPAdapter -> http, adapter).
        parts: list[str] = []
        for underscore_part in raw.split("_"):
            if underscore_part:
                parts.extend(p.lower() for p in _CAMEL_RE.findall(underscore_part))

        if len(parts) > 1:
            tokens.extend(parts)
        elif len(parts) == 1 and parts[0] != lowered:
            tokens.append(parts[0])
    return tokens


def format_chunk_text(chunk: dict[str, Any]) -> str:
    """Put file, name, and docstring first so embedding truncation keeps key signals."""
    doc = chunk.get("docstring") or ""
    lines = [
        f"file: {chunk['file_path']}",
        f"kind: {chunk['kind']}",
        f"name: {chunk['qualname']}",
    ]
    if doc:
        lines.append(f"docstring: {doc}")
    lines.append("code:")
    lines.append(chunk["code"])
    return "\n".join(lines)


def load_chunks_file(chunks_path: Path) -> dict[str, Any]:
    """Load the JSON payload produced by app.parse."""
    return json.loads(chunks_path.read_text(encoding="utf-8"))


def build_bm25_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Tokenize every chunk and return a JSON-safe BM25 index payload."""
    chunks: list[dict[str, Any]] = data["chunks"]
    tokenized_docs = [tokenize_code(format_chunk_text(chunk)) for chunk in chunks]
    return {
        "repo": data.get("repo", ""),
        "source_dir": data.get("source_dir", ""),
        "commit": data.get("commit", ""),
        "chunk_count": len(chunks),
        "tokenized_docs": tokenized_docs,
        "chunks": chunks,
    }


def write_bm25_index(data: dict[str, Any], out_path: Path) -> None:
    """Save the tokenized BM25 index as readable JSON (safer than pickle)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_bm25_payload(data)
    out_path.write_text(json.dumps(payload), encoding="utf-8")


def write_vector_index(
    data: dict[str, Any],
    qdrant_dir: Path,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> int:
    """Embed chunks with sentence-transformers and store them in local Qdrant."""
    from sentence_transformers import SentenceTransformer

    chunks: list[dict[str, Any]] = data["chunks"]
    texts = [format_chunk_text(chunk) for chunk in chunks]

    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    dim = int(embeddings.shape[1])

    qdrant_dir.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(qdrant_dir))
    try:
        if client.collection_exists(COLLECTION_NAME):
            client.delete_collection(COLLECTION_NAME)

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

        points = [
            PointStruct(id=idx, vector=vec.tolist(), payload=chunk)
            for idx, (chunk, vec) in enumerate(zip(chunks, embeddings))
        ]
        client.upsert(collection_name=COLLECTION_NAME, points=points)
    finally:
        client.close()

    # Save index metadata so retrieval can verify commit and model match.
    meta = {
        "repo": data.get("repo", ""),
        "source_dir": data.get("source_dir", ""),
        "commit": data.get("commit", ""),
        "chunk_count": len(chunks),
        "embedding_model": model_name,
        "vector_dim": dim,
        "collection": COLLECTION_NAME,
    }
    (qdrant_dir / "repomind_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dim


def main() -> None:
    parser = argparse.ArgumentParser(description="Build BM25 and Qdrant indexes.")
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    args = parser.parse_args()

    data = load_chunks_file(args.chunks)
    bm25_path = args.out_dir / "bm25.json"
    qdrant_dir = args.out_dir / "qdrant"

    write_bm25_index(data, bm25_path)
    print(f"Saved BM25 index ({data['chunk_count']} chunks) to {bm25_path}")

    dim = write_vector_index(data, qdrant_dir, model_name=args.model)
    print(
        f"Saved Qdrant vector index ({data['chunk_count']} chunks, dim={dim}, "
        f"model={args.model}) to {qdrant_dir}"
    )


if __name__ == "__main__":
    main()
