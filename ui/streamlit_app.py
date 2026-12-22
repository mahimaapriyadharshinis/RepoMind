"""Streamlit UI for RepoMind — talks to the FastAPI backend."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

API_URL = os.getenv("REPOMIND_API_URL", "http://127.0.0.1:8000").rstrip("/")
DEFAULT_MODES = [
    "hybrid_calls_rerank",
    "hybrid_rerank_35",
    "hybrid_rerank",
    "hybrid_calls",
    "hybrid",
    "vector",
    "bm25",
]

st.set_page_config(page_title="RepoMind", page_icon="🔎", layout="wide")
st.title("RepoMind")
st.caption("Code Q&A over `psf/requests` with call-graph-aware retrieval and checked citations.")


def fetch_health() -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{API_URL}/health", timeout=3.0)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError:
        return None


with st.sidebar:
    st.header("Retrieval Settings")
    health = fetch_health()
    if health:
        if health.get("status") == "ok":
            st.success(f"API connected · {health['chunk_count']} chunks")
        else:
            st.warning(
                f"API degraded · vector={health.get('vector_index_ready')}, "
                f"callgraph={health.get('callgraph_ready')}"
            )
        modes = health.get("modes", DEFAULT_MODES)
    else:
        st.error(f"API offline at `{API_URL}`")
        st.caption("Start it with: `uvicorn app.api:app --reload`")
        modes = DEFAULT_MODES

    default_idx = modes.index("hybrid_calls_rerank") if "hybrid_calls_rerank" in modes else 0
    mode = st.selectbox("Retrieval mode", options=modes, index=default_idx)
    top_k = st.slider("Chunks to send to LLM (top_k)", min_value=1, max_value=12, value=8)

    use_custom_gate = False
    min_score: float | None = None
    if "rerank" in mode:
        use_custom_gate = st.checkbox("Override min reranker score", value=False)
        if use_custom_gate:
            min_score = st.slider(
                "Min reranker score (0–1 probability)",
                min_value=0.0,
                max_value=1.0,
                value=0.005,
                step=0.005,
                format="%.3f",
            )
    else:
        st.caption("Reranker score gate applies only to reranked modes.")

question = st.text_input(
    "Ask a question about Requests:",
    placeholder="How does Requests decide whether to follow a redirect?",
)

if st.button("Ask RepoMind", type="primary", disabled=not question.strip()):
    payload: dict[str, Any] = {
        "question": question.strip(),
        "mode": mode,
        "top_k": top_k,
        "min_score": min_score,
    }
    with st.spinner(f"Searching ({mode}) and generating cited answer..."):
        try:
            response = httpx.post(f"{API_URL}/ask", json=payload, timeout=120.0)
        except httpx.HTTPError as exc:
            st.error(f"Could not reach FastAPI backend at `{API_URL}`: {exc}")
            st.stop()

    if response.status_code != 200:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        st.error(f"Error {response.status_code}: {detail}")
        st.stop()

    data = response.json()

    st.subheader("Answer")
    if data["refused"]:
        st.warning(f"**Refused ({data['refusal_reason']}):** {data['answer']}")
    else:
        st.markdown(data["answer"])
        if data["refusal_reason"]:
            st.warning(f"Citation check notice: `{data['refusal_reason']}`")

    col1, col2, col3 = st.columns(3)
    col1.metric("Mode", data["mode"])
    col2.metric("Latency", f"{data['latency_ms']:.0f} ms")
    col3.metric("Model", data["model"] or "skipped (gated)")

    def _find_matching_chunk(cite: str, chunks: list[dict[str, Any]]) -> dict[str, Any] | None:
        file_part, line_part = cite.rsplit(":", 1)
        start_str, end_str = line_part.split("-", 1)
        start_i, end_i = int(start_str), int(end_str)
        for ch in chunks:
            if (
                ch["file_path"] == file_part
                and int(ch["start_line"]) <= start_i
                and end_i <= int(ch["end_line"])
            ):
                return ch
        return None

    c_valid, c_invalid = st.columns(2)
    with c_valid:
        st.markdown("**Checked citations (in retrieved chunks)**")
        st.caption("Confirms the file and lines were retrieved, not semantic entailment.")
        if data["valid_citations"]:
            for cite in data["valid_citations"]:
                matched = _find_matching_chunk(cite, data["chunks"])
                with st.expander(f"✅ `{cite}` — open matching code"):
                    if matched is not None:
                        st.caption(
                            f"{matched['qualname']} ({matched['file_path']}:"
                            f"{matched['start_line']}-{matched['end_line']})"
                        )
                        st.code(matched["code"], language="python")
                    else:
                        st.info("Matching chunk not in response.")
        else:
            st.caption("None")
    with c_invalid:
        st.markdown("**Flagged citations (outside retrieved chunks)**")
        if data["invalid_citations"]:
            for cite in data["invalid_citations"]:
                st.error(f"`{cite}`")
        else:
            st.caption("None")

    st.subheader(f"Retrieved Chunks ({len(data['chunks'])})")
    for chunk in data["chunks"]:
        source_tag = f" · {chunk['source']}" if chunk["source"] else ""
        label = (
            f"#{chunk['rank']} — {chunk['file_path']}:{chunk['start_line']}-{chunk['end_line']} "
            f"({chunk['qualname']}{source_tag}) · score={chunk['score']:.4f}"
        )
        with st.expander(label):
            st.code(chunk["code"], language="python")

eval_path = Path("data/eval_results.json")
with st.expander("Saved evaluation table (data/eval_results.json)"):
    if eval_path.is_file():
        rows = json.loads(eval_path.read_text(encoding="utf-8"))
        st.dataframe(rows, width="stretch")
    else:
        st.info("No saved results yet. Run `python -m eval.run_eval` to generate `data/eval_results.json`.")
