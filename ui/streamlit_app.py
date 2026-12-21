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
    "hybrid_rerank",
    "hybrid_calls",
    "hybrid",
    "vector",
    "bm25",
]

st.set_page_config(page_title="RepoMind", page_icon="🔎", layout="wide")
st.title("RepoMind")
st.caption("Code Q&A over `psf/requests` with call-graph-aware retrieval and verified citations.")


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
        st.success(f"API connected · {health['chunk_count']} chunks")
        modes = health.get("modes", DEFAULT_MODES)
    else:
        st.error(f"API offline at `{API_URL}`")
        st.caption("Start it with: `uvicorn app.api:app --reload`")
        modes = DEFAULT_MODES

    default_idx = modes.index("hybrid_calls_rerank") if "hybrid_calls_rerank" in modes else 0
    mode = st.selectbox("Retrieval mode", options=modes, index=default_idx)
    top_k = st.slider("Chunks to send to LLM (top_k)", min_value=1, max_value=12, value=8)

    use_custom_gate = st.checkbox("Override min reranker score", value=False)
    min_score: float | None = None
    if use_custom_gate:
        min_score = st.slider(
            "Min reranker score (0–1 probability)",
            min_value=0.0,
            max_value=1.0,
            value=0.005,
            step=0.005,
            format="%.3f",
        )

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

    c_valid, c_invalid = st.columns(2)
    with c_valid:
        st.markdown("**Verified citations**")
        if data["valid_citations"]:
            for cite in data["valid_citations"]:
                st.success(f"`{cite}`")
        else:
            st.caption("None")
    with c_invalid:
        st.markdown("**Invalid / unverified citations**")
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
        st.dataframe(rows, use_container_width=True)
    else:
        st.info("No saved results yet. Run `python -m eval.run_eval` to generate `data/eval_results.json`.")
