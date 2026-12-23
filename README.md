# RepoMind

[![CI](https://github.com/mahimaapriyadharshinis/RepoMind/actions/workflows/ci.yml/badge.svg)](https://github.com/mahimaapriyadharshinis/RepoMind/actions/workflows/ci.yml)

A plain-Python code question-answering (RAG) system over [`psf/requests`](https://github.com/psf/requests) with cited answers, line-range citation checking, and call-graph-aware retrieval evaluation. No LangChain, LangGraph, agents, or Neo4j.

## Summary of Results (`n=28` answerable held-out, `7` easy unanswerable; AI-drafted labels)
- **Label caveat:** The 50 evaluation questions in `eval/questions.json` were drafted with AI assistance from the parsed chunk list and still await full human verification.
- **Retrieval:** Plain `hybrid` (BM25 + BGE-small + RRF) reached **`0.729` Recall@8 in `39 ms`** vs `0.601` for `bm25` and `0.670` for `vector`.
- **Call expansion:** No statistically significant Recall@5 gain over a pool-size control (`+1/-0`, `p = 1.000`) — `hybrid` top 20 already contained **41/49 (83.7%)** of gold chunks.
- **Reranker:** `bge-reranker-base` showed no statistically significant recall difference (`+1/-3`, `p = 0.625` at R@8) while running **~340× slower** on CPU (`13.4 s` vs `39 ms`).
- **Safety & stability (6 `hybrid` runs archived in `results/runs/`, `temperature=0.0`):** refusal accuracy `0.829–0.857` (`7/7` easy unanswerable, `5–6/28` answerable refusals), checked citations `72–83`, flagged `0–3`. On a separate **8-question hard near-miss set** (`eval/hard_unanswerables.json`), `hybrid` refused **`8/8`** (`llm_insufficient_evidence`). Single-run `hybrid_calls` showed **no net gain** (`6/28` refusals). Only `Q26` flipped its refusal decision in Batch 2, though citation counts changed on **`16/35`** questions (`Q42`: `5, 1, 2`). Citation checking verifies line-range provenance, **not** whether the cited chunk supports the claim.
- **Full tables, sign tests, pool diagnostics, and 3 failure case studies:** see **[docs/RESULTS.md](docs/RESULTS.md)** (raw JSON in `results/`).

## How It Works

```text
Indexing (once):
  psf/requests (pinned commit)
    -> Tree-sitter AST parse into function/method/class chunks (app/parse.py)
    -> BM25 JSON + local Qdrant BGE-small index (app/index.py)
    -> conservative 1-hop static call map: calls / called_by (app/callgraph.py)

Answering (per question):
  BM25 top 20 + Vector top 20 -> Reciprocal Rank Fusion: sum(1 / (60 + rank))
    -> optional 1-hop call expansion + BGE cross-encoder reranker (app/retrieve.py)
    -> strict grounded prompt -> swappable OpenAI-compat LLM -> citation check / refusal (app/answer.py)
```

## Folder Structure

```text
repomind/
  app/
    parse.py         # Tree-sitter AST parser -> data/chunks.json
    index.py         # Code tokenizer, BM25 JSON, local Qdrant vector index
    callgraph.py     # Direct, self.method, & unique constructor edges
    retrieve.py      # 7 selectable retrieval modes + BGE reranker
    answer.py        # Grounded prompt, swappable LLM, citation check & refusal
    api.py           # FastAPI backend (/health, /ask)
  ui/
    streamlit_app.py # Streamlit web UI
  eval/
    questions.json   # 50 evaluation questions (15 tune, 35 held_out; AI-drafted)
    run_eval.py      # Recall@5/8, MRR, sign test, refusals, --exclude-classes
    diagnose.py      # Pool coverage & class-chunk ablation diagnostics
  docs/
    RESULTS.md       # Full tables, diagnostics, failure case studies, caveats
  results/           # Committed JSON artifacts backing docs/RESULTS.md
  tests/             # Offline pytest suite (+ slow real-index integration tests)
  Dockerfile
  docker-compose.yml
  .env.example
```

## Quickstart

### 1. Install dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure your LLM API key (never committed)

Copy `.env.example` to `.env` and fill in any OpenAI-compatible endpoint (Gemini free tier, Groq, OpenRouter, or local Ollama):

```powershell
Copy-Item .env.example .env
```

### 3. Clone pinned `psf/requests` and build local indexes

```powershell
git clone https://github.com/psf/requests.git data/requests
git -C data/requests checkout 76dfda3dbbe33933fa68700320ad889a3b97aa6a
.venv\Scripts\python.exe -m app.parse --repo data/requests --source-subdir src/requests --out data/chunks.json
.venv\Scripts\python.exe -m app.index --chunks data/chunks.json --out-dir data
.venv\Scripts\python.exe -m app.callgraph --chunks data/chunks.json --out data/callgraph.json
```

### 4. Run tests

```powershell
.venv\Scripts\python.exe -m pytest -v
```

### 5. Run the API & Streamlit UI

```powershell
# Terminal 1
.venv\Scripts\python.exe -m uvicorn app.api:app --reload

# Terminal 2
.venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py
```

Or with Docker Compose (requires local `.env` and `data/`):

```bash
docker compose up --build
```
- FastAPI: `http://localhost:8000/health` · Streamlit: `http://localhost:8501`

### 6. CLI example

```powershell
.venv\Scripts\python.exe -m app.answer "How does Requests decide whether to follow a redirect?" --mode hybrid
```

## License

MIT — see [LICENSE](LICENSE).
