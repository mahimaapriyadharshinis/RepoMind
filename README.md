# RepoMind

A plain-Python code question-answering (RAG) system over [`psf/requests`](https://github.com/psf/requests) with cited answers, citation verification, and call-graph-aware retrieval evaluation.

**Core experiment:** Does following 1-hop function calls retrieve more of the right code than hybrid search (BM25 + dense vectors + RRF) alone?

## How It Works

```text
Indexing (once):
  clone psf/requests (pinned commit)
    -> Tree-sitter AST parse into function/method/class chunks (app/parse.py)
    -> BM25 index + local Qdrant vector index with BGE-small (app/index.py)
    -> conservative 1-hop call map: calls / called_by (app/callgraph.py)

Answering (per question):
  BM25 top 20 + Vector top 20
    -> Reciprocal Rank Fusion: score = sum(1 / (60 + rank))
    -> top 5 seeds + up to 15 unique 1-hop call neighbors (max 20 candidates)
    -> BGE cross-encoder reranker -> top 8 chunks (app/retrieve.py)
    -> strict grounded prompt -> swappable LLM -> citation check / refusal (app/answer.py)
```

No LangChain, LangGraph, agents, or Neo4j — just plain, readable Python with unit tests.

## Folder Structure

```text
repomind/
  app/
    parse.py         # Tree-sitter AST parser -> data/chunks.json
    index.py         # Code tokenizer, BM25 JSON, local Qdrant vector index
    callgraph.py     # Direct & self.method call graph (skips ambiguous matches)
    retrieve.py      # 6 selectable retrieval modes + BGE reranker
    answer.py        # Grounded prompt, swappable OpenAI-compat LLM, citation check
    api.py           # FastAPI backend (/health, /ask)
  ui/
    streamlit_app.py # Streamlit web UI
  eval/
    questions.json   # Starter template (replace with 50 human-written questions)
    run_eval.py      # Recall@5, Recall@8, MRR, and latency comparison table
  tests/             # Offline pytest suite
  Dockerfile
  .env.example
  AGENTS.md
```

## Quickstart

### 1. Create a virtual environment and install dependencies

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

### 3. Clone `psf/requests` and build all local indexes

```powershell
git clone --depth 1 https://github.com/psf/requests.git data/requests
.venv\Scripts\python.exe -m app.parse --repo data/requests --source-subdir src/requests --out data/chunks.json
.venv\Scripts\python.exe -m app.index --chunks data/chunks.json --out-dir data
.venv\Scripts\python.exe -m app.callgraph --chunks data/chunks.json --out data/callgraph.json
```

*(First run downloads `BAAI/bge-small-en-v1.5` and, when reranking is used, `BAAI/bge-reranker-base` from Hugging Face.)*

### 4. Run the test suite

```powershell
.venv\Scripts\python.exe -m pytest -v
```

### 5. Run the API and Streamlit UI

Terminal 1 (FastAPI backend):
```powershell
.venv\Scripts\python.exe -m uvicorn app.api:app --reload
```

Terminal 2 (Streamlit UI):
```powershell
.venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py
```

### 6. Or ask from the CLI

```powershell
.venv\Scripts\python.exe -m app.answer "How does Requests decide whether to follow a redirect?" --mode hybrid_calls_rerank
```

### 7. Run FastAPI with Docker

Mount your pre-built `data/` directory and pass `.env` at runtime (neither is baked into the image):

```bash
docker build -t repomind .
docker run --rm -p 8000:8000 --env-file .env -v "$(pwd)/data:/app/data" repomind
```

## Evaluation (Fill With Your Own 50 Questions)

`eval/questions.json` intentionally ships with only **1 starter question** so no labels or numbers are fabricated.

To run the real experiment:
1. Author ~50 questions by reading `data/requests/src/requests/` (~20 `single_function`, ~20 `multi_function`, ~10 `unanswerable` with `"relevant": []`).
2. Tag 15 as `"split": "tune"` and 35 as `"split": "held_out"`.
3. Run:
   ```powershell
   .venv\Scripts\python.exe -m eval.run_eval --questions eval/questions.json --split held_out
   ```
4. Replace `TBD` below with your real held-out output:

| Mode | Recall@5 | Recall@8 | MRR | Avg ms |
|---|---:|---:|---:|---:|
| `bm25` | TBD | TBD | TBD | TBD |
| `vector` | TBD | TBD | TBD | TBD |
| `hybrid` | TBD | TBD | TBD | TBD |
| `hybrid_calls` | TBD | TBD | TBD | TBD |
| `hybrid_rerank` | TBD | TBD | TBD | TBD |
| `hybrid_calls_rerank` | TBD | TBD | TBD | TBD |

## Key Engineering Decisions & Indexed Repo Stats

Indexed target: `psf/requests` pinned at commit `76dfda3dbbe33933fa68700320ad889a3b97aa6a` (`src/requests/`, **19 files → 307 chunks**: 84 functions, 177 methods, 46 classes; **0** line-range mismatches across all 307 chunks).

- **AST chunking over character slicing (`app/parse.py`):** Preserves complete functions, decorated methods (`@property`, `@staticmethod`), docstrings, and exact 1-indexed line bounds.
- **Metadata header first (`app/index.py`):** Prepends `file`, `kind`, `name`, and `docstring` before raw code so 512-token embedding/reranker limits never drop the identity of large classes (e.g., `HTTPAdapter` is 591 lines).
- **Code-aware BM25 tokenization (`app/index.py`):** Keeps full identifiers alongside `snake_case` and `CamelCase` sub-tokens, stored as safe readable JSON (`data/bm25.json`) instead of `pickle`.
- **Conservative static call graph (`app/callgraph.py`):** Resolved **155 unique high-confidence edges** (`direct=98`, `self=71`, including same-file mixin lookup like `Session(SessionRedirectMixin)`) while explicitly skipping **350** non-self attribute calls, **382** unknown/builtin calls, and **12** ambiguous matches.
- **2-stage Bi-Encoder + Cross-Encoder funnel (`app/retrieve.py`):** Fast retrieval (`bge-small-en-v1.5` + BM25 + RRF + 1-hop call expansion → ≤20 candidates) followed by `bge-reranker-base` (→ top 8).
- **3-layer grounding defense (`app/answer.py`):** Pre-LLM weak-evidence probability gate (`0.0–1.0` sigmoid scale from `CrossEncoder`), strict `INSUFFICIENT_EVIDENCE` prompt, and regex citation span checker verifying every `[file:start-end]` falls inside a retrieved chunk.

## Interview Prep Checklist

Be ready to explain without opening the code:
1. Why chunk by function/method/class instead of character count?
2. Why does BM25 help with code search alongside embeddings?
3. How does Reciprocal Rank Fusion (`1 / (60 + rank)`) work?
4. When is the static AST call map wrong or incomplete?
5. Why use a Bi-Encoder + Cross-Encoder 2-stage funnel instead of reranking everything?
6. Which questions still fail on your 35 held-out questions, and why?
