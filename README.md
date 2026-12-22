# RepoMind

[![CI](https://github.com/mahimaapriyadharshinis/RepoMind/actions/workflows/ci.yml/badge.svg)](https://github.com/mahimaapriyadharshinis/RepoMind/actions/workflows/ci.yml)

A plain-Python code question-answering (RAG) system over [`psf/requests`](https://github.com/psf/requests) with cited answers, citation line-range checking, and call-graph-aware retrieval evaluation.

**Core experiment:** Does following 1-hop function calls retrieve more of the right code than hybrid search (BM25 + dense vectors + RRF) alone?

**Key findings (35 held-out `psf/requests` questions — 28 answerable, 7 unanswerable):**
- **Call expansion had no statistically significant Recall@5 gain** over a pool-size control (`+1/-0`, `p = 1.0000`) — pool diagnostic shows `hybrid` top 20 already contained **41/49 (83.7%)** of gold chunks, leaving only **2/49 (4.1%)** newly added by `call_expand`.
- **Plain `hybrid` (`0.729` R@8, `39 ms`) beat `bge-reranker-base` (`0.673` R@8, `13.4 s`)** while running **~340× faster** on CPU.
- **Whole-class chunks occupied 16–21% of top-8 slots**; filtering them out lifted `hybrid` R@5 from **`0.601 → 0.676` (+7.5 pts)** and `vector` R@8 from **`0.670 → 0.732` (+6.2 pts)** at zero latency cost.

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
    -> hybrid_calls: fuse up to 15 query-ranked 1-hop neighbors of top 5 seeds via RRF
    -> hybrid_calls_rerank: keep all 20 hybrid hits + up to 15 query-ranked 1-hop neighbors
       -> BGE cross-encoder reranker -> top 8 chunks (app/retrieve.py)
    -> strict grounded prompt -> swappable LLM -> citation span check / refusal (app/answer.py)
```

No LangChain, LangGraph, agents, or Neo4j — just plain, readable Python with unit tests.

## Folder Structure

```text
repomind/
  app/
    parse.py         # Tree-sitter AST parser -> data/chunks.json
    index.py         # Code tokenizer, BM25 JSON, local Qdrant vector index
    callgraph.py     # Direct & self.method call graph (skips ambiguous matches)
    retrieve.py      # 7 selectable retrieval modes + BGE reranker
    answer.py        # Grounded prompt, swappable OpenAI-compat LLM, citation check
    api.py           # FastAPI backend (/health, /ask)
  ui/
    streamlit_app.py # Streamlit web UI
  eval/
    questions.json   # 50 evaluation questions (15 tune, 35 held_out)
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
git clone https://github.com/psf/requests.git data/requests
git -C data/requests checkout 76dfda3dbbe33933fa68700320ad889a3b97aa6a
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

### 7. Run Both API and UI with Docker Compose

Make sure `.env` and your pre-built `data/` directory exist locally, then start both services with one command:

```bash
docker compose up --build
```
- FastAPI backend: `http://localhost:8000/health`
- Streamlit UI: `http://localhost:8501`

## Held-Out Results (35 Questions: 14 Single, 14 Multi, 7 Unanswerable)

*Benchmark note: `eval/questions.json` contains 50 questions (15 `tune`, 35 `held_out`) drafted with AI assistance from the parsed chunk list. Pinned target: `psf/requests` @ `76dfda3dbbe33933fa68700320ad889a3b97aa6a` (`287` unique chunks, `186` static call edges).*

| Mode | Recall@5 | Recall@8 | MRR | Avg ms (CPU) |
|---|---:|---:|---:|---:|
| `bm25` | 0.536 | 0.601 | 0.327 | 2.5 |
| `vector` | 0.574 | 0.670 | **0.584** | 33.8 |
| `hybrid` | 0.601 | **0.729** | 0.514 | 39.3 |
| `hybrid_calls` | **0.637** | 0.682 | 0.509 | 37.6 |
| `hybrid_rerank` | 0.565 | 0.673 | 0.540 | 13350.4 |
| `hybrid_rerank_35` *(pool-size control)* | 0.536 | 0.613 | 0.525 | 29080.5 |
| `hybrid_calls_rerank` | 0.554 | 0.708 | 0.543 | 29595.5 |

**Per-question-type Recall@5 (14 single / 14 multi):**
- `bm25`: `0.714` single / `0.357` multi
- `vector`: `0.643` single / `0.506` multi
- `hybrid`: `0.714` single / `0.488` multi
- `hybrid_calls`: `0.786` single / `0.488` multi *(caveat: double-counts BM25)*
- `hybrid_rerank`: `0.643` single / `0.488` multi
- `hybrid_rerank_35`: `0.643` single / `0.429` multi
- `hybrid_calls_rerank`: `0.643` single / `0.464` multi

**Pool-size-controlled sign test (`hybrid_calls_rerank` vs `hybrid_rerank_35` at Recall@5):**
- Better on **1** (`Q41`), worse on **0**, same on **27**, exact two-sided sign-test **`p = 1.0000`** (not statistically significant).
- At **Recall@8**, `hybrid_calls_rerank` (`0.708`) recovered **+9.5 pts** over `hybrid_rerank_35` (`0.613`), though plain `hybrid` (`0.729`) still led overall.

**Key honest takeaways (with 28 answerable questions, each question moves overall recall by ~3.6 pts; ~7.1 pts per type):**
1. **Keyword vs meaning by question type (`n=14` each — suggestive, not conclusive):** BM25 edged Vector on `single_function` R@5 (`0.714` vs `0.643`, ~1 question), while Vector led on `multi_function` R@5 (`0.506` vs `0.357`).
2. **A general English reranker hurt recall on Python code:** `BAAI/bge-reranker-base` dropped `hybrid` from `0.601 → 0.565` R@5 and `0.729 → 0.673` R@8 while running **~340× slower** on CPU (`13.4s` vs `39 ms`). Expanding its pool to 35 pure hybrid chunks (`hybrid_rerank_35`) degraded it further (`0.536` R@5 / `0.613` R@8). *Untested hypothesis:* MS MARCO web-passage training and 512-token truncation mismatch Python code.
3. **Why call expansion showed a null result (pool diagnostic across 49 gold chunks):**
   - Already in `hybrid` top 8: **31/49 (63.3%)**
   - Already in `hybrid` top 20: **41/49 (83.7%)**
   - Already in `hybrid` top 35 (control): **43/49 (87.8%)**
   - **Newly added by `call_expand`** (outside `hybrid` top 20): **2/49 (4.1%)** — `Q21` (`HTTPAdapter.proxy_manager_for`) and `Q32` (`merge_cookies`)
   - Missing from `hybrid top 20 + call_expand`: **6/49 (12.2%)**
   Because `hybrid` top 20 already covered 83.7% of gold chunks, call expansion had little room to add new hits (`+1/-0` at R@5 vs `hybrid_rerank_35`, `p = 1.0000`).

**Whole-class chunk ablation (filtering out `kind == "class"` at query time, 28 answerable held-out questions):**
Whole-class chunks occupied **48/224 (21.4%)** of `bm25`, **45/224 (20.1%)** of `vector`, **42/224 (18.8%)** of `hybrid`, and **36/224 (16.1%)** of `hybrid_calls` top-8 slots (none are gold labels in this benchmark):

| Mode | R@5 (Before → After) | R@8 (Before → After) | MRR (Before → After) |
|---|---:|---:|---:|
| `bm25` | 0.536 → 0.548 | 0.601 → 0.601 | 0.327 → 0.376 |
| `vector` | 0.574 → 0.622 | 0.670 → **0.732** | 0.584 → **0.635** |
| `hybrid` | 0.601 → **0.676** | **0.729** → 0.693 | 0.514 → 0.573 |
| `hybrid_calls` | 0.637 → **0.676** | 0.682 → 0.693 | 0.509 → 0.570 |

## Evaluation Commands

Reproduce the held-out comparison and run refusal accuracy:
```powershell
.venv\Scripts\python.exe -m eval.run_eval --questions eval/questions.json --split held_out --compare hybrid_rerank_35 hybrid_calls_rerank
.venv\Scripts\python.exe -m eval.run_eval --questions eval/questions.json --split held_out --check-refusals
```
*(Saves `data/eval_results.json`, `data/compare_results.json`, and `data/refusal_results.json`.)*

## Key Engineering Decisions & Indexed Repo Stats

Indexed target: `psf/requests` pinned at commit `76dfda3dbbe33933fa68700320ad889a3b97aa6a` (`src/requests/`, **19 files → 287 unique chunks** after skipping 20 `@overload` stubs; **0** duplicate IDs and **0** line-range mismatches).

- **AST chunking over character slicing (`app/parse.py`):** Preserves complete functions, decorated methods (`@property`, `@staticmethod`), docstrings, and exact 1-indexed line bounds while skipping `typing.overload` stubs.
- **Metadata header first (`app/index.py`):** Prepends `file`, `kind`, `name`, and `docstring` before raw code so 512-token embedding/reranker limits never drop the identity of large classes (e.g., `HTTPAdapter` is 591 lines).
- **Code-aware BM25 tokenization (`app/index.py`):** Keeps full identifiers alongside `snake_case` and `CamelCase` sub-tokens, stored as safe readable JSON (`data/bm25.json`) instead of `pickle`.
- **Conservative static call graph (`app/callgraph.py`):** Resolved **186 unique edges** (`direct=110`, `self=71`, `ctor=22`, including same-file mixin lookup like `Session(SessionRedirectMixin)` and unique non-exception constructor links) while explicitly skipping **33** exception-class constructor calls (`exceptions.py`), **350** non-self attribute calls (including `Session.send` → `adapter.send`, where `adapter` comes from `get_adapter()`), **327** unknown/builtin calls, and **0** ambiguous matches.
- **Fair pool-size-controlled ablation (`app/retrieve.py`):** `hybrid_rerank` reranks 20 hybrid hits, `hybrid_calls_rerank` reranks those same 20 + up to 15 BM25-ranked 1-hop neighbors (≤35 total), and **`hybrid_rerank_35` controls for pool size** by reranking 35 pure hybrid hits with no call graph. *(Known caveat: in `hybrid_calls` without reranking, neighbors are pre-ranked by BM25 and then fused with BM25, double-counting BM25 signal.)*
- **3-layer grounding defense (`app/answer.py`):** Pre-LLM weak-evidence probability gate (`0.0–1.0` sigmoid scale from `CrossEncoder`), strict `INSUFFICIENT_EVIDENCE` prompt, and regex citation span checker confirming every `[file:start-end]` lies inside a retrieved chunk (it checks provenance, not semantic entailment).

## License

MIT — see [LICENSE](LICENSE).
