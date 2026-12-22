# RepoMind

[![CI](https://github.com/mahimaapriyadharshinis/RepoMind/actions/workflows/ci.yml/badge.svg)](https://github.com/mahimaapriyadharshinis/RepoMind/actions/workflows/ci.yml)

A plain-Python code question-answering (RAG) system over [`psf/requests`](https://github.com/psf/requests) with cited answers, citation line-range checking, and call-graph-aware retrieval evaluation.

**Core experiment:** Does following 1-hop function calls retrieve more of the right code than hybrid search (BM25 + dense vectors + RRF) alone?

**Key findings (`n=28` answerable held-out `psf/requests` questions, `49` gold chunks; `7` unanswerable — all JSON artifacts in `results/`):**
- **Call expansion gave no statistically significant Recall@5 gain** over a pool-size control (`+1/-0`, `p = 1.0000`) — `hybrid` top 20 already held **41/49 (83.7%)** of gold chunks, leaving only **2/49 (4.1%)** newly added by `call_expand`.
- **Plain `hybrid` (`0.729` R@8, `39 ms`) showed no statistically significant recall difference from `bge-reranker-base` (`0.673` R@8, `13.4 s`)** (`+1/-3`, `p = 0.6250` at R@8; `+2/-3`, `p = 1.0000` at R@5; `n = 28`) while running **~340× faster** on CPU; **10/49** gold chunks sit at `hybrid` ranks 9–20 (`77.6%` in top 15).
- **Refusal & citation check (`hybrid` + `gemini-2.5-flash`, `35` held-out):** refused **`7/7` easy unanswerable** questions (`5/28` answerable refusals: `3` full retrieval misses, `1` partial miss, `1` true LLM refusal on `Q22`), with **`75` checked citations, `3` flagged (caught on `Q26`, `Q28`), and `0` missing** across `23` non-refused answers.
- **Filtering out whole-class chunks (`0/50` gold labels are classes)** shifted `hybrid` R@5 `0.601 → 0.676` (`+4/-0`, `p = 0.125`) and R@8 `0.729 → 0.693` (`+2/-3`, `p = 1.000`) — not statistically significant and not adopted as default.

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
    run_eval.py      # Recall@5, Recall@8, MRR, sign test, --exclude-classes
    diagnose.py      # Pool coverage & class-chunk ablation diagnostics
  results/           # Committed JSON outputs backing the README tables
  tests/             # Offline pytest suite (+ slow real-index integration tests)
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
2. **A general English reranker gave no statistically significant recall gain and was ~340× slower (`results/hybrid_vs_rerank_compare.json`):** `BAAI/bge-reranker-base` shifted `hybrid` R@5 `0.601 → 0.565` (better on `2` `[27, 43]`, worse on `3` `[17, 29, 38]`, same on `23`, `p = 1.0000`) and R@8 `0.729 → 0.673` (better on `1` `[39]`, worse on `3` `[17, 22, 32]`, same on `24`, `p = 0.6250`) while jumping from `39 ms` to `13.4 s` on CPU. Plain `hybrid` is preferred for latency, not because reranking was proven harmful. *Untested hypothesis:* MS MARCO web-passage training and 512-token truncation mismatch Python code.
3. **Why call expansion showed a null result (pool diagnostic across `n=28` answerable questions, `49` gold chunks — `results/held_out_diagnostics.json`):**
   - Already in `hybrid` top 8: **31/49 (63.3%)**
   - Already in `hybrid` top 12: **35/49 (71.4%)**
   - Already in `hybrid` top 15: **38/49 (77.6%)**
   - Already in `hybrid` top 20: **41/49 (83.7%)**
   - Already in `hybrid` top 35 (control): **43/49 (87.8%)**
   - **Newly added by `call_expand`** (outside `hybrid` top 20): **2/49 (4.1%)** — `Q21` (`HTTPAdapter.proxy_manager_for`) and `Q32` (`merge_cookies`)
   - Missing from `hybrid top 20 + call_expand`: **6/49 (12.2%)**
   Because `hybrid` top 20 already covered 83.7% of gold chunks, call expansion had little room to add new hits (`+1/-0` at R@5 vs `hybrid_rerank_35`, `p = 1.0000`). The larger headroom (**10/49 gold chunks**) sits at `hybrid` ranks 9–20.

**Whole-class chunk ablation (post-filtering `kind == "class"` using `top_k=30, per_source_k=40`, `n=28` answerable held-out questions):**
Whole-class chunks occupied **48/224 (21.4%)** of `bm25`, **45/224 (20.1%)** of `vector`, **42/224 (18.8%)** of `hybrid`, and **36/224 (16.1%)** of `hybrid_calls` top-8 slots:

| Mode | R@5 (Before → After) | R@5 Sign Test | R@8 (Before → After) | R@8 Sign Test | MRR (Before → After, top 8) |
|---|---:|---:|---:|---:|---:|
| `bm25` | 0.536 → 0.548 | +1/-0 (`p=1.000`) | 0.601 → 0.601 | +0/-0 (`p=1.000`) | 0.327 → 0.364 |
| `vector` | 0.574 → 0.622 | +2/-0 (`p=0.500`) | 0.670 → 0.732 | +3/-0 (`p=0.250`) | 0.584 → 0.627 |
| `hybrid` | 0.601 → 0.676 | +4/-0 (`p=0.125`) | **0.729** → 0.693 | +2/-3 (`p=1.000`) | 0.514 → 0.566 |
| `hybrid_calls` | 0.637 → 0.676 | +4/-1 (`p=0.375`) | 0.682 → 0.693 | +2/-1 (`p=1.000`) | 0.509 → 0.563 |

**Answer-level refusal & citation-check results (`hybrid` mode + `gemini-2.5-flash`, `35` held-out — `results/held_out_refusals.json`):**

| Metric | Value |
|---|---:|
| Overall refusal accuracy | **0.857** (`30/35`) |
| Unanswerable correctly refused *(easy absent features)* | **7/7** (`100%`) |
| Answerable refusals (breakdown below) | **5/28** (`17.9%`) |
| Checked citations (in retrieved chunks) | **75** |
| Flagged citations (outside retrieved chunks) | **3** (`Q26`: 2, `Q28`: 1) |
| Non-refused answers missing citations | **0** |

*False-refusal diagnosis (`per_question` in `results/held_out_refusals.json`):*
- **Full retrieval miss (`0/gold` in top 8 — justified refusal):** `Q21` (`0/1`), `Q30` (`0/3`), `Q40` (`0/3`).
- **Partial retrieval miss:** `Q43` (`1/2` — had `Response.close`, missed `Response.__exit__`).
- **True LLM false refusal (all gold retrieved):** `Q22` (`1/1` — `api.py::request` was retrieved; `api.py::post` was not shown to confirm the caller link).

*Caveats: the 7 unanswerable questions test clearly absent features (e.g., WebSockets, GraphQL), so `7/7` is weak evidence of hard-refusal robustness. Citation checking verifies file and line-range provenance against retrieved chunks, not semantic entailment; manual answer-correctness grading is separate. Tune-split pool diagnostics (`n=12` answerable, `22` gold chunks) are saved in `results/tune_diagnostics.json` (`16/22` in top 8, `18/22` in top 15/20, `21/22` in top 35; filtering classes on `tune` moved `hybrid` R@8 `0.792 → 0.917`, `+2/-0`, `p = 0.500`).*

*Benchmark-bias caveat: `0/50` labels in `eval/questions.json` are class chunks, so removing classes cannot hurt recall by construction here (and would hurt class-overview questions like "what does `HTTPAdapter` do?"). Because this ablation was inspected on `held_out` and no difference reached `p < 0.05`, class filtering is exposed as an opt-in flag (`--exclude-classes`) rather than enabled by default.*

## Evaluation Commands

Reproduce every table and saved JSON artifact in `results/`:
```powershell
.venv\Scripts\python.exe -m eval.run_eval --questions eval/questions.json --split held_out --compare hybrid_rerank_35 hybrid_calls_rerank --out results/held_out_eval.json --compare-out results/held_out_compare.json
.venv\Scripts\python.exe -m eval.diagnose --questions eval/questions.json --split held_out --out results/held_out_diagnostics.json
.venv\Scripts\python.exe -m eval.run_eval --questions eval/questions.json --split held_out --modes bm25 vector hybrid hybrid_calls --exclude-classes
.venv\Scripts\python.exe -m eval.run_eval --questions eval/questions.json --split held_out --modes hybrid --check-refusals --refusal-mode hybrid
```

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
