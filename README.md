# RepoMind

Ask questions about the [`psf/requests`](https://github.com/psf/requests) library and get answers with file and line citations. Tested on 7 retrieval setups with plain Python.

[![CI](https://github.com/mahimaapriyadharshinis/RepoMind/actions/workflows/ci.yml/badge.svg)](https://github.com/mahimaapriyadharshinis/RepoMind/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

![RepoMind animated title card and demo](docs/img/demo.gif)

**Best measured result:** Plain hybrid search (BM25 + dense vectors + RRF) reached **0.729 Recall@8 in 39 ms** on 28 held-out answerable questions (`0.589` for BM25 alone), while call-graph expansion and a cross-encoder reranker gave no statistically significant Recall@5 gain.

---

## What it does

RepoMind parses a Python repository into whole functions, methods, and classes, searches with both keyword and meaning indexes, and asks an LLM to answer **only** from the retrieved code with inline `file:start-end` citations — or refuse when evidence is missing.

> **Q:** How does Requests decide whether to follow a redirect?
>
> **A:** Requests checks whether the response is a well-formed HTTP redirect via `Response.is_redirect`, which returns `True` if `"location"` is in `self.headers` and `self.status_code` is in `REDIRECT_STATI` `[models.py:876-881]`. `SessionRedirectMixin.get_redirect_target(resp)` checks `resp.is_redirect`; if `True`, it extracts and returns the redirect URI from `"location"`, otherwise `None` `[sessions.py:134-152]`.

---

## Results

| Mode | Recall@8 | Avg Latency (CPU) |
|---|---:|---:|
| `bm25` | 0.589 | 2.4 ms |
| `vector` | 0.676 | 33.8 ms |
| `hybrid` | **0.729** | 39.3 ms |
| `hybrid + calls` | 0.699 | 39.5 ms |
| `hybrid + rerank`* | 0.673* | 13.4 s* |

*`n = 28` answerable held-out questions (`7` easy unanswerable excluded from recall). Fast rows come from `results/held_out_fast_post_fix.json` (post-`Q26`/`Q40` label fixes); `*` reranked row is from the pre-fix run in `results/held_out_eval.json`. Full 7-mode table, sign tests, p-values, and 6-run LLM stability ranges live in **[docs/RESULTS.md](docs/RESULTS.md)**.*

![Recall@8 vs Latency chart](docs/img/recall_vs_latency.png)

- **Mixing keyword and meaning search beat keyword search alone:** Recall@8 rose from `0.589` (`bm25`) to `0.729` (`hybrid`) at just `39 ms`.
- **Following function calls didn't help overall:** hybrid top 20 already contained **41 of 49 (83.7%)** gold chunks, leaving only **3 of 49 (6.1%)** newly added by call expansion.
- **A general reranker was ~340× slower with no significant gain:** `bge-reranker-base` took `13.4 s` on CPU without beating plain hybrid (see `docs/RESULTS.md` for sign tests).

---

## How it works

```mermaid
flowchart LR
  Q["Question"] --> B["BM25 top 20"]
  Q --> V["Vector top 20"]
  B --> R["RRF fusion"]
  V --> R
  R --> G["Optional call expansion + reranker"]
  G --> L["LLM (strict prompt)"]
  L --> C["Citation check"]
  C --> A["Cited answer or refusal"]
```

- **AST chunking:** Tree-sitter splits `src/requests/` into **287 unique** functions, methods, and classes (skipping 20 `@overload` stubs), with exact 1-indexed line ranges.
- **Two search indexes:** A code-tokenized BM25 index (`snake_case`, `CamelCase`, and full tokens) plus local Qdrant cosine vectors (`BAAI/bge-small-en-v1.5`).
- **Rank fusion:** Reciprocal Rank Fusion merges both top-20 lists using `score = sum(1 / (60 + rank))` so keyword and vector scales never clash.
- **Conservative call graph:** **186** static AST edges (`direct`, `self.method`, and unique non-exception constructors) stored as plain Python dicts — skips ambiguous and dynamic attribute calls instead of guessing.
- **Citation check & refusal:** Refuses on weak reranker evidence, `INSUFFICIENT_EVIDENCE`, or **zero valid citations** (`no_valid_citations`), and checks that every `[file:start-end]` lies inside a retrieved chunk.

---

## What didn't work

- **Call-graph expansion:** Adding 1-hop neighbors added only `3/49` gold chunks outside `hybrid` top 20 and gave no significant Recall@5 win over a pool-size control (`hybrid_rerank_35`). On end-to-end refusals it rescued `Q21` but lost `Q22` and `Q27` — no net gain.
- **Q30 (implicit dunder calls):** The question asks why `response.headers` ignores case when looking up and preserves case when iterating. Python dispatches `headers['x']` to `__getitem__` implicitly, so a static AST call graph cannot link it from `Response.__init__`.
- **Q26 (citation-gate gap):** Before the `no_valid_citations` rule, `Q26` returned unrefused with `0/1` gold chunks and `2` invalid citations. After fixing `Q26`'s label, Gemini cited unindexed module constants (`adapters.py:18-19, 53-59`) and the rule caught and refused it — yet a span checker still cannot prove a *real* retrieved chunk supports a claim.

Full diagnostics and case studies: **[docs/RESULTS.md](docs/RESULTS.md)**.

---

## Evaluation and limitations

`eval/questions.json` holds **50 questions** (`15` tune, `35` held-out; `20` single-function, `20` multi-function, `10` unanswerable). **Honesty note:** all 50 were drafted with AI assistance from the parsed chunk list; `Q26` and `Q40` were verified and updated from source (logged in [eval/LABEL_CHANGES.md](eval/LABEL_CHANGES.md)), and `Q30` was verified kept. Metrics: **Recall@5 / Recall@8** (share of gold chunks retrieved), **MRR** (rank of the first hit), and **exact sign tests** for paired comparisons.

**Limitations:**
- Single repository (`psf/requests`, ~6,400 lines) with only `28` answerable held-out questions (~`3.6` pts per question).
- Full manual verification of all 50 labels and hand-grading of the `22` non-refused answers ([eval/GRADING_SHEET.md](eval/GRADING_SHEET.md)) are still in progress.
- Static call graph skips `350` non-self attribute calls (including `Session.send → adapter.send`), and module-level constants aren't indexed yet.
- The `no_valid_citations` rule was added after inspecting `Q26` on `held_out`, so refusal metrics on that set are no longer strictly blind (`8/8` separate hard near-misses refused in `eval/hard_unanswerables.json`).
- **Future work:** A full-context LLM baseline ("why RAG?"), a larger second repository, chunking module constants, and a code-trained reranker.

---

## Quickstart

```powershell
# 1. Install dependencies (Python 3.11+)
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# -> Successfully installed ...

# 2. Add your own OpenAI-compatible API key (Gemini free tier, Groq, OpenRouter, or Ollama)
Copy-Item .env.example .env
# -> Edit .env with LLM_BASE_URL, LLM_API_KEY, LLM_MODEL (never committed)

# 3. Clone pinned psf/requests & build local indexes
git clone https://github.com/psf/requests.git data/requests
git -C data/requests checkout 76dfda3dbbe33933fa68700320ad889a3b97aa6a
.venv\Scripts\python.exe -m app.parse --repo data/requests --source-subdir src/requests --out data/chunks.json
# -> Parsed 19 files -> 287 chunks (commit 76dfda3dbbe3) saved to data\chunks.json
.venv\Scripts\python.exe -m app.index --chunks data/chunks.json --out-dir data
# -> Saved BM25 index (287 chunks) & Qdrant vector index (dim=384)
.venv\Scripts\python.exe -m app.callgraph --chunks data/chunks.json --out data/callgraph.json
# -> Built call graph -> 186 unique edges

# 4. Run the test suite
.venv\Scripts\python.exe -m pytest -v
# -> 49 passed (46 fast unit + 3 slow real-index integration)

# 5. Launch API (Terminal 1) & UI (Terminal 2)
.venv\Scripts\python.exe -m uvicorn app.api:app --reload
.venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py
# -> Open http://localhost:8501 (API health at http://localhost:8000/health)
```

<details>
<summary>macOS / Linux & Docker Compose commands</summary>

```bash
# macOS / Linux venv setup
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Docker Compose (requires local .env and pre-built data/)
docker compose up --build
```
</details>

---

## Reproduce the results

```powershell
# Fast post-fix retrieval table (results/held_out_fast_post_fix.json)
.venv\Scripts\python.exe -m eval.run_eval --questions eval/questions.json --split held_out --modes bm25 vector hybrid hybrid_calls --out results/held_out_fast_post_fix.json

# Pool coverage & class-filter ablation (results/held_out_diagnostics_post_fix.json)
.venv\Scripts\python.exe -m eval.diagnose --questions eval/questions.json --split held_out --out results/held_out_diagnostics_post_fix.json

# Hard near-miss refusals (eval/hard_unanswerables.json)
.venv\Scripts\python.exe -m eval.run_eval --questions eval/hard_unanswerables.json --split hard_unanswerable --modes hybrid --check-refusals --refusal-mode hybrid --refusal-out results/runs/hard_unanswerables_hybrid.json

# Regenerate docs/img/recall_vs_latency.png and docs/img/demo.gif from JSON
.venv\Scripts\python.exe scripts/make_assets.py
```

---

## Design decisions & tech stack

- **Function-level AST chunks** keep complete logic and exact line numbers instead of slicing functions in half.
- **Metadata header first** (`file`, `kind`, `name`, `docstring`) preserves chunk identity even when long classes hit 512-token limits.
- **RRF over score averaging** avoids mixing incompatible BM25 and cosine-similarity scales.
- **Plain Python (no framework)** keeps retrieval math, prompts, and failure modes inspectable and unit-testable.
- **Conservative call graph & citation check** favor precision and explicit refusals over silent guessing.

| Layer | Choice |
|---|---|
| Parsing & call graph | `tree-sitter`, `tree-sitter-python` |
| Keyword / vector search | `rank-bm25`, local `qdrant-client`, `BAAI/bge-small-en-v1.5` |
| Reranker | `BAAI/bge-reranker-base` (`CrossEncoder`) |
| LLM API | Plain `httpx` against any OpenAI-compatible endpoint (`.env`) |
| App & tests | FastAPI, Streamlit, Docker Compose, `pytest`, GitHub Actions |

<details>
<summary>Folder structure</summary>

```text
repomind/
  app/
    parse.py         # Tree-sitter AST parser -> data/chunks.json
    index.py         # Code tokenizer, BM25 JSON, local Qdrant vector index
    callgraph.py     # Direct, self.method & unique constructor edges
    retrieve.py      # 7 retrieval modes + BGE reranker
    answer.py        # Grounded prompt, swappable LLM, citation check & refusal
    api.py           # FastAPI backend (/health, /ask)
  ui/
    streamlit_app.py # Streamlit web UI
  eval/
    questions.json         # 50 evaluation questions (AI-drafted, Q26/Q40 fixed)
    hard_unanswerables.json # 8 hard near-miss refusal stress tests
    LABEL_CHANGES.md       # Source-verified label edit log
    GRADING_SHEET.md       # 22 non-refused answers for manual grading
    run_eval.py            # Retrieval, sign test, refusal & citation metrics
    diagnose.py            # Pool coverage & class-filter ablation
  scripts/
    make_assets.py   # Generates demo.gif & recall_vs_latency.png from JSON
  docs/
    RESULTS.md       # Full tables, sign tests, case studies & caveats
    img/             # demo.gif & recall_vs_latency.png
  results/           # Committed JSON outputs (incl. results/runs/)
  tests/             # 46 fast unit + 3 slow real-index integration tests
  Dockerfile         # CPU-only PyTorch API/UI image
  docker-compose.yml # Runs FastAPI + Streamlit together
  .env.example
```
</details>

---

## Author

**mahimaapriyadharshinis** · [GitHub](https://github.com/mahimaapriyadharshinis/RepoMind) · `mahimaapriyadharshinis@gmail.com`

MIT License — see [LICENSE](LICENSE).
