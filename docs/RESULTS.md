# RepoMind Evaluation Results

Detailed evaluation tables, diagnostics, failure case studies, and caveats backing the summary in [README.md](../README.md).

## Benchmark Details
- **Target repo:** `psf/requests` pinned at `76dfda3dbbe33933fa68700320ad889a3b97aa6a` (`src/requests/`, `19` files → **`287` unique chunks**, `0` duplicate IDs, `0` line-range mismatches after skipping `20` `@overload` stubs).
- **Call graph:** `186` unique static AST edges (`direct=110`, `self=71`, `ctor=22`; skipped `33` exception constructors, `350` non-self attribute calls including `Session.send → adapter.send`, `327` unknown/builtin calls, `0` ambiguous).
- **Questions (`eval/questions.json`):** `50` total (`15` `tune`, `35` `held_out`: `14` `single_function`, `14` `multi_function`, `7` `unanswerable`).
- **Provenance note:** All 50 questions were drafted with AI assistance from the parsed chunk list. With `n = 28` answerable held-out questions, each question moves overall recall by ~`3.6` pts (~`7.1` pts per question type).

---

## 1. Retrieval Comparison (`n=28` answerable held-out)

**Post-`Q26`/`Q40`-fix fast modes (`results/held_out_fast_post_fix.json`):**

| Mode | Recall@5 | Recall@8 | MRR | Avg ms (CPU) |
|---|---:|---:|---:|---:|
| `bm25` | 0.542 | 0.589 | 0.327 | 2.4 |
| `vector` | 0.574 | 0.676 | **0.584** | 33.8 |
| `hybrid` | 0.601 | **0.729** | 0.514 | 39.3 |
| `hybrid_calls` *(double-counts BM25)* | **0.655** | 0.699 | 0.526 | 39.5 |

*Post-fix pool coverage (`results/held_out_diagnostics_post_fix.json`, `49` gold chunks):* `31/49` (`63.3%`) in top 8, `35/49` (`71.4%`) in top 12, `38/49` (`77.6%`) in top 15, `41/49` (`83.7%`) in top 20, `44/49` (`89.8%`) in top 35, **`3/49` (`6.1%`)** newly added by `call_expand`, `5/49` (`10.2%`) missing.

**Archived pre-`Q26`/`Q40`-fix full 7-mode run (`results/held_out_eval.json`):**

| Mode | Recall@5 | Recall@8 | MRR | Avg ms (CPU) |
|---|---:|---:|---:|---:|
| `bm25` | 0.536 | 0.601 | 0.327 | 2.5 |
| `vector` | 0.574 | 0.670 | **0.584** | 33.8 |
| `hybrid` | 0.601 | **0.729** | 0.514 | 39.3 |
| `hybrid_calls` *(double-counts BM25)* | **0.637** | 0.682 | 0.509 | 37.6 |
| `hybrid_rerank` | 0.565 | 0.673 | 0.540 | 13350.4 |
| `hybrid_rerank_35` *(pool-size control)* | 0.536 | 0.613 | 0.525 | 29080.5 |
| `hybrid_calls_rerank` | 0.554 | 0.708 | 0.543 | 29595.5 |

**Per-question-type Recall@5 (`14` single / `14` multi):**
- `bm25`: `0.714` single / `0.357` multi
- `vector`: `0.643` single / `0.506` multi
- `hybrid`: `0.714` single / `0.488` multi
- `hybrid_calls`: `0.786` single / `0.488` multi
- `hybrid_rerank`: `0.643` single / `0.488` multi
- `hybrid_rerank_35`: `0.643` single / `0.429` multi
- `hybrid_calls_rerank`: `0.643` single / `0.464` multi

### Paired Exact Sign Tests (`n=28` answerable held-out)
- **`hybrid_calls_rerank` vs `hybrid_rerank_35` @ R@5** (`results/held_out_compare.json`): better on `1` (`Q41`), worse on `0`, same on `27`, **`p = 1.0000`**.
- **`hybrid_rerank` vs `hybrid` @ R@5** (`results/hybrid_vs_rerank_compare.json`): better on `2` (`Q27`, `Q43`), worse on `3` (`Q17`, `Q29`, `Q38`), same on `23`, **`p = 1.0000`**.
- **`hybrid_rerank` vs `hybrid` @ R@8** (`results/hybrid_vs_rerank_compare.json`): better on `1` (`Q39`), worse on `3` (`Q17`, `Q22`, `Q32`), same on `24`, **`p = 0.6250`**.
  - Plain `hybrid` is preferred for **latency** (~340× faster on CPU), not because reranking was proven statistically worse.

---

## 2. Pool Coverage Diagnostic (`n=28` held-out, `49` gold chunks — `results/held_out_diagnostics.json`)

| Pool | Gold chunks covered | % |
|---|---:|---:|
| `hybrid` top 8 | 31 / 49 | 63.3% |
| `hybrid` top 12 | 35 / 49 | 71.4% |
| `hybrid` top 15 | 38 / 49 | 77.6% |
| `hybrid` top 20 | 41 / 49 | 83.7% |
| `hybrid` top 35 *(control)* | 43 / 49 | 87.8% |
| Newly added by `call_expand` *(outside `hybrid` top 20)* | 2 / 49 | 4.1% |
| Missing from `hybrid top 20 + call_expand` | 6 / 49 | 12.2% |

*Newly added by `call_expand`:* `Q21` (`adapters.py::HTTPAdapter.proxy_manager_for`) and `Q32` (`cookies.py::merge_cookies`). Because `hybrid` top 20 already covered `83.7%` of gold chunks, call expansion had very little room to add new hits; the larger headroom (`10/49` chunks) sits at `hybrid` ranks 9–20.

Tune-split diagnostics (`n=12` answerable, `22` gold chunks — `results/tune_diagnostics.json`): `16/22` (`72.7%`) in top 8, `18/22` (`81.8%`) in top 15/20, `21/22` (`95.5%`) in top 35.

---

## 3. Whole-Class Chunk Ablation (`--exclude-classes`, `top_k=30, per_source_k=40`)

Whole-class chunks occupied `48/224` (`21.4%`) of `bm25`, `45/224` (`20.1%`) of `vector`, `42/224` (`18.8%`) of `hybrid`, and `36/224` (`16.1%`) of `hybrid_calls` top-8 slots on `held_out`.

| Mode | R@5 (Before → After) | R@5 Sign Test | R@8 (Before → After) | R@8 Sign Test | MRR (Before → After, top 8) |
|---|---:|---:|---:|---:|---:|
| `bm25` | 0.536 → 0.548 | +1/-0 (`p=1.000`) | 0.601 → 0.601 | +0/-0 (`p=1.000`) | 0.327 → 0.364 |
| `vector` | 0.574 → 0.622 | +2/-0 (`p=0.500`) | 0.670 → 0.732 | +3/-0 (`p=0.250`) | 0.584 → 0.627 |
| `hybrid` | 0.601 → 0.676 | +4/-0 (`p=0.125`) | **0.729** → 0.693 | +2/-3 (`p=1.000`) | 0.514 → 0.566 |
| `hybrid_calls` | 0.637 → 0.676 | +4/-1 (`p=0.375`) | 0.682 → 0.693 | +2/-1 (`p=1.000`) | 0.509 → 0.563 |

*Caveat:* `0/50` labels in `eval/questions.json` are class chunks, so removing classes cannot hurt recall by construction here (and would hurt class-overview questions). On `tune`, class filtering gave `hybrid` R@8 `+2/-0` (`p=0.500`); pooled with `held_out` (`+2/-3`), the net effect is mixed, so `--exclude-classes` remains opt-in.

---

## 4. Failure Case Studies (`hybrid` Top-8 Complete Misses on `held_out`)

### Q21 — RRF rank cutoff (rescued by call graph)
> *"When I set `proxies={'https': ...}`, where is the object that tunnels through it created, and how are SOCKS proxies handled?"*
- **Gold:** `adapters.py::HTTPAdapter.proxy_manager_for` — BM25 `#37`, Vector `#15`, **Hybrid `#22`**.
- **Retrieved instead:** `HTTPAdapter.request_url`, `rebuild_proxies`, `BaseAdapter.send`, `HTTPAdapter.get_connection`, `proxy_headers`, `HTTPAdapter.send`, `get_connection_with_tls_context`, `BaseAdapter` (`[class]`).
- **Why it missed & what helped:** Generic proxy words favored sibling methods; `get_connection` (#4) calls `proxy_manager_for`, so `call_expand` pulled the gold chunk back in (the single `hybrid_calls` R@5 win).

### Q30 — Vocabulary mismatch & missing bridge method
> *"Why does `response.headers` ignore capitalization on lookup but still show the original casing when I iterate?"*
- **Gold:** `CaseInsensitiveDict.__setitem__` (BM25 `#71`, Vec `#91`), `__getitem__` (`#271`, `#140`), `__iter__` (`#273`, `#69`) — **all absent from `hybrid` top 20**.
- **Retrieved instead:** `Response.__init__`, `Response.text`, `Response.json`, `Response.iter_lines`, `Response` (`[class]`), `prepare_content_length`, `rebuild_auth`, `add_headers`.
- **Why it missed:** The query says `response.headers`, never `CaseInsensitiveDict`. Our call graph links `Response.__init__` → `CaseInsensitiveDict.__init__`, not the dunder lookup/iteration methods.

### Q40 — Rank dilution + class-chunk crowding
> *"How is the final request URL built from a base URL plus a params dict?"*
- **Gold:** `PreparedRequest.prepare_url` (**BM25 `#3`**, Vec `#24`, **Hybrid `#12`**), `RequestEncodingMixin._encode_params` (BM25 `#83`, **Vec `#7`**, **Hybrid `#17`**), `utils.py::requote_uri` (`#111`, `#269`, absent).
- **Retrieved instead:** `api.py::get`, `HTTPAdapter.request_url`, `Session.get`, `BaseAdapter` (`[class]`), `Request` (`[class]`), `_urllib3_request_context`, `PreparedRequest.prepare`, `api.py::request`.
- **Why it missed:** Strong single-source hits (`#3` BM25 and `#7` Vector) were diluted by RRF and crowded out by two whole-class chunks (`BaseAdapter`, `Request`); both sit in the `hybrid` ranks 9–20 headroom gap.

---

## 5. Refusal & Citation-Check Results (All 6 Runs Archived in `results/runs/`)

*Earlier pre-rule runs (`results/held_out_refusals.json`):* Run 1 had `83` checked / `0` flagged citations; Run 2 had `75` checked / `3` flagged (`Q26`: `2`, `Q28`: `1`), with `7/7` easy unanswerable refusals and `5/28` answerable refusals (`3` full retrieval misses `Q21`/`Q30`/`Q40`, `1` partial miss `Q43`, `1` true LLM refusal `Q22`). `Q26` (`0/1` gold retrieved, `0` valid citations, `2` invalid) was **not** refused before adding `no_valid_citations`.

*After adding the `no_valid_citations` rule — **all 6 completed `hybrid` runs preserved** (`results/runs/hybrid_3x_batch1_b07253b.json` + `results/runs/hybrid_3x_batch2_3e8cba0.json`, `gemini-2.5-flash`, `temperature=0.0`):*

| Metric | B1-R1 | B1-R2 | B1-R3 | B2-R1 | B2-R2 | B2-R3 | **Range (6 runs)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Overall refusal accuracy | 0.857 | 0.829 | 0.857 | 0.829 | 0.857 | 0.857 | **0.829–0.857** |
| Unanswerable refused *(easy)* | 7/7 | 7/7 | 7/7 | 7/7 | 7/7 | 7/7 | **7/7** |
| Answerable refusals | 5/28 | 6/28 | 5/28 | 6/28 | 5/28 | 5/28 | **5–6 / 28** |
| Checked citations | 75 | 76 | 80 | 83 | 73 | 72 | **72–83** |
| Flagged citations | 1 | 3 | 1 | 2 | 0 | 0 | **0–3** |
| Answers w/ flagged citations | 1 | 2 | 1 | 1 | 0 | 0 | **0–2** |

- **Refusal vs answer variance (Batch 2 full `per_question` logs):**
  - Only **`Q26`** flipped its **refused / not-refused** decision (`B2-R1`: refused by `no_valid_citations`, `2` flagged; `B2-R2`/`B2-R3`: answered with `0/1` gold chunk and a citation to a *different* retrieved chunk, passing the span check).
  - **Checked citation counts varied on `16/35` questions** (`[16, 17, 18, 20, 23, 24, 26, 28, 31, 32, 33, 34, 35, 37, 38, 42]`, e.g., `Q42`: `5, 1, 2`), showing answer text itself shifts across runs even at `temperature=0.0`.
  - In Batch 2, `no_valid_citations` fired `1` time (`B2-R1`, `Q26`) and `0` times in `B2-R2`/`B2-R3`. *(Batch 1 did not save `per_question` logs.)*

*Single-run `hybrid_calls` comparison (`results/runs/hybrid_calls_1x_3e8cba0.json`) — **no net gain**:*
- Overall accuracy: **`0.829`** (`7/7` unanswerable refused, `6/28` answerable refusals vs `5–6/28` for `hybrid`, `no_valid_citations` fired `1` time on `Q36`, `77` checked citations, `0` flagged).
- Rescued **`Q21`** (`0/1 → 1/1` gold retrieved, `refused: True → False`, `3` checked citations), **but** lost **`Q22`** (`0/1`) and **`Q27`** (`0/1`) from top 8, and refused **`Q36`** (`2/2` gold retrieved, prompt-compliance failure: `0` inline citations).

- **Q26 resolved with full answer text (`results/runs/hybrid_for_grading.json`):** after fixing `Q26` (`multi_function`: `HTTPAdapter.__init__` + `init_poolmanager`, logged in [eval/LABEL_CHANGES.md](../eval/LABEL_CHANGES.md)), `hybrid` got `0/2` gold chunks, Gemini tried to cite `adapters.py:18-19` and `adapters.py:53-59` (unindexed module-level lines), and `no_valid_citations` refused it (`rule_fired=1`).
- **Hard near-miss unanswerable stress test (`eval/hard_unanswerables.json`, `results/runs/hard_unanswerables_hybrid.json`):** **`8/8` refused** (`llm_insufficient_evidence`, `29.7s`), covering `resume_incomplete`, `hashlib`, `<meta`, `"persist"`, AWS SigV4, proxy rotation, HTTP pipelining, and Brotli decoding.
- **Manual answer grading:** all `22` non-refused answers from `results/runs/hybrid_for_grading.json` are formatted in [eval/GRADING_SHEET.md](../eval/GRADING_SHEET.md) for human grading (Supported / Partly / Wrong).

*Important methodological caveats:*
- **`no_valid_citations` was designed after observing `Q26` on `held_out`**, so refusal metrics on this same set are no longer strictly blind and need a fresh held-out set for an unbiased test.
- Combined with `8/8` hard near-misses, `n=15` total unanswerable questions is still modest (and single-run for the hard set).
- Citation checking verifies file/line-range provenance against retrieved chunks, **not** semantic entailment; manual answer-correctness grading is tracked in `eval/GRADING_SHEET.md`.

---

## Reproduction Commands

```powershell
.venv\Scripts\python.exe -m eval.run_eval --questions eval/questions.json --split held_out --compare hybrid_rerank_35 hybrid_calls_rerank --out results/held_out_eval.json --compare-out results/held_out_compare.json
.venv\Scripts\python.exe -m eval.diagnose --questions eval/questions.json --split held_out --out results/held_out_diagnostics.json
.venv\Scripts\python.exe -m eval.diagnose --questions eval/questions.json --split tune --out results/tune_diagnostics.json
.venv\Scripts\python.exe -m eval.run_eval --questions eval/questions.json --split held_out --modes bm25 vector hybrid hybrid_calls --exclude-classes
.venv\Scripts\python.exe -m eval.run_eval --questions eval/questions.json --split held_out --modes hybrid --check-refusals --refusal-mode hybrid --refusal-out results/held_out_refusals.json
```
