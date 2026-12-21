# rule-proof

Rulebook-grounded clip review and verdicts with citations.

This README is a guide to **what each part does, what problem it solves, and
what it helps with** — so future-me can come back and remember how it works.

## Setup

```bash
uv sync
```

The first `ingest` / `query` run downloads the local embedding and reranker
models from Hugging Face; after that everything runs locally.

## The idea

The goal is to take a rulebook PDF and a clip/play description, find the relevant
rules, and eventually produce a verdict with citations. The current system is
the **retrieval layer**: it ingests a PDF into a local searchable store and
returns the best context chunks for a query.

Design principles:

- **Local-first** — models and data stay on this machine. No API keys or network
  services are needed after the one-time model downloads.
- **Text-first** — generic PDF text extraction, no NFL-specific parsers or
  regexes. The same pipeline should work for any rulebook PDF.
- **Single store** — one LanceDB `chunks` table in `data/lancedb`.
- **Metadata, not boundaries** — page fields are tracked on chunks for citation;
  page boundaries do not force chunk boundaries.
- **Local models only** — Harrier for embeddings, `bge-reranker-v2-m3` for
  reranking.

### Overview

Start here, then use the tables as a refresher.

**Summary.** Ingest turns a PDF into one local LanceDB table: page
text → joined stream → global chunks (≤512 tokens) → Harrier vectors plus page
metadata, with a BM25 index. A query runs vector search and BM25, fuses their
rankings with RRF into 20 candidates, reranks to 5 with a cross-encoder, and adds
±1 neighbor chunks around the top 2. `ask` sends that context to an LLM. Memory
hook: **PDF → chunks → two retrievers → RRF → rerank → neighbors → answer.**

**Example: "What is a hip-drop tackle?"**

1. Harrier embeds the question with its `web_search_query` prefix; BM25 matches
   the exact phrase `hip-drop tackle`.
2. Vector search surfaces paraphrases ("dropping the hips under a runner"),
   while BM25 favors chunks containing the literal term.
3. RRF merges both lists by rank (`K = 60`); the two score scales never mix.
4. The cross-encoder reads each of the 20 candidates with the question and moves
   the chunk containing the definition to #1.
5. Neighbor expansion adds the chunks before and after it, so the LLM sees the
   full rule and its penalty instead of a fragment.

**Pipeline stages**

Ingest:

| # | Step | What happens | Why it exists |
|---|---|---|---|
| 1 | Extract pages | `pypdf` reads each page's text layer | Generic, no league-specific parser; scans need OCR later |
| 2 | Join pages | One text stream plus each page's character range | Chunking is uniform and independent of page breaks |
| 3 | Chunk globally | `RecursiveChunker`, Harrier tokenizer, ≤512 tokens, prefers paragraph/sentence boundaries | Consistent size; budget matches the embedder; 512 is a baseline |
| 4 | Save metadata | `chunk_index`, `page_start`, `page_end` | Citations map to pages; `chunk_index` enables neighbors |
| 5 | Embed chunks | Harrier, normalized 1024-d vectors from raw text | Semantic search via cosine similarity; query prefix reserved for queries |
| 6 | Store | `data/lancedb` table `chunks` + FTS (BM25) index | One local store for text, vectors, metadata; ingest overwrites the table |

Query:

| # | Step | What happens | Why it exists |
|---|---|---|---|
| 1 | Embed query | Harrier `web_search_query` | Aligns a short request with passage vectors |
| 2 | Vector search | Cosine similarity over chunk vectors | Finds meaning and paraphrase; can miss rare exact tokens |
| 3 | BM25 search | FTS index scores literal terms | Catches rule names and exact wording; TF/IDF/length normalization |
| 4 | Fuse (RRF) | `Σ 1/(60 + rank)` over both lists, then take top 20 | Scores are not comparable; ranks are; cheap and untrained |
| 5 | Rerank | `bge-reranker-v2-m3` scores (query, chunk) pairs, keeps top 5 | Cross-encoder sees both together; bi-encoder only met via vectors |
| 6 | Neighbors | Top 2 hits ±1 chunk, same doc, deduped, document order | Rules split across chunks; context stays small; neighbors are marked |
| 7 | Output | `SearchHit` with text, pages, score, `is_neighbor` | Feeds `query` output and `ask` context |

`ask` uses the same retrieval, formats those hits with source/pages/chunk ID, and
makes one LLM call. There is no multi-turn chat layer yet.

**Module map**

| Task | Files |
|---|---|
| PDF → pages / offsets | `src/rule_proof/ingest/pdf.py`, `pages.py` |
| Stream → chunks | `src/rule_proof/ingest/chunking.py`, `pipeline.py` |
| Embeddings | `src/rule_proof/retrieval/embeddings.py` |
| Store + FTS | `src/rule_proof/store.py` |
| Hybrid search + rerank + neighbors | `src/rule_proof/retrieval/query.py`, `reranker.py` |
| LLM answer | `src/rule_proof/llm.py` |
| Retrieval metrics | `src/rule_proof/eval.py` |

**Caveats**

- RRF runs **before** the top 20; the 20 candidates are already fused.
- Page fields are metadata: a chunk can cross a page boundary.
- Reranking does not fetch new chunks; it only reorders the same 20.
- Neighbors are context, not ranked hits, and eval excludes them.
- Chunks are embedded raw; only the query gets the `web_search_query` prefix.
- Re-running `ingest` overwrites the single table; no multi-document store yet.

## Asking an LLM (`rule-proof ask`)

`ask` runs the same retrieval pipeline, formats the returned chunks (source,
pages, chunk ID, text), and sends them to an OpenAI-compatible chat completions
endpoint. Pass `--clip PATH` to include a video clip in the same single call.

### Configuration

Create a `.env` file (gitignored) or export environment variables:

```bash
LLM_API_KEY=sk-or-...
LLM_MODEL=openai/gpt-4o-mini
LLM_BASE_URL=https://openrouter.ai/api/v1
```

- `LLM_BASE_URL` defaults to OpenRouter.
- Change `LLM_BASE_URL` and `LLM_MODEL` to point at any OpenAI-compatible
  endpoint (local vLLM/Ollama/LM Studio, etc.) without changing code.
- The request sends only the question and retrieved rulebook context to the
  configured endpoint; retrieval itself stays local.

### Run

```bash
uv run rule-proof ask "What makes a facemask tackle a foul?"
```

With a clip (requires `ffmpeg`; frames are extracted at 5 FPS and sent as
timestamp-labeled images):

```bash
uv run rule-proof ask "Was there a foul on this play?" --clip data/clips/clip1.mp4
```

The prompt tells the model to:
- answer only from the provided rulebook context,
- lead with the directly relevant rule and ignore loosely related text,
- cite claims like `[2026-NFL-Rulebook-Text.pdf p. 50]` using supporting pages only,
- say when the context does not establish an answer.

With `--clip`, the model also receives 5 FPS timestamp-labeled frames and is told
to decide whether the visible action should be a penalty, return short structured
clip facts, a direct finding (penalty, no penalty, or insufficient evidence), and
a concise reason, using the clip for visible facts and the retrieved rulebook
context for rules and penalties.

## Evaluating retrieval (`rule-proof eval`)

`eval` is a local, deterministic retrieval benchmark. One run evaluates two
stages on the same candidate pool — hybrid retrieval (vector + BM25 fused by RRF)
as the baseline, then that same hybrid result reordered by the cross-encoder
(`Hybrid + Rerank`) — and reports standard IR metrics. It does not call the LLM
or judge answers.

Labeled cases live in `evals/nfl_rulebook.yaml`:

```yaml
cases:
  - id: defensive_holding
    query: "What is defensive holding?"
    expected_pages: [32, 46]
    notes: "Both rulebook definitions of defensive holding."

  - id: offensive_holding
    query: "When is offensive holding called?"
    expected_pages: [45]
    related_pages: [46]
    notes: "Main rule on p. 45; supporting exceptions continue on p. 46."
```

- **`expected_pages`** — pages that directly answer the query (grade 2).
- **`related_pages`** — acceptable alternatives or supporting pages (grade 1).

Run it:

```bash
# One pass: top 5 from 20 candidates, Hybrid vs Hybrid + Rerank
uv run rule-proof eval

# Override depth or dataset if needed
uv run rule-proof eval --limit 5 --candidates 20
```

### Overview

Start here, then use the sections below as a refresher.

**Summary.** Each case is a question with graded pages: expected = 2,
related = 1, everything else = 0. Retrieval is scored on the top k (default 5).
Memory hook: **Recall = found it · MRR = found it fast · nDCG = ranked it well ·
CI = is the difference real?**

**Example.** Case: expected `[50]`, related `[49]`. A perfect score needs
p. 50 at #1; p. 49 is useful but not conclusive.

| Ranking | Recall@5 | MRR@5 | nDCG@5 |
|---|---|---|---|
| #1 p. 50 | 1.0 | 1.0 | 1.00 |
| #1 p. 49, #2 p. 50 | 1.0 | 1.0 | 0.86 |
| #1 p. 12, #2 p. 50 | 1.0 | 0.5 | 0.48 |
| no relevant page | 0.0 | 0.0 | 0.00 |

Recall is identical in the first three rows; MRR cannot tell a related page at #1
from an expected one; only nDCG sees both grade and position.

**Metric reference.**

| Metric | Question it answers | Computed as | Blind spot |
|---|---|---|---|
| Recall@k | Did the expected pages appear? | expected pages found / expected pages total | ignores order and related pages |
| MRR@k | How fast is the first useful page? | mean `1/rank` of first grade > 0 | ignores the rest of the list and the grade |
| nDCG@k | Is the ranking right? | `Σ grade / log2(rank+1)` divided by the ideal score | page-level labels are coarse |
| Candidate recall@20 | Was the answer even in the pool? | recall on the 20 pre-rerank candidates | says nothing about ordering |

A chunk covering several labeled pages counts each page once, at its first
appearance. Neighbor expansion is excluded from ranked metrics so the comparison
stays about retrieval ordering.

**Reading the report.**

1. **Candidate recall@20** — if it is low, fix retrieval before touching the reranker.
2. **Summary** — nDCG is the headline. Compare `Hybrid` vs `Hybrid + Rerank`; the
   bootstrap CI resamples per-query deltas. If it spans 0, call it a tie.
3. **Per Query** — find the misses and regressions. That table is where fixes come from.

**Caveats.**

- Don't tune against all 108 cases — hold some out.
- Don't call a small positive delta a win if the CI spans 0.
- A "hit" means the right *page*, not necessarily the right sentence.
- `Hybrid + Rerank` is the full pipeline on the same candidates, not a separate retriever.

## Cheat sheet: what helps with what

| Piece | Helps with |
|---|---|
| Global recursive chunking | consistent token-sized chunks without page-edge cuts |
| Page ranges + `chunk_index` | citations, neighbor lookup, document ordering |
| Harrier embeddings | semantic/paraphrase retrieval |
| BM25 FTS | exact and rare keyword matches |
| RRF | combining two incomparable ranked lists cheaply |
| Cross-encoder rerank | precise ordering of top candidates |
| Neighbor expansion | surrounding rule context around the best hits |
| LLM (`ask`) | turns retrieved context into a cited answer |

## Code map

| File | Role |
|---|---|
| `src/rule_proof/cli.py` | Typer CLI: `ingest`, `query`, `ask`, `eval`, `--version` |
| `src/rule_proof/ingest/pdf.py` | Generic `pypdf` page text extraction |
| `src/rule_proof/ingest/pages.py` | Join pages + map character offsets to page ranges |
| `src/rule_proof/ingest/chunking.py` | Chonkie recursive token-budgeted chunking |
| `src/rule_proof/ingest/pipeline.py` | Ingestion orchestration |
| `src/rule_proof/retrieval/embeddings.py` | Harrier wrapper: document and query encoding |
| `src/rule_proof/store.py` | LanceDB schema, write, FTS index creation |
| `src/rule_proof/retrieval/query.py` | Hybrid search, reranking, and neighbor expansion |
| `src/rule_proof/retrieval/reranker.py` | Local cross-encoder query-chunk reranker |
| `src/rule_proof/llm.py` | OpenAI-compatible LLM client + prompt formatting |
| `src/rule_proof/video.py` | `ffmpeg` frame extraction + image data URLs |
| `src/rule_proof/settings.py` | Environment/`.env` settings for the LLM endpoint |
| `src/rule_proof/eval.py` | Retrieval eval loading, graded metrics, bootstrap CI, runner |
| `evals/nfl_rulebook.yaml` | Labeled NFL rulebook queries + graded expected/related pages |

## Usage

Place source PDFs under `data/` (gitignored).

```bash
# Ingest a rulebook PDF
uv run rule-proof ingest data/rulebooks/2026-NFL-Rulebook-Text.pdf

# Search: rerank 20 candidates, keep top 5, expand neighbors of top 2
uv run rule-proof query "hip-drop tackle" --candidates 20 --limit 5 --neighbor-hits 2

# Ask the LLM using the same retrieved context
uv run rule-proof ask "What makes a facemask tackle a foul?"

# Ask about a clip using retrieved context + the video in one call
uv run rule-proof ask "Was there a foul on this play?" --clip data/clips/clip1.mp4

# Evaluate Hybrid vs Hybrid + Rerank on the labeled query set
uv run rule-proof eval
```

## Current limits / next steps

- **No multi-turn chat/agent layer yet** — `ask` is a single question → answer
  call; Agno/chat history can be added later if needed.
- **No OCR/layout parsing** — text-layer PDFs only.
- **Single corpus** — re-ingesting overwrites the table; no multi-document
  append/upsert.
- **No parent/section expansion** — neighbor expansion is a generic ±1 window.
- **Chunk size not tuned** — 512 is a baseline; use the eval set before changing it.
- **Small single-document eval set** — 108 NFL rulebook queries covering rule
  definitions, buried details, penalties, and multi-page procedures; expand it as
  more documents and failure cases are added. Retrieval-only (no LLM answer judge).
