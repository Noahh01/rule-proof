# rule-proof

Rulebook-grounded clip review and verdicts with citations.

This README is a guide to **what each part does, what problem it solves, and
what it helps with** — so future-me can come back and remember how it works.

## Setup

```bash
uv sync
```

The first `ingest` / `query` run downloads the local embedding and reranker
models from Hugging Face; after that retrieval stays local. Clip review uses
OpenCV + Ultralytics YOLO; place the YOLO detection weights at
`data/models/yolo26s.pt` or set `VIDEO_MODEL`.

## The idea

The goal is to take a rulebook PDF and a clip/play description, find the relevant
rules, and produce a verdict with citations. The core is a local retrieval
pipeline over one rulebook store; `ask` runs the Agno clip-review workflow over that retrieval.

Design principles:

- **Local-first** — rulebooks, embeddings, reranking, and the LanceDB store stay
  on this machine; only the configured LLM endpoint is remote.
- **Text-first** — generic PDF text extraction, no NFL-specific parsers or
  regexes. The same pipeline should work for any rulebook PDF.
- **Single store** — one LanceDB `chunks` table in `data/lancedb`.
- **Metadata, not boundaries** — page fields are tracked on chunks for citation;
  page boundaries do not force chunk boundaries.
- **Local models for retrieval** — Harrier for embeddings, `bge-reranker-v2-m3`
  for reranking.

### Overview

Start here, then use the tables as a refresher.

**Summary.** Ingest turns a PDF into one local LanceDB table: page
text → joined stream → global chunks (≤512 tokens) → Harrier vectors plus page
metadata, with a BM25 index. A query runs vector search and BM25, fuses their
rankings with RRF into 20 candidates, reranks to 5 with a cross-encoder, and adds
±1 neighbor chunks around the top 2. `ask` feeds that context into the clip-review workflow. Memory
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
| 7 | Output | `SearchHit` with text, pages, score, `is_neighbor` | Feeds `query` output and clip-review context |

`ask` requires `--clip` and runs the three-agent Agno workflow over the same
retrieval. There is no multi-turn chat layer yet.

**Module map**

| Task | Files |
|---|---|
| PDF → pages / offsets | `src/rule_proof/ingest/pdf.py`, `pages.py` |
| Stream → chunks | `src/rule_proof/ingest/chunking.py`, `pipeline.py` |
| Embeddings | `src/rule_proof/retrieval/embeddings.py` |
| Store + FTS | `src/rule_proof/services/storage.py` |
| Hybrid search + rerank + neighbors | `src/rule_proof/retrieval/query.py`, `reranker.py` |
| Clip review workflow | `src/rule_proof/agents/`, `workflows/clip_review.py` |
| Retrieval metrics | `src/rule_proof/eval.py` |

**Caveats**

- RRF runs **before** the top 20; the 20 candidates are already fused.
- Page fields are metadata: a chunk can cross a page boundary.
- Reranking does not fetch new chunks; it only reorders the same 20.
- Neighbors are context, not ranked hits, and eval excludes them.
- Chunks are embedded raw; only the query gets the `web_search_query` prefix.
- Re-running `ingest` overwrites the single table; no multi-document store yet.

## Asking an LLM (`rule-proof ask`)

`ask` requires `--clip PATH` and runs the three-agent Agno clip-review workflow
over the configured OpenAI-compatible endpoint.

### Configuration

Create a `.env` file (gitignored) or export environment variables. All config is
loaded through Pydantic `Settings` (`src/rule_proof/settings.py`):

```bash
LLM_API_KEY=sk-or-...
LLM_MODEL=openai/gpt-4o-mini
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_QUERY_MODEL=...    # optional: query planner override
LLM_VERDICT_MODEL=...  # optional: verdict agent override
LLM_TEMPERATURE=0.2
LLM_QUERY_TEMPERATURE=0.3
LLM_VERDICT_TEMPERATURE=0.2
LLM_TOP_P=0.95

RETRIEVAL_DB_PATH=data/lancedb
RETRIEVAL_LIMIT=5
RETRIEVAL_CANDIDATE_LIMIT=20
RETRIEVAL_NEIGHBOR_HITS=2
RETRIEVAL_EMBEDDING_MODEL=microsoft/harrier-oss-v1-0.6b
RETRIEVAL_RERANKER_MODEL=BAAI/bge-reranker-v2-m3

VIDEO_MAX_SECONDS=30
VIDEO_MODEL=data/models/yolo26s.pt
VIDEO_DEVICE=auto
VIDEO_ANALYSIS_FPS=30
VIDEO_CONFIDENCE=0.25
VIDEO_MOTION_SMOOTHING_SECONDS=0.25
VIDEO_TRACKER=botsort.yaml
INGEST_CHUNK_SIZE=512
EVAL_PATH=evals/nfl_rulebook.yaml
EVAL_BOOTSTRAP_RESAMPLES=1000
EVAL_BOOTSTRAP_SEED=0
```

- `LLM_BASE_URL` defaults to OpenRouter.
- Change `LLM_BASE_URL` and `LLM_MODEL` to point at any OpenAI-compatible
  endpoint (local vLLM/Ollama/LM Studio, etc.) without changing code.
- `LLM_QUERY_MODEL` and `LLM_VERDICT_MODEL` override the model for Agents 2
  and 3; both fall back to `LLM_MODEL` when unset.
- Sampling defaults and low reasoning effort live in `LLMSettings`.
- CLI flags override the corresponding settings values for that command.
- `ClipReviewService` uses settings for LLM, retrieval, and video preprocessing;
  other services (`ChatModelService`, `RetrievalService`) receive their settings
  group at construction; agent builders receive only an already-built Agno model.
- `VIDEO_DEVICE=auto` chooses CUDA when available, then MPS, then CPU.
- Retrieval itself stays local.

### Run

```bash
uv run rule-proof ask "Was there a foul on this play?" --clip data/clips/clip1.mp4
```

Frames are selected with PySceneDetect shot cuts, Ultralytics GMC camera
windows and BoT-SORT person tracks from clips up to 30s. Camera-compensated
track motion and pairwise closing define activity bursts, and frames are sampled
densely across those bursts, then sent as timestamp-labeled images. Pass
`--frames-dir data/frames/clip1` to keep
the selected frames for inspection; `data/` is gitignored. The verdict prompt
tells the model to:
- use only the clip facts and retrieved rulebook context,
- cite claims like `[2026-NFL-Rulebook-Text.pdf p. 50]` using supporting pages only,
- say when the context does not establish an answer.

An Agno workflow runs three agents plus a local retrieval step:
1. **Observer** watches timestamp-labeled major frames and extracts visible facts
   (no question or rulebook).
2. **Query planner** turns those facts plus the question into 1–3 targeted rulebook
   queries.
3. **Retrieval** runs each query, merges hits with RRF, and expands neighbors.
4. **Verdict** uses the facts, retrieved rulebook context, and question to return a
   structured verdict (penalty, no penalty, or insufficient evidence) and a concise
   reason.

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
| Agno clip-review workflow (`ask`) | turns retrieved context into a cited verdict |

## Code map

| File | Role |
|---|---|
| `src/rule_proof/cli.py` | Typer CLI: `ingest`, `query`, `ask`, `eval`, `--version` |
| `src/rule_proof/ingest/pdf.py` | Generic `pypdf` page text extraction |
| `src/rule_proof/ingest/pages.py` | Join pages + map character offsets to page ranges |
| `src/rule_proof/ingest/chunking.py` | Chonkie recursive token-budgeted chunking |
| `src/rule_proof/ingest/pipeline.py` | Ingestion orchestration |
| `src/rule_proof/retrieval/embeddings.py` | Harrier wrapper: document and query encoding |
| `src/rule_proof/services/storage.py` | LanceDB schema, write, FTS index creation |
| `src/rule_proof/retrieval/query.py` | Hybrid search, reranking, and neighbor expansion primitives |
| `src/rule_proof/retrieval/service.py` | `RetrievalService`: settings-configured DB/embedder/reranker wiring |
| `src/rule_proof/retrieval/reranker.py` | Local cross-encoder query-chunk reranker |
| `src/rule_proof/retrieval/multi_query.py` | Multi-query retrieval merge (RRF) for planned queries |
| `src/rule_proof/agents/` | Agno agents: clip observer, rule-query planner, verdict |
| `src/rule_proof/workflows/clip_review.py` | Agno workflow: observe → plan queries → retrieve → verdict |
| `src/rule_proof/retrieval/context.py` | Format retrieved chunks with source/page labels |
| `src/rule_proof/services/video_processor.py` | OpenCV + YOLO major-frame selection + image data URLs |
| `src/rule_proof/settings.py` | Pydantic settings groups for LLM, retrieval, video, ingest, and eval |
| `src/rule_proof/services/llm.py` | `ChatModelService`: cached Agno chat models from settings |
| `src/rule_proof/eval.py` | Retrieval eval loading, graded metrics, bootstrap CI, runner |
| `evals/nfl_rulebook.yaml` | Labeled NFL rulebook queries + graded expected/related pages |

## Usage

Place source PDFs under `data/` (gitignored).

```bash
# Ingest a rulebook PDF
uv run rule-proof ingest data/rulebooks/2026-NFL-Rulebook-Text.pdf

# Search: rerank 20 candidates, keep top 5, expand neighbors of top 2
uv run rule-proof query "hip-drop tackle" --candidates 20 --limit 5 --neighbor-hits 2

# Run the Agno clip-review workflow (observe → plan queries → retrieve → verdict)
uv run rule-proof ask "Was there a foul on this play?" --clip data/clips/clip1.mp4

# Evaluate Hybrid vs Hybrid + Rerank on the labeled query set
uv run rule-proof eval
```

## Current limits / next steps

- **No multi-turn chat/history yet** — `ask` is single-turn; the Agno clip
  workflow does not persist sessions or history yet.
- **No OCR/layout parsing** — text-layer PDFs only.
- **Single corpus** — re-ingesting overwrites the table; no multi-document
  append/upsert.
- **No parent/section expansion** — neighbor expansion is a generic ±1 window.
- **Chunk size not tuned** — 512 is a baseline; use the eval set before changing it.
- **Small single-document eval set** — 108 NFL rulebook queries covering rule
  definitions, buried details, penalties, and multi-page procedures; expand it as
  more documents and failure cases are added. Retrieval-only (no LLM answer judge).
