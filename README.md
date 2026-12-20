# rule-proof

Rulebook-grounded clip review and verdicts with citations.

This README is a guide to **what the system does, why each piece exists, and what
it helps with** — so future-me can come back and remember how it works.

## Setup

```bash
uv sync
```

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
- **Metadata, not boundaries** — pages are tracked as metadata on chunks; page
  boundaries do not force chunk boundaries.
- **Local models only** — Harrier for embeddings, `bge-reranker-v2-m3` for
  reranking. OpenRouter/cloud rerankers are deliberately not required.

## Pipeline at a glance

```text
Ingest:
PDF ──> extract pages ──> join into one stream ──> recursive chunk (≤512 tokens)
                                                          │
                                                          ▼
LanceDB <── embed chunks (Harrier, 1024-d) <── chunks + page ranges + chunk_index
   │
   └── FTS (BM25) index on `text` + vector column `vector`

Query:
"hip-drop tackle"
   ├── Harrier embeds query (web_search_query prompt) ──> vector search (cosine)
   └── raw query text ─────────────────────────────────> BM25 full-text search
                                                               │
                                                               ▼
                                      LanceDB RRFReranker fuses both ranked lists
                                                               │
                                                               ▼
                                      top 20 candidates (configurable)
                                                               │
                                                               ▼
                    bge-reranker-v2-m3 scores query + chunk pairs → top 5
                                                               │
                                                               ▼
          expand top 2 hits with ±1 neighbor chunks (same doc, deduped)
                                                               │
                                                               ▼
                     context chunks in document order (marked ranked/neighbor)
```

## Ingestion (`rule-proof ingest`)

### 1. Extract pages with `pypdf`

**What:** read the text layer from each PDF page.

**Why:** it is generic and dependency-light — no layout-specific or
league-specific parsing. One rulebook format should not break the pipeline for
another document.

**Limits:** scanned PDFs or complex multi-column layouts need OCR/layout-aware
parsing later; this assumes a text-layer PDF.

### 2. Join pages into one continuous stream

**What:** combine page texts with a small separator and remember the character
offset span of each page.

**Why:** page breaks are a PDF artifact, not a rule boundary. A rule or exception
can start at the bottom of one page and continue on the next. Chunking the
continuous stream lets chunks cross pages naturally instead of cutting a rule at
every page break.

### 3. Chunk globally with `RecursiveChunker`

**What:** split the joined text using Harrier's tokenizer, max `512` tokens per
chunk, recursively breaking on paragraph → sentence → word → token boundaries.

**Why:**
- **Global chunking** keeps related rule text together across page boundaries.
- **Recursive splitting** tries to end chunks at meaningful boundaries before
  falling back to hard token splits.
- **Harrier's tokenizer** means the token budget matches the embedding model and
  keeps each chunk within a predictable context size.
- **512 tokens** is a practical default for rulebook text: enough context for a
  rule, not so large that similarity gets diluted. It is a baseline to tune with
  an evaluation set later, not a proven optimum.

### 4. Record `chunk_index` and page ranges

**What:** each chunk gets:
- `chunk_index`: zero-based position within its document.
- `page_start`, `page_end`: inclusive source pages, mapped from character
  offsets in the joined text.

**Why:**
- Page ranges let results cite the real rulebook location.
- `chunk_index` lets us find previous/next chunks for neighbor expansion and
  order context in document order, without parsing `chunk_id` strings.
- Page fields are **metadata only**; they do not split chunks.

### 5. Embed chunks with Harrier

**What:** `microsoft/harrier-oss-v1-0.6b` turns each chunk into a normalized
1024-dimensional vector.

**Why:**
- Vectors capture meaning and paraphrase, so a query like "grabbing and dropping
  body weight" can match rule text that uses different wording.
- Normalized vectors make cosine similarity behave cleanly.
- Chunks are embedded as raw text (no instruction prefix) because they are the
  document/passage side of retrieval.
- Runs locally after a one-time Hugging Face download.

### 6. Store in LanceDB + build FTS index

**What:** write the `chunks` table to `data/lancedb`, then run:

```python
table.create_index("text", config=FTS())
```

**Why:**
- LanceDB gives us one local store for metadata, vectors, and full-text search.
- The FTS index creates the BM25 half of hybrid search on the `text` column.
- Re-running `ingest` overwrites the table; this is a single-corpus setup for
  now, not multi-document append/upsert.

Chunk fields:

`chunk_id`, `doc_id`, `chunk_index`, `page_start`, `page_end`, `source_file`,
`text`, `vector`.

## Querying (`rule-proof query`)

### 1. Embed the query with Harrier

**What:** encode the query with `prompt_name="web_search_query"`.

**Why:** retrieval is asymmetric — a query is a short request, a chunk is a
passage. Harrier was trained with an instruction prefix on the query side
(`Instruct: Given a web search query, retrieve relevant passages...\nQuery: `)
and raw text on the document side. Using the prompt matches that training format
and gives better query→passage matching. The prefix is internal to the embedding
call; it is not stored in chunk text.

### 2. Vector search

**What:** cosine similarity between the query vector and chunk vectors.

**Why:** finds semantic matches even when the exact words differ.

### 3. BM25 full-text search

**What:** LanceDB's FTS index scores literal keyword matches using BM25.

**Why:** BM25 is the standard keyword-ranking baseline. It rewards rare terms,
uses term frequency with diminishing returns, and normalizes for chunk length.
This catches exact terms that vectors can miss: rule names, penalty names, IDs,
and rare phrases like `hip-drop`.

### 4. Fuse vector + BM25 with RRF

**What:** LanceDB's built-in `RRFReranker` (Reciprocal Rank Fusion) merges both
ranked lists using rank position:

```text
score = Σ 1 / (rank + 60)
```

**Why:** cosine distances and BM25 scores are on different scales and are not
directly comparable. RRF needs only the ranking positions, requires no extra
model or training, and is cheap and robust. It is the default fusion method for
hybrid search — not a model reranker.

### 5. Cross-encoder rerank with `bge-reranker-v2-m3`

**What:** retrieve a wider pool (`--candidates`, default `20`), then score each
`(query, candidate chunk)` pair with local `BAAI/bge-reranker-v2-m3` and keep
the top `--limit` (default `5`).

**Why:**
- RRF gives a good candidate list, but it only compares ranked lists; it does
  not read the query and chunk together.
- A cross-encoder reads both jointly and outputs one relevance score, which
  usually improves ordering over RRF alone.
- Retrieving 20 then keeping 5 separates **recall** (wide candidate pool) from
  **precision/context budget** (small final set).
- It is a local scoring model, not a generative LLM. It does not answer or
  generate text — just scores relevance.
- `bge-reranker-v2-m3` is multilingual, handles long input, and fits comfortably
  on the local 8 GB GPU. The small `ms-marco-MiniLM-L6-v2` is a faster baseline
  if needed.

### 6. Neighbor expansion

**What:** take the top `--neighbor-hits` (default `2`) reranked hits and add
their immediate previous/next chunks (`±1`) from the same `doc_id`.

Process:
1. Build lookup conditions for the top hits' `chunk_index` ranges.
2. Do **one** filtered LanceDB query.
3. Union ranked hit IDs + neighbor IDs; a Python `set`/dict keyed by `chunk_id`
   deduplicates overlaps.
4. Keep original ranked scores for chunks that were ranked; mark newly added
   chunks `is_neighbor=True`.
5. Sort everything by document position (`source_file`, `doc_id`, `chunk_index`).

**Why:**
- A rule can be split across a chunk boundary; its exception or penalty may be
  in the neighboring chunk. Expanding context helps the future LLM see the whole
  rule instead of a fragment.
- Only expanding the **top 2** keeps context small (usually ~7–9 chunks instead
  of 15) while covering the most relevant hits.
- Expanding within the same `doc_id` prevents accidentally pulling a chunk from
  another document.
- A single batched lookup is cheap; no repeated search loop.
- Document order lets the LLM read rules continuously instead of hopping around
  by rank.
- Neighbors are marked `[neighbor]` in the CLI so it is clear which chunks were
  retrieved directly and which were added as surrounding context.

### 7. Return `SearchHit` results

Each result has:

- `chunk_id`, `doc_id`, `chunk_index`
- `source_file`, `page_start`, `page_end`
- `text`
- `relevance_score` (hybrid/RRF or reranker score; `0.0` for neighbor-only rows)
- `is_neighbor`

The CLI renders a context table plus each chunk's clean wrapped text.

**There is no LLM/verdict layer yet.** `query` returns the context chunks that
would eventually be passed to an LLM.

## Code map

| File | Role |
|---|---|
| `src/rule_proof/cli.py` | Typer CLI: `ingest`, `query`, `--version` |
| `src/rule_proof/ingest/pdf.py` | Generic `pypdf` page text extraction |
| `src/rule_proof/ingest/pages.py` | Join pages + map character offsets to page ranges |
| `src/rule_proof/ingest/chunking.py` | Chonkie recursive token-budgeted chunking |
| `src/rule_proof/ingest/pipeline.py` | Ingestion orchestration |
| `src/rule_proof/embeddings.py` | Harrier wrapper: document and query encoding |
| `src/rule_proof/store.py` | LanceDB schema, write, FTS index creation |
| `src/rule_proof/query.py` | Hybrid search, reranking, and neighbor expansion |
| `src/rule_proof/reranker.py` | Local cross-encoder query-chunk reranker |

## Usage

Place source PDFs under `data/` (gitignored).

```bash
# Ingest a rulebook PDF
uv run rule-proof ingest data/rulebooks/2026-NFL-Rulebook-Text.pdf

# Search: rerank 20 candidates, keep top 5, expand neighbors of top 2
uv run rule-proof query "hip-drop tackle" --candidates 20 --limit 5 --neighbor-hits 2
```

## Current limits / next steps

- **No LLM verdict layer yet** — query returns source context only.
- **No OCR/layout parsing** — text-layer PDFs only.
- **Single corpus** — re-ingesting overwrites the table; no multi-document
  append/upsert.
- **No parent/section expansion** — neighbor expansion is a generic ±1 window;
  true parent/section retrieval would need structure parsing.
- **Chunk size not evaluated** — 512 is a baseline; build a small eval query set
  before sweeping chunk sizes/overlap.
- **No retrieval evaluation harness yet** — useful for comparing RRF vs
  cross-encoder, candidate pool sizes, and chunk sizes.
