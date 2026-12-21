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

**Why it helps:** generic and dependency-light — no league-specific parsing. One
rulebook format should not break the pipeline for another document.

**Limits:** scanned PDFs or complex multi-column layouts need OCR/layout-aware
parsing later.

### 2. Join pages before chunking

**What:** combine page texts into one continuous stream, remembering each
page's character range so chunks can later be mapped back to pages.

**Why it helps:** chunking becomes **global and uniform** instead of depending on
PDF page lengths or page edges. Pages can be short or long; chunking the whole
document under one token budget avoids uneven per-page chunks and arbitrary page
cuts. Cross-page chunks are a side effect; citation mapping is done afterward
from the saved page offsets.

### 3. Chunk globally with `RecursiveChunker`

**What:** split the stream using Harrier's tokenizer, max `512` tokens per chunk,
trying paragraph/sentence/punctuation/whitespace boundaries before token splits.

**Why it helps:**
- **Global chunking** keeps chunk size consistent across the document.
- **Recursive splitting** prefers meaningful boundaries over hard cuts.
- **Harrier's tokenizer** makes the token budget match the embedding model.
- **512 tokens** is a starting baseline, not a proven optimum — tune it later
  with an evaluation set.

### 4. Store `chunk_index` and page ranges

**What:** each chunk gets its position in the document (`chunk_index`) and the
inclusive pages it covers (`page_start`, `page_end`).

**Why it helps:**
- Page ranges give citations back to the rulebook.
- `chunk_index` enables neighbor expansion and document-order sorting.
- Page fields are metadata only; they never split chunks.

### 5. Embed chunks with Harrier

**What:** `microsoft/harrier-oss-v1-0.6b` turns each chunk into a normalized
1024-dimensional vector.

**Why it helps:**
- Turns text into vectors for **semantic search** — matches meaning and
  paraphrase, not just exact words.
- Normalized vectors make cosine similarity clean and consistent.
- Chunks are embedded as raw document text; Harrier's query prompt is reserved
  for queries.

### 6. Store in LanceDB + FTS index

**What:** write the `chunks` table to `data/lancedb` and build a full-text index
on `text`.

**Why it helps:**
- One local store for metadata, vectors, and keyword search.
- The FTS index adds a **BM25** keyword retriever alongside vector search.
- Re-running `ingest` currently overwrites the table (single-corpus setup).

Chunk fields: `chunk_id`, `doc_id`, `chunk_index`, `page_start`, `page_end`,
`source_file`, `text`, `vector`.

## Querying (`rule-proof query`)

### 1. Embed the query

**What:** encode the query with Harrier using `web_search_query`.

**Why it helps:** retrieval is asymmetric — the query is a short request, the
chunk is a passage. Harrier's `web_search_query` prompt is its query-side format;
documents are embedded raw. Using the matching query format helps align the
query vector with passage vectors.

### 2. Vector search

**What:** cosine similarity between the query vector and chunk vectors.

**Why it helps:** finds semantic matches even when the wording differs.

**Limitation:** can miss exact rare tokens like rule numbers or unusual terms.

### 3. BM25 full-text search

**What:** LanceDB's FTS index scores literal keyword matches with BM25.

**Why it helps:**
- **Term frequency** rewards repeated query terms with diminishing returns.
- **IDF** boosts rare terms (`hip-drop`) over common ones (`tackle`).
- **Length normalization** stops long chunks from winning just by being long.
- Catches exact rule names, penalties, IDs, and terminology that vectors might
  blur.

**Limitation:** matches words, not synonyms or paraphrase.

### 4. Fuse with RRF

**What:** LanceDB's `RRFReranker` (Reciprocal Rank Fusion) combines the vector
and BM25 ranked lists:

```text
score(doc) = Σ 1 / (K + rank(doc))    # K = 60 in LanceDB
```

**Why it helps:**
- Cosine distance and BM25 scores are on different scales and are not directly
  comparable. RRF avoids score calibration by using **rank position only**.
- A chunk that ranks highly in both lists gets two contributions and rises.
- Cheap, no training, no extra model.
- It is **rank fusion**, not a learned reranker.

### 5. Cross-encoder rerank

**What:** retrieve `--candidates` (default `20`), then rerank down to
`--limit` (default `5`) with local `BAAI/bge-reranker-v2-m3`.

**Why it helps:**
- The embedding model is a **bi-encoder**: query and chunk are encoded
  separately, so they only meet through vector similarity.
- A **cross-encoder** reads `(query, chunk)` together and scores their
  interaction more precisely.
- Retrieving 20 candidates gives **recall**; reranking to 5 gives a small,
  precise final context.
- Runs locally on the 8 GB GPU.

**Honest note:** run `rule-proof eval` to measure whether the cross-encoder
improves ordering over RRF alone on the labeled query set.

### 6. Neighbor expansion

**What:** take the top `--neighbor-hits` (default `2`) reranked hits and add
their previous/next chunks (`±1`) from the same document, deduplicated and
ordered by document position.

**Why it helps:**
- A rule or exception can be split across chunks; neighbors give surrounding
  context so the future LLM sees more than a fragment.
- Expanding only the top 2 keeps the context small: top 5 + at most 4 neighbors.
- Same-document filtering avoids pulling chunks from another PDF.
- Union by `chunk_id` prevents duplicate chunks when top hits share neighbors.
- Document order lets the LLM read rules continuously instead of by rank.
- Neighbors are marked `[neighbor]` in the CLI.

### 7. Output

Each `SearchHit` has `chunk_id`, `doc_id`, `chunk_index`, `source_file`,
`page_start`, `page_end`, `text`, `relevance_score`, and `is_neighbor`.

**There is no multi-turn chat/agent layer yet.** `ask` performs one retrieval +
one LLM call; `query` still returns the context chunks directly.

## Asking an LLM (`rule-proof ask`)

`ask` runs the same retrieval pipeline, formats the returned chunks (source,
pages, chunk ID, text), and sends them to an OpenAI-compatible chat completions
endpoint.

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

The prompt tells the model to:
- answer only from the provided rulebook context,
- lead with the directly relevant rule and ignore loosely related text,
- cite claims like `[2026-NFL-Rulebook-Text.pdf p. 50]` using supporting pages only,
- say when the context does not establish an answer.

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

What the report shows:
- **Candidate recall@20** — whether the right pages were even in the pre-rerank
  pool. If this is low, the reranker is not the problem.
- **Summary** — nDCG@k, recall@k, and MRR@k for `Hybrid` and
  `Hybrid + Rerank`, plus the rerank − hybrid delta and a paired bootstrap 95%
  CI for the nDCG delta. `Hybrid + Rerank` is the full pipeline: it uses the same
  hybrid candidates, not a separate retriever.
- **Per Query** — expected/related pages, first relevant rank (or top miss page),
  and whether the hybrid baseline or hybrid + rerank won on nDCG.

Metrics:
- **nDCG@k** — graded ranking quality (expected = 2, related = 1), discounted by
  position and normalized against the ideal ordering. Primary ranking metric.
- **Recall@k** — fraction of expected pages covered by the top-k chunks.
- **MRR@k** — mean reciprocal rank of the first relevant chunk (`1/rank`).

Neighbor expansion is excluded from the ranked metrics so the comparison stays
about retrieval ordering.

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
