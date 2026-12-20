# rule-proof

Rulebook-grounded clip review and verdicts with citations.

## Setup

```bash
uv sync
```

## How it works

```text
Ingest:
PDF ──> extract pages ──> join into one stream ──> recursive chunk (≤512 tokens)
                                                          │
                                                          ▼
LanceDB <── embed chunks (Harrier, 1024-d) <── chunks + page_start/page_end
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

### Ingestion (`rule-proof ingest`)

1. **Extract** — `pypdf` reads text from each PDF page; pages are joined into one
   continuous document stream, so chunks can cross page boundaries.
2. **Chunk** — Chonkie `RecursiveChunker` splits the stream using Harrier's
   tokenizer (max 512 tokens per chunk), falling back through
   paragraph → sentence → word → token boundaries.
3. **Page ranges** — each chunk records its zero-based position in the document
   (`chunk_index`) and the inclusive pages it covers (`page_start`, `page_end`),
   derived from character offsets in the joined text.
4. **Embed** — Harrier (`microsoft/harrier-oss-v1-0.6b`) turns each chunk into a
   normalized 1024-dimensional vector. Chunks are embedded as raw text with no
   instruction prefix. Model runs locally after a one-time Hugging Face download.
5. **Store** — LanceDB table `chunks` in `data/lancedb`, plus a full-text
   (BM25) index on `text` (`table.create_index("text", config=FTS())`).

Chunk fields: `chunk_id`, `doc_id`, `chunk_index`, `page_start`, `page_end`,
`source_file`, `text`, `vector`.

Re-running `ingest` **overwrites** the whole table (single corpus for now).

### Querying (`rule-proof query`)

Hybrid search combines two retrievers and fuses their rankings:

1. **Query embedding** — Harrier encodes the query with the `web_search_query`
   prompt (`Instruct: Given a web search query, retrieve relevant passages...`).
   The instruction prefix is how Harrier was trained for asymmetric
   query→passage retrieval; chunks at ingest use raw text.
2. **Vector search** — cosine similarity between the query vector and chunk
   vectors; catches paraphrases and meaning.
3. **BM25 full-text search** — LanceDB's FTS index scores literal keyword
   matches with BM25 (term frequency, rare-term boost, length normalization);
   catches exact terms like rule names, penalties, and IDs.
4. **Fusion** — LanceDB's built-in `RRFReranker` (Reciprocal Rank Fusion) merges
   both ranked lists using rank position: `score = Σ 1 / (rank + 60)`. No extra
   model, just arithmetic.
5. **Rerank** — `BAAI/bge-reranker-v2-m3` (local cross-encoder) reads each
   `(query, candidate chunk)` pair together and outputs a relevance score. It
   scores the `--candidates` pool (default 20) and keeps the top `--limit`
   (default 5). Runs locally after a one-time Hugging Face download.
6. **Neighbor expansion** — for the top `--neighbor-hits` (default 2) ranked
   hits, fetch adjacent chunks (`±1` within the same `doc_id`), union them by
   `chunk_id`, and dedupe. This is one filtered LanceDB lookup, then everything
   is ordered by document position (`chunk_index`). Neighbors are marked
   `[neighbor]` in the CLI.
7. **Results** — each `SearchHit` carries `chunk_id`, `source_file`, page range,
   score (`neighbor` for expanded chunks), and `text`; the CLI prints them.

### Code map

| File | Role |
|---|---|
| `src/rule_proof/cli.py` | Typer CLI: `ingest`, `query`, `--version` |
| `src/rule_proof/ingest/pdf.py` | Generic pypdf page text extraction |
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

# Search chunks: rerank 20 candidates, keep top 5, expand neighbors of top 2
uv run rule-proof query "hip-drop tackle" --candidates 20 --limit 5 --neighbor-hits 2
```

## Current limits

- No OCR or layout-aware PDF parsing (text-layer PDFs only).
- No answer/verdict generation yet — query returns source chunks only.
- One table, overwritten on each ingest; no multi-document append/upsert yet.
- No parent/section expansion yet; neighbor expansion uses a fixed ±1 window
  around the top `--neighbor-hits` hits.
