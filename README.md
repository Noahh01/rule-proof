# rule-proof

Rulebook-grounded clip review and verdicts with citations.

## Setup

```bash
uv sync
```

## Ingest a PDF

Place source PDFs under `data/` (gitignored), then:

```bash
uv run rule-proof ingest data/rulebooks/2026-NFL-Rulebook-Text.pdf
```

This writes the `chunks` table to `data/lancedb` with Harrier embeddings.
Chunk fields: `chunk_id`, `doc_id`, `page_start`, `page_end`, `source_file`,
`text`, `vector`. Re-running `ingest` overwrites the table.

## Query

```bash
uv run rule-proof query "hip-drop tackle" --limit 5
```

Returns the top hybrid-search hits (vector + full-text, fused with LanceDB's
RRF reranker) with source file, page range, relevance score, and text.
