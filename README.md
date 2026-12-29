# rule-proof

Rulebook-grounded clip review for NFL plays, with cited verdicts.

`rule-proof` ingests a rulebook PDF into a local LanceDB store, retrieves the
relevant rule passages for a clip, and uses an Agno workflow to produce a cited
verdict. It includes a Streamlit UI, an AgentOS API, and local ingestion and
retrieval evaluation libraries.

## Requirements

- Python 3.14
- [uv](https://docs.astral.sh/uv/)
- An OpenAI-compatible LLM endpoint and API key for clip review

## Setup

Install the core dependencies:

```bash
uv sync
```

For the Streamlit UI, install the optional UI dependencies:

```bash
uv sync --extra ui
```

Create a `.env` file (gitignored) with at least:

```bash
LLM_API_KEY=sk-or-...
LLM_MODEL=openai/gpt-4o-mini
LLM_BASE_URL=https://openrouter.ai/api/v1
```

Optional overrides:

```bash
LLM_QUERY_MODEL=...
LLM_VERDICT_MODEL=...
LLM_TIMEOUT_SECONDS=120
RETRIEVAL_DB_PATH=data/lancedb
VIDEO_MAX_WINDOW_SECONDS=15
```

All configuration lives in `src/rule_proof/settings.py` and is loaded from `.env`
and environment variables.

The first retrieval run downloads the local embedding and reranker models from
Hugging Face. After that, retrieval stays on your machine.

## Ingest a rulebook

Put rulebook PDFs and clips under `data/` (gitignored). Call
`rule_proof.ingest.pipeline.ingest_pdf` with the PDF path, `RetrievalSettings`,
`IngestSettings`, and the document `title`. Re-ingesting replaces the local
store at `RETRIEVAL_DB_PATH` (default `data/lancedb`).

## Run the backend (AgentOS API)

Serve the clip-review workflow through AgentOS:

```bash
uv run python -m rule_proof.main
```

On startup, `rule_proof.main` ingests `INGEST_PDF_PATH` (default
`data/rulebooks/2026-NFL-Rulebook-Text.pdf`) when the local LanceDB tables are
missing. The server listens on `AGENTOS_HOST`/`AGENTOS_PORT` (default
`127.0.0.1:7777`).

The API exposes only the end-to-end `clip-review` workflow. Send its input as a
JSON `message` with a question and a local clip path:

```bash
curl -X POST http://127.0.0.1:7777/workflows/clip-review/runs \
  -F 'message={"question":"Should there have been a penalty?","clip_path":"/abs/path/clip.mp4"}' \
  -F stream=false
```

Add optional `start_seconds` and `end_seconds` fields to review a cropped window
(max 15 seconds).

## Run the UI

Start the backend first, then run the UI:

```bash
uv run streamlit run src/rule_proof/ui/app.py
```

The UI lets you upload an MP4, MOV, or WebM clip, crop to the action window
(max 15 seconds), pick a preset question, and review the cited verdict, sampled
evidence frames, and reasoning. It saves the upload and sends the question, clip
path, and selected window to the AgentOS `clip-review` workflow, which extracts
frames and returns evidence previews. Set `AGENTOS_HOST` and `AGENTOS_PORT` if
the API is not at `http://127.0.0.1:7777`.

## Evaluate retrieval

`rule_proof.eval.run_eval` scores retrieval on the labeled dataset in
`evals/nfl_rulebook.yaml` without calling an LLM.

## Project layout

| Path | Purpose |
|---|---|
| `src/rule_proof/settings.py` | Pydantic settings loaded from `.env` and environment |
| `src/rule_proof/ingest/` | PDF extraction and token-budgeted chunking |
| `src/rule_proof/retrieval/` | Hybrid search, reranking, neighbors, and eval |
| `src/rule_proof/services/` | LanceDB storage, LLM models, and video frame sampling |
| `src/rule_proof/agents/` | Agno observer, query planner, and verdict agents |
| `src/rule_proof/workflows/clip_review.py` | End-to-end clip-review workflow |
| `src/rule_proof/main.py` | Backend entry point: auto-ingest and AgentOS API |
| `src/rule_proof/ui/` | Streamlit interface |
| `evals/nfl_rulebook.yaml` | Labeled NFL retrieval evaluation cases |

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Do not commit `*.pdf`, video clips, `.env`, credentials, or local files under
`data/`.
