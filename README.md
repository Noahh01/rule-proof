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
- The official NFL Rulebook PDF (see below)

## Get the rulebook

The rulebook PDF is not included in this repository. Download the official 2026
NFL Rulebook from the NFL Football Operations site:

<https://operations.nfl.com/the-rules/nfl-rulebook/>

Save the PDF to the default path:

```text
data/rulebooks/ops-2026-NFL-Rulebook-FINAL.pdf
```

or set `INGEST_PDF_PATH` to wherever you saved it. The file is gitignored; do
not commit it. Ingestion strips front/back matter and keeps the rule pages
automatically.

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
INGEST_PDF_PATH=data/rulebooks/ops-2026-NFL-Rulebook-FINAL.pdf
RETRIEVAL_DB_PATH=data/lancedb
VIDEO_MAX_WINDOW_SECONDS=15
```

All configuration lives in `src/rule_proof/settings.py` and is loaded from `.env`
and environment variables.

The first retrieval run downloads the local embedding and reranker models from
Hugging Face. After that, retrieval stays on your machine.

## Ingest a rulebook

Start the backend once; it automatically ingests the configured PDF when the
local LanceDB tables are missing. To ingest explicitly, call
`rule_proof.ingest.pipeline.ingest_pdf` with the PDF path, `RetrievalSettings`,
`IngestSettings`, and the document `title`. Re-ingesting replaces the local
store at `RETRIEVAL_DB_PATH` (default `data/lancedb`).

## Run the backend (AgentOS API)

Serve the clip-review workflow and rule-expert agent through AgentOS:

```bash
uv run python -m rule_proof.main
```

On startup, `rule_proof.main` ingests `INGEST_PDF_PATH` (default
`data/rulebooks/ops-2026-NFL-Rulebook-FINAL.pdf`) when the local LanceDB tables
are missing. The server listens on `AGENTOS_HOST`/`AGENTOS_PORT` (default
`127.0.0.1:7777`).

Send a clip-review request as a JSON `message` with a question and a local clip
path:

```bash
curl -X POST http://127.0.0.1:7777/workflows/clip-review/runs \
  -F 'message={"question":"Should there have been a penalty?","clip_path":"/abs/path/clip.mp4"}' \
  -F stream=false
```

Add optional `start_seconds` and `end_seconds` fields to review a cropped window
(max 15 seconds). Rule-expert chat is available at
`POST /agents/rule-expert/runs` with `message`, `session_id`, and `stream=false`.

## Run the UI

Start the backend first, then run the UI:

```bash
uv run streamlit run src/rule_proof/ui/app.py
```

The UI has two modes. **Clip review** lets you upload an MP4, MOV, or WebM clip,
crop to the action window (max 15 seconds), pick a preset question, and review
the cited verdict, sampled evidence frames, and reasoning. **Rule expert** lets
you chat with a rulebook-grounded agent that answers rule questions with cited
pages; chat memory is scoped to the current conversation and New chat clears it.

Clip reviews send the question, clip path, and selected window to the AgentOS
`clip-review` workflow. Rule expert chat uses the AgentOS `rule-expert` agent
with a local rulebook search tool. Set `AGENTOS_HOST` and `AGENTOS_PORT` if the
API is not at `http://127.0.0.1:7777`.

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
| `src/rule_proof/agents/` | Agno clip agents and the rule-expert chat agent |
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
