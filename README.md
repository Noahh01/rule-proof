# rule-proof

Rulebook-grounded clip review for NFL plays, with cited verdicts.

`rule-proof` ingests a rulebook PDF into a local LanceDB store, retrieves the
relevant rule passages for a clip, and uses an Agno workflow to produce a cited
verdict. It includes a Streamlit UI, a Typer CLI, and a local retrieval
evaluation command.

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
RETRIEVAL_DB_PATH=data/lancedb
VIDEO_MAX_SECONDS=30
```

All configuration lives in `src/rule_proof/settings.py`. CLI flags override the
corresponding settings for that command.

The first retrieval run downloads the local embedding and reranker models from
Hugging Face. After that, retrieval stays on your machine.

## Ingest a rulebook

Put rulebook PDFs and clips under `data/` (gitignored). Then ingest a PDF:

```bash
uv run rule-proof ingest data/rulebooks/2026-NFL-Rulebook-Text.pdf \
  --title "2026 NFL Rulebook"
```

Re-ingesting replaces the local store at `RETRIEVAL_DB_PATH` (default
`data/lancedb`).

## Run the UI

```bash
uv run streamlit run src/rule_proof/ui/app.py
```

The UI lets you upload an MP4, MOV, or WebM clip, pick a preset question, and
review the cited verdict, sampled evidence frames, and reasoning.

## Run the CLI

Search the local rulebook store:

```bash
uv run rule-proof query "hip-drop tackle"
```

Review a clip end to end:

```bash
uv run rule-proof ask "Was there a foul on this play?" \
  --clip data/clips/clip1.mp4
```

Keep extracted frames for inspection:

```bash
uv run rule-proof ask "Is this a touchdown?" \
  --clip data/clips/clip1.mp4 \
  --frames-dir data/frames/clip1
```

Other useful commands:

```bash
uv run rule-proof --help
uv run rule-proof --version
uv run rule-proof eval
```

`eval` scores retrieval on the labeled dataset in `evals/nfl_rulebook.yaml`
without calling an LLM.

## Project layout

| Path | Purpose |
|---|---|
| `src/rule_proof/cli.py` | Typer CLI commands: `ingest`, `query`, `ask`, `eval` |
| `src/rule_proof/settings.py` | Pydantic settings loaded from `.env` and environment |
| `src/rule_proof/ingest/` | PDF extraction and token-budgeted chunking |
| `src/rule_proof/retrieval/` | Hybrid search, reranking, neighbors, and eval |
| `src/rule_proof/services/` | LanceDB storage, LLM models, and video frame sampling |
| `src/rule_proof/agents/` | Agno observer, query planner, and verdict agents |
| `src/rule_proof/workflows/clip_review.py` | End-to-end clip-review workflow |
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
