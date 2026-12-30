# rule-proof

**Upload a play. Ask a rules question. Get a verdict backed by the official rulebook — with page citations, sampled evidence frames, and a shareable HTML report.**

![Clip review flow ending in a cited HTML report](docs/report-flow.gif)

`rule-proof` is a local-first RAG app for football play review. It ingests the
official rulebook PDF into a local LanceDB store, runs an Agno workflow over
sampled clip frames, and returns a verdict grounded in retrieved rule text with
citations. It ships as a Streamlit UI backed by a local AgentOS API, plus a
chat-based rule expert.

---

## Highlights

- **Clip review** — upload a short clip, pick a question, and get a verdict with
  reasoning, sampled evidence frames, and rulebook citations.
- **Rule expert** — chat with a rulebook-grounded agent that cites page numbers.
- **Hybrid retrieval** — local vector + keyword search, cross-encoder reranking,
  and neighbor-chunk expansion.
- **Local-first** — rulebook storage and retrieval stay on your machine; only
  model calls go to OpenRouter.

## How it works

```mermaid
flowchart LR
    PDF["Rulebook PDF"] --> Ingest["Ingest: chunk + embed"] --> DB[("LanceDB")]
    DB --> Retrieval["Retrieve + rerank"]

    Clip["Clip + question"] --> UI["Streamlit UI :8501"]
    UI -->|HTTP| API["AgentOS API :7777"]
    API --> Workflow["Clip-review workflow"]
    API --> Expert["Rule-expert agent"]

    Workflow --> Preprocess["Video preprocessing"]
    Preprocess --> Observer["Clip observer"]
    Observer --> Planner["Query planner"]
    Planner --> Retrieval
    Retrieval --> Verdict["Verdict agent"]
    Verdict --> Result["Cited verdict + evidence"]
    Expert --> Retrieval
```

1. The rulebook PDF is split into page-aware chunks and embedded into LanceDB.
2. Frames from the selected clip window are sampled and sent to the **clip
   observer**.
3. The **query planner** turns what happened into rulebook search queries.
4. Relevant rules are retrieved, reranked, and passed with the clip facts to the
   **verdict agent**.
5. The result includes a verdict, reasoning, citations, and evidence frames.

---

## Quick start

**Requirements**

- Python 3.14
- [uv](https://docs.astral.sh/uv/)
- An [OpenRouter](https://openrouter.ai/) API key
- The official 2026 NFL Rulebook PDF

### 1. Install dependencies

```bash
uv sync
```

### 2. Add the rulebook PDF

Download the official 2026 NFL Rulebook from
[NFL Football Operations](https://operations.nfl.com/the-rules/nfl-rulebook/)
and save it to the default path:

```text
data/rulebooks/ops-2026-NFL-Rulebook-FINAL.pdf
```

The PDF is gitignored — do not commit it. To store it elsewhere, change
`ingest.pdf_path` in [`config.yaml`](config.yaml) or set `INGEST_PDF_PATH`.

### 3. Add your API key

```bash
cp .env.example .env
```

Then edit `.env`:

```bash
LLM_API_KEY=sk-or-...
```

That is the only required environment setting.

### 4. Run the app

```bash
uv run rule-proof
```

Open **<http://localhost:8501>**. Ctrl-C stops the backend and UI together.

> **First run:** the app ingests the rulebook PDF into `data/lancedb` and
> downloads the local embedding and reranker models from Hugging Face. This can
> take a few minutes. After that, retrieval stays local.

> **Performance note:** this project was primarily developed and tested on a
> machine with an NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM). It still runs
> on CPU-only machines, but local embedding and reranking — and first-time
> ingestion — can be much slower there. On slower CPUs, retrieval plus model
> calls can approach the configured timeouts (`llm.*.timeout_seconds` and
> `agentos.timeout_seconds` in `config.yaml`); raise them if needed.

---

## Using the app

### Clip review

Upload an MP4, MOV, or WebM clip, crop to the action window (max 15 seconds),
pick a preset question, and review:

- the verdict and concise reasoning
- cited rulebook pages
- sampled evidence frames
- a downloadable HTML report

### Rule expert

![Rule expert chat flow](docs/rule-expert-flow.gif)

Ask rules questions in a chat backed by the rulebook. Answers include page
citations, and chat memory stays within the current conversation until you
start a **New chat**.

`uv run rule-proof` starts the AgentOS backend on `127.0.0.1:7777` and the
Streamlit UI on port `8501`; the UI talks to the backend over HTTP.

---

## Configuration

The repo ships with [`config.yaml`](config.yaml), the configuration this app was
built and tested with. Most settings live there — change it at your discretion
(models, temperatures, paths, limits, ports, etc.). The Pydantic schema in
`src/rule_proof/settings.py` validates values on startup.

`LLM_API_KEY` belongs in `.env` (gitignored) or the environment.
`LLM_MAX_RETRIES` defaults to `0` and can be set in the environment or added
under `llm:` in `config.yaml`.

**Precedence:** environment variables > `.env` > `config.yaml`.

Each YAML section maps to a settings group and an environment prefix. A field
like `llm.timeout_seconds` becomes `LLM_TIMEOUT_SECONDS`; nested agent fields
use `__`, like `LLM_CLIP_OBSERVER__MODEL`. Override one value without editing
`config.yaml`:

```bash
RETRIEVAL_DB_PATH=data/my-lancedb AGENTOS_PORT=8888 uv run rule-proof
```

<details>
<summary>All settings</summary>

### LLM (`llm:` / `LLM_*`)

Requests go to OpenRouter through Agno's OpenRouter model. Each agent has its
own block with `model`, `temperature`, and optional `reasoning` (`default`,
`off`, `low`, `medium`, `high`; omitted means no reasoning override):

| Agent block | What it runs | Env prefix for its keys |
|---|---|---|
| `clip_observer` | Watches sampled clip frames (model must accept images) | `LLM_CLIP_OBSERVER__*` |
| `clip_query_planner` | Turns clip facts into rulebook search queries | `LLM_CLIP_QUERY_PLANNER__*` |
| `clip_verdict` | Produces the cited verdict from facts + rule context | `LLM_CLIP_VERDICT__*` |
| `rule_expert` | Answers rulebook chat questions | `LLM_RULE_EXPERT__*` |

Shared LLM settings:

| YAML key | Env override | Purpose |
|---|---|---|
| — | `LLM_API_KEY` | OpenRouter API key (required) |
| `max_retries` | `LLM_MAX_RETRIES` | Retries for failed model requests (default `0`) |

Each agent block also accepts `timeout_seconds`.

### Retrieval (`retrieval:` / `RETRIEVAL_*`)

| YAML key | Env override | Purpose |
|---|---|---|
| `db_path` | `RETRIEVAL_DB_PATH` | Local LanceDB store directory |
| `limit` | `RETRIEVAL_LIMIT` | Ranked rule chunks kept per request |
| `candidate_limit` | `RETRIEVAL_CANDIDATE_LIMIT` | Hybrid-search candidates per query |
| `neighbor_hits` | `RETRIEVAL_NEIGHBOR_HITS` | Top hits expanded with adjacent chunks |
| `embedding_model` | `RETRIEVAL_EMBEDDING_MODEL` | Embedding model ID |
| `reranker_model` | `RETRIEVAL_RERANKER_MODEL` | Cross-encoder reranker ID |
| `embedding_batch_size` | `RETRIEVAL_EMBEDDING_BATCH_SIZE` | Batch size for embedding requests |
| `reranker_batch_size` | `RETRIEVAL_RERANKER_BATCH_SIZE` | Batch size for reranker predictions |

### Video preprocessing (`video_preprocessing:` / `VIDEO_*`)

| YAML key | Env override | Purpose |
|---|---|---|
| `max_window_seconds` | `VIDEO_MAX_WINDOW_SECONDS` | Maximum review window (capped at 15) |
| `analysis_fps` | `VIDEO_ANALYSIS_FPS` | Target analysis FPS cap |
| `selection_fps` | `VIDEO_SELECTION_FPS` | Steady frame sampling rate |
| `observer_image_max_width` | `VIDEO_OBSERVER_IMAGE_MAX_WIDTH` | Max image width sent to the observer |
| `evidence_image_max_width` | `VIDEO_EVIDENCE_IMAGE_MAX_WIDTH` | Max image width for returned evidence frames |

### Rule expert (`rule_expert:` / `RULE_EXPERT_*`)

| YAML key | Env override | Purpose |
|---|---|---|
| `tool_call_limit` | `RULE_EXPERT_TOOL_CALL_LIMIT` | Maximum tool calls per rule-expert run |
| `num_history_runs` | `RULE_EXPERT_NUM_HISTORY_RUNS` | Prior chat runs included in context |

### Ingestion (`ingest:` / `INGEST_*`)

| YAML key | Env override | Purpose |
|---|---|---|
| `pdf_path` | `INGEST_PDF_PATH` | Rulebook PDF to ingest |
| `title` | `INGEST_TITLE` | Title stored with the document |
| `chunk_size` | `INGEST_CHUNK_SIZE` | Maximum tokens per chunk |

The app ingests the PDF automatically when the local tables are missing.
Re-ingesting via `rule_proof.ingest.pipeline.ingest_pdf` replaces the local
store.

### Backend (`agentos:` / `AGENTOS_*`)

| YAML key | Env override | Purpose |
|---|---|---|
| `port` | `AGENTOS_PORT` | Local AgentOS/backend port |
| `timeout_seconds` | `AGENTOS_TIMEOUT_SECONDS` | UI timeout for a workflow run |

The UI always connects to the backend on `127.0.0.1` at `AGENTOS_PORT`.

### Evaluation (`eval:` / `EVAL_*`)

Thresholds used by `rule-proof-eval`:

| YAML key | Purpose |
|---|---|
| `retrieval_min_ndcg` | Minimum mean nDCG for RRF and rerank |
| `retrieval_min_recall` | Minimum mean expected-page recall |
| `retrieval_min_mrr` | Minimum mean MRR |
| `retrieval_min_candidate_recall` | Minimum pre-rerank candidate recall |
| `retrieval_failure_min_recall` | Per-case recall floor reported as a failure |
| `retrieval_failure_min_ndcg` | Per-case nDCG floor reported as a failure |
| `clip_min_verdict_accuracy` | Minimum clip verdict-label accuracy |
| `clip_min_citation_recall` | Minimum clip reason citation recall |
| `clip_min_frame_alignment` | Minimum evidence-frame alignment rate |
| `rule_expert_min_pass_rate` | Minimum rule-expert eval pass rate |
| `rule_expert_min_citation_recall` | Minimum rule-expert citation recall |

</details>

---

## AgentOS API

While the app is running, the backend exposes the AgentOS API on
`http://127.0.0.1:7777` (or `AGENTOS_PORT`).

**Clip review**

```bash
curl -X POST http://127.0.0.1:7777/workflows/clip-review/runs \
  -F 'message={"question":"Should there have been a penalty?","clip_path":"/abs/path/clip.mp4"}' \
  -F stream=false
```

Add optional `start_seconds` and `end_seconds` fields to review a cropped
window (max 15 seconds).

**Rule expert chat**

```bash
curl -X POST http://127.0.0.1:7777/agents/rule-expert/runs \
  -F 'message=What makes a catch complete?' \
  -F session_id=session-1 \
  -F stream=false
```

---

## Evaluation

Run the evaluation suites with thresholds from `eval:` in
[`config.yaml`](config.yaml):

```bash
uv run rule-proof-eval --only retrieval
uv run rule-proof-eval --only clip
uv run rule-proof-eval --only rule-expert
uv run rule-proof-eval
```

The CLI exits nonzero when a configured threshold fails and supports `--json`
for machine-readable output.

- **Retrieval** (`evals/nfl_rulebook.yaml`): offline/local graded nDCG,
  expected-page recall, MRR, candidate recall, and RRF-vs-rerank comparison
  across the rulebook pages.
- **Clip review** (`evals/clip_review.yaml`): live-LLM smoke gate over the 4
  local clips — verdict-label match, citation precision/recall, and
  evidence-frame alignment. With `clip_min_verdict_accuracy: 0.80`, one miss
  fails the suite; this is not a statistical benchmark.
- **Rule expert** (`evals/rule_expert.yaml`): live-LLM suite checking citation
  precision/recall/validity, heuristic case-insensitive required-term matching,
  and heuristic abstention detection on unanswerable questions. Each question
  uses a fresh agent, so multi-turn chat memory is not evaluated.

Citation checks require bracketed citations such as
`[2026 NFL Rulebook p. 33]` or `[2026 NFL Rulebook pp. 33-35]`, and validate
cited pages against the ingested rulebook in LanceDB. Clip eval cases point at
the local clips under `data/clips/` (not committed). Update
`evals/clip_review.yaml` whenever you add or relabel a test clip. No LLM judge
is used.

---

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Browser UI tests use Playwright and skip when Chromium is unavailable; install
the browser with `uv run playwright install chromium`.

### Project structure

```text
src/rule_proof/
  agents/        Agno agents and structured output models
  workflows/     Clip-review workflow
  retrieval/     LanceDB hybrid retrieval, embedding, and reranking
  ingest/        Rulebook PDF ingestion and chunking
  services/      LLM, video, and storage helpers
  ui/            Streamlit app, HTML report builder, and theme
  eval/          Evaluation suites and CLI
evals/           YAML evaluation cases and thresholds
tests/           Unit and UI browser tests
docs/            Demo GIFs
config.yaml      Default configuration
```

### Repository hygiene

Do not commit `*.pdf`, video clips, `.env`, credentials, or local files under
`data/`. Rulebook pages, clips, and retrieval indexes stay local; only model
requests are sent to OpenRouter.

---

## License

Licensed under the [Apache License 2.0](LICENSE). Copyright 2026 Noah Hammoud.

*Not affiliated with or endorsed by the NFL. The rulebook PDF is not
redistributed here — download it from the official source above.*
