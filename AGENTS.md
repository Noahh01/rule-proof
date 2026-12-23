# AGENTS.md

## Project

`rule-proof` — rulebook-grounded clip review and verdicts with citations.
Local-first; the NFL rulebook is the first corpus.

## Environment & tooling

- Python **3.14**, managed with **uv** (`uv --version`, `.python-version`).
- Use `uv` only — do not use `pip`, `poetry`, or `conda`.
- Add dependencies with `uv add` / `uv add --dev`; keep `uv.lock` committed.
- Do not edit `.venv/` or `uv.lock` by hand.

## Commands

```bash
uv sync
uv run ruff check .
uv run ruff format .
uv run pytest
uv run rule-proof
```

## Python rules

- Target Python 3.14; use modern typing (`list[str]`, `X | None`). All code
  must be type-hinted (public functions, methods, and variables where helpful);
  no unexplained `Any`.
- Linters are mandatory: run `uv run ruff check .` and `uv run ruff format --check .`
  (or format with `.`) before considering work done; config lives in
  `pyproject.toml`. Do not add Black, isort, or flake8.
- Write the simplest, cleanest code that works — use the least amount of code
  necessary. No speculative abstractions, no dead code, no over-engineering.
- Do **not** put module docstrings at the top of files; keep modules clean.
- Use **Google-style docstrings** for public classes/functions; keep them
  concise (one-line summary unless `Args`/`Returns`/`Raises` are needed).
- Keep inline comments clean and concise: explain *why*, not *what*; no
  commented-out code, TODOs without context, or noise comments.
- Do not write docstrings or comments that merely restate the code.
- Follow single responsibility at every level: each file, class, and method
  should do one job. Split anything handling multiple concerns; no god files
  or god methods.
- Prefer small, typed modules; use Pydantic models at boundaries (config,
  parsed records, API results).
- Do not reinvent the wheel: use established libraries/frameworks where they
  fit instead of hand-rolling common functionality. Check existing deps first;
  get approval before adding a new dependency.
- Handle errors explicitly: raise specific exceptions; no bare `except`, silent
  failures, or swallowed errors. Use `logging` in library code; `print` only
  for CLI output.
- Add tests under `tests/` for behavior changes; use pytest.

## Architecture rules

- All application config belongs in Pydantic settings groups in
  `src/rule_proof/settings.py`; do not add per-agent config classes or duplicate
  model/endpoint/sampling defaults in agent or service modules.
- Services receive `Settings` (or a settings group) at construction and own the
  wiring for models, retrieval, and agents.
- Agent modules must not import or reconstruct `Settings`; agent builders take
  already-built Agno models only.
- Use Agno native agent steps (`Step(agent=...)`) whenever a workflow step is an
  agent; use custom executors only for non-agent work. Do not wrap agents in
  custom executor functions.
- Let Agno handle agent execution, structured output schemas, and prompt/context
  plumbing. Keep only necessary input formatting and output validation at
  service boundaries.

## Repo guardrails

- Never commit `*.pdf`, video clips, local data (`/data/`), `.env`, secrets, or
  credentials.
- Do not redistribute the rulebook PDF or rulebook videos; link to official
  sources and quote briefly.
- No NFL logos, branding, or anything implying affiliation.
- Do not download files, create folders, or scaffold outside the requested
  scope without explicit user approval.

## Workflow

- Do only what was asked; no unrequested refactors, features, or abstractions.
- Keep diffs focused; do not commit or push unless asked.
- Commit messages follow Conventional Commits: `type(scope): summary`
  (e.g. `feat(retrieval): add corpus filter`, `fix(cli): handle missing db`).
  Use `feat`, `fix`, `docs`, `refactor`, `test`, or `chore`; imperative,
  lowercase summary, <=72 chars. Add a body only to explain *why*. No AI
  attribution or `Co-authored-by` trailer unless asked.
- Preserve existing user changes; do not run destructive git commands without
  approval.
- Ask when requirements are ambiguous or an action is destructive.
- Update README/AGENTS.md when setup or commands change.
