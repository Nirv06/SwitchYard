# SwitchYard
A shared, OpenAI-compatible LLM gateway with multi-tenant auth, rate limiting, failover, smart model routing, and deadline-aware batch scheduling.

Sprint 1 ships only the service skeleton: a `/health` endpoint, tests, linting and CI.

## Setup (macOS)

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pre-commit install          # run ruff automatically before every commit
cp .env.example .env        # then fill in your API keys (never commit .env)
```

## Run the server

```bash
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000/health (should return `{"status": "ok"}`) or http://127.0.0.1:8000/docs for the interactive API docs.

## Test and lint

```bash
pytest -v              # run the tests
ruff check .           # lint
ruff format .          # auto-format
```

CI (GitHub Actions) runs the same lint and test steps on every pull request.

## Project layout

```
app/main.py              FastAPI app
tests/                   pytest tests
.github/workflows/ci.yml CI: lint + test on every PR
pyproject.toml           ruff and pytest settings
requirements*.txt        dependencies (runtime / dev)
```
