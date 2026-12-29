# SwitchYard
A shared, OpenAI-compatible LLM gateway with multi-tenant auth, rate limiting, failover, smart model routing, and deadline-aware batch scheduling.

Works today: `POST /v1/chat/completions` in front of Groq and Gemini, streaming and non-streaming.

## Setup (macOS)

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pre-commit install          # run ruff automatically before every commit
cp -n .env.example .env     # then fill in your API keys (never commit .env)
```

## Run the server

```bash
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000/health (should return `{"status": "ok"}`) or http://127.0.0.1:8000/docs for the interactive API docs.

## Call a model

| `model` | Provider |
| --- | --- |
| `gpt-oss-120b`, `gpt-oss-20b` | Groq |
| `gemini-3.8-flash`, `gemini-3.5-flash-lite` | Gemini |
| `mock` | Fake answers, no key needed. Start the server with `ENABLE_MOCK_PROVIDER=1` |

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-oss-20b", "stream": true, "messages": [{"role": "user", "content": "Say hello"}]}'
```

Or point any OpenAI SDK at `http://127.0.0.1:8000/v1`. **There is no caller authentication until Sprint 3, so only run this locally.**

- **Errors** always look like `{"error": {"message", "type", "param", "code"}}`. If a provider fails after a stream has started, the error is sent as the last event and there is no `[DONE]`.
- **Every call logs one JSON line**: provider, status, tokens, `latency_ms`, and `ttft_ms` (time to first visible text, streaming only). Prompts and answers are not logged.
- **Gemini models are text only for now.** Tools, images and JSON mode return a 400 instead of being ignored.

## Measure latency

With the server running, this calls one Groq and one Gemini model 20 times each and prints the median time to first token and total latency:

```bash
python scripts/measure_latency.py
```

## Add a provider

1. Write an adapter in `app/providers/` with `complete` and `stream` (see `Provider` in `base.py`).
2. Create it in `build_providers` in `app/main.py`, with its API key in `app/config.py`.
3. Add its models to `MODELS` in `app/registry.py`.

The endpoint, error handling and call log don't change.

## Test and lint

```bash
pytest -v              # run the tests
ruff check .           # lint
ruff format .          # auto-format
```

CI (GitHub Actions) runs the same lint and test steps on every pull request.

## Project layout

```
app/main.py              FastAPI app, provider setup, error handlers
app/chat.py              POST /v1/chat/completions, streaming
app/registry.py          model name -> provider
app/providers/           adapters: groq, gemini, mock (interface in base.py)
app/errors.py            the one error format, and how provider errors map to it
app/call_log.py          tokens, latency and time to first token per call
scripts/                 latency measurement
tests/                   pytest tests (no network, no keys)
.github/workflows/ci.yml CI: lint + test on every PR
pyproject.toml           ruff and pytest settings
requirements*.txt        dependencies (runtime / dev)
```
