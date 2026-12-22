# LLM Gateway Design Doc v1

A shared, OpenAI-compatible LLM gateway so ~20 internal apps call one endpoint instead of each provider directly, giving the platform team one place for keys, rate limits, cost and failover.

## At a glance

- **Who uses it:** about 20 internal apps, built by a dozen product teams, that already call LLMs.
- **Why:** today each team manages its own keys, limits and spend. One team can starve the others, an outage takes everyone down, and nobody sees the total cost. The gateway is one front door that fixes all three.
- **How much traffic:** about 1 million requests a day, peaking around 50 per second; about 1.5 billion tokens a day, roughly $685 a day before smart routing.
- **Gateway overhead target:** the gateway itself adds under 15 ms (p95) on top of the model's own time.

## Context and goals

About a dozen internal product teams already call model APIs (Groq, Gemini, and others) directly. Each team manages its own keys, handles its own rate limiting, and no one can see or control total spend. When one team's batch job exhausts a shared quota, other teams' live requests fail; when an upstream provider has an outage, nothing fails over.

The gateway is one OpenAI-compatible endpoint that every app calls instead. Callers change only the base URL. The gateway owns authentication, per-tenant rate limits and quotas, request logging, failover, and (in later sprints) routing and scheduling.

**Sprint 1 goal:** this design doc passes review, and the repo skeleton plus CI are in place. No gateway logic is built yet. The first real caller, Meridian, comes online by the end of Phase 1 (Session 5).

## User stories

1. As an **app developer**, I point my OpenAI client at the gateway's base URL and my existing code works unchanged, so I can adopt it in an afternoon.
2. As an **app developer**, I get a stable OpenAI-compatible response (streaming and non-streaming) regardless of which provider served it, so I never write provider-specific code.
3. As an **app developer**, when my request fails I get a clear, uniform error (status + code + message), so I can handle it without reading provider docs.
4. As a **platform engineer**, every call carries a per-tenant API key, so I can tell which app made which request.
5. As a **platform engineer**, I set a rate limit and a monthly token quota per tenant, so one team's batch job cannot starve another team's live traffic.
6. As a **platform engineer**, every request is logged with tenant, model, token counts, and latency, so I can report cost and usage per team.
7. As a **FinOps owner**, I can see total and per-tenant spend, so I can set budgets and show where money goes.
8. As an **on-call engineer**, when one provider is down the gateway fails over to another, so callers stay up (Phase 1 target).

## Non-functional requirements

| Area | Requirement | Why |
| --- | --- | --- |
| Latency (gateway overhead) | Added overhead excluding model time: p50 < 5 ms, p95 < 15 ms | The gateway must be a thin layer; the model dominates total time |
| Availability | 99.9% monthly for the gateway itself; survive any single provider outage via failover | One shared dependency cannot become a new single point of failure |
| Throughput | Handle the estimated peak QPS (below) with headroom of ~2x | Absorb bursts without queueing live requests |
| Compatibility | Drop-in OpenAI `/v1/chat/completions`, streaming and non-streaming | Callers adopt with only a base-URL change |
| Multi-tenancy | Per-tenant API keys, rate limits, and monthly token quotas | One tenant cannot degrade another |
| Observability | Log tenant, model, input/output tokens, latency, and time to first token per call | Required for cost reporting and the numbers we report each sprint |
| Security | Keys stored hashed; provider keys never exposed to callers | A leaked gateway key must not leak provider keys |
| Cost | Measurable per tenant; routing/batch cut it in later phases | Cost control is a core reason the gateway exists |

These are v1 targets for a design review, not SLAs; they will be validated with load tests in Phase 4.

## Capacity estimation

A transparent model for 20 connected apps. Every number below follows from these assumptions, so the review can push on the assumptions, not the arithmetic.

| Assumption | Value |
| --- | --- |
| Connected apps | 20 |
| Requests per app per day (avg) | 50,000 |
| Total requests per day | 1,000,000 |
| Peak factor (vs 24h average) | 4x |
| Avg tokens per request | 1,000 in + 500 out = 1,500 |
| Large-model rate (gpt-oss-120b) | $0.33 in / $0.71 out per M tokens |
| Small-model rate (gpt-oss-20b) | $0.17 in / $0.36 out per M tokens |

Rates are from [Groq's model page](https://console.groq.com/docs/models), checked 2026-12-21.

**Peak QPS.** 24h average = 1,000,000 / 86,400 ≈ 11.6 req/s. At a 4x peak factor, **peak ≈ 46 req/s, round to ~50 QPS**. Design for ~100 QPS (2x headroom).

**Daily token volume.** 1,000,000 req × 1,500 tokens = **1.5 billion tokens/day** (~1.0B input, ~0.5B output).

**Cost.**

- All traffic on the large model: 1,000M × $0.33/M + 500M × $0.71/M = **~$685/day (~$20,600/month)**.
- All traffic on the small model would cost ~$350/day, so routing ~70% of traffic to it costs 0.7 × $350 + 0.3 × $685 = **~$450/day (~$13,500/month)**.

The ~$7k/month gap (about 34%) is the business case for the routing work in Phase 2.

**What the numbers mean for the design**

- ~50 QPS is small, so one service can carry it. Running several copies is for availability, not scale.
- If a call takes ~5 s, about 250 requests are in flight at peak. The gateway mostly waits, so it must be async.
- 1.5B tokens/day averages ~1M tokens/minute, above the 250K/minute Groq lists for one model on its Developer plan. Provider quota is the real bottleneck, which is why rate limiting, several providers and scheduling matter.
- At ~1 KB per log row (no prompt text), logs grow ~1 GB/day, ~365 GB/year. A single Postgres is enough; no sharding.

> **Reported numbers (for the sprint):** peak ~50 QPS (design for 100) · ~1.5B tokens/day · ~$685/day baseline, ~$450/day with routing.

## Interface

**One endpoint, OpenAI-compatible:** `POST /v1/chat/completions`. Request and response match the OpenAI schema so existing clients work unchanged.

**Why OpenAI-compatible.** Every major SDK and tool already speaks it, so callers adopt by changing the base URL and nothing else. It is the de-facto standard, so new providers can be adapted to it behind the gateway. The cost is that we are bound to its request/response shape, which is an acceptable trade for zero-friction adoption.

**Request (the fields we support in v1).**

```http
POST /v1/chat/completions
Authorization: Bearer <tenant_api_key>
Content-Type: application/json

{
  "model": "gpt-oss-120b",
  "messages": [{"role": "user", "content": "..."}],
  "temperature": 0,
  "max_tokens": 500,
  "stream": false
}
```

**Response (non-streaming)** matches OpenAI: `choices[].message.content`, `finish_reason`, and a `usage` block with `prompt_tokens` / `completion_tokens` / `total_tokens`. **Streaming** (`stream: true`) returns `text/event-stream` with `data:` chunks ending in `data: [DONE]`.

**Auth.** `Authorization: Bearer <key>`; each key maps to one tenant. Keys are stored hashed. Provider keys live only in the gateway and are never returned to callers.

**Errors** use a uniform OpenAI-style body `{"error": {"type", "code", "message"}}` with the right HTTP status: 401 bad key, 429 rate limit or quota (with `Retry-After`), 400 bad request, 502/503 upstream failure after retries.

## Architecture

Every request takes the same path through the gateway. Later sprints add caching, routing and scheduling as stages in this same pipeline.

```mermaid
flowchart LR
    caller[Caller] --> auth
    subgraph gateway["Gateway (FastAPI)"]
        auth[Auth] --> rate["Rate + quota"] --> router[Router] --> adapter[Adapter]
    end
    adapter --> groq[Groq]
    adapter --> gemini[Gemini]
    adapter --> ollama[Ollama]
    rate -->|counters| redis[("Redis")]
    gateway -->|log every call| postgres[("Postgres + pgvector")]
```

Auth checks the tenant key, rate + quota enforces per-tenant limits (counters in Redis), the router picks a model, and the adapter translates to the chosen provider and back to OpenAI format. Every call is logged to Postgres.

**Components:** Gateway API (FastAPI) · Redis (rate counters, cache) · Postgres + pgvector (tenants, keys, request logs, and later semantic cache) · provider adapters (Groq, Gemini, Ollama).

## Open questions and the most uncertain assumption

**Most uncertain assumption:** the request volume. 50,000 requests/app/day is a guess with no production data behind it; real traffic could be 5x lower or higher, and that moves peak QPS, token volume and cost by the same factor. The overhead target (p95 < 15 ms) does not depend on it; the dollar figures are the soft part. Plan: confirm with Meridian's real traffic once it connects in Phase 1, and revise.

**Open questions for review**

- Average tokens per request (1,500) is also a guess. Do any known workloads skew long (RAG with big contexts) or short (classification)?
- Do we need request-body size limits or max_tokens caps in v1, to bound a single request's cost?
- Which model is the default when a caller does not pin one?
- Is 99.9% the right availability target, or do some callers need more?
