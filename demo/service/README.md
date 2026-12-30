# Conntrail live demo service

A small FastAPI service that runs the **real Conntrail SDK** (contrast
generation + divergence analysis) on a visitor-configured routing agent
blueprint using the visitor's own provider, model and API key. It powers the
"Live demo" page on the website.

```
POST /api/analyse  {message, provider, model?, api_key, agent, turnstile_token?}
GET  /api/config   -> providers, byok flag, limits
GET  /healthz      -> liveness
```

## Why it exists

The static demo on the site is precomputed. This service lets a visitor see
Conntrail *actually run* on their own agent blueprint: 1 contrast call + 4 node
re-runs, paid with their own provider key. There is no server key, free trial,
cache or daily cap. Keys are never stored or logged; the key is held in memory
for the single request only.

## Providers

| Provider id | Label | Default model | Key prefix | Get Key |
|---|---|---|---|---|
| `anthropic` | Claude | `claude-haiku-4-5-20251001` | `sk-ant-` | https://console.anthropic.com/settings/keys |
| `openai` | OpenAI | `gpt-4o-mini` | `sk-` | https://platform.openai.com/api-keys |
| `groq` | Groq | `llama-3.3-70b-versatile` | `gsk_` | https://console.groq.com/keys |
| `openrouter` | OpenRouter | `deepseek/deepseek-v4.1-flash-1214` | `sk-or-` | https://openrouter.ai/settings/keys |
| `google` | Google Gemini | `gemini-2.0-flash` | `AIza` | https://aistudio.google.com/app/apikey |

`model` is optional in the request and defaults to the provider's default model.
Model names are editable in the UI; paid providers may charge the visitor's key
for the 5 model calls per analysis.

## Agent blueprint

```json
{
  "message": "I want a refund for an order that never arrived.",
  "provider": "openai",
  "model": "gpt-4o-mini",
  "api_key": "sk-...",
  "agent": {
    "name": "Support router",
    "role": "the routing layer of a customer-support agent",
    "routes": [
      {"id": "refund", "description": "the customer wants money back for an order"},
      {"id": "order_status", "description": "the customer asks about delivery status"}
    ],
    "instructions": "Read the customer message and decide which team should handle it."
  }
}
```

- `name`: 1-60 characters; also becomes the trace `node_id` slug.
- `role`: optional, up to 160 characters.
- `routes`: 2-6 unique entries. Route `id` must match `^[a-z][a-z0-9_]{0,23}$`;
  `description` is optional, up to 120 characters.
- `instructions`: 10-2000 characters.
- The server renders role + instructions + route list + a strict "reply with
  ONLY the route id" line into the system prompt. Unparseable replies return
  route `unknown`.

Presets (support router, lead qualifier, moderation triage, ticket dispatcher)
live in `demo/site/data/agents.json` so the page renders even when the service
is asleep.

## Run locally

```bash
PYTHONPATH=src uvicorn demo.service.app:app --host 127.0.0.1 --port 8000
```

No provider key is needed on the server. Then preview the site with
`python demo/site/dev_server.py` (port 8090) and open `/live.html`; it calls
`http://127.0.0.1:8000` automatically on localhost. Paste your own provider key
in the page to run an analysis.

## Deploy to Render (free plan)

`demo/render.yaml` is a Render blueprint. Render only auto-detects a blueprint
at the **repo root**, so either create the web service manually in the Render
dashboard with the commands below, or copy `demo/render.yaml` to the repo root
when using Blueprints.

- build: `pip install -e ".[server,openai,groq,anthropic,google]"`
- start: `uvicorn demo.service.app:app --host 0.0.0.0 --port $PORT`
- health check: `/healthz`

Environment variables:

| Variable | Purpose |
|---|---|
| `ALLOWED_ORIGINS` | comma-separated CORS origins |
| `DEMO_ANALYSIS_TIMEOUT_S` | max seconds per analysis before a clear 504 response (default 60) |
| `TURNSTILE_SECRET` / `TURNSTILE_SITE_KEY` | optional bot check |

No server provider key is configured or required. Set the deployed URL in
`demo/site/config.js` (`CONNTRAIL_DEMO_API`) and keep `demo/site/_headers`
`connect-src` in sync with that origin.

Render's free plan sleeps after 15 minutes idle (~1 min cold start), so the
first request after idle may be slow.

## Tests

- `tests/unit/test_demo_service.py` covers provider builders, blueprint
  validation, prompt rendering, route parsing, API validation and error
  mapping without network calls.
- `tests/integration/test_demo_service_live.py` runs against a real provider
  and is skipped unless `DEMO_TEST_API_KEY` is set (optionally
  `DEMO_TEST_PROVIDER`, default `openai`, and `DEMO_TEST_MODEL`).
