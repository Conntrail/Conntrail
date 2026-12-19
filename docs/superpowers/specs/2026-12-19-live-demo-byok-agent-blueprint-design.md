# Live demo: mandatory bring-your-own-key + agent blueprint builder

Date: 2026-12-19
Status: Proposed (awaiting approval)
Size: Small-to-medium (demo service + live page + tests/docs)

## Intent and why

The live demo at `conntrail.ibzie.dev/live.html` should let a LinkedIn visitor
run the real Conntrail SDK on their own agent, not only the built-in support
router, without the project paying for model calls.

1. Make bring-your-own-key (BYOK) mandatory: no server key, no free trial, no
   cap. The visitor chooses a provider and pastes their key. Each provider row
   carries a **Get Key** link to the provider console.
2. Replace the single hard-coded support router with an **agent blueprint**:
   the visitor picks a preset or edits their own (name, role, route definitions,
   instructions, model, sample messages), previews the node -> routes diagram,
   and runs the real analysis on one message.
3. Add a small contact CTA ("Want this wired into your own agent? Get in
   touch") linking to `contact.html` / `hello@ibzie.dev`.

## Approaches considered

1. **Agent blueprint (picked):** preset gallery + editable blueprint with
   routes, instructions, model and sample messages. Run one node through the
   real SDK. Fits the "configure an agent" story without turning into a graph
   IDE.
2. **Mini flow builder:** 2-3 connected nodes, pick which node to measure. More
   visibly a builder, but more UI/service scope and dilutes the single-decision
   story.
3. **Code scratchpad:** visitor writes a node function in a sandbox. Maximum
   freedom, unsafe/heavy for a public demo, fragile.

## Goals

- Every `/api/analyse` call requires `api_key`, `provider`, `model` and an
  `agent` blueprint. Missing key is a validation error.
- Providers: Anthropic (Claude), OpenAI, Groq, OpenRouter, Google (Gemini).
  Each has a label, default model, key prefix hint, and Get Key URL.
- Visitor can select one of four presets (support router, lead qualifier,
  moderation triage, ticket dispatcher) or edit a custom blueprint:
  name, role, 2-6 routes (id + one-line description), instructions, model,
  sample messages (click to fill the message box).
- The blueprint preview shows the node and its routes, so the configured agent
  is visible before running.
- The service runs the real SDK path: 1 ContrastGenerator call + 4 node runs
  using `make_router_node(llm, blueprint=...)`; returns the existing
  TraceRecord-shaped payload plus `agent_name`, `candidate_routes`, `provider`,
  `model`.
- The output pane shows the agent name and routes alongside the existing
  entropy gauge, variant table, attribution, counterfactual and analysis
  overhead.
- A small contact CTA appears below the demo.

## Non-goals / anti-goals

- No arbitrary visitor code execution, no sandbox, no multi-node graph.
- No batch/multi-message runs (each run uses the visitor's key for typically 5
  model calls).
- No key storage: never in localStorage/sessionStorage/cookies, never logged, no
  server env fallback. Key lives in memory for the request only.
- Never show a frozen fixture as if it were a live run. The page starts with an
  empty output state; an explicit "Show a frozen example" button may load a
  labelled frozen example without a key.
- Do not change the SDK packages in `src/`; this is demo-service + site work.

## Design

### Backend (`demo/service/`)

- `models.py`: replace the free-model/trial logic with a provider registry and
  explicit-key LangChain builders:
  - `PROVIDERS`: id, label, default_model, key_prefix, get_key_url.
  - `build_chat_model(provider, model, api_key, max_tokens=...)`:
    Anthropic `ChatAnthropic(api_key=...)`, OpenAI `ChatOpenAI(api_key=...,
    stream_usage=True)`, Groq `ChatGroq(api_key=...)`, OpenRouter
    `ChatOpenAI(api_key=..., base_url="https://openrouter.ai/api/v1",
    stream_usage=True)`, Google `ChatGoogleGenerativeAI(google_api_key=...)`.
  - Defaults: Anthropic `claude-haiku-4-5-20251001`, OpenAI `gpt-4o-mini`,
    Groq `llama-3.3-70b-versatile`, OpenRouter `deepseek/deepseek-v4.1-flash`,
    Google `gemini-2.0-flash` (all editable in the UI).
- Remove `server_config`, `resolve_config`, `candidate_configs`, `FREE_MODELS`,
  `FREE_FALLBACKS`, and `NoProviderKey` trial behaviour. Delete `limits.py`
  usage from the app (no server cache, no daily cap). Keep CORS and optional
  Turnstile verification.
- `router.py`:
  - `AgentBlueprint` fields: `name` (1-60), `role` (0-160), `routes` (2-6
    items `{id, description}` with `id` matching `[a-z][a-z0-9_]{0,23}` and
    unique), `instructions` (10-2000 chars).
  - `build_system_prompt(blueprint)` combines role, instructions, a generated
    route list with descriptions, and the strict "reply with ONLY one route
    id" instruction. This keeps route chips authoritative even if the
    visitor edits labels.
  - `parse_route(text, route_ids)` extracts a matching route; unparseable
    replies return `"unknown"` (the malformed-output signal).
  - `make_router_node(llm, blueprint)` returns the async node that calls the
    model and sets `route`.
- `runner.py`: `run_analysis(message, *, provider, model, api_key, agent)`
  builds the model, runs ContrastGenerator + DivergenceAnalyser, builds the
  TraceRecord with `node_id` derived from the agent name, returns the existing
  payload shape plus `agent_name` and `candidate_routes`. Cost overhead uses
  the existing price-table estimate (no free-model zeroing).
- `app.py`:
  - `POST /api/analyse` body: `{message, provider, model?, api_key, agent,
    turnstile_token?}`. `api_key` required (`min_length=8`), `provider` one of
    the five ids, `model` defaults to the provider default.
  - Validation errors -> 422; provider auth errors -> 400 with a clear
    "check your key" message; rate limits -> 429; other upstream -> 502. Never
    echo the key or log request bodies.
  - `GET /api/config` returns `{providers: [...], byok: true,
    max_message_chars: 600}` (including `get_key_url`, `default_model`,
    `key_prefix`).
  - Use Pydantic `SecretStr` for the key so it does not appear in reprs/logs.
- `presets` live in `demo/site/data/agents.json` (static, so the page renders
  even when the service is asleep):
  1. Support router (`refund`, `order_status`, `escalate`, `general`).
  2. Lead qualifier (`sales`, `nurture`, `support`, `disqualify`).
  3. Moderation triage (`allow`, `review`, `block`).
  4. Ticket dispatcher (`billing`, `technical`, `account`, `escalate`).
  Each has name, role, routes with descriptions, instructions, and 3 sample
  messages.

### Frontend (`demo/site/`)

- `live.html` layout:
  - Page head explaining: bring your own key, configure an agent, run 1
    contrast call + 4 node runs on one message.
  - **Agent blueprint** panel: preset cards, name/role inputs, route rows
    (id + description, add/remove), instructions textarea, sample message
    chips, and a node -> routes diagram preview.
  - **Model and key** panel: provider select/cards, model input (prefilled
    per provider), API key password input, **Get Key** link for the selected
    provider, privacy note ("sent only with this request, never stored or
    logged") and cost note ("uses your key for typically 5 model calls").
  - **Message + result** panel: message textarea, sample chips, Run button,
    status line; output pane starts empty with instructions and a "Show a
    frozen example" button; a submitted run replaces it.
  - Contact CTA block linking to `contact.html` and `hello@ibzie.dev`.
- `live.js`:
  - Load `data/agents.json`; render presets; switching preset loads its
    blueprint; editing fields updates the diagram and enables Run.
  - Provider switching updates default model, placeholder hint and Get Key
    link from `/api/config` (with client-side fallback metadata so the form
    still works when unreachable).
  - POST to `/api/analyse` with the blueprint, message, provider, model and
    key; render result with existing UI helpers (gauge, variant table, cost
    line), adding agent name/routes in the header.
  - No auto-loaded fixture; frozen example button loads fixture 01 via
    existing renderer and labels it "Frozen fixture example".
  - Key is only read from the input field for the request; never saved.
- `style.css`: add §24 for builder panels, preset cards, route rows, diagram,
  empty state, provider link, contact CTA; responsive <=900 / <=560.
- `_headers`: allow the demo service origin in `connect-src` (currently
  `connect-src 'self'` would block the live API on Cloudflare Pages):
  `connect-src 'self' https://conntrail-demo.onrender.com`.
- Copy stays dash-free and follows the no-overclaim rules: the analysis still
  measures one routing node's stability; the blueprint is a configuration, not
  a full agent runtime.

### Docs and tests

- Rewrite `demo/service/README.md` for BYOK + blueprint; remove trial env vars
  from `.env.example` and `demo/render.yaml`; update `demo/site/README.md`
  live-demo section and constraints.
- Unit tests (`tests/unit/test_demo_service.py`), no network:
  - provider metadata/default models/Get Key URLs;
  - blueprint validation (routes count/charset/uniqueness, instructions);
  - `build_system_prompt` includes routes and strict reply instruction;
  - `parse_route` custom routes + unknown fallback;
  - `/api/analyse` rejects missing/empty key (422) and missing blueprint;
  - `/api/analyse` happy path with runner monkeypatched (no key in response);
  - `/api/config` shape.
- Update `tests/integration/test_demo_service_live.py` to BYOK + blueprint,
  skipped unless a test key env (`DEMO_TEST_API_KEY` + `DEMO_TEST_PROVIDER`)
  is present; remove cache/free-tier assertions.
- Run full unit suite, ruff, `node --check`, dash grep, and browser screenshots
  light/dark/390px.

## Calls made (not asked, easy to change)

- Five providers include Google Gemini alongside Claude, OpenAI, Groq and
  OpenRouter.
- Model field is editable with provider defaults, rather than a fixed model
  per provider.
- Route definitions are structured rows (id + description) that are rendered
  into the prompt, so added routes are understood by the model.
- No server cache, trial key, daily cap, or per-IP quota after BYOK; keep
  optional Turnstile + CORS.
- Page opens with an empty result and an explicit frozen-example button.
