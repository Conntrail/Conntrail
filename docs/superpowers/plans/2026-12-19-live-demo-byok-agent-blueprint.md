# Live Demo BYOK + Agent Blueprint Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the live demo exclusively bring-your-own-key across five providers and let visitors run the real SDK on a preset or custom agent blueprint.

**Architecture:** The demo service drops all server-key/free-trial logic, builds explicit-key LangChain clients per provider, and accepts a validated agent blueprint (name, role, route definitions, instructions). A generic router node renders the blueprint into a system prompt and parses custom routes. The static live page loads preset blueprints, edits them with a route-diagram preview, collects provider/model/key, and displays the existing measurement UI. No SDK code in `src/` changes.

**Tech Stack:** FastAPI, Pydantic v2, LangChain chat model adapters, vanilla JS/CSS static site, vanilla HTML forms, pytest.

**Spec:** `docs/superpowers/specs/2026-12-19-live-demo-byok-agent-blueprint-design.md`

## Global Constraints

- BYOK is mandatory: `POST /api/analyse` requires an `api_key`; no server env key, free trial, cache, daily cap, or per-IP quota.
- Providers: `anthropic`, `openai`, `groq`, `openrouter`, `google`; every provider has a default model, key prefix hint, and a **Get Key** link.
- Never store or log the API key (no localStorage/cookies/server logs/response echo); use Pydantic `SecretStr` server-side.
- Blueprint: `name` 1-60 chars, `role` 0-160, `instructions` 10-2000, `routes` 2-6 with unique `id` matching `^[a-z][a-z0-9_]{0,23}$` and `description` 0-120.
- No arbitrary code execution, no multi-node graph, no batch runs. One analysis = 1 contrast call + 4 node runs.
- Site copy: no em/en dashes; no contact CTA on the live demo for now.
- Live page starts with an empty result; frozen example loads only via an explicit button and stays labelled.
- CSP `_headers` must allow the demo API origin in `connect-src`.
- Render user-entered text with `textContent` / DOM nodes, never `innerHTML`.
- No changes to `src/` packages; demo service and `demo/site/` only.

## Review Focus

- A wrong/missing provider key on submit should return a clear 400 (bad key) or 422 (missing key) without echoing the key; rate-limit -> 429; other upstream failure -> 502.
- A model reply containing an invalid route label must return route `"unknown"` and still produce an analysis payload, not crash.
- Switching presets/providers/models and adding/removing routes must keep inputs, key placeholder, Get Key link, and diagram in sync; removing below 2 or adding above 6 routes is prevented in UI and rejected by the API.
- When the demo service is unreachable, the page must still render presets, provider links, and builder fields, show a clear status on submit, and leave the frozen example explicitly labelled; no uncaught console errors.
- Key handling: key never appears in response JSON, logs, or storage; service does not print request bodies.

---

### Task 1: Provider registry and explicit-key model builders

**Files:**
- Modify: `demo/service/models.py`
- Test: `tests/unit/test_demo_service.py` (new)

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class ProviderSpec: id: str; label: str; default_model: str; key_prefix: str; get_key_url: str`
  - `PROVIDERS: dict[str, ProviderSpec]` keyed by `"anthropic"`, `"openai"`, `"groq"`, `"openrouter"`, `"google"`
  - `build_chat_model(provider: str, model: str, api_key: str, *, max_tokens: int = 1500) -> BaseChatModel`
  - `provider_configs() -> list[dict[str, str]]` returning id/label/default_model/key_prefix/get_key_url dicts
- Consumes: none from earlier tasks.

- [ ] **Step 1: Write failing tests** in `tests/unit/test_demo_service.py`:
  - `test_provider_registry_has_five_providers`: ids == five, every `get_key_url` starts `https://`, `default_model` non-empty.
  - `test_build_chat_model_passes_explicit_key_per_provider`: monkeypatch each provider class (`langchain_anthropic.ChatAnthropic`, `langchain_openai.ChatOpenAI`, `langchain_groq.ChatGroq`, `langchain_google_genai.ChatGoogleGenerativeAI`) and assert explicit key kwarg (`api_key=` for anthropic/openai/groq, `google_api_key=` for google), `temperature=0.0`, and OpenRouter uses `base_url="https://openrouter.ai/api/v1"` with `stream_usage=True`; OpenAI also has `stream_usage=True`. Assert `build_chat_model("unknown", ...)` raises `ValueError`.
- [ ] **Step 2: Run tests to verify failure**: `PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest tests/unit/test_demo_service.py -q` (expect import errors/failures). Use the repo's normal venv in CI: `pytest tests/unit/test_demo_service.py -q`.
- [ ] **Step 3: Implement `demo/service/models.py`**:
  - Remove `FREE_MODELS`, `FREE_FALLBACKS`, `_SERVER_ORDER`, `_KEY_ENV`, `NoProviderKey`, `server_config`, `resolve_config`, `candidate_configs`, `infer_provider_from_key`, `ModelConfig`.
  - Define `PROVIDERS` with:
    - anthropic: label `Claude`, default `claude-haiku-4-5-20251001`, prefix `sk-ant-`, URL `https://console.anthropic.com/settings/keys`
    - openai: label `OpenAI`, default `gpt-4o-mini`, prefix `sk-`, URL `https://platform.openai.com/api-keys`
    - groq: label `Groq`, default `llama-3.3-70b-versatile`, prefix `gsk_`, URL `https://console.groq.com/keys`
    - openrouter: label `OpenRouter`, default `deepseek/deepseek-v4.1-flash`, prefix `sk-or-`, URL `https://openrouter.ai/settings/keys`
    - google: label `Google Gemini`, default `gemini-2.0-flash`, prefix `AIza`, URL `https://aistudio.google.com/app/apikey`
  - `build_chat_model` uses lazy imports and explicit key arguments; unknown provider raises `ValueError`; OpenRouter via `ChatOpenAI(base_url="https://openrouter.ai/api/v1", stream_usage=True, api_key=api_key)`; OpenAI `stream_usage=True`.
- [ ] **Step 4: Run tests to verify pass**: `pytest tests/unit/test_demo_service.py -q` (all Task 1 tests PASS).
- [ ] **Step 5: Commit**: `git add demo/service/models.py tests/unit/test_demo_service.py && git commit -m "demo service: explicit-key provider builders"`.

### Task 2: Generic agent blueprint router

**Files:**
- Modify: `demo/service/router.py`
- Test: `tests/unit/test_demo_service.py`

**Interfaces:**
- Produces:
  - `class RouteDef(BaseModel): id: str; description: str = ""`
  - `class AgentBlueprint(BaseModel): name: str; role: str = ""; routes: list[RouteDef]; instructions: str`
  - `build_system_prompt(blueprint: AgentBlueprint) -> str`
  - `parse_route(text: str, route_ids: Sequence[str]) -> str` (returns matching id or `"unknown"`)
  - `make_router_node(llm: Any, blueprint: AgentBlueprint, *, input_key: str = "message", route_key: str = "route") -> Callable[[dict], Awaitable[dict]]`
- Consumes: none from earlier tasks.

- [ ] **Step 1: Write failing tests**:
  - `test_build_system_prompt_renders_role_routes_and_reply_rule`: blueprint with routes `billing`/`technical`; assert prompt contains role, instructions, both ids + descriptions, and `"Reply with ONLY the route id"` plus valid route list.
  - `test_blueprint_rejects_duplicate_routes_and_bad_count`: duplicate ids -> `ValidationError`; 1 route and 7 routes -> `ValidationError`; id `"Refund Now"` -> `ValidationError`.
  - `test_parse_route_matches_custom_route_and_unknown_fallback`: `parse_route("I think billing.", ["billing", "technical"]) == "billing"`; `parse_route("not sure", ["billing", "technical"]) == "unknown"`.
  - `test_make_router_node_uses_blueprint_prompt_and_custom_route`: fake async `llm.ainvoke` capturing messages, returns object with `content="technical"`; node returns `{**state, "route": "technical"}` and system message contains blueprint instructions/routes.
- [ ] **Step 2: Run tests to verify failure**: `pytest tests/unit/test_demo_service.py -q`.
- [ ] **Step 3: Implement `demo/service/router.py`**:
  - Replace fixed `ROUTES`/`SYSTEM_PROMPT`/`parse_route(text)` with the interfaces above; keep `input_key`/`route_key` parameters. Route definition rendering: `- {id}: {description}` when description non-empty, else `- {id}`. Final strict line: `Reply with ONLY the route id, in lowercase, and nothing else. Valid routes: billing, technical.`
  - `parse_route` lowercases, extracts `[a-z][a-z0-9_]*` tokens, returns first token in route_ids else `"unknown"`.
  - Node builds `[SystemMessage(content=build_system_prompt(blueprint)), HumanMessage(content=message)]` and calls `await llm.ainvoke(...)`.
- [ ] **Step 4: Run tests to verify pass**: `pytest tests/unit/test_demo_service.py -q`.
- [ ] **Step 5: Commit**: `git add demo/service/router.py tests/unit/test_demo_service.py && git commit -m "demo service: blueprint router"`.

### Task 3: BYOK runner, API contract, remove trial guard

**Files:**
- Modify: `demo/service/runner.py`, `demo/service/app.py`, `demo/service/__init__.py`
- Delete: `demo/service/limits.py`
- Test: `tests/unit/test_demo_service.py`

**Interfaces:**
- Produces:
  - `async def run_analysis(message: str, *, provider: str, model: str, api_key: str, agent: AgentBlueprint) -> dict[str, Any]`
  - `AnalyseRequest` with fields `message` (1-600), `provider: Literal[...]`, `model: str | None`, `api_key: SecretStr`, `agent: AgentBlueprint`, `turnstile_token: str | None`.
  - `POST /api/analyse` -> payload with existing TraceRecord fields + `agent_name`, `candidate_routes`, `provider`, `model`.
  - `GET /api/config` -> `{providers, byok: True, max_message_chars: 600, turnstile_site_key}`.
- Consumes: `PROVIDERS`, `build_chat_model` from Task 1; `AgentBlueprint`, `make_router_node` from Task 2.

- [ ] **Step 1: Write failing tests**:
  - `test_analyse_requires_api_key_and_agent`: POST `/api/analyse` without `api_key` -> 422; with 3-char key -> 422; without `agent` -> 422; unknown provider -> 422.
  - `test_analyse_happy_path_uses_default_model_and_hides_key`: monkeypatch `demo.service.app.run_analysis` with `AsyncMock`; POST with provider `openai`, omitted model, api_key `"sk-test-secret-123"`, valid blueprint -> 200; response has mocked payload, response text has no `"sk-test-secret-123"`, mock called with `model == PROVIDERS["openai"].default_model`, `api_key == "sk-test-secret-123"` (runner still receives raw key argument), `agent.name`.
  - `test_analyse_maps_provider_errors`: monkeypatch `run_analysis` raising an exception whose class name contains `Authentication` -> 400 and message mentions key; exception name `RateLimitError` -> 429; generic `RuntimeError` -> 502; no key in response.
  - `test_config_lists_providers_and_byok`: GET `/api/config` -> `byok is True`, provider ids five, `max_message_chars == 600`.
  - `test_healthz_ok`: GET `/healthz` -> 200 and status ok.
- [ ] **Step 2: Run tests to verify failure**: `pytest tests/unit/test_demo_service.py -q`.
- [ ] **Step 3: Implement `runner.py`**: build `llm = build_chat_model(provider, model, api_key)`, run `ContrastGenerator(llm=llm)` then `DivergenceAnalyser().analyse(make_router_node(llm, agent), {"message": message}, contrasts, input_key="message", route_key="route")`; `build_analysis_overhead(...)`; `node_id = re.sub(r"[^a-z0-9]+", "_", agent.name.lower()).strip("_") or "agent"`; `TraceRecord` as before with `agent_name`, `candidate_routes = [r.id for r in agent.routes]`, `provider`, `model` added to payload. Remove free-model zeroing of `cost_usd`.
- [ ] **Step 4: Implement `app.py`**:
  - Remove `DemoGuard`, `guard`, `candidate_configs`, `server_config`, free-trial/cache logic, `daily_remaining`, `cached`.
  - Keep `MAX_MESSAGE_CHARS = 600`, CORS, `_client_ip`, `_verify_turnstile` (optional env secret unchanged).
  - Validate with `AnalyseRequest`; strip message (empty -> 400). Key: `payload.api_key.get_secret_value().strip()`. Resolve model: `(payload.model or PROVIDERS[payload.provider].default_model).strip()`.
  - Error mapping helper: inspect exception class name lower: contains `authentication`/`permission` -> 400 `"The provider rejected that API key. Check the key and try again."`; contains `ratelimit` or `rate_limit` -> 429 `"The provider rate-limited this key. Wait a moment and try again."`; else 502 `"Analysis failed ({type(exc).__name__}). Check your key, model, and provider status, then try again."`. Do not log request body or key.
  - `GET /api/config` returns providers from `provider_configs()`, `byok: True`, `max_message_chars`, `turnstile_site_key` env.
  - `/healthz` `{"status": "ok"}`.
  - Delete `demo/service/limits.py`; update `__init__.py` docstring to BYOK + blueprint.
- [ ] **Step 5: Run tests to verify pass**: `pytest tests/unit/test_demo_service.py -q`.
- [ ] **Step 6: Commit**: `git add demo/service tests/unit/test_demo_service.py && git commit -m "demo service: mandatory BYOK and custom agent API"`.

### Task 4: Presets, live page builder UI, CSS, CSP

**Files:**
- Create: `demo/site/data/agents.json`
- Modify: `demo/site/live.html`, `demo/site/live.js`, `demo/site/style.css`, `demo/site/_headers`

**Interfaces:**
- Consumes: `POST /api/analyse` body `{message, provider, model, api_key, agent: {name, role, routes:[{id,description}], instructions}}`; `GET /api/config` -> `{providers:[{id,label,default_model,key_prefix,get_key_url}], byok, max_message_chars, turnstile_site_key}`.
- Produces DOM ids: `#live-form`, `#live-message`, `#live-examples`, `#live-submit`, `#live-status`, `#live-result`, `#live-empty`, `#live-example-btn`, `#live-provider`, `#live-model`, `#live-key`, `#live-get-key`, `#live-meta`; builder ids `#agent-presets`, `#agent-name`, `#agent-role`, `#agent-routes`, `#agent-add-route`, `#agent-instructions`, `#agent-diagram`, `#agent-samples`.
- Site JS helpers: `window.ConntrailUI` from `app.js` (`el`, `gauge`, `variantTable`, `fmtUsd`, `fmtTokens`).

- [ ] **Step 1: Create `demo/site/data/agents.json`** with `presets` array: support router (`refund`, `order_status`, `escalate`, `general`), lead qualifier (`sales`, `nurture`, `support`, `disqualify`), moderation triage (`allow`, `review`, `block`), ticket dispatcher (`billing`, `technical`, `account`, `escalate`). Each preset: `id`, `title`, `name`, `role`, `routes` (id + description), `instructions`, `sample_messages` (3 dash-free strings). Validate JSON and route id format with a Python assertion.
- [ ] **Step 2: Rewrite live page markup/CSS**:
  - Update page head to explain mandatory key and blueprint.
  - Add `.builder-shell` with **Agent blueprint** panel (preset buttons, name/role inputs, route rows + add button, instructions textarea, sample chips, node→routes diagram) and **Model and key** panel (provider select, model input, key password input, `Get Key` link, privacy/cost notes).
  - Keep existing `#live-form` structure for message input + examples + turnstile + submit; output pane starts with `#live-empty` instructions and `#live-example-btn`, `#live-result hidden`.
  - Add `style.css` §24 for builder panels, preset cards, route rows, diagram, empty state, provider/key row, responsive <=900/<=560, reduced-motion safe. No hardcoded hex outside token blocks.
  - Update `_headers` CSP: `connect-src 'self' https://conntrail-demo.onrender.com`.
- [ ] **Step 3: Implement `live.js`**:
  - `FALLBACK_PROVIDERS` array matching Task 1 metadata; fetch `/api/config` to override on success; render provider options and update model default, key placeholder, Get Key href/aria-label (link text exactly `Get Key`), and provider label on change.
  - Fetch `data/agents.json`, render preset buttons, load first preset; clicking preset loads name/role/routes/instructions/samples and active state.
  - Route rows with add/remove (2 min, 6 max), sample chips filling `#live-message`, diagram re-render on any blueprint edit using `textContent`.
  - On submit: validate message, key length >= 8, name, instructions >= 10, route ids valid/unique/2-6; build payload and POST `/api/analyse`; display errors from response or offline failure; disable submit while running with status `"Analysing with your key... (typically 5 model calls)"`.
  - Render success payload with existing UI helpers; heading uses `agent_name`, input line, provider/model/routes meta; estimated cost line labelled estimate. Frozen example button loads first routing case from `data/demo.json` via existing renderer, labelled `"Frozen fixture example"`; no auto-load on page load.
  - Key never written to storage; only read from `#live-key` for the request.
- [ ] **Step 4: Verify static checks and preview**: `node --check demo/site/app.js && node --check demo/site/live.js`; `python3 -c "import json; json.load(open('demo/site/data/agents.json'))"`; run dev server + local uvicorn demo service and check `/live.html` in headless Chromium at 1440/390 light/dark: presets render, provider change updates model/Get Key, route add/remove bounds, frozen example loads, no horizontal overflow, no console errors. Also check service unreachable state (fail fetch) and dash grep prints nothing.
- [ ] **Step 5: Commit**: `git add demo/site && git commit -m "live demo: BYOK agent blueprint builder"`.

### Task 5: Docs, deploy config, env example, integration test

**Files:**
- Modify: `.env.example`, `demo/render.yaml`, `demo/service/README.md`, `demo/site/README.md`, `DesignSpec.md`, root `README.md`, `tests/integration/test_demo_service_live.py`

- [ ] **Step 1: Update config/docs**:
  - `.env.example`: remove demo `GROQ_API_KEY`/`OPENROUTER_API_KEY` trial keys, `DEMO_PROVIDER`, `DEMO_MODEL_*`, `DEMO_PER_IP_LIMIT`, `DEMO_DAILY_CAP`; keep `ALLOWED_ORIGINS` and Turnstile vars under Live demo service (note BYOK requires no server provider key).
  - `demo/render.yaml`: build command `pip install -e ".[server,openai,groq,anthropic,google]"`; remove trial/cap/key env vars; keep origins + Turnstile.
  - `demo/service/README.md`: rewrite for BYOK + blueprint, providers/default models/Get Key URLs, endpoints/request shape, local run, Render deploy, tests.
  - `demo/site/README.md`: update live-demo section (mandatory BYOK, presets/blueprint, key never stored, frozen example explicit button, CSP connect-src note); update constraints.
  - `DesignSpec.md`: add a short note that live demo is BYOK + blueprint (Phase 24 styles); root `README.md`: adjust website line to mention bring-your-own-key live demo.
- [ ] **Step 2: Update `tests/integration/test_demo_service_live.py`**:
  - Remove imports of `NoProviderKey, candidate_configs`; read `DEMO_TEST_API_KEY` and `DEMO_TEST_PROVIDER` (default `openai`), optional `DEMO_TEST_MODEL`; skip unless key present.
  - Test `run_analysis` with a small blueprint (e.g. support preset blueprint) -> routes/contrasts/entropy/stability/overhead present; `cost_usd` may be estimate.
  - Test `/api/analyse` missing key -> 422 (no network); with key returns 200 and no `cached`; repeated call is not cached (two `cached` keys absent) — only run when env key present.
- [ ] **Step 3: Full verification**:
  - `PYTHONPATH=src /tmp/opencode/venv/bin/python -m pytest tests/unit -m "not integration" -q` (or repo venv) => all pass.
  - `ruff check .` => clean.
  - `node --check demo/site/app.js && node --check demo/site/live.js`; dash grep over site HTML/JS/JSON + fixtures => empty.
  - Headless browser smoke on live page (desktop/mobile, light/dark, service unreachable + local service config) => no overflow, no console errors.
- [ ] **Step 4: Commit**: `git add .env.example demo/render.yaml demo/service/README.md demo/site/README.md DesignSpec.md README.md tests/integration/test_demo_service_live.py && git commit -m "docs: BYOK and agent blueprint live demo"`.
