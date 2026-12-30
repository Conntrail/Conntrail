# Conntrail website demo

The marketing site and interactive demo for Conntrail, served at
**https://conntrail.ibzie.dev** (a subdomain of an existing `ibzie.dev` — no new
domain needed).

It is a static site: precomputed `TraceRecord` fixtures for the use-case pages,
**no LLM calls and no server-side rendering** for those. Cloudflare Pages
Functions provide the contact endpoint (`POST /api/contact`). The **Live demo**
page (`live.html`) additionally calls the separate `demo/service` API to run
the real Conntrail analysis on a visitor-configured agent blueprint using the
visitor's own provider key (bring-your-own-key, mandatory).

This whole folder (and `../service`, `../fixtures`) is the demo/marketing
material — it is intentionally kept out of the SDK packages in `src/`.

## Files

```
demo/site/
  index.html            hero, four-frame homepage storyboard, live demo teaser, method, links
  use-cases.html        four stories, each a four-frame storyboard with a step/board toggle
  live.html             configure an agent + bring your own key, run one message
  how-it-works.html     four-frame method board, failure classifier, boundaries, labels
  compare.html          Conntrail compared with Arize Phoenix, Langfuse, LangSmith
  trials.html           external trials: repo links, frozen-holdout results, metric key, cost efficiency
  pricing.html          self-hosted vs managed enterprise
  contact.html          contact form
  style.css             visual language: one stylesheet, custom properties, light/dark
  app.js                storyboard stepper, use-case renderer, contact form, active nav
  live.js               live-demo page logic (calls the demo/service API)
  config.js             runtime config: demo API URL + Turnstile site key
  favicon.svg           brand mark (one node, three routes)
  data/demo.json        frozen use-case fixtures (generated, committed)
  data/agents.json      four preset agent blueprints for the live demo
  functions/api/contact.js   Cloudflare Pages Function for the contact form
  dev_server.py         zero-dependency local preview (static + form stub)
  _headers              security headers (CSP, etc.)
  robots.txt
  wrangler.toml         Pages config (output dir = this folder)
```

## Live demo

`live.html` lets a visitor pick one of four preset agent blueprints or edit
their own (name, role, routes with descriptions, instructions, sample
messages), choose a provider (Claude, OpenAI, Groq, OpenRouter, Google
Gemini) and paste their own API key. Each provider row has a **Get Key** link
to the provider console. The page calls the `demo/service` API (see
`../service/README.md`), which runs the real Conntrail SDK: 1 contrast call +
4 node runs on that key.

- The key is sent only with that request; it is never stored in localStorage,
  cookies or server logs.
- No server key or free trial exists; a key is required to run.
- The result pane starts empty. **Show a frozen example** loads fixture 01
  explicitly and labels it as a frozen example (not a live run).
- Set the deployed API URL in `config.js` (`CONNTRAIL_DEMO_API`); when
  previewing on localhost the page calls `http://127.0.0.1:8000`
  automatically. `_headers` must allow that origin in `connect-src`.

## Use cases and storyboards

Four real-world failure patterns (fictional companies, real patterns). Each is
presented as a four-frame storyboard, stepping through both points of view:

1. Frame 01, user side: what the user saw at the incident.
2. Frame 02, PM side: what Conntrail captured (entropy, attribution, variants,
   failure signals).
3. Frame 03, PM side: the decision the team made. Conntrail measures and
   classifies; it does not edit the agent or apply a fix.
4. Frame 04, user side: what the user saw after the team's change.

The homepage carries a compact storyboard of the NorthPeak refund case; each
page lets the reader step frame by frame or flip to **All frames**.

1. Support chatbot invents a refund policy (Cursor / Air Canada / Priceline)
2. WhatsApp order bot misses the escalation window (Zomato + WhatsApp API errors)
3. Lead-gen bot buries a high-intent buyer (false confidence)
4. Provider outage goes unnoticed until users churn: Conntrail classifies each
   failing node and fires `on_alert`; wiring the classifications to on-call and
   fallbacks is the team's runbook (OpenAI status incidents)

Entropy, stability, attribution and the counterfactual are **derived** from the
frozen route labels by `demo/fixtures/build_fixtures.py` using the SDK's own
`routing_entropy` and attribution table — they are not hand-typed. Scenario copy,
cost blocks and after views are illustrative and labelled as such in the UI.

## Regenerate the fixtures

```bash
python demo/fixtures/build_fixtures.py --out demo/site/data/demo.json
```

## Preview locally

Zero-dependency preview (static site + a stub that makes the contact form
succeed locally):

```bash
python demo/site/dev_server.py            # http://localhost:8090
```

To preview the **live demo** page, also run the demo service (visitors bring
their own provider key):

```bash
uvicorn demo.service.app:app --port 8000    # from the repo root
python demo/site/dev_server.py              # then open http://localhost:8090/live.html
```

Full fidelity, including the real Cloudflare Pages Function:

```bash
cd demo/site && npx wrangler pages dev .  # http://localhost:8788
```

A plain static server also works for everything except the form:

```bash
python -m http.server 8080 --directory demo/site
```

## Deploy to Cloudflare Pages (conntrail.ibzie.dev)

1. **Create the Pages project** — Cloudflare dashboard → Workers & Pages →
   Create → Pages → connect the Git repo.
   - **Root directory:** `demo/site`
   - **Build command:** *(leave empty)*
   - **Build output directory:** `/` (the root dir is already the site)
   - `demo/site/functions/` is auto-detected as the Functions directory.

   Or deploy directly with Wrangler:

   ```bash
   npx wrangler pages deploy demo/site --project-name conntrail
   ```

2. **Add the custom domain** — Pages project → Custom domains → Set up a
   domain → `conntrail.ibzie.dev`. If `ibzie.dev` is on Cloudflare DNS, the
   `CNAME` record is created automatically. Otherwise add it manually:

   ```
   Type:  CNAME
   Name:  conntrail
   Value: <your-project>.pages.dev
   Proxy: on (recommended)
   ```

3. **Contact form env vars** — Pages project → Settings → Environment
   variables (Production). Set **one** delivery path:

   | Variable | Purpose |
   |---|---|
   | `RESEND_API_KEY` | Resend API key (recommended) |
   | `CONTACT_TO_EMAIL` | Where enquiries go (default `ibrahimakhtar3@gmail.com`) |
   | `CONTACT_FROM_EMAIL` | Verified Resend sender on your domain, e.g. `Conntrail <contact@ibzie.dev>` |
   | `CONTACT_WEBHOOK_URL` | Alternative: any JSON webhook (Slack, Zapier, …) |
   | `TURNSTILE_SECRET` | Optional Cloudflare Turnstile bot check |

   If none are set, `/api/contact` returns `503` and the form opens a pre-filled
   `mailto:ibrahimakhtar3@gmail.com` draft fallback.

## Constraints (do not drift)

- Precomputed fixtures only; no live calls in the use-case pages. The live
  page starts with an empty result pane; the frozen example loads only via
  **Show a frozen example** and is labelled as a frozen fixture.
- The live demo is bring-your-own-key only: no server key, free trial, cache
  or daily cap. Keys are never stored or logged. Paid providers may charge the
  visitor's key for the 5 model calls per analysis; the page states this.
- The improvement loop (CPE-GEPA) is opt-in and human-reviewed — one footer
  link (`trials.html`), never in the pitch, pricing, or demo flow. The trials
  page keeps the opt-in label, links the tested repos, and defines `M1`–`M8`
  in Conntrail's context.
- Self-hosted is available now; managed enterprise is labelled "in progress"
  and its planned features are marked "Planned".
- **Do not claim capabilities Conntrail does not have.** It measures and
  classifies; it does not change the agent, apply fixes, page on-call, or run a
  status page. `on_alert` is a callback the team wires into its own runbook.
  Attribution is a fixed priority table (opposite, then neutral, then similar);
  the counterfactual route is the route the node actually took under the
  variant that flipped.
- Cost capture observes LangChain LLM calls only (best effort); `cost_usd` is
  a price-table estimate, not an invoice. After views and cost blocks in the
  fixtures are illustrative and labelled as such.
- Cost audit report (`conntrail report --kind cost`) exists; the AI Act report
  kind is not implemented and must not be advertised.
