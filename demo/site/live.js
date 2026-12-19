/*
 * Live demo page: configure an agent blueprint, bring your own provider key,
 * and run the real Conntrail analysis on one message.
 * Reuses the render helpers exposed by app.js (window.ConntrailUI).
 */
(function () {
  "use strict";

  var UI = window.ConntrailUI;
  var form = document.getElementById("live-form");
  if (!form || !UI) return;
  var el = UI.el;

  function $(id) { return document.getElementById(id); }

  var ROUTE_ID_RE = /^[a-z][a-z0-9_]{0,23}$/;

  var FALLBACK_PROVIDERS = [
    {
      id: "anthropic",
      label: "Claude",
      default_model: "claude-haiku-4-5-20251001",
      key_prefix: "sk-ant-",
      get_key_url: "https://console.anthropic.com/settings/keys"
    },
    {
      id: "openai",
      label: "OpenAI",
      default_model: "gpt-4o-mini",
      key_prefix: "sk-",
      get_key_url: "https://platform.openai.com/api-keys"
    },
    {
      id: "groq",
      label: "Groq",
      default_model: "llama-3.3-70b-versatile",
      key_prefix: "gsk_",
      get_key_url: "https://console.groq.com/keys"
    },
    {
      id: "openrouter",
      label: "OpenRouter",
      default_model: "deepseek/deepseek-v4.1-flash",
      key_prefix: "sk-or-",
      get_key_url: "https://openrouter.ai/settings/keys"
    },
    {
      id: "google",
      label: "Google Gemini",
      default_model: "gemini-2.0-flash",
      key_prefix: "AIza",
      get_key_url: "https://aistudio.google.com/app/apikey"
    }
  ];

  var state = {
    presets: [],
    providers: FALLBACK_PROVIDERS.slice(),
    activePresetId: null
  };

  function apiBase() {
    var h = window.location.hostname;
    // Always use the local service when previewing locally.
    if (h === "localhost" || h === "127.0.0.1") return "http://127.0.0.1:8000";
    var cfg = window.CONNTRAIL_DEMO_API;
    return cfg ? cfg.replace(/\/$/, "") : "";
  }
  var API = apiBase();

  function setStatus(msg, cls) {
    var node = $("live-status");
    node.className = "live-status" + (cls ? " " + cls : "");
    node.textContent = msg || "";
  }

  function setMeta(msg) {
    var node = $("live-meta");
    if (node) node.textContent = msg || "";
  }

  // Optional Turnstile widget.
  if (window.CONNTRAIL_TURNSTILE_SITEKEY) {
    var s = document.createElement("script");
    s.src = "https://challenges.cloudflare.com/turnstile/v0/api.js";
    s.async = true; s.defer = true;
    document.head.appendChild(s);
    var widget = document.createElement("div");
    widget.className = "cf-turnstile";
    widget.setAttribute("data-sitekey", window.CONNTRAIL_TURNSTILE_SITEKEY);
    $("live-turnstile").appendChild(widget);
  }

  function turnstileToken() {
    var node = form.querySelector('[name="cf-turnstile-response"]');
    return node ? node.value : null;
  }

  function providerSpec(id) {
    for (var i = 0; i < state.providers.length; i++) {
      if (state.providers[i].id === id) return state.providers[i];
    }
    return null;
  }

  function updateProviderUi(opts) {
    opts = opts || {};
    var spec = providerSpec($("live-provider").value) || state.providers[0];
    if (!spec) return;
    if (!opts.keepModel) $("live-model").value = spec.default_model || "";
    $("live-key").placeholder = spec.key_prefix ? spec.key_prefix + "..." : "Paste your API key";
    var link = $("live-get-key");
    link.href = spec.get_key_url || "#";
    link.textContent = "Get Key";
    link.setAttribute("aria-label", "Get a " + spec.label + " API key (opens in a new tab)");
    $("live-get-key-label").textContent = "for " + spec.label;
    $("live-provider-label").textContent = spec.label + " key";
  }

  function renderProviderOptions() {
    var select = $("live-provider");
    var current = select.value;
    var currentModel = $("live-model").value;
    select.innerHTML = "";
    state.providers.forEach(function (p) {
      var opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.label;
      select.appendChild(opt);
    });
    if (current && providerSpec(current)) select.value = current;
    else if (providerSpec("openai")) select.value = "openai";
    else if (state.providers.length) select.value = state.providers[0].id;
    updateProviderUi({ keepModel: Boolean(current && select.value === current && currentModel) });
  }

  // ---- agent blueprint -----------------------------------------------------

  function renderPresets() {
    var wrap = $("agent-presets");
    wrap.innerHTML = "";
    state.presets.forEach(function (preset) {
      var active = preset.id === state.activePresetId;
      var btn = el("button", "preset-card" + (active ? " active" : ""));
      btn.type = "button";
      btn.setAttribute("aria-pressed", active ? "true" : "false");
      btn.appendChild(el("span", "preset-title", preset.title || preset.name));
      btn.appendChild(el("span", "preset-meta", preset.routes.length + " routes"));
      btn.addEventListener("click", function () { loadPreset(preset); });
      wrap.appendChild(btn);
    });
  }

  function loadPreset(preset) {
    state.activePresetId = preset.id;
    $("agent-name").value = preset.name || "";
    $("agent-role").value = preset.role || "";
    $("agent-instructions").value = preset.instructions || "";
    var routesEl = $("agent-routes");
    routesEl.innerHTML = "";
    (preset.routes || []).forEach(function (route) { addRouteRow(route, true); });
    updateRouteButtons();
    renderSamples(preset.sample_messages || []);
    renderPresets();
    renderDiagram();
  }

  function markCustomEdit() {
    if (state.activePresetId !== null) {
      state.activePresetId = null;
      renderPresets();
    }
    renderDiagram();
  }

  function addRouteRow(route, skipUpdate) {
    var routesEl = $("agent-routes");
    var row = el("div", "route-row");

    var idInput = document.createElement("input");
    idInput.className = "route-id";
    idInput.type = "text";
    idInput.maxLength = 24;
    idInput.value = route.id || "";
    idInput.placeholder = "route_id";
    idInput.setAttribute("aria-label", "Route id");
    idInput.addEventListener("input", markCustomEdit);

    var descInput = document.createElement("input");
    descInput.className = "route-desc";
    descInput.type = "text";
    descInput.maxLength = 120;
    descInput.value = route.description || "";
    descInput.placeholder = "When should the router pick this route?";
    descInput.setAttribute("aria-label", "Route description");
    descInput.addEventListener("input", markCustomEdit);

    var remove = el("button", "route-remove", "Remove");
    remove.type = "button";
    remove.addEventListener("click", function () {
      if (routesEl.querySelectorAll(".route-row").length <= 2) return;
      row.parentNode.removeChild(row);
      updateRouteButtons();
      markCustomEdit();
    });

    row.appendChild(idInput);
    row.appendChild(descInput);
    row.appendChild(remove);
    routesEl.appendChild(row);
    if (!skipUpdate) {
      updateRouteButtons();
      renderDiagram();
    }
  }

  function updateRouteButtons() {
    var rows = $("agent-routes").querySelectorAll(".route-row");
    var count = rows.length;
    $("agent-add-route").disabled = count >= 6;
    Array.prototype.forEach.call(rows, function (row) {
      var btn = row.querySelector(".route-remove");
      if (btn) btn.disabled = count <= 2;
    });
  }

  function collectRoutes() {
    var out = [];
    var rows = $("agent-routes").querySelectorAll(".route-row");
    Array.prototype.forEach.call(rows, function (row) {
      var idInput = row.querySelector(".route-id");
      var descInput = row.querySelector(".route-desc");
      out.push({
        id: (idInput ? idInput.value : "").trim(),
        description: (descInput ? descInput.value : "").trim()
      });
    });
    return out;
  }

  function renderSamples(samples) {
    var builderSamples = $("agent-samples");
    var formExamples = $("live-examples");
    if (builderSamples) builderSamples.innerHTML = "";
    var label = formExamples ? formExamples.querySelector(".live-examples-label") : null;
    if (formExamples) {
      formExamples.innerHTML = "";
      if (label) formExamples.appendChild(label);
    }
    samples.forEach(function (text) {
      [builderSamples, formExamples].forEach(function (container) {
        if (!container) return;
        var short = text.length > 48 ? text.slice(0, 48) + "\u2026" : text;
        var chip = el("button", "chip", short);
        chip.type = "button";
        chip.title = text;
        chip.addEventListener("click", function () {
          $("live-message").value = text;
          $("live-message").focus();
        });
        container.appendChild(chip);
      });
    });
  }

  function renderDiagram() {
    var diagram = $("agent-diagram");
    if (!diagram) return;
    diagram.innerHTML = "";
    var name = $("agent-name").value.trim() || "Your agent";
    var role = $("agent-role").value.trim();
    var routes = collectRoutes();

    var node = el("div", "diagram-node");
    node.appendChild(el("span", "diagram-node-name", name));
    if (role) node.appendChild(el("span", "diagram-node-role", role));
    diagram.appendChild(node);
    diagram.appendChild(el("span", "diagram-arrow", "\u2192"));

    var routeWrap = el("div", "diagram-routes");
    if (!routes.length) {
      routeWrap.appendChild(el("span", "field-hint", "Add routes to preview."));
    }
    routes.forEach(function (route) {
      var chip = el("span", "diagram-route");
      chip.appendChild(el("code", null, route.id || "route"));
      if (route.description) chip.title = route.description;
      routeWrap.appendChild(chip);
    });
    diagram.appendChild(routeWrap);
  }

  function validateInputs(bp, key) {
    if (key.length < 8) return "Paste your provider API key (at least 8 characters).";
    if (!bp.name) return "Give your agent a name.";
    if (bp.name.length > 60) return "Agent name must be 60 characters or fewer.";
    if (bp.role.length > 160) return "Role must be 160 characters or fewer.";
    if (bp.routes.length < 2 || bp.routes.length > 6) return "Use between 2 and 6 routes.";
    var seen = {};
    for (var i = 0; i < bp.routes.length; i++) {
      var route = bp.routes[i];
      if (!ROUTE_ID_RE.test(route.id)) {
        return "Route ids must start with a letter and use only lowercase letters, digits or underscores (max 24).";
      }
      if (seen[route.id]) return "Route ids must be unique.";
      seen[route.id] = true;
      if (route.description.length > 120) return "Route descriptions must be 120 characters or fewer.";
    }
    if (bp.instructions.length < 10) return "Instructions need at least 10 characters.";
    if (bp.instructions.length > 2000) return "Instructions must be 2000 characters or fewer.";
    return null;
  }

  // ---- result rendering ----------------------------------------------------

  function renderResult(p, opts) {
    var empty = $("live-empty");
    if (empty) empty.hidden = true;
    var view = $("live-result");
    view.hidden = false;
    view.innerHTML = "";

    var head = el("div", "case-head");
    head.appendChild(el("h3", null, p.agent_name || p.demoLabel || "Live analysis"));
    head.appendChild(el("p", "case-incident", "Input: \u201C" + p.original_input + "\u201D"));
    if (p.provider === "precomputed") {
      head.appendChild(el("p", "fixture-note",
        "Frozen fixture example from the static demo. Paste a key and submit a message to run the real SDK."));
    }
    var metaBits = [];
    if (p.provider && p.provider !== "precomputed") {
      metaBits.push(p.provider + " \u00B7 " + p.model);
    } else if (p.model) {
      metaBits.push(p.model);
    }
    if (p.candidate_routes && p.candidate_routes.length) {
      metaBits.push("routes: " + p.candidate_routes.join(", "));
    }
    if (metaBits.length) head.appendChild(el("p", "result-meta", metaBits.join(" \u00B7 ")));
    view.appendChild(head);

    var grid = el("div", "case-grid");

    var surface = el("div", "surface");
    var sHead = el("div", "surface-head");
    sHead.appendChild(el("span", null, "Contrast variants"));
    sHead.appendChild(el("span", null, p.provider === "precomputed" ? "frozen fixture" : p.provider));
    surface.appendChild(sHead);
    var sBody = el("div", "surface-body");
    var vGrid = el("div", "variant-grid");
    ["similar", "neutral", "opposite"].forEach(function (key) {
      var route = p.raw_outputs[key];
      var changed = route !== p.original_route;
      var card = el("div", "variant" + (changed ? " changed" : ""));
      card.appendChild(el("span", "variant-label", key));
      card.appendChild(el("p", "variant-text", p.raw_contrasts[key]));
      card.appendChild(el("span", "variant-route", "\u2192 " + route + (changed ? " (flipped)" : "")));
      vGrid.appendChild(card);
    });
    sBody.appendChild(vGrid);
    surface.appendChild(sBody);
    grid.appendChild(surface);

    var analysis = el("div", "analysis");
    var aHead = el("div", "analysis-head");
    aHead.appendChild(el("span", null, "What Conntrail saw"));
    aHead.appendChild(el("span", null, p.provider === "precomputed" ? "frozen example" : "fresh run"));
    analysis.appendChild(aHead);
    var aBody = el("div", "analysis-body");

    var top = el("div", "result-top");
    top.appendChild(UI.gauge(p.entropy_score, p.stability));
    var verdict = el("div", "verdict");
    verdict.appendChild(el("span", "badge badge-" + p.stability, p.stability));
    verdict.appendChild(el("p", "counterfactual", p.counterfactual_route
      ? "Under the variant that flipped, the node took the other route: " + p.counterfactual_route + "."
      : "No variant flips the route. The decision holds across all three."));
    top.appendChild(verdict);
    aBody.appendChild(top);

    aBody.appendChild(UI.variantTable(p.original_route, p.raw_outputs));
    var driver = el("p", "attr-driver");
    driver.appendChild(el("span", null, "First flip: "));
    driver.appendChild(el("strong", null, p.attribution_dimension || "none detected"));
    aBody.appendChild(driver);

    var overhead = p.analysis_overhead || {};
    var cost = overhead.cost_usd != null ? UI.fmtUsd(overhead.cost_usd) : "not reported";
    var tokens = UI.fmtTokens(overhead.total_tokens) || "0 tokens";
    var latency = overhead.latency_ms != null ? Math.round(overhead.latency_ms) + " ms" : "n/a";
    var costText = p.provider === "precomputed"
      ? "Fixture example overhead: " + cost + " (" + tokens + ", " + latency + "). Not a live run."
      : "Estimated analysis cost: " + cost + " (" + tokens + ", " + latency + "). Price-table estimate; your provider bills your key.";
    aBody.appendChild(el("p", "cost-line", costText));

    analysis.appendChild(aBody);
    grid.appendChild(analysis);

    view.appendChild(grid);
    if ((!opts || opts.scroll !== false) && typeof view.scrollIntoView === "function") {
      view.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  // ---- wire up -------------------------------------------------------------

  $("live-provider").addEventListener("change", function () { updateProviderUi(); });

  $("agent-add-route").addEventListener("click", function () {
    var rows = $("agent-routes").querySelectorAll(".route-row");
    if (rows.length >= 6) return;
    addRouteRow({ id: "", description: "" });
    updateRouteButtons();
    markCustomEdit();
    var lastRow = $("agent-routes").lastElementChild;
    if (lastRow) {
      var input = lastRow.querySelector(".route-id");
      if (input) input.focus();
    }
  });

  ["agent-name", "agent-role", "agent-instructions"].forEach(function (id) {
    $(id).addEventListener("input", markCustomEdit);
  });

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    var message = $("live-message").value.trim();
    if (!message) { setStatus("Type a message first.", "err"); return; }

    var provider = $("live-provider").value;
    var spec = providerSpec(provider);
    if (!spec) { setStatus("Pick a provider first.", "err"); return; }
    var model = $("live-model").value.trim() || spec.default_model || "";
    if (!model) { setStatus("Add a model name.", "err"); return; }
    var key = $("live-key").value.trim();

    var bp = {
      name: $("agent-name").value.trim(),
      role: $("agent-role").value.trim(),
      routes: collectRoutes(),
      instructions: $("agent-instructions").value.trim()
    };
    var error = validateInputs(bp, key);
    if (error) { setStatus(error, "err"); return; }

    var payload = {
      message: message,
      provider: provider,
      model: model,
      api_key: key,
      agent: bp
    };
    var token = turnstileToken();
    if (token) payload.turnstile_token = token;

    var submit = $("live-submit");
    submit.disabled = true;
    setStatus("Analysing with your key... (typically 5 model calls)", "");

    fetch(API + "/api/analyse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    })
      .then(function (r) {
        return r.text().then(function (text) {
          var body = {};
          try { body = text ? JSON.parse(text) : {}; } catch (e) { body = { error: text || "" }; }
          return { ok: r.ok, status: r.status, body: body };
        });
      })
      .then(function (res) {
        if (!res.ok) {
          setStatus(res.body.error || ("Request failed (" + res.status + ")."), "err");
          return;
        }
        renderResult(res.body);
        setStatus("", "");
      })
      .catch(function () {
        setStatus("Could not reach the demo service. Try again shortly.", "err");
      })
      .finally(function () { submit.disabled = false; });
  });

  $("live-example-btn").addEventListener("click", function () {
    var btn = this;
    btn.disabled = true;
    fetch("data/demo.json")
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function (bundle) {
        var c = (bundle.use_cases || [])[0];
        if (!c || c.detection.kind !== "routing") throw new Error("no routing fixture");
        var d = c.detection;
        var a = c.analysis.before;
        $("live-message").value = d.original_input || "";
        renderResult({
          demoLabel: "Frozen fixture example",
          agent_name: "Support router (frozen example)",
          original_input: d.original_input,
          original_route: a.route,
          raw_contrasts: d.contrasts,
          raw_outputs: a.variant_routes,
          entropy_score: a.entropy_score,
          stability: a.stability,
          attribution_dimension: a.attribution_dimension,
          counterfactual_route: a.counterfactual_route,
          analysis_overhead: c.cost ? c.cost.analysis_overhead : null,
          provider: "precomputed",
          model: "frozen demo fixture",
          candidate_routes: d.candidate_routes || []
        });
      })
      .catch(function () { setStatus("Could not load the frozen example.", "err"); })
      .finally(function () { btn.disabled = false; });
  });

  function loadConfig() {
    fetch(API + "/api/config")
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function (cfg) {
        if (cfg && Array.isArray(cfg.providers) && cfg.providers.length) {
          state.providers = cfg.providers;
          renderProviderOptions();
        }
        setMeta("Live service ready. Paste your own provider key to run.");
      })
      .catch(function () {
        setMeta("Live service not reachable right now. Configure your agent here; analysis needs the service.");
      });
  }

  function initPresets() {
    fetch("data/agents.json")
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function (data) {
        state.presets = data.presets || [];
        if (state.presets.length) {
          loadPreset(state.presets[0]);
        } else {
          renderPresets();
          renderDiagram();
        }
      })
      .catch(function () {
        $("agent-diagram").textContent = "Could not load agent presets.";
      });
  }

  renderProviderOptions();
  initPresets();
  loadConfig();
})();
