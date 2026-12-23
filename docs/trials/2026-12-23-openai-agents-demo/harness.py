"""Reproduction harness for the 2026-12-23 OpenAI customer-service agents demo trial.

The trial optimizes the Triage Agent's routing instructions in
openai/openai-cs-agents-demo against a frozen airline policy holdout. The
student model defaults to DeepSeek V4.1 Flash through OpenRouter and can be
overridden with OPENAI_AGENT_MODEL (for example, the GPT-4o-mini A/B arm uses
``OPENAI_AGENT_MODEL=openai/openai/gpt-4o-mini`` - the Agents SDK strips the
first ``openai/`` alias and sends ``openai/gpt-4o-mini`` to OpenRouter). The
Conntrail contrast and GEPA reflection models also use DeepSeek V4.1 Flash.
The harness records token usage and estimated OpenRouter USD cost for every
model role, plus an efficiency summary.

From the Conntrail repo root (with openai-agents, openai-chatkit, openai,
python-dotenv and the demo's ``airline`` package importable):

    PYTHONPATH=src:.:/path/to/openai-cs-agents-demo/python-backend \
        python docs/trials/2026-12-23-openai-agents-demo/harness.py \
        --max-metric-calls 24 --out /tmp/suggestion.json --diff-out /tmp/suggestion.diff

Also supports ``--baseline-only`` to score the current Triage prompt on all splits.
Requires OPENROUTER_API_KEY in the repo-root .env (or environment).
"""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

REPO_ROOT = Path(__file__).resolve().parents[3]
DATASET = Path(__file__).with_name("dataset.json")
OUT = Path("openai_agents_demo_suggestion.json")
DIFF_OUT = Path("openai_agents_demo_suggestion.diff")

# OpenRouter list prices in USD per token (queried 2026-12-23).
MODEL_PRICES = {
    "deepseek/deepseek-v4.1-flash": {
        "prompt": 0.13 / 1_000_000,
        "completion": 0.59 / 1_000_000,
        "cache_read": 0.002 / 1_000_000,
    },
    "openai/gpt-4o-mini": {
        "prompt": 0.15 / 1_000_000,
        "completion": 0.60 / 1_000_000,
        "cache_read": 0.075 / 1_000_000,
    },
}


def openrouter_slug(model_name: str) -> str:
    """Map a Conntrail/Agents-SDK model string to its OpenRouter pricing slug."""
    for prefix in ("openrouter/", "openai/"):
        if model_name.startswith(prefix):
            return model_name[len(prefix):]
    return model_name


def estimate_token_cost(
    slug: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
) -> float | None:
    """Estimate USD cost from token counts and OpenRouter list prices."""
    pricing = MODEL_PRICES.get(slug)
    if pricing is None:
        return None
    input_tokens = int(input_tokens or 0)
    output_tokens = int(output_tokens or 0)
    cached = min(int(cached_input_tokens or 0), input_tokens)
    uncached = max(input_tokens - cached, 0)
    return round(
        uncached * pricing["prompt"]
        + cached * pricing["cache_read"]
        + output_tokens * pricing["completion"],
        8,
    )


def configure_demo() -> None:
    """Point the demo at OpenRouter and make the ``airline`` package importable."""
    load_dotenv(REPO_ROOT / ".env")
    # The Agents SDK's OpenAI provider strips an ``openai/`` alias before
    # sending the literal OpenRouter model slug (deepseek/deepseek-v4.1-flash).
    os.environ.setdefault("OPENAI_AGENT_MODEL", "openai/deepseek/deepseek-v4.1-flash")
    os.environ.setdefault("OPENAI_GUARDRAIL_MODEL", "openai/deepseek/deepseek-v4.1-flash")
    backend = os.environ.get("OPENAI_CS_DEMO_BACKEND", "")
    if backend:
        sys.path.insert(0, backend)
    from agents import (
        set_default_openai_api,
        set_default_openai_client,
        set_tracing_disabled,
    )

    set_default_openai_client(
        AsyncOpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
        ),
        use_for_tracing=False,
    )
    set_default_openai_api("chat_completions")
    set_tracing_disabled(True)


configure_demo()

from agents import Runner  # noqa: E402
from agents.handoffs import Handoff  # noqa: E402
from airline.agents import triage_agent  # noqa: E402
from airline.context import AirlineAgentChatContext, create_initial_context  # noqa: E402

from conntrail import ConntrailConfig  # noqa: E402
from conntrail.gepa import PromptConstraints, PromptSuggestionPipeline, PromptTarget  # noqa: E402
from conntrail.interceptor import NodeInterceptor  # noqa: E402

TOOL_TO_AGENT = {Handoff.default_tool_name(a): a.name for a in triage_agent.handoffs}


class AirlineRoutingAdapter:
    input_keys = ("message",)
    output_field = "agent"

    def __init__(self):
        self.calls = 0
        self.decision_calls = 0
        self.usage = {
            "requests": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_input_tokens": 0,
            "reasoning_tokens": 0,
        }
        self.records: dict[tuple[str, str], str] = {}
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)

    def _record_usage(self, usage) -> None:
        if usage is None:
            return
        in_details = getattr(usage, "input_tokens_details", None)
        out_details = getattr(usage, "output_tokens_details", None)
        self.usage["requests"] += int(getattr(usage, "requests", 0) or 0)
        self.usage["input_tokens"] += int(getattr(usage, "input_tokens", 0) or 0)
        self.usage["output_tokens"] += int(getattr(usage, "output_tokens", 0) or 0)
        self.usage["cached_input_tokens"] += int(
            getattr(in_details, "cached_tokens", 0) or 0
        )
        self.usage["reasoning_tokens"] += int(
            getattr(out_details, "reasoning_tokens", 0) or 0
        )

    def run(self, instructions, inputs, config):
        async def decision(state):
            self.decision_calls += 1
            agent = triage_agent.clone(input_guardrails=[], instructions=instructions)
            ctx = AirlineAgentChatContext.model_construct(state=create_initial_context())
            stream = Runner.run_streamed(agent, state["message"], context=ctx, max_turns=4)
            target = "no_handoff"
            async for event in stream.stream_events():
                if getattr(event, "type", None) == "run_item_stream_event":
                    item = event.item
                    if type(item).__name__ == "HandoffCallItem":
                        tool_name = getattr(item.raw_item, "name", None)
                        target = TOOL_TO_AGENT.get(tool_name, "unknown")
                        if hasattr(stream, "cancel"):
                            stream.cancel()
                        break
            context_wrapper = getattr(stream, "context_wrapper", None)
            self._record_usage(getattr(context_wrapper, "usage", None))
            return {"message": state["message"], "agent": target}

        interceptor = NodeInterceptor(
            decision,
            node_id="airline_triage_handoff",
            config=config,
            input_key="message",
            route_key="agent",
        )
        state = self.loop.run_until_complete(interceptor({"message": inputs["message"]}))
        self.calls += 1
        self.records[(instructions, inputs["message"])] = state["agent"]
        return {"agent": state["agent"]}

    def metric(self, gold, output):
        return 1.0 if output.get("agent") == gold.get("agent") else 0.0


def load_splits():
    data = json.loads(DATASET.read_text())
    splits = {"train": [], "val": [], "holdout": []}
    for ex in data["examples"]:
        normalized = {**ex, "agent": ex["label"]}
        splits[ex["split"]].append(normalized)
    return data, splits["train"], splits["val"], splits["holdout"]


def score_split(adapter, instructions, split):
    correct = 0
    mistakes = []
    for ex in split:
        out = adapter.run(
            instructions,
            {"message": ex["message"]},
            ConntrailConfig(sample_rate=0.0, capture_cost=False, async_mode=True, on_alert=None),
        )
        ok = out["agent"] == ex["agent"]
        correct += int(ok)
        if not ok:
            mistakes.append((ex["message"], ex["agent"], out["agent"]))
    return correct, mistakes


def summarize_reflection_usage(usage_by_lm):
    totals = {
        "models": {},
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_input_tokens": 0,
        "cost_usd": 0.0,
        "cost_known": True,
    }
    for lm_name, entry in (usage_by_lm or {}).items():
        prompt_tokens = int(
            entry.get("prompt_tokens") or entry.get("input_tokens") or 0
        )
        completion_tokens = int(
            entry.get("completion_tokens") or entry.get("output_tokens") or 0
        )
        details = entry.get("prompt_tokens_details") or entry.get("input_tokens_details") or {}
        cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
        slug = openrouter_slug(lm_name)
        cost = estimate_token_cost(slug, prompt_tokens, completion_tokens, cached)
        if cost is None:
            totals["cost_known"] = False
        else:
            totals["cost_usd"] += cost
        totals["input_tokens"] += prompt_tokens
        totals["output_tokens"] += completion_tokens
        totals["cached_input_tokens"] += cached
        totals["models"][slug] = {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "cached_input_tokens": cached,
            "cost_usd": cost,
            "raw": entry,
        }
    totals["cost_usd"] = round(totals["cost_usd"], 8) if totals["cost_known"] else None
    return totals


def summarize_contrast_usage(attempts, contrast_model):
    slug = openrouter_slug(contrast_model)
    totals = {
        "model": slug,
        "trace_count": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
    }
    for attempt in attempts:
        for trace in attempt.traces:
            overhead = trace.analysis_overhead
            if not overhead:
                continue
            totals["trace_count"] += 1
            totals["input_tokens"] += int(overhead.get("input_tokens") or 0)
            totals["output_tokens"] += int(overhead.get("output_tokens") or 0)
    totals["cost_usd"] = estimate_token_cost(
        slug, totals["input_tokens"], totals["output_tokens"]
    )
    return totals


def build_holdout_rows(holdout, baseline_prompt, suggestion, adapter):
    rows = []
    for ex in holdout:
        before = adapter.records.get((baseline_prompt, ex["message"]), "missing")
        after = adapter.records.get((suggestion.suggested_prompt, ex["message"]), "missing")
        rows.append(
            {
                "message": ex["message"],
                "expected": ex["agent"],
                "before": before,
                "after": after,
                "before_ok": before == ex["agent"],
                "after_ok": after == ex["agent"],
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--max-metric-calls", type=int, default=24)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--diff-out", type=Path, default=DIFF_OUT)
    parser.add_argument("--holdout-out", type=Path, default=None)
    parser.add_argument("--telemetry-out", type=Path, default=None)
    args = parser.parse_args()

    data, train, val, holdout = load_splits()
    adapter = AirlineRoutingAdapter()
    baseline_prompt = triage_agent.instructions
    target = PromptTarget(
        name="airline.triage_agent.instructions",
        instructions=baseline_prompt,
        constraints=PromptConstraints(max_chars=3000),
    )

    if args.baseline_only:
        for name, split in (("train", train), ("val", val), ("holdout", holdout)):
            correct, mistakes = score_split(adapter, baseline_prompt, split)
            print(f"{name}: {correct}/{len(split)} = {correct / len(split):.3f}")
            for m in mistakes:
                print("  WRONG", m)
        return

    from dspy.utils.usage_tracker import track_usage

    from examples.gepa.run_live import make_lm

    reflection_model = os.environ.get(
        "CONNTRAIL_GEPA_REFLECTION_MODEL",
        "openrouter/deepseek/deepseek-v4.1-flash",
    )
    reflection_lm = make_lm(reflection_model, max_tokens=4000)
    pipeline = PromptSuggestionPipeline(
        target=target,
        adapter=adapter,
        trainset=train,
        valset=val,
        holdout=holdout,
        base_conntrail_config=ConntrailConfig(
            sample_rate=1.0,
            entropy_alert_threshold=0.0,
            async_mode=False,
        ),
        gepa_kwargs={
            "reflection_lm": reflection_lm,
            "max_metric_calls": args.max_metric_calls,
            "num_threads": 1,
            "use_merge": False,
            "skip_perfect_score": False,
            "reflection_minibatch_size": 6,
        },
        cost_weight=0.0,
    )
    started = time.perf_counter()
    with track_usage() as usage_tracker:
        suggestion = pipeline.run()
    duration_seconds = time.perf_counter() - started
    reflection_usage = summarize_reflection_usage(usage_tracker.get_total_tokens())
    contrast_usage = summarize_contrast_usage(
        pipeline.optimizer.attempt_records,
        pipeline.optimizer.conntrail_config.contrast_model,
    )
    student_slug = openrouter_slug(os.environ.get("OPENAI_AGENT_MODEL", ""))
    student_usage = {
        "model": student_slug,
        "decisions": adapter.decision_calls,
        **adapter.usage,
    }
    student_usage["cost_usd"] = estimate_token_cost(
        student_slug,
        student_usage["input_tokens"],
        student_usage["output_tokens"],
        student_usage["cached_input_tokens"],
    )
    costs = [
        student_usage["cost_usd"],
        contrast_usage["cost_usd"],
        reflection_usage["cost_usd"],
    ]
    total_cost_usd = round(sum(c for c in costs if c is not None), 8) if all(
        c is not None for c in costs
    ) else None

    args.out.write_text(json.dumps(suggestion.to_dict(), indent=2))
    args.diff_out.write_text(suggestion.diff)
    rows = build_holdout_rows(holdout, baseline_prompt, suggestion, adapter)
    if args.holdout_out is not None:
        args.holdout_out.write_text(json.dumps(rows, indent=2))

    fixed = sum((not r["before_ok"]) and r["after_ok"] for r in rows)
    regressions = sum(r["before_ok"] and not r["after_ok"] for r in rows)
    still_wrong = sum((not r["before_ok"]) and (not r["after_ok"]) for r in rows)
    delta = suggestion.holdout["delta"]
    telemetry = {
        "student_model": student_slug,
        "reflection_model": openrouter_slug(reflection_model),
        "contrast_model": contrast_usage["model"],
        "duration_seconds": round(duration_seconds, 2),
        "student": student_usage,
        "contrast_and_analysis": contrast_usage,
        "reflection": reflection_usage,
        "total_cost_usd": total_cost_usd,
        "total_tokens": {
            "input": student_usage["input_tokens"]
            + contrast_usage["input_tokens"]
            + reflection_usage["input_tokens"],
            "output": student_usage["output_tokens"]
            + contrast_usage["output_tokens"]
            + reflection_usage["output_tokens"],
        },
        "pricing_note": (
            "USD estimates from OpenRouter list prices queried 2026-12-23; "
            "student cached input tokens use the cache-read price. Contrast "
            "overhead tokens come from Conntrail trace analysis_overhead."
        ),
        "efficiency": {
            "holdout_n": len(rows),
            "baseline_correct": sum(r["before_ok"] for r in rows),
            "candidate_correct": sum(r["after_ok"] for r in rows),
            "fixed_examples": fixed,
            "regressions": regressions,
            "still_wrong": still_wrong,
            "delta_points": round(delta * 100, 2),
            "cost_per_fixed_example_usd": (
                round(total_cost_usd / fixed, 6)
                if total_cost_usd is not None and fixed
                else None
            ),
            "fixed_examples_per_dollar": (
                round(fixed / total_cost_usd, 2)
                if total_cost_usd is not None and total_cost_usd > 0
                else None
            ),
            "improvement_points_per_dollar": (
                round((delta * 100) / total_cost_usd, 2)
                if total_cost_usd is not None and total_cost_usd > 0
                else None
            ),
            "cost_per_holdout_example_usd": (
                round(total_cost_usd / len(rows), 6)
                if total_cost_usd is not None and rows
                else None
            ),
        },
    }
    if args.telemetry_out is not None:
        args.telemetry_out.write_text(json.dumps(telemetry, indent=2))

    print("status:", suggestion.status)
    print("holdout:", json.dumps(suggestion.holdout, indent=2))
    print("gate:", suggestion.gate)
    print("metrics seed:", suggestion.metrics["seed"])
    print("metrics candidate:", suggestion.metrics["candidate"])
    print("adapter calls:", adapter.calls)
    print("attempts:", len(pipeline.optimizer.attempt_records))
    print("telemetry:", json.dumps({k: v for k, v in telemetry.items() if k != "reflection"}, indent=2))
    print("reflection:", json.dumps({k: v for k, v in reflection_usage.items() if k != "models"}, indent=2))
    print("diff:\n", suggestion.diff[:3000])


if __name__ == "__main__":
    main()
