"""Reproduction harness for the 2026-12-23 OpenAI customer-service agents demo trial.

The trial optimizes the Triage Agent's routing instructions in
openai/openai-cs-agents-demo against a frozen airline policy holdout. Both the
student model (the demo's Triage routing calls) and the Conntrail contrast /
GEPA reflection model use DeepSeek V4.1 Flash through OpenRouter.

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
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

REPO_ROOT = Path(__file__).resolve().parents[3]
DATASET = Path(__file__).with_name("dataset.json")
OUT = Path("openai_agents_demo_suggestion.json")
DIFF_OUT = Path("openai_agents_demo_suggestion.diff")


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
        self.records: dict[tuple[str, str], str] = {}
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)

    def run(self, instructions, inputs, config):
        async def decision(state):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--max-metric-calls", type=int, default=24)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--diff-out", type=Path, default=DIFF_OUT)
    parser.add_argument("--holdout-out", type=Path, default=None)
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

    from examples.gepa.run_live import make_lm

    reflection_lm = make_lm(
        os.environ.get(
            "CONNTRAIL_GEPA_REFLECTION_MODEL",
            "openrouter/deepseek/deepseek-v4.1-flash",
        ),
        max_tokens=4000,
    )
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
    suggestion = pipeline.run()
    args.out.write_text(json.dumps(suggestion.to_dict(), indent=2))
    args.diff_out.write_text(suggestion.diff)

    if args.holdout_out is not None:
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
        args.holdout_out.write_text(json.dumps(rows, indent=2))

    print("status:", suggestion.status)
    print("holdout:", json.dumps(suggestion.holdout, indent=2))
    print("gate:", suggestion.gate)
    print("metrics seed:", suggestion.metrics["seed"])
    print("metrics candidate:", suggestion.metrics["candidate"])
    print("adapter calls:", adapter.calls)
    print("attempts:", len(pipeline.optimizer.attempt_records))
    print("diff:\n", suggestion.diff[:3000])


if __name__ == "__main__":
    main()
