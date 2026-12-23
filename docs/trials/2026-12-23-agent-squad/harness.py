"""Reproduction harness for the 2026-12-23 agent-squad suggestion trial.

From the Conntrail repo root (with agent-squad, openai and python-dotenv installed):

    PYTHONPATH=src:. python docs/trials/2026-12-23-agent-squad/harness.py \
        --max-metric-calls 24 --out /tmp/suggestion.json --diff-out /tmp/suggestion.diff

Also supports ``--baseline-only`` to score the weak baseline prompt on all splits.
Requires OPENROUTER_API_KEY in the repo-root .env (or environment).
"""
import argparse
import asyncio
import json
import os
from pathlib import Path

from agent_squad.agents import Agent, AgentOptions
from agent_squad.classifiers import OpenAIClassifier, OpenAIClassifierOptions
from dotenv import load_dotenv

from conntrail import ConntrailConfig
from conntrail.gepa import PromptConstraints, PromptSuggestionPipeline, PromptTarget
from conntrail.interceptor import NodeInterceptor

REPO_ROOT = Path(__file__).resolve().parents[3]
DATASET = Path(__file__).with_name("dataset.json")
OUT = Path("agent_squad_retention_suggestion.json")
DIFF_OUT = Path("agent_squad_retention_suggestion.diff")

WEAK_PROMPT = """You are AgentMatcher. Choose the single best agent id for the user's request from the agent list.

<agents>
{{AGENT_DESCRIPTIONS}}
</agents>

<history>
{{HISTORY}}
</history>

Reply with the selected agent id and a confidence."""


class StubAgent(Agent):
    async def process_request(self, input_text, user_id, session_id, chat_history, additional_params=None):
        raise NotImplementedError


def ensure_template(instructions: str) -> str:
    template = instructions
    if "{{AGENT_DESCRIPTIONS}}" not in template:
        template += "\n\n<agents>\n{{AGENT_DESCRIPTIONS}}\n</agents>"
    if "{{HISTORY}}" not in template:
        template += "\n\n<history>\n{{HISTORY}}\n</history>"
    return template


class AgentSquadAdapter:
    input_keys = ("message",)
    output_field = "agent"

    def __init__(self, classifier, agents):
        self.classifier = classifier
        self.agents = agents
        self.calls = 0

    def run(self, instructions, inputs, config):
        template = ensure_template(instructions)
        self.classifier.set_agents(self.agents)

        async def decision(state):
            self.classifier.prompt_template = template
            result = await self.classifier.classify(state["message"], [])
            selected = result.selected_agent.id if result.selected_agent else "unknown"
            return {"message": state["message"], "agent": selected}

        interceptor = NodeInterceptor(
            decision,
            node_id="agent_squad_router",
            config=config,
            input_key="message",
            route_key="agent",
        )
        state = asyncio.run(interceptor({"message": inputs["message"]}))
        self.calls += 1
        return {"agent": state["agent"]}

    def metric(self, gold, output):
        return 1.0 if output.get("agent") == gold.get("agent") else 0.0


def load_splits():
    data = json.loads(DATASET.read_text())
    agents = {}
    for a in data["agents"]:
        agent = StubAgent(AgentOptions(name=a["name"], description=a["description"]))
        agents[agent.id] = agent
    by_label = {}
    for ex in data["examples"]:
        normalized = {**ex, "agent": ex["label"]}
        by_label.setdefault(ex["label"], []).append(normalized)
    assert set(by_label) == {
        "helpdesk-agent",
        "billing-agent",
        "incident-agent",
        "retention-agent",
    }
    retention = by_label["retention-agent"]
    assert len(retention) == 24
    train = retention[:10]
    val = retention[10:14]
    holdout = retention[14:]
    for label in ("incident-agent", "billing-agent", "helpdesk-agent"):
        items = by_label[label][:8]
        train.extend(items[:3])
        holdout.extend(items[5:8])
    return data, agents, train, val, holdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--max-metric-calls", type=int, default=16)
    parser.add_argument("--classifier-model", default="openai/gpt-4o-mini")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--diff-out", type=Path, default=DIFF_OUT)
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"

    data, agents, train, val, holdout = load_splits()
    classifier = OpenAIClassifier(
        OpenAIClassifierOptions(
            api_key=os.environ["OPENROUTER_API_KEY"],
            model_id=args.classifier_model,
        )
    )
    adapter = AgentSquadAdapter(classifier, agents)
    target = PromptTarget(
        name="agent_squad_classifier.prompt_template",
        instructions=WEAK_PROMPT,
        constraints=PromptConstraints(max_chars=3000),
    )

    if args.baseline_only:
        for name, split in (("train", train), ("val", val), ("holdout", holdout)):
            correct = 0
            mistakes = []
            for ex in split:
                out = adapter.run(WEAK_PROMPT, {"message": ex["message"]}, ConntrailConfig(sample_rate=0.0, capture_cost=False, async_mode=True, on_alert=None))
                ok = out["agent"] == ex["agent"]
                correct += int(ok)
                if not ok:
                    mistakes.append((ex["message"], ex["agent"], out["agent"]))
            print(f"{name}: {correct}/{len(split)} = {correct/len(split):.3f}")
            for m in mistakes:
                print("  WRONG", m)
        return

    from examples.gepa.run_live import make_lm

    reflection_lm = make_lm(
        os.environ.get("CONNTRAIL_GEPA_REFLECTION_MODEL", "openrouter/deepseek/deepseek-v4.1-flash"),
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
