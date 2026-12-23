# Conntrail external trials

Runnable evidence from trying Conntrail on existing open-source agent projects before release.

| Date | Project | Focus | Result | Report |
|---|---|---|---|---|
| 2026-12-23 | [`2FastLabs/agent-squad`](https://github.com/2FastLabs/agent-squad) | AgentMatcher multi-agent routing prompt | Holdout 11/19 -> 19/19, p=0.0052, recommended (native lm15 rerun: 18/19, p=0.0087) | [report](2026-12-23-agent-squad/README.md) |
| 2026-12-23 | [`openai/openai-cs-agents-demo`](https://github.com/openai/openai-cs-agents-demo) | Agents SDK Triage Agent routing instructions (DeepSeek vs GPT-4o-mini student A/B) | DeepSeek: 17/24 -> 24/24, p=0.0089, recommended, $0.0067/fixed; GPT-4o-mini: 21/24 -> 24/24, p=0.125, rejected (underpowered), $0.0132/fixed | [report](2026-12-23-openai-agents-demo/README.md) |

Each trial directory contains the dataset, Conntrail suggestion artifact (JSON + diff),
per-example holdout evidence, and a reproduction harness.
