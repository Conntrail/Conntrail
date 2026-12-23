# Conntrail external trials

Runnable evidence from trying Conntrail on existing open-source agent projects before release.

| Date | Project | Focus | Result | Report |
|---|---|---|---|---|
| 2026-12-23 | [`2FastLabs/agent-squad`](https://github.com/2FastLabs/agent-squad) | AgentMatcher multi-agent routing prompt | Holdout 11/19 -> 19/19, p=0.0052, recommended (native lm15 rerun: 18/19, p=0.0087) | [report](2026-12-23-agent-squad/README.md) |

Each trial directory contains the dataset, Conntrail suggestion artifact (JSON + diff),
per-example holdout evidence, and a reproduction harness.
