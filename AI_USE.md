# AI use ? Track 3

| Agent and model | Purpose | Files or components |
|---|---|---|
| OpenAI Codex CLI 0.180.0, recorded main-session model `gpt-6.3-astra` | Design discussions, implementation, debugging, tests and visualizations | Track 3 world model, object relations, navigation, exploration, replay and maps |
| Same Codex sessions | Offline experiments, reproduction, packaging and drafting documentation | Track 3 evaluation, tests, results, README, write-up, agent setup and project logs |
| Codex automatic review, recorded as `codex-auto-review` | Review of requested tool operations | Auxiliary review sessions in the log inventory |

## How I directed the work

I asked for an explanation and approval step before implementation. I separated the room graph, object identity, belief revision and navigation tasks. I then requested a keyboard agent that left exploration decisions to me and logged the observations for replay. I asked for tests that separated tracking accuracy from improvements in uncertainty reporting.

## An error I challenged

The agent initially reported that the frontier display had been added, but I could not see it in my live run. I asked why. The session had started before the wrapper changed, so that process was still running the earlier code. Comparing the session and file timestamps identified the problem. Replay recovered the rankings, and a new session verified the updated interface.

I also questioned whether confidence-based warnings generalized. The first manual sample looked successful. I requested held-out evaluation and a visibility ablation before integration. Synthetic testing exposed false alarms on genuine partially visible objects. I kept the experimental scores outside production matching.

## Personal contribution

I chose the manual actions and identified the phantom bowl in L7 and the repeated green cup/mug identity switches in L5. I raised the possibility of a real replacement, requested the comparison with label noise and set the requirement to preserve the existing matcher during evaluation. I also stopped further algorithm work for submission preparation.

The available evidence establishes manual investigation and experiment direction. It does not establish sole authorship of a particular source file or function, so no independently written code is claimed here.

## Tools and evidence

This is the spatial track. No decision-model mock applies. The supplied detector and simulator support optional experiments. The required demo replay uses the supplied observations directly.

See [agent setup](agent/SETUP.md), [session inventory](agent/logs/curio_manifest.json) and [failure evidence](round1/track3_spatial/tests/FAILURES.md).
