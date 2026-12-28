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
I divided the implementation into smaller stages: room and doorway mapping, navigation, persistent object identification, relationship modelling, uncertainty handling and frontier exploration. Before moving to the next stage, i asked the agent to explain its approach and the alternatives available. i then decided which approach to proceed with.

i also manually explored the simulator using keyboard controls rather than relying entirely on automated tests. Based on the failures I encountered, I directed the agent to investigate their causes, experiments and compare potential solutions before modifying the existing implementation.

One thing the agent got wrong, and how you caught it:

During manual exploration of the noisy environment, I noticed that the same green cup was repeatedly assigned different persistent IDs whenever its detected label changed between "cup" and "mug", despite its colour, position and surroundings remaining unchanged.

The original matching algorithm treated different labels as incompatible. I identified this problem by comparing the observations and object histories across consecutive steps. I then asked the agent to investigate semantic compatibility, weighted feature matching and temporal evidence, while also considering whether the original object could genuinely have been replaced by another objectThe initial implementation did not check whether an observation had already been processed. While manually replaying observations and inspecting the cup–saucer relationship, I noticed that the evidence count increased when I replayed an earlier observation, even though no new information had been received.

I asked the agent to investigate whether duplicate observations were also affecting object histories, doorway evidence and last-seen information. The investigation confirmed that repeated observations could incorrectly strengthen existing beliefs and, in some cases, corrupt temporal information.

I directed the agent to introduce a processed-observation registry so that identical observations would not be processed twice, and to add regression tests verifying this behaviour..

This led to further experiments on semantic matching and the limitations of object identification under partial observations. I also made AI run different algorithms like Dijkstra,A* and bfs algorithms, i made viisual graphs to view the trajectory

.

See [agent setup](agent/SETUP.md), [session inventory](agent/logs/curio_manifest.json) and [failure evidence](round1/track3_spatial/tests/FAILURES.md).
