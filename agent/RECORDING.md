# Track 3 narrated recording plan

Target duration is seven minutes. Use actual footage of the project and the public agent conversations. Identify replayed observations as replay. Keep private terminals, account names, notifications, credentials and unrelated browser tabs off screen. Use the project's redacted copies for conversation excerpts.

Start in `round1/track3_spatial` with the project environment activated. The commands below use its Python interpreter.

| Time | Show | Narration prompts |
|---|---|---|
| 0:00?0:45 | Project instructions and the original request for manual control | Explain why you wanted to choose every action and how you kept the hidden layout out of the model. |
| 0:45?1:30 | Run `python starter/run_demos.py`. Open the two map PNGs in `outputs/visual/`. | Point out the fifth and sixth rooms and distinguish a traveled edge from an unverified exit. |
| 1:30?2:15 | Search demo 5 for `door_locked` and `possible_relocation`. | Explain why a lock revises traversability and why the red cup identity remains an inference. |
| 2:15?3:15 | Show your L7 observation and question in the agent transcript, then replay steps 3?7. | Explain why a single 0.21-confidence sighting should remain tentative. Point out the failed inspection and the first missing sighting. |
| 3:15?4:30 | Compare steps 15?20 in the two replays below. | Describe the unchanged green color and shelf. Count four ID switches and then zero. Explain why a genuine replacement is still possible. |
| 4:30?5:30 | Run `python tests/run_tests.py` and show `evaluation/fixed_ablation.csv`. | Explain why 90 passing regression tests can coexist with nine failed scenarios. Show the held-out change from 29/34 to 27/34 when color is removed. |
| 5:30?6:30 | Show the message requesting an ablation and the B1 and B2 reports. | Explain the visibility stress test and why better local probability scores did not earn a change to global assignment. |
| 6:30?7:00 | Show the decisions log and next experiment. | Summarize what you personally checked, one limitation and what information would resolve it. |

## Replay commands

```text
python keyboard_world_agent.py --replay tests/recordings/noisy_42_jndv5m17 --exact-labels
python keyboard_world_agent.py --replay tests/recordings/noisy_42_jndv5m17 --semantic-penalty 0.15
```

Use terminal search for `Step 16` after replay completes. Both runs read the same recording. The [failure table](../round1/track3_spatial/tests/FAILURES.md) gives the IDs to check.

After recording, verify access from a reviewer account and place the actual link in the root README and agent setup file.
