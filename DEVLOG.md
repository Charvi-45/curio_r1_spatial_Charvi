# Track 3 development log

The December 26 association table is the original dated report. The surrounding entries were reconstructed from Git dates, public Codex transcripts and saved results during submission preparation. Dates follow local time in India. Session filenames can start on the preceding date.

## 2026-12-25 ? Scope and setup

Initialized the kit and set the Track 3 agent rules. The starter supplied observations and coordinate conversion but no finished map or query results. The first design problem was separating frame-local detection IDs from persistent identities. Next step was to build the registry and verify successful crossings before adding route queries.

## 2026-12-26 — Track 3 object association verification

Ran the fixed ablations with Python 3.10.10, NetworkX 3.4.2 and SciPy 1.15.3 in soil_env. Each run started fresh. Accuracy counts correct predecessor links including first sightings. Times are median total update milliseconds over five replays.

| Dataset | Method | Accuracy | False merges | False splits | Switches | ms |
|---|---|---:|---:|---:|---:|---:|
| Development | Full | 39/45 | 5 | 1 | 4 | 4.116 |
| Development | No colour | 38/45 | 5 | 2 | 5 | 6.113 |
| Development | No distance | 34/45 | 2 | 9 | 9 | 6.170 |
| Development | No room | 38/45 | 5 | 2 | 5 | 5.185 |
| Development | Greedy | 35/45 | 9 | 1 | 7 | 4.182 |
| Held-out | Full | 29/34 | 4 | 1 | 3 | 3.035 |
| Held-out | No colour | 27/34 | 5 | 2 | 6 | 2.745 |
| Held-out | No distance | 26/34 | 2 | 6 | 6 | 3.046 |
| Held-out | No room | 28/34 | 4 | 2 | 4 | 2.755 |
| Held-out | Greedy | 27/34 | 6 | 1 | 5 | 2.177 |

The supplied 23 frames contained 51 detections. The full model stored 14 tracks. The red cup obj_0007 appeared in R4 at steps 6 and 7, was missed on the step 15 revisit and was associated with a cup in R3 at step 19. Estimated displacement was 8.488 m. The new-ID alternative cost 0.10 more than relocation, above the 0.05 ambiguity threshold. No associations were flagged. This log has no independent identity truth. Removing colour or room produced 15 tracks and no relocation. Removing distance or using greedy produced 14 tracks and one relocation.

Five development failures remain reproducible. A hidden original and a moved cup give identical observations. An exact tie gives no unique identity and creates a provisional split. A near tie selects the wrong twin despite an ambiguity flag. Crossing twins exchange IDs because nearest positions favour the opposite pairing. A nearby replacement inherits an old ID inside the radius. The latter three illustrate limits of the available cues and model assumptions. The held-out rapid move also splits because it lacks the required history.

Reproduce from round1 with soil_env Python and -B -E track3_spatial/evaluation/fixed_ablation.py. See [metrics](round1/track3_spatial/evaluation/fixed_ablation.csv), [plot](round1/track3_spatial/evaluation/ablation.svg) and [trace](round1/track3_spatial/evaluation/supplied_trace.json). Production changes await approval.

## 2026-12-26 ? Navigation and exploration

Compared BFS, Dijkstra and A* over the supplied trajectory. All agreed on path lengths. The apparent expansion advantage for BFS depended on termination and tie rules. Compared frontier policies on labelled scenarios. Nearest outperformed the combined heuristic on held-out facts per action. Kept the trade-off explicit and planned to inspect visual replay for errors.

## 2026-12-27 ? Evidence, maps and manual debugging

Checked duplicate frames and relationship counting. Reciprocal reports can describe one observation, so stored both reports but counted distinct frames. Added first and final map pictures and consolidated the archived evaluations. Connected the keyboard agent to the existing world model. The normal runner can end before the agent sees the final observation, so the manual wrapper records terminal frames as well. Next step was manual exploration with controlled noise.

## 2026-12-28 ? Manual failures and uncertainty

The manual seed-42 recording exposed the L7 phantom bowl and the L5 cup/mug split. The running console still had the previous wrapper after frontier diagnostics were added. Replayed the saved observations and started a new console to verify the rankings. Tested disappearance, replacement and label confusion. Temporal evidence helped identify uncertainty in synthetic gaps, but the manual recordings contained no eligible absence under the conservative rule.

Compared exact matching with opt-in semantic matching and tested local and joint probability diagnostics. Confidence alone flagged genuine partial detections. Visibility helped on intact simulator output but sensitivity to corrupted flags remained. Learned appearance improved local scores while increasing some incorrect existing-track choices. Kept both Bayesian experiments offline.

## 2026-12-28 ? Submission preparation

Froze matching changes and audited the task brief. The simulator package was ignored, dependency pins were missing and three saved demos lagged behind the model. Corrected packaging, located original Codex sessions, exported redacted chats and failures, added test entry points and refreshed demos and test reports. The shared environment had unrelated dependency conflicts. The project pins installed in an isolated environment and all 90 automated tests passed. Nine labelled scenarios still failed end to end and are reported separately.

Prepared documentation and replay copies with relative image references. Remaining checks include the narrated recording, private repository access and a fresh clone of the final approved commit.
