# Track 3 — Spatial World Modelling

## Approach

`WorldModel.update_world_model()` checks that observations arrive in order. It ignores an exact repeat and rejects conflicting data for an already processed step. It validates detections, then updates rooms, doors and objects.

The model stores physical room connections in an undirected graph and keeps doorway state by direction. A successful crossing adds a room connection and confirms only the direction crossed as open. The opposite destination may be inferred, but that direction remains unverified. A `door_locked` result marks the attempted direction blocked. Door observations and every belief change are kept as evidence and history.

`to_world_xy()` combines the robot's heading, a detection's bearing and its distance to estimate the object's house coordinates. `_update_objects()` calls `_candidate()` to compare it with existing tracks. By default, labels must match and known colors must not conflict. Same-room matches must be within 0.75 m and cost distance/0.75; a new track costs 1.0. Cross-room matches cost 0.90 and require shared color, two earlier sightings, a missed revisit, no local or competing candidate, and a non-provisional track.

`_cost_matrix()` gives each detection its own new-track option. `_assign()` uses the Hungarian algorithm to find the lowest-cost set of matches for the whole frame, without giving one ID to two detections. It checks alternative assignments and marks close choices ambiguous; exact ties start a provisional track. Hungarian was retained over greedy matching because it handles competition across a frame: held-out accuracy was 85.3% versus 79.4%. Semantic matching is optional and off by default because different objects can look alike.

`scene_relations.update()` converts relation targets from temporary detection IDs to persistent object IDs. It stores `on` as directional and `next_to` as symmetric, along with evidence and belief changes. `_update_temporal()` tracks existence separately from identity: one clear sighting is tentative, two confirm it, and absence counts only when the object's support is visible and reliable. A return after visible absence raises a warning; the model cannot know whether it is the same physical item.

Routes use BFS over verified open directions. All crossings have equal cost, so BFS finds shortest routes without Dijkstra's extra work or A* heuristic setup. It matched all 567 saved room-pair answers. `frontier_exploration.rank()` also uses BFS distances, then ranks doorways by information, unfamiliar labels, repeat checks and travel. It only recommends options; it does not act for the user. The model uses NetworkX graphs, NumPy cost matrices and SciPy assignment. Production is deterministic and uses no trained model.

```mermaid
flowchart TD
    A[Observation] --> B[Check order and deduplicate]
    B --> C[Update rooms, doors and evidence]
    C --> D[Convert detections to house coordinates]
    D --> E[Assign persistent object IDs]
    E --> F[Record relations and temporal beliefs]
    F --> G[Show map, routes and ranked frontiers]
```

## Results

| Measure | Development | Held-out |
|---|---:|---:|
| Baseline object matching | 39/45 (86.7%) | 29/34 (85.3%) |
| Without color | 84.4% | 79.4% |
| Without distance | 75.6% | 76.5% |
| Without room awareness | 84.4% | 82.4% |
| Greedy matching | 77.8% | 79.4% |

A re-score of existing labelled predictions found first-sighting accuracy of 26/28 (dev) and 16/18 (held-out); repeat-sighting accuracy was 13/17 and 13/16. This split is not yet in the archived reports. The house replay has no independent object IDs, so its 51 detections and 14 tracks are counts, not accuracy. It matched the recorded six rooms, six connections, nine crossed directions, seven open directions and one lock transition without extra predictions. All 567 room-pair route answers matched the reference.

All eight demos verified; 75 starter tests and 15 evaluation tests passed, as did the demo verifier. Removing color lost two correct held-out matches and raised switches from three to six. Removing distance caused the largest accuracy drop. On eight small held-out frontier cases, combined ranking found 2.104 facts/action after 0.75 crossings; choosing the nearest doorway found 3.250 facts/action with no extra crossings. The utility score therefore shows a tradeoff, not a general win.

B1 was an offline visibility/confidence experiment. With spatial evidence, it found all 481 synthetic clutter detections and retained all 600 genuine objects (Brier 0.000086, ECE 0.37%). I withheld it because the result depends on this simulator's noise and visibility patterns and does not measure long-term existence. B2's local appearance probabilities scored 88.0% and 88.4% on two holdouts, below global Hungarian results of 90.6% and 93.0%. B2 reduced false births but increased wrong existing-ID matches, so it does not control production assignments.

First and final house maps:

<p align="center">
<img src="round1/track3_spatial/outputs/visual/map_first_10.png" width="48%" alt="Map after the first ten observations">
<img src="round1/track3_spatial/outputs/visual/map_final.png" width="48%" alt="Final spatial map">
</p>

## Three Failures and What Happened

1. **Phantom bowl, noisy L7.** In `noisy_42_jndv5m17`, step 3 reports bowl `d1`, confidence 0.21, distance 0.85 m. The model creates `obj_0004`; inspection at step 4 returns `unknown_target`, and steps 4–7 show only a box. One weak detection should not confirm existence. A first sighting now stays tentative, but frontier familiarity still counts its label, so this is a partial fix. Reproduce from `round1/track3_spatial`: `python keyboard_world_agent.py --replay tests/recordings/noisy_42_jndv5m17 --exact-labels`.

2. **Cup/mug switches, noisy L5.** At steps 15–20, a green object stays near (2.601, 9.101) m on shelf `obj_0011`, while labels alternate cup/mug. The default matcher switches between `obj_0009` and `obj_0013` four times in five transitions. The optional semantic penalty 0.15 kept one ID in this replay. It remains off by default because lookalike replacements are possible. Compare with `python keyboard_world_agent.py --replay tests/recordings/noisy_42_jndv5m17 --semantic-penalty 0.15`.

3. **Replacement gets old ID.** In the labelled `replacement` fixture, red cup A at 1.00 m is followed by a different red cup B at 1.69 m. The same label, color, room and bearing make the old-track cost 0.92, below the 1.00 new-track cost. The model returns A→A instead of A→B. This remains unresolved because the observations also fit a moved cup. Reproduce with `python tests/compute_metrics.py failures` from `round1/track3_spatial`.

## Limitations

The house replay has no independent object IDs. The custom identity sets are small and synthetic; costs are not calibrated probabilities. False detections can still create tentative tracks, and identical replacement versus relocation may be impossible to distinguish from one view. Frontier results come from short constructed cases. B1 and B2 remain offline.

## Next Steps

Add labelled house observations, test lifecycle decisions under different noise, and compare frontier choices over longer manual runs. I was not well versed in every algorithm at the start, so I used small experiments to see how they behaved. I plan to study them more in Round 2. I was away on a winter trip and apologize for the gap in availability.