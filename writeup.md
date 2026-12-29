# Track 3 — Spatial World Modelling

## Approach

`WorldModel.update_world_model()` accepts increasing step numbers, hashes payloads to ignore exact retries, and rejects conflicting retries or out-of-order input. It validates detections and converts their relative geometry before updating the map.

The model keeps an undirected physical room graph and a directional doorway registry. A successful crossing records the physical connection and verifies only the direction crossed as open. The reverse destination can be inferred, but the reverse direction remains unverified. `door_locked` marks the attempted direction blocked without assuming the reverse is blocked. Exit glimpses, crossings, failures and belief revisions are retained as evidence and history.

`to_world_xy()` adds the detection's range along heading plus bearing to the robot pose. `_update_objects()` obtains candidates through `_candidate()`: the default requires the same label, rejects conflicting known colors, and accepts a local track only within 0.75 m. Local cost is distance/0.75; new-track cost is 1.0. A remote candidate costs 0.90 and requires shared reliable color, two prior sightings, a missed revisit, no local candidate or competing detection, and a non-provisional track.

`_cost_matrix()` gives each detection its own new-object column. `_assign()` uses SciPy's Hungarian algorithm for a minimum-cost one-to-one assignment, then forbids chosen edges and resolves again to measure global ambiguity. Near-ties are flagged; exact ties create provisional tracks. I kept Hungarian over greedy because it resolves frame-wide competition: held-out accuracy was 85.3% versus 79.4%. Semantic matching is optional and off by default; strict labels reduce the risk of merging lookalike replacements.

`scene_relations.update()` maps frame-local relation targets to persistent IDs, keeps `on` directed and `next_to` symmetric, and stores evidence and belief changes. `_update_temporal()` separates existence from identity: an unambiguous first sighting is tentative, the second confirms it, and only misses with a visible reliable support count as eligible absences. Other misses are weak evidence. A return after visible absence raises a continuity warning; it cannot prove physical continuity.

Routes use BFS over verified open directed crossings. With unit edge costs, BFS gives shortest paths without Dijkstra's extra work or A* heuristic setup. `frontier_exploration.rank()` uses BFS distances to score doorway options by information, unfamiliar labels, repeated checks and travel; it ranks candidates and never takes the action. NetworkX stores graphs, NumPy builds cost matrices, and SciPy supplies assignment. The production model is deterministic and has no trained model.

```mermaid
flowchart TD
    A[Observation] --> B[Validate, order-check and deduplicate]
    B --> C[Update room graph and doorway evidence]
    C --> D[Transform detections to world coordinates]
    D --> E[Build costs and run Hungarian assignment]
    E --> F[Record object IDs and sightings]
    F --> G[Resolve semantic relations]
    G --> H[Update temporal and missing-evidence beliefs]
    H --> I[Map snapshot, BFS routes and frontier ranking]
```

## Results

| Measure | Development | Held-out |
|---|---:|---:|
| Baseline association | 39/45 (86.7%) | 29/34 (85.3%) |
| Without color | 84.4% | 79.4% |
| Without distance | 75.6% | 76.5% |
| Without room awareness | 84.4% | 82.4% |
| Greedy instead of Hungarian | 77.8% | 79.4% |

The labelled-set diagnostic split (re-scored from existing predictions; not yet archived) was 26/28 first sightings and 13/17 repeats in development, and 16/18 first sightings and 13/16 repeats held out. The supplied house replay has no independent object identity labels, so its 51 detections and 14 tracks do not yield identity accuracy. Observable replay checks recovered six visited rooms, six physical connections, nine crossed directions, seven verified-open directions and one lock transition without extra predictions. All 567 ordered room-pair queries matched the saved navigation reference.

All eight required demo payloads verified; 75 starter tests and 15 evaluation tests passed, as did the demo verifier. Removing color lost two held-out correct links and raised identity switches from three to six. Removing distance caused the largest accuracy drop. The frontier comparison did not show the production utility heuristic dominating: on eight held-out one-step cases, combined scoring gave 2.104 facts/action and 0.75 approach crossings; nearest gave 3.250 facts/action and zero approach crossings. These small cases show a tradeoff, not general exploration performance.

B1, an offline visibility/confidence clutter experiment, classified 481/481 synthetic holdout clutter detections while retaining all 600 genuine objects (Brier 0.000086, ECE 0.37%) when combined with spatial evidence. It was withheld from production because it depends on the simulator's noise and visibility distributions and estimates detection reliability, not long-term existence. B2's local appearance probabilities scored 88.0% mixed and 88.4% transfer holdout, below the global Hungarian reference at 90.6% and 93.0%. It reduced false births but increased wrong existing-ID predictions, so it does not control production assignments.

First and final house maps:

<p align="center">
<img src="round1/track3_spatial/outputs/visual/map_first_10.png" width="48%" alt="Map after the first ten observations">
<img src="round1/track3_spatial/outputs/visual/map_final.png" width="48%" alt="Final spatial map">
</p>

## Three Failures and What Happened

1. **Phantom bowl (noisy L7).** In `noisy_42_jndv5m17`, step 3 reports bowl `d1` at confidence 0.21 and 0.85 m. The model creates `obj_0004`; inspection at step 4 returns `unknown_target`, and steps 4–7 show only a box. A single weak detection should not establish confirmed existence. The lifecycle now leaves a first sighting tentative, but frontier familiarity still includes its label, so this is a partial fix. Reproduce from `round1/track3_spatial`: `python keyboard_world_agent.py --replay tests/recordings/noisy_42_jndv5m17 --exact-labels`.

2. **Cup/mug switches (noisy L5).** At steps 15–20, a green object stays near (2.601, 9.101) m on shelf `obj_0011` while labels alternate cup/mug. Strict-label matching switches between `obj_0009` and `obj_0013` four times in five transitions. An opt-in semantic penalty of 0.15 kept one ID on this replay; production remains strict because a different object can share appearance and position. Compare with `python keyboard_world_agent.py --replay tests/recordings/noisy_42_jndv5m17 --semantic-penalty 0.15`.

3. **Nearby replacement inherits an ID.** In the labelled `replacement` fixture, red cup A at 1.00 m is followed by a different red cup B at 1.69 m. With the same label, color, room and bearing, the old-track cost is 0.69/0.75 = 0.92, below the 1.00 new-track cost. The model returns A→A; expected is A→B. This is unresolved because the observations also fit a moved object. Reproduce with `python tests/compute_metrics.py failures` from `round1/track3_spatial`.

## Limitations

The house replay lacks independent identity labels. Custom association sets are small and synthetic, and aggregate accuracy includes first sightings. Costs are not calibrated probabilities. A detector false positive can create a tentative track; visually identical replacement and relocation can be indistinguishable. Frontier results use one-step constructed cases, not long interactive trajectories. B1 and B2 remain offline experiments.

## Next Steps

Add independently labelled house detections to score first and repeat sightings, test lifecycle behavior under changed clutter and visibility, and evaluate frontier choices across multi-step manual trajectories. I was not well versed in every algorithm at the start, so I compared their behavior experimentally before choosing what to retain. I plan to study them more systematically in Round 2. I was away on a winter trip and apologize for the gap in availability.