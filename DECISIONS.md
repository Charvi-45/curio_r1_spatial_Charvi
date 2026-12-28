# Track 3 technical decisions

## 2026-12-26 — Track 3 association baseline

Retain the 0.75 m radius, 1.00 new-object cost, 0.90 cross-room cost and 0.05 ambiguity gap. No held-out tuning. The full model had the highest development link accuracy of the five variants (39/45). Greedy produced nine development merges versus five with global assignment. Removing distance reduced merges but raised splits from one to nine. Colour is the only configured stable attribute, so its removal also prevents relocation. Removing room information applies local distance gating everywhere.

Keep relocation inferred. A missed revisit cannot distinguish occlusion from movement. A gap above the ambiguity threshold says only that the configured costs favour one explanation. The full model recovered one of two true held-out moves and predicted one false move. Preserve the five development counterexamples for future regression checks. Defer changes to matching and semantic relations pending review.

## 2026-12-26 - Track 3 navigation and frontier selection

Retain BFS for shortest verified routes, reachability and travel to frontier origins. Each open directed crossing costs one. FIFO traversal discovers rooms in nondecreasing crossing count, so the first parent of the goal gives a shortest path. Search costs O(V + E) time and O(V) additional space. One BFS supplies all reachable frontier distances. The navigation graph is rebuilt from the current doorway beliefs to respect revisions.

The controlled comparison used 567 ordered queries across 23 snapshots and 15 routes on a 225-room grid. BFS, Dijkstra and A* all agreed with NetworkX on reachability and shortest length. On replay, production BFS expanded 1,004 rooms and examined 1,168 edges. FIFO-tie Dijkstra expanded 1,154 and examined 1,442. The entire gap disappeared when termination matched. BFS stops at discovery while standard Dijkstra settles the goal on removal. Stopping Dijkstra on discovery would be unsafe with general weighted edges. Room-ID ties changed grid work and some equally short routes.

Replay median end-to-end microseconds per query over 20 shuffled batches were 35.75 for BFS, 38.17 for Dijkstra and 46.52 for cold A*. Graph construction alone measured 29.63 microseconds. Timing ranges overlap. A* uses undirected physical hop distance as a consistent lower bound because every verified arc has a physical edge. The table itself needs a BFS. On the grid, warm A* measured 2.204 ms versus 2.326 ms for BFS and 2.590 ms for cold A*. Its search expansions rose from 322 to 1,890 when equal priorities used FIFO instead of preferring deeper paths. These small samples do not establish universal speedups.

Consider Dijkstra for unequal nonnegative costs, especially all-destination searches. Consider A* for larger goal-directed searches with an inexpensive consistent lower bound in matching units or reusable tables keyed by goal and physical graph revision. Reassess admissibility if the cost model changes. Do not use raw metres to estimate a crossing count.

Retain the current frontier weights without held-out tuning. On eight synthetic one-step held-out cases, mean facts per action were 2.287 for uniform random, 3.250 for nearest, 2.010 for information-only and 2.104 for combined utility. Information-only had the highest new-room rate (62.5%). Combined utility reduced mean approach travel from 1.125 to 0.750 crossings versus information-only. The heuristic is a configurable trade-off. Fixed replay cannot establish interactive efficiency.

See [navigation benchmark](round1/track3_spatial/evaluation/NAVIGATION.md) and [frontier comparison](round1/track3_spatial/evaluation/FRONTIERS.md).

## 2026-12-27 ? Count observations once

Exact retries leave the model unchanged. Conflicting retries and older unseen frames raise errors. Reapplying every frame would inflate sighting counts. Likewise, a reciprocal pair of relationship reports from one frame contributes one observed frame. Preserving both reports keeps their provenance available.

## 2026-12-27 ? Preserve manual control

The wrapper records the initial frame, each action before execution and each resulting frame before the model update. It displays frontier suggestions without executing them. A policy-driven rollout would have changed the observation sequence and obscured the human-discovered failures. Replaying stored detections also avoids relying on a seed to recreate keyboard commands.

## 2026-12-28 ? Separate absence, existence and identity

Use a clearly visible previous support as a conservative opportunity to notice absence. Time in another room cannot establish disappearance. Keep single sightings tentative and retain histories through missing and dormant states. Deleting singletons would hide false positives from later analysis. The three-miss continuity warning is a heuristic, and similar sightings cannot prove the original object returned.

## 2026-12-28 ? Keep semantic matching optional

Exact labels fragmented the green cup in L5. A configurable local penalty with corroborating attributes preserved the track on replay. Development selection favored 0.15. Genuine replacements at similar positions can inherit the previous ID, so the default remains exact matching. Label voting is diagnostic because repeated misclassification can outvote an initially correct reading.

## 2026-12-28 ? Retain global assignment and test probabilities separately

Hungarian assignment enforces one-to-one use of existing tracks. Independent top choices can conflict. Local and joint estimates remain diagnostic because they depend on uncalibrated priors and candidate coverage. A joint distribution cannot recover a candidate the label gate removed.

The [B1 experiment](round1/track3_spatial/evaluation/B1_VISIBILITY.md) estimates confidence and visibility together. Counting low confidence and occlusion as independent evidence would penalize the same effect twice. Its clean separation on simulated inputs weakened when visibility flags were flipped. The [B2 experiment](round1/track3_spatial/evaluation/B2_APPEARANCE.md) improved local probability scores, but the unrestricted candidate set gave a shelf substantial weight for a mug. With the existing gate, wrong existing-track choices increased. Neither experiment changes the default assignment or removes observations.

## 2026-12-28 ? Freeze and reproduce

Retain the supplied public API, keep the simulator source in version control and pin the verified environment. Use thin test entry points that call the original scenario definitions and scorers. This avoids maintaining divergent copies. Preserve the original sessions separately from redacted submission evidence.
