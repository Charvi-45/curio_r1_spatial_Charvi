# Decisions

Copy this to `DECISIONS.md`. Add an entry for each important technical decision.

## Example: how to rank prior examples (Memory)
- Chose: a weighted overlap score on room type, visible objects and mission.
- Why: easy to explain, and the threshold is easy to tune.
- Considered and rejected: BM25, because 22 examples are too few to need it.

## <your decision>
- Chose:
- Why:
- Considered and rejected:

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
