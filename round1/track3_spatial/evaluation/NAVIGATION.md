# Track 3 navigation benchmark

Run from round1. The first two commands after setting the interpreter refresh the measurement files. Run scripts in sequence to avoid CPU contention.

```powershell
$py = "$env:USERPROFILE\soil_env\Scripts\python.exe"
& $py -B -E track3_spatial/evaluation/benchmark_navigation.py --trials 20
& $py -B -E track3_spatial/evaluation/evaluate_frontiers.py
& $py -B -E -m unittest discover -s track3_spatial/starter
& $py -B -E track3_spatial/evaluation/verify_stage5.py
```

[Per-query counts](navigation_cases.csv) · [Totals](navigation_totals.csv) · [Timing statistics](navigation_timing.csv) · [Environment, observation digest and raw trials](navigation_results.json)

## Measurement design

Each of 23 snapshots contributes every ordered room pair, including 107 same-room queries overall. Of 567 queries, 413 are reachable including those trivial queries. A second workload uses 15 mirrored endpoint pairs across a bidirectional 15 by 15 grid. The grid is open and unusually favourable to a strong heuristic. Seven grid queries admit a different path chosen by the default A* compared with production BFS. Every variant passed all reachability, endpoint, edge and shortest-length checks against NetworkX.

The audit shares one frozen directed graph per snapshot, checking freshly built adjacency order against it. Production BFS runs unchanged against a graph provider. Expansion means starting to scan a room's outgoing adjacency, including an empty list. A goal popped and returned without scanning is not expanded. Edge examinations count each neighbour actually yielded, including already discovered neighbours and partial scans. Setup work is counted separately. Timing runs omit instrumentation.

### Why the counts differ

| Search | Replay expansions / edges | Grid expansions / edges |
|---|---:|---:|
| Production BFS, discovery | 1004 / 1168 | 3049 / 11478 |
| BFS, pop | 1154 / 1442 | 3135 / 11800 |
| Dijkstra, FIFO ties, pop | 1154 / 1442 | 3135 / 11800 |
| Dijkstra, room-ID ties, pop | 1154 / 1442 | 3168 / 11923 |
| Dijkstra, FIFO ties, discovery | 1004 / 1168 | 3049 / 11478 |
| A*, larger g then ID | 994 / 1282 | 322 / 1131 |
| A*, FIFO ties | 1029 / 1319 | 1890 / 7263 |

With FIFO ties, both matched termination controls assert identical room and edge sequences per query. A discovered goal can wait behind other rooms of equal or smaller distance. Standard Dijkstra completes the current adjacency scan and processes those rooms. Production BFS can stop mid-scan because all edges cost one. Discovery termination is a diagnostic for this special case only.

A* uses physical undirected hop distance to the target. Every traversable directed path is a physical walk of the same length. Thus h never exceeds true remaining cost, h(goal) = 0 and h(u) <= 1 + h(v) for each directed edge. Disconnected physical components default to zero. The audit checks these conditions. Building a fresh table for each nontrivial query adds 2600 expansions and 5040 neighbour examinations on replay, or 3375 and 12600 on the grid. Warm timings assume tables already available for an immutable snapshot and destination. They exclude cache management, storage and invalidation.

## Timing

Each cell gives the median and interquartile range (Q1–Q3) of batch mean microseconds per query. One warm-up batch precedes 20 shuffled batches per phase, seed 501. Search includes route reconstruction. Totals rebuild the navigation graph each time. Cold A* also builds the heuristic. The independently measured medians need not add up.

| Phase | Replay µs | Grid µs |
|---|---:|---:|
| Graph construction | 29.63 (27.27–33.65) | 2180.39 (2046.09–2289.06) |
| Heuristic construction | 6.64 (6.08–8.75) | 363.07 (318.62–387.43) |
| BFS search | 3.53 (3.08–4.11) | 221.96 (193.86–255.03) |
| Dijkstra search | 5.95 (4.37–6.61) | 423.52 (390.80–489.80) |
| A* search, prepared table | 5.08 (4.05–6.39) | 80.57 (76.23–100.36) |
| BFS total | 35.75 (31.08–38.87) | 2326.21 (2270.91–2633.02) |
| Dijkstra total | 38.17 (33.73–40.22) | 2625.40 (2548.73–2789.65) |
| Cold A* total | 46.52 (38.87–50.48) | 2589.75 (2435.17–2803.33) |
| Warm A* total | 36.78 (30.57–40.11) | 2204.02 (2116.77–2373.58) |

### Earlier exploratory measurements

The earlier in-memory runs reported these end-to-end medians in microseconds. Their original raw trials and edge counters were unavailable. The controlled rerun above reproduced the original expansion counts. Timing changes with scheduling, implementation details and trial batching.

| Earlier comparison | Replay BFS / alternative | Grid BFS / alternative |
|---|---:|---:|
| Dijkstra | 27.654 / 29.150 | 2284.157 / 2516.383 |
| Cold A* | 26.626 / 33.850 | 2039.867 / 2196.340 |
| Warm A* | 24.571 / 26.960 | 2526.303 / 2115.080 |

Keep BFS for unit costs and single-source frontier distances. Consider Dijkstra when crossing costs differ and remain nonnegative. A* is attractive for larger single-goal tasks with a cheap lower bound in the correct units or repeated queries that amortize preprocessing. The held-out policy results are documented in [FRONTIERS.md](FRONTIERS.md).
