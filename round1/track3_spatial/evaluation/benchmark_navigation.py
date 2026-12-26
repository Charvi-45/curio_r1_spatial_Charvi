"""Read-only navigation comparison. Run from round1 with the soil_env interpreter."""
import argparse
import csv
import hashlib
import heapq
import json
import random
import statistics
import sys
from collections import deque
from copy import deepcopy
from pathlib import Path
from time import perf_counter_ns

import networkx as nx
import scipy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "starter"))
from world_model import WorldModel

SOURCE = HERE.parent / "observations.jsonl"
BFS = WorldModel.shortest_known_route


class Prepared:
    """Run the production method on a supplied graph, without rebuilding it."""
    def __init__(self, graph):
        self.directed = graph

    def _navigation_graph(self):
        return self.directed


class Counted:
    """Only used in untimed trials. Count actual yields, including a partial scan."""
    def __init__(self, graph):
        self.graph = graph
        self.expanded = []
        self.examined = []

    def __contains__(self, node):
        return node in self.graph

    def successors(self, u):
        self.expanded.append(u)
        for v in self.graph.successors(u):
            self.examined.append((u, v))
            yield v


def path(parent, node):
    result = []
    while node is not None:
        result.append(node)
        node = parent[node]
    return result[::-1]


def bfs_pop(w, start, goal):
    g = w._navigation_graph()
    parent = {start: None}
    queue = deque([start])
    while queue:
        u = queue.popleft()
        if u == goal:
            return path(parent, u)
        for v in g.successors(u):
            if v not in parent:
                parent[v] = u
                queue.append(v)


def dijkstra(w, start, goal, *, discover=False, by_id=False):
    g = w._navigation_graph()
    if start not in g or goal not in g:
        return None
    best, parent = {start: 0}, {start: None}
    heap = [(0, 0, start)]
    serial = 0
    while heap:
        cost, _, u = heapq.heappop(heap)
        if cost != best[u]:
            continue
        if u == goal:
            return path(parent, u)
        for v in g.successors(u):
            candidate = cost + 1
            if v not in best or candidate < best[v]:
                best[v], parent[v] = candidate, u
                # This diagnostic early stop is valid ONLY for uniform costs.
                if discover and v == goal:
                    return path(parent, v)
                serial += 1
                heapq.heappush(heap, (candidate, v if by_id else serial, v))


def heuristic(physical, goal):
    """Unit-hop distance after relaxing direction and removing restrictions."""
    h = {goal: 0}
    queue = deque([goal])
    while queue:
        u = queue.popleft()
        for v in physical[u]:
            if v not in h:
                h[v] = h[u] + 1
                queue.append(v)
    return h


def astar(w, start, goal, h=None, *, fifo=False):
    g = w._navigation_graph()
    if start not in g or goal not in g:
        return None
    if start == goal:
        return [start]
    if h is None:
        h = heuristic(w.graph, goal)
    best, parent = {start: 0}, {start: None}
    heap = [(h.get(start, 0), 0, start, 0)]
    serial = 0
    while heap:
        _, _, u, cost = heapq.heappop(heap)
        if cost != best[u]:
            continue
        if u == goal:
            return path(parent, u)
        for v in g.successors(u):
            candidate = cost + 1
            if v not in best or candidate < best[v]:
                best[v], parent[v] = candidate, u
                serial += 1
                heapq.heappush(heap, (candidate + h.get(v, 0),
                                      serial if fifo else -candidate, v, candidate))


def cases():
    w = WorldModel()
    replay = []
    for line in SOURCE.read_text(encoding="utf8").splitlines():
        w.update_world_model(json.loads(line))
        snapshot = deepcopy(w)
        replay.extend((snapshot, a, b) for a in snapshot.graph for b in snapshot.graph)
    grid = WorldModel()
    for u, v in nx.grid_2d_graph(15, 15).edges:
        grid.graph.add_edge(u, v)
        for a, b in ((u, v), (v, u)):
            grid.doorways[a, b] = dict(destination=b, destination_status="known",
                                       traversability="open", traversability_status="known")
    return {"replay": replay, "grid": [(grid, (0, i), (14, 14-i)) for i in range(15)]}


def audit(dataset, workloads):
    variants = {
        "bfs": BFS, "bfs_pop": bfs_pop, "dijkstra": dijkstra,
        "dijkstra_id": lambda w,a,b: dijkstra(w,a,b,by_id=True),
        "dijkstra_discover": lambda w,a,b: dijkstra(w,a,b,discover=True),
        "astar": astar, "astar_fifo": lambda w,a,b,h: astar(w,a,b,h,fifo=True),
    }
    snapshots, tables, rows, batch = {}, {}, [], []
    for index, (w, a, b) in enumerate(workloads):
        if w not in snapshots:
            g = w._navigation_graph()
            assert set(g) == set(w.graph) and all(w.graph.has_edge(*edge) for edge in g.edges)
            snapshots[w] = Prepared(nx.freeze(g))
        ready = snapshots[w]
        g = ready.directed
        if (w,b) not in tables:
            tables[w,b] = heuristic(w.graph,b)
        h = tables[w,b]
        batch.append((w, ready, a, b, h))
        distance = nx.single_source_shortest_path_length(g,a).get(b)
        assert h[b] == 0 and (distance is None or h.get(a,0) <= distance)
        assert all(h.get(u,0) <= 1+h.get(v,0) for u,v in g.edges)
        assert list(w._navigation_graph().edges) == list(g.edges)
        original = w.shortest_known_route(a,b)
        traces = {}
        for name, fn in variants.items():
            counted = Counted(g)
            is_astar = name.startswith("astar")
            result = fn(Prepared(counted), a, b, *([h] if is_astar else []))
            valid = (result is None if distance is None else
                     bool(result) and result[0] == a and result[-1] == b and
                     len(result)-1 == distance and all(g.has_edge(u,v) for u,v in zip(result,result[1:])))
            assert valid, (dataset,index,name,a,b,distance,result)
            traces[name] = (counted.expanded, counted.examined)
            prep = is_astar and a != b
            rows.append(dict(dataset=dataset, case=index, snapshot=len(snapshots)-1,
                             start=str(a), goal=str(b), algorithm=name, correct=int(valid),
                             same_path=int(original==result), reachable=int(distance is not None),
                             expanded=len(counted.expanded), examined=len(counted.examined),
                             cold_h_expanded=len(h) if prep else 0,
                             cold_h_examined=sum(len(w.graph[v]) for v in h) if prep else 0))
        assert traces["bfs_pop"] == traces["dijkstra"], (dataset,index,"pop")
        assert traces["bfs"] == traces["dijkstra_discover"], (dataset,index,"discovery")
    return batch, rows


def time_batch(dataset, batch, trials):
    # The immutable snapshot and target identify a warm heuristic table.
    tasks = {
        "graph_build": lambda w,r,a,b,h: w._navigation_graph(),
        "heuristic_build": lambda w,r,a,b,h: heuristic(w.graph,b) if a != b else None,
        "bfs_search": lambda w,r,a,b,h: BFS(r,a,b),
        "bfs_pop_search": lambda w,r,a,b,h: bfs_pop(r,a,b),
        "dijkstra_search": lambda w,r,a,b,h: dijkstra(r,a,b),
        "astar_search": lambda w,r,a,b,h: astar(r,a,b,h),
        "bfs_total": lambda w,r,a,b,h: BFS(w,a,b),
        "dijkstra_total": lambda w,r,a,b,h: dijkstra(w,a,b),
        "astar_total": lambda w,r,a,b,h: astar(w,a,b),
        "astar_warm_total": lambda w,r,a,b,h: astar(w,a,b,h),
    }
    rng = random.Random(501)
    samples = {name: [] for name in tasks}
    order = list(tasks)
    for trial in range(trials+1):
        rng.shuffle(order)
        for name in order:
            fn = tasks[name]
            t = perf_counter_ns()
            for args in batch:
                fn(*args)
            elapsed = (perf_counter_ns()-t)/len(batch)/1000
            if trial:
                samples[name].append(elapsed)
    summary = []
    for name, values in samples.items():
        q1, med, q3 = statistics.quantiles(values,method="inclusive")
        summary.append(dict(dataset=dataset, phase=name, median_us=med, q1_us=q1, q3_us=q3,
                            iqr_us=q3-q1, min_us=min(values), max_us=max(values)))
    return samples, summary


def save(filename, rows):
    with (HERE / filename).open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    if not __debug__ or args.trials < 4:
        parser.error("Enable assertions and use at least four trials")
    if (sys.version_info[:3], nx.__version__, scipy.__version__) != ((3,10,10),"3.4.2","1.15.3"):
        raise RuntimeError("Verify soil_env versions")
    data = dict(python=sys.version, executable=sys.executable, networkx=nx.__version__,
                scipy=scipy.__version__, trials=args.trials, seed=501,
                observations_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                trial_means_us={}, totals=[])
    counts, timing = [], []
    for dataset, workloads in cases().items():
        batch, rows = audit(dataset, workloads)
        counts.extend(rows)
        for name in sorted({row["algorithm"] for row in rows}):
            group = [r for r in rows if r["algorithm"] == name]
            total = dict(dataset=dataset,algorithm=name,queries=len(group))
            for k in ("correct","same_path","reachable","expanded","examined",
                      "cold_h_expanded","cold_h_examined"):
                total[k] = sum(r[k] for r in group)
            data["totals"].append(total)
            print(dataset,name,total["correct"],total["expanded"],total["examined"])
        samples, summary = time_batch(dataset,batch,args.trials)
        data["trial_means_us"][dataset] = samples
        timing.extend(summary)
    save("navigation_cases.csv", counts)
    save("navigation_timing.csv",timing)
    save("navigation_totals.csv",data["totals"])
    (HERE/"navigation_results.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
