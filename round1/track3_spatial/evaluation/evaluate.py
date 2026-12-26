"""Stage 3 evaluation. No fixtures or tracking IDs are supplied to WorldModel."""
import csv
import hashlib
import itertools
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import networkx
import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "starter"))
import world_model as wm

BASE = wm.MatchingConfig()
SOURCE = HERE.parent / "observations.jsonl"


def obj(truth, x, color="red", label="cup"):
    return truth, dict(label=label, bearing_deg=0, distance_m=x, confidence=.95,
                       partially_visible=color is None,
                       attributes={} if color is None else {"color": color})


def local(*frames):
    return [("A", items) for items in frames]


def move(end="a", x=1, y=9):
    return local([obj("a", x)], [obj("a", x+.04)]) + [
        ("B", []), ("A", []), ("B", [obj(end, y)])]


DEV = {
    "noise": local(*[[obj("a", x)] for x in (1, 1.23, .68, 1.27)]),
    "twins": local([obj("a", 1), obj("b", 1.9)], [obj("b", 1.82), obj("a", 1.06)]),
    "labels": local([obj("a", 1)], [obj("b", 1, label="ball")]),
    "new": local([obj("a", 1), obj("b", 1.1), obj("c", 2, None, "unknown")]),
    "competition": local([obj("a", 1)], [obj("b", 1.32), obj("a", 1.03)]),
    "attributes": local([obj("a", 1)], [obj("a", 1.03, None)], [obj("b", 1.03, "blue")]),
    "partial": local([obj("a", 1)], [], [obj("a", 1.18, None)]),
    "relocation": move(),
    "lookalike": move("b"),
    "near_tie": local([obj("a", 1), obj("b", 2)], [obj("a", 1.51)]),
    "greedy_trap": local([obj("a", 1), obj("b", 1.5)], [obj("b", 1.2), obj("a", 1)]),
    "empty": local([], []),
    "crossing": local([obj("a", 1), obj("b", 1.6)], [obj("a", 1.55), obj("b", 1.05)]),
    "replacement": local([obj("a", 1)], [obj("b", 1.69)]),
    "tie": local([obj("a", 1), obj("b", 2)], [obj("b", 1.5)]),
    "adjacent_rooms": [("A", [obj("a", 1)]), ("B", [obj("b", 1.1)])],
}
# Distinct sequences. Select parameters on DEV only.
TEST = {
    "jitter": local(*[[obj("k", x)] for x in (2, 2.31, 1.84, 2.36, 2.04)]),
    "crowd": local([obj("k", 1), obj("l", 1.42), obj("m", 2.4)],
                   [obj("l", 1.17), obj("m", 2.21), obj("k", .94)]),
    "colour": local([obj("k", 1), obj("l", 1.3, "blue")],
                    [obj("l", 1.02, "blue"), obj("k", 1.26)]),
    "occlusion": local([obj("k", 2)], [], [], [obj("k", 2.44, None)]),
    "new_nearby": local([obj("k", 2)], [obj("l", 2.74)]),
    "missed": [("X", [obj("p", 3)]), ("X", [obj("p", 3.16)]), ("Y", []),
               ("X", []), ("X", []), ("Y", [obj("q", 6)])],
    "transport": [("X", [obj("p", 3)]), ("X", [obj("p", 3.16)]), ("Y", []),
                  ("X", []), ("Y", [obj("p", 5), obj("q", 7, "blue")])],
    "rapid_move": [("X", [obj("p", 1)]), ("Y", [obj("p", 6)])],
    "different_room": [("X", [obj("p", 3)]), ("Y", [obj("q", 3.18)])],
    "swap": local([obj("p", 2), obj("q", 2.8)], [obj("p", 2.72), obj("q", 2.12)]),
}


def prepare(cases):
    sequences = {}
    for name, frames in cases.items():
        sequences[name] = [
            (dict(t=t, location_id=room, pose=dict(x=0, y=0, heading="E"),
                  detections=[dict(det, det_id=str(i)) for i, (_, det) in enumerate(items)]),
             [key for key, _ in items])
            for t, (room, items) in enumerate(frames)]
    return sequences


def run(sequences, cfg, labelled=True):
    """Compare the predecessor linked by each track with the true predecessor."""
    total = correct = merges = splits = switches = moves = hits = false = 0
    tracks = ambiguous = elapsed = 0
    details = {}
    for name, sequence in sequences.items():
        model = wm.WorldModel()
        model.matching = cfg
        truth_last, track_last, aliases, truth_alias = {}, {}, {}, {}
        expected, actual, flags = [], [], []
        for obs, keys in sequence:
            start = perf_counter_ns()
            model.update_world_model(obs)
            elapsed += perf_counter_ns() - start
            mapping = model.current_detection_map
            assert len(mapping) == len(set(mapping.values())) == len(obs["detections"])
            room = obs["location_id"]
            frame_ids, events = [], []
            for i, det in enumerate(obs["detections"]):
                pid = mapping[det["det_id"]]
                frame_ids.append(aliases.setdefault(pid, chr(97 + len(aliases))))
                event = model.objects[pid]["history"][-1]
                flag = bool(event["association"]["ambiguous"])
                ambiguous += flag
                events.append(flag)
                total += 1
                predicted = event["event"] == "possible_relocation"
                if not labelled:
                    false += predicted
                    continue
                key = keys[i]
                last = truth_last.get(key)
                prev = track_last.get(pid)
                match = (last is None and prev is None) or (
                    last is not None and prev is not None and last[0] == prev[0])
                correct += match
                merges += prev is not None and prev[1] != key
                splits += last is not None and prev is None
                switches += last is not None and last[1] != pid
                moved = last is not None and last[2] != room
                moves += moved
                hits += moved and predicted and match
                false += predicted and not (moved and match)
                truth_last[key] = (total, pid, room)
                track_last[pid] = (total, key)
            expected.append([truth_alias.setdefault(k, chr(97+len(truth_alias))) for k in keys]
                            if labelled else None)
            actual.append(frame_ids)
            flags.append(events)
        tracks += len(model.objects)
        if labelled:
            details[name] = dict(expected=expected, actual=actual, ambiguous=flags,
                                 passed=expected == actual)
    result = dict(detections=total, tracks=tracks, ambiguous=ambiguous,
                  predicted_moves=hits+false, ms=elapsed/1e6)
    if labelled:
        result.update(correct=correct, accuracy=correct/total, merges=merges,
                      splits=splits, switches=switches, true_moves=moves, hits=hits,
                      recall=hits/moves if moves else None, false_moves=false,
                      false_share=false/(hits+false) if hits+false else None)
    return result, details


def correctness():
    _, details = run(prepare(DEV), BASE)
    for name, row in details.items():
        print(name, row["expected"], row["actual"], row["passed"])
    return details

RADII = (.25, .50, .75, 1., 1.5)
NEW = (.50, .75, 1., 1.25, 1.50)
CROSS = (.50, .70, .90, 1.10, 1.30)
FULL_ASSIGN = wm._assign
CANDIDATE = wm._candidate


def greedy(matrix, rows, config):
    """Input-order cheapest unused eligible column; no global gap calculation."""
    available = matrix.copy()
    decisions = []
    for i, row in enumerate(rows):
        j = int(available[i].argmin())
        choice = row[j]["id"] if j in row else None
        decisions.append(dict(object_id=choice, solver_choice=choice or "new",
                              cost=float(available[i, j]), alternative=None,
                              global_gap=None, ambiguous=False, candidates=list(row.values())))
        available[:, j] = np.inf
    return decisions


def no_distance(det, xy, room, obj, config):
    return CANDIDATE(det, obj["xy"], room, obj, config)


def no_room(det, xy, room, obj, config):
    return CANDIDATE(det, xy, obj["location"], obj, config)


def bench(data, cfg, labelled):
    times = []
    for _ in range(5):
        row, _ = run(data, cfg, labelled)
        times.append(row.pop("ms"))
    row["median_ms"] = round(statistics.median(times), 5)
    return row


def sweep(data, labelled):
    rows = []
    for r, n, c in itertools.product(RADII, NEW, CROSS):
        cfg = wm.MatchingConfig(r, n, c)
        rows.append(dict(radius=r, new=n, cross=c, **bench(data, cfg, labelled)))
    return rows


def ablate(data, labelled):
    rows = []
    for method in ("full", "no_color", "no_distance", "no_room", "greedy"):
        cfg = wm.MatchingConfig(reliable=()) if method == "no_color" else BASE
        candidate = {"no_distance": no_distance, "no_room": no_room}.get(method, CANDIDATE)
        with patch.object(wm, "_candidate", candidate), patch.object(
                wm, "_assign", greedy if method == "greedy" else FULL_ASSIGN):
            rows.append(dict(method=method, **bench(data, cfg, labelled)))
    return rows


def write_csv(name, rows):
    with (HERE / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(name, rows, metric, title, percent=False):
    """Each panel fixes cross-room cost. All panels share one colour scale."""
    lo, hi = min(r[metric] for r in rows), max(r[metric] for r in rows)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="620" viewBox="0 0 1150 620">',
           '<rect width="100%" height="100%" fill="#f5f8fb"/>',
           '<g font-family="Segoe UI, sans-serif" fill="#12334a" text-anchor="middle">']
    def label(x, y, text, size=14, color="#12334a"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}">{text}</text>')
    label(575, 38, title, 24)
    label(575, 65, "Rows = radius (m)   /   Columns = new-object cost   /   Darker = higher value", 16)
    for k, cost in enumerate(CROSS):
        x, y = 64 + 374*(k%3), 142 + 260*(k//3)
        label(x+134, y-38, f"Cross-room cost {cost:.2f}", 17)
        for i, r in enumerate(RADII):
            label(x-30, y+32*i+21, f"{r:.2f}")
            for j, n in enumerate(NEW):
                if i == 0:
                    label(x+54*j+26, y-10, f"{n:.2f}")
                value = next(a[metric] for a in rows if (a["radius"], a["new"], a["cross"]) == (r,n,cost))
                t = (value-lo)/(hi-lo or 1)
                rgb = tuple(round(a+(b-a)*t) for a,b in zip((220,239,245),(8,76,101)))
                svg.append(f'<rect x="{x+54*j}" y="{y+32*i}" width="52" height="30" rx="3" fill="rgb{rgb}"/>')
                label(x+54*j+26, y+32*i+20, f"{100*value:.1f}" if percent else value,
                      14, "white" if t>.54 else "#12334a")
    (HERE / (name+".svg")).write_text("\n".join(svg+["</g></svg>"]), encoding="utf8")


def main():
    print(sys.executable, sys.version, networkx.__version__, scipy.__version__)
    if sys.version_info[:3] != (3,10,10) or networkx.__version__ != "3.4.2" or scipy.__version__ != "1.15.3":
        raise RuntimeError("Check the intended Python, NetworkX and SciPy versions")
    details = correctness()
    assert details["near_tie"]["ambiguous"][-1] == [True]
    dev = prepare(DEV)
    grid = sweep(dev, True)
    # Predeclared ordering: correct predecessor links, merge count, recall,
    # then fewest grid steps from the production configuration.
    def rank(row):
        delta = (abs(row["radius"]-.75)/.25 + abs(row["new"]-1)/.25
                 + abs(row["cross"]-.9)/.2)
        return (-row["correct"], row["merges"], -row["hits"], round(delta, 6))
    best = min(grid, key=rank)
    selected = wm.MatchingConfig(best["radius"], best["new"], best["cross"])
    print("Locked before held-out evaluation", selected)
    supplied = {"log": [(o, None) for o in map(json.loads, SOURCE.read_text().splitlines())]}
    summary = dict(python=sys.version, executable=sys.executable, networkx=networkx.__version__,
                   scipy=scipy.__version__, numpy=np.__version__,
                   source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                   selected=vars(selected), baseline=vars(BASE), datasets={})
    for name, data in [("dev",dev), ("heldout",prepare(TEST)), ("supplied",supplied)]:
        labelled = name != "supplied"
        rows = grid if name == "dev" else sweep(data, labelled)
        ablations = ablate(data, labelled)
        write_csv(name+"_grid", rows)
        write_csv(name+"_ablation", ablations)
        result = dict(baseline=ablations[0], selected=bench(data, selected, labelled))
        if labelled:
            result["baseline_cases"] = run(data, BASE)[1]
            result["selected_cases"] = run(data, selected)[1]
            plot(name, rows, "accuracy", name.title()+" | Correct predecessor links (%)", True)
        else:
            plot(name, rows, "tracks", "Supplied observations | Stored identities (unlabelled)")
        summary["datasets"][name] = result
        print(name, result["baseline"], result["selected"])
    (HERE/"results.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
