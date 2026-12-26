"""One-decision comparisons on independent synthetic outcomes. No simulator layout."""
import csv
import json
import random
import sys
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "starter"))
from world_model import WorldModel

# Each row lists north-facing frontier clues from nearest to farthest.
# Outcome = newly visited room, number of new distinct labels, movement successful.
# Only the evaluator sees these outcomes after the policies choose.
DEV = {
    "rich_near": ([["lamp","bed"], ["sofa"]], [(1,2,1),(0,0,1)]),
    "worth_one": ([[], ["lamp","bed"]], [(0,0,1),(1,3,1)]),
    "long_detour": ([["box"], [], [], ["lamp","bed"]], [(1,2,1),(0,0,1),(1,1,1),(1,2,1)]),
    "hidden_lock": ([["lamp","bed"], []], [(0,0,0),(1,1,1)]),
    "all_empty": ([[], [], []], [(0,0,1),(1,1,1),(1,2,1)]),
    "duplicate": ([["sofa","sofa"], ["box","box"]], [(1,0,1),(1,1,1)]),
}
HELDOUT = {
    "familiar_new_room": ([["sofa"], ["cup","mat"]], [(1,2,1),(0,0,1)]),
    "rich_far": ([[], ["sofa"], ["box","chair","plant"]], [(0,0,1),(0,0,1),(1,4,1)]),
    "empty_surprise": ([[], ["chair"]], [(1,3,1),(1,1,1)]),
    "detour": ([["box"], [], [], ["chair","desk"]], [(0,0,1),(1,2,1),(1,1,1),(1,2,1)]),
    "near_locked": ([[], ["box","box","lamp"]], [(0,0,0),(1,2,1)]),
    "far_locked": ([["mat"], ["box","chair","plant"]], [(1,1,1),(0,0,0)]),
    "loop": ([["chair","lamp"], ["desk"], []], [(0,0,1),(1,2,1),(1,1,1)]),
    "equal_clues": ([["lamp"], ["cup"], ["desk"]], [(1,2,1),(0,0,1),(1,2,1)]),
}


def build(clues):
    w = WorldModel()
    def feed(i, **extra):
        w.update_world_model(dict(t=len(w.detection_history), location_id=f"S{i}",
                                  exits=["N"], detections=[], **extra))
        # Movement-only frames have empty detections. The sofa is directly observed at start.
    w.update_world_model(dict(t=0,location_id="S0",pose=dict(x=0,y=0,heading="E"),
                              detections=[dict(det_id="a",label="sofa",distance_m=1,
                                               bearing_deg=0,confidence=.95)]))
    for i, labels in enumerate(clues):
        if i:
            feed(i,last_action=dict(action="MOVE_TO_ADJACENT_LOCATION",direction="E"),
                 last_outcome=dict(status="success"))
        feed(i,last_action=dict(action="EXPLORE"),
             last_outcome=dict(status="success",glimpses={"N":labels}))
    for i in reversed(range(len(clues)-1)):
        feed(i,last_action=dict(action="MOVE_TO_ADJACENT_LOCATION",direction="W"),
             last_outcome=dict(status="success"))
    candidates = sorted(w.promising_unexplored()["recommendations"],key=lambda d:d["origin"])
    assert len(candidates)==len(clues)
    assert all(c["direction"]=="N" and c["travel_cost"]==i for i,c in enumerate(candidates))
    return candidates


def choose(method, items, rng):
    if method == "random":
        return rng.randrange(len(items))
    key = {"nearest":"travel_cost","information":"information_value","combined":"utility"}[method]
    return (min if method=="nearest" else max)(range(len(items)),key=lambda i:items[i][key])


def evaluate():
    rows = []
    for split, cases in [("development",DEV), ("heldout",HELDOUT)]:
        for name,(clues,truth) in cases.items():
            for method in ("random","nearest","information","combined"):
                items = build(clues)
                rng = random.Random(501)
                times = []
                for _ in range(5):
                    start = perf_counter_ns()
                    for _ in range(100):
                        choose(method,items,rng)
                    times.append((perf_counter_ns()-start)/100/1000)
                if method == "random":
                    # Exact expectation under uniform sampling, plus seeded draws for audit.
                    indices = list(range(len(items)))
                    draws = [rng.randrange(len(items)) for _ in range(100)]
                else:
                    indices = [choose(method,items,rng)]
                    draws = []
                    if method == "combined":
                        assert items[indices[0]]["rank"] == 1
                outcomes = []
                for i in indices:
                    room, labels, success = truth[i]
                    travel = items[i]["travel_cost"]
                    outcomes.append(dict(travel=travel,new_room=room,new_labels=labels,
                                         verified=success,resolved=success,failure=1-success,
                                         facts_per_action=(room+labels+2*success)/(1+travel)))
                rows.append(dict(split=split,scenario=name,policy=method,indices=indices,
                                 seed=501,draws=draws,selection_us=median(times),
                                 **{k:mean(r[k] for r in outcomes) for k in outcomes[0]}))
    return rows


def main():
    rows = evaluate()
    (HERE/"frontier_trials.json").write_text(json.dumps(rows,indent=2)+"\n",encoding="utf8")
    summary = []
    for split in ("development","heldout"):
        for method in ("random","nearest","information","combined"):
            group = [r for r in rows if r["split"]==split and r["policy"]==method]
            summary.append(dict(split=split,policy=method,scenarios=len(group),
                **{k:round(mean(r[k] for r in group),5) for k in
                   ("travel","new_room","new_labels","verified","resolved","failure",
                    "facts_per_action","selection_us")}))
    with (HERE/"frontier_summary.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="465">',
           '<rect width="100%" height="100%" fill="#f6f9fb"/>',
           '<g font-family="Segoe UI, sans-serif" fill="#153548" font-size="15">',
           '<text x="24" y="32" font-size="22">Synthetic frontier choices · mean outcomes per decision</text>']
    for j,(key,label,scale) in enumerate([("travel","Travel (crossings)",100),
                                          ("new_room","New room rate",180),
                                          ("facts_per_action","Facts per action",42)]):
        x = 185+250*j
        svg.append(f'<text x="{x}" y="65">{label}</text>')
        for i,r in enumerate(summary):
            y = 104+39*i+39*(i//4)
            color = "#057466" if r["policy"]=="combined" else "#527992"
            if not j:
                svg.append(f'<text x="22" y="{y}">{r["policy"]}</text>')
            v = r[key]
            svg.append(f'<rect x="{x}" y="{y-15}" width="{v*scale}" height="17" fill="{color}"/>')
            svg.append(f'<text x="{x+v*scale+6}" y="{y}">{v:.2f}</text>')
    svg.extend(['<text x="22" y="65" font-weight="bold">Development</text>',
                '<text x="22" y="259" font-weight="bold">Held-out</text>',
                '<text x="22" y="449">Uniform random uses exact expectations. These one-step trials do not measure interactive exploration.</text>',
                '</g></svg>'])
    (HERE/"frontier_comparison.svg").write_text("\n".join(svg),encoding="utf8")


if __name__ == "__main__":
    main()
