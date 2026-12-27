"""Rebuild the Track 3 report from replay, labelled fixtures and archived runs."""
import csv
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
from matplotlib.figure import Figure
import evaluate as ev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "results"


def target(name):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def dump(name, data):
    target(name).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")


def table(name, rows):
    with target(name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(metric, tp, fp, fn):
    def ratio(n, d):
        return n/d if d else None
    return dict(metric=metric, tp=tp, fp=fp, fn=fn, precision=ratio(tp,tp+fp),
                recall=ratio(tp,tp+fn), f1=ratio(2*tp,2*tp+fp+fn))


def compare(name, predicted, reference):
    return score(name, len(predicted & reference), len(predicted-reference), len(reference-predicted))


def replay():
    model = ev.wm.WorldModel()
    rooms, edges, crossed, open_arcs, locks = (set() for _ in range(5))
    rows, routes = [], []
    destinations, blocked_keys = {}, set()
    previous = None
    for obs in map(json.loads, ev.SOURCE.read_text().splitlines()):
        t, room = obs["t"], obs["location_id"]
        rooms.add(room)
        action, result = obs.get("last_action") or {}, obs.get("last_outcome") or {}
        if action.get("action") == "MOVE_TO_ADJACENT_LOCATION":
            key = previous, action["direction"]
            if result.get("status") == "success":
                destinations[key] = room
                blocked_keys.discard(key)
                edges.add(frozenset([previous,room]))
                crossed.add((previous,room))
                open_arcs.add((previous,room))
            elif result.get("reason") == "door_locked":
                if key not in blocked_keys:
                    locks.add((t,*key))
                    blocked_keys.add(key)
                dest = destinations.get(key)
                open_arcs.discard((previous,dest))
                open_arcs.discard((dest,previous))
        previous = room
        model.update_world_model(obs)
        m = model.get_map()
        doors = m["doorways"]
        blocked = {(h["source"],d["room_id"],d["direction"]) for d in doors
                   for h in d["history"] if h["field"]=="traversability" and h["new"]=="blocked"}
        scores = [
            compare("Visited rooms",{r["room_id"] for r in m["rooms"]},rooms),
            compare("Physical connections",{frozenset((e["room_a"],e["room_b"])) for e in m["connections"]},edges),
            compare("Directions ever crossed",{(d["room_id"],d["destination"]) for d in doors if d["ever_traversed"]},crossed),
            compare("Verified open directions",set(model._navigation_graph().edges),open_arcs),
            compare("Lock transitions",blocked,locks)]
        rows.extend(dict(step=t,**s) for s in scores)
        graph = nx.DiGraph()
        graph.add_nodes_from(rooms)
        graph.add_edges_from(open_arcs)
        for a in sorted(rooms):
            lengths = nx.single_source_shortest_path_length(graph,a)
            for b in sorted(rooms):
                path = model.shortest_known_route(a,b)
                ok = b not in lengths if path is None else (
                    bool(path) and path[0]==a and path[-1]==b and len(path)-1==lengths.get(b)
                    and all(pair in open_arcs for pair in zip(path,path[1:])))
                routes.append(dict(step=t,start=a,end=b,expected_hops=lengths.get(b),route=json.dumps(path),correct=ok))
    table("room_connections/by_step.csv",rows)
    table("navigation/replay_routes.csv",routes)
    dump("room_connections/connections.json",m["connections"])
    dump("belief_revision/doorways.json",doors)
    dump("spatial_relations/graph.json",dict(graph=m["scene_graph"],unresolved=m["unresolved_relations"]))
    return scores, sum(r["correct"] for r in routes), len(routes), Counter(
        r["belief"]["status"] for r in m["scene_graph"]["relationships"])


def archive():
    for p in HERE.iterdir():
        if p.suffix not in {".csv",".svg",".json"}:
            continue
        group = "object_association"
        if "ablation" in p.name:
            group = "ablation_studies"
        elif "grid" in p.name or "sensitivity" in p.name:
            group = "sensitivity_analysis"
        elif p.name.startswith("navigation"):
            group = "navigation"
        elif p.name.startswith("frontier"):
            group = "frontier_exploration"
        elif p.name.startswith("bayesian"):
            group = "bayesian_exploration"
        elif p.suffix == ".svg":
            group = "figures"
        shutil.copyfile(p,target(group+"/"+p.name))
    for p in (ROOT/"outputs").glob("demo_*.json"):
        shutil.copyfile(p,target("demos/"+p.name))
    for p in (ROOT/"outputs/visual").glob("*.svg"):
        shutil.copyfile(p,target("figures/"+p.name))


def tests():
    reports = {}
    for name,args in [("starter",["-m","unittest","discover","-s","starter","-v"]),
                      ("evaluation",["-m","unittest","discover","-s","evaluation","-v"]),
                      ("verification",["evaluation/verify_stage5.py"])]:
        proc = subprocess.run([sys.executable,"-B",*args],cwd=ROOT,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True)
        target("tests/"+name+".txt").write_text(proc.stdout,encoding="utf8")
        reports[name] = proc.returncode
        print(name,proc.returncode,proc.stdout[-160:])
    return reports


def chart(scores, policies):
    fig = Figure(figsize=(12,5),layout="constrained")
    ax,bx = fig.subplots(1,2)
    for i,(key,color) in enumerate(zip(["precision","recall","f1"],["#146480","#d05a2b","#17856b"])):
        ax.barh([j+(i-1)*.24 for j in range(len(scores))],
                [s[key] if s[key] is not None else float("nan") for s in scores],height=.22,label=key,color=color)
    ax.set_yticks(range(len(scores)),[s["metric"] for s in scores])
    ax.legend(loc="lower center",bbox_to_anchor=(.5,-.22),ncol=3)
    ax.set_title("Replay evidence and labelled moves")
    bx.barh([p["policy"] for p in policies],[float(p["facts_per_action"]) for p in policies],color="#146480")
    bx.set_title("Archived held-out facts per action")
    for axis in [ax,bx]:
        axis.spines[["top","right"]].set_visible(False)
        axis.invert_yaxis()
    fig.savefig(target("figures/comparison.png"),dpi=170)


def main():
    archive()
    reports = tests()
    scores,correct,total,beliefs = replay()
    tracking = {}
    for name,cases in [("dev",ev.DEV),("heldout",ev.TEST)]:
        stats,details = ev.run(ev.prepare(cases),ev.BASE)
        tracking[name] = stats
        dump("object_association/"+name+"_cases.json",details)
        scores.append(score(name+" relocations",stats["hits"],stats["false_moves"],stats["true_moves"]-stats["hits"]))
    with (HERE/"bayesian_summary.csv").open() as f:
        policies = [r for r in csv.DictReader(f) if r["split"]=="heldout" and r["family"]=="all"
                    and r["policy"] in {"random","nearest","production","adaptive","contextual_expected","parameter_ig"}]
    chart(scores,policies)
    table("evaluation_summary.csv",scores)
    dump("evaluation_summary.json",dict(metrics=scores,association=tracking,tests_exit_codes=reports,
         navigation=dict(correct=correct,total=total),relation_beliefs=beliefs,archived_policies=policies))
    def pct(x):
        return "N/A" if x is None else f"{x:.1%}"
    lines = ["# Track 3 evaluation","",
        "Run `python -B evaluation/build_results.py` from Track 3 with the project dependencies and Matplotlib.",
        "The first five rows measure agreement with the observation log through its final frame. Unvisited rooms and hidden connections are outside the reference. The last two rows use labelled synthetic identities.","",
        "| Metric | TP | FP | FN | Precision | Recall | F1 |","|---|---:|---:|---:|---:|---:|---:|"]
    for s in scores:
        lines.append("| "+" | ".join(str(s[k]) for k in ("metric","tp","fp","fn"))+" | "+
                     " | ".join(pct(s[k]) for k in ("precision","recall","f1"))+" |")
    lines += ["","Precision divides correct predictions by predictions. Recall divides them by reference positives. F1 is their harmonic mean. Empty denominators appear as N/A or blank.",
        "Physical edges count unique unordered successful crossings. Directed edges retain crossing history. A lock removes forward access and suspends reverse verification until new evidence arrives. Lock transitions count new blocked states.",
        "",f"**Navigation** — {correct}/{total} ordered room pairs across all snapshots agreed with shortest paths on the replay reference, including unreachable pairs.",
        f"**Relation beliefs** — {dict(beliefs)}. Independent relation and object identities are unavailable for the supplied replay. See [relation evidence](spatial_relations/graph.json) and [door history](belief_revision/doorways.json).","",
        "## Object association",""]
    for name,s in tracking.items():
        lines.append(f"- {name} — {s['correct']}/{s['detections']} predecessor decisions correct ({pct(s['accuracy'])}), {s['merges']} merges, {s['splits']} splits and {s['switches']} switches. Only {s['true_moves']} true moves.")
    lines += ["","## Verification",""]
    for name,code in reports.items():
        lines.append(f"- [{name}](tests/{name}.txt) — {'FAILED' if code else 'passed'}")
    lines += ["","## Experiment archive","",
        "Fresh outputs include these scores, per-step room metrics, routes, door and relation evidence, labelled case predictions and tests. Other files are snapshots of prior experiments and demos. Historical timings depend on hardware.",
        "","![Comparison](figures/comparison.png)","",
        " | ".join(f"[{p.name}]({p.name}/)" for p in sorted(OUT.iterdir()) if p.is_dir()),"",
        "[Maps and interactive replay](../outputs/visual/) · [Association methods](../evaluation/README.md) · [Navigation](../evaluation/NAVIGATION.md) · [Frontiers](../evaluation/FRONTIERS.md) · [Bayesian experiments](../evaluation/BAYESIAN_EXPLORATION.md)"]
    target("README.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    if any(reports.values()) or correct != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
