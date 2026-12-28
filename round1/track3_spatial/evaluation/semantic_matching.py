"""Offline S1 comparison. No session or benchmark files are written."""
from collections import Counter
import json
from statistics import median
from time import perf_counter_ns

import evaluate as ev
from association_calibration import noisy


def compare(sequences, config):
    """Score genuine detections by predecessor, retaining clutter in model history."""
    counts = Counter(dict(correct=0, detections=0, merges=0, splits=0, switches=0,
                          ambiguous=0, clutter_reuses=0))
    timings = []
    for sequence in sequences:
        model = ev.wm.WorldModel()
        model.matching = config
        last, owner = {}, {}
        for obs, truths in sequence:
            start = perf_counter_ns()
            model.update_world_model(obs)
            timings.append(perf_counter_ns() - start)
            updates = {}
            for det, key in zip(obs["detections"], truths, strict=True):
                pid = model.current_detection_map[det["det_id"]]
                updates[pid] = key
                if key is None:
                    counts["clutter_reuses"] += pid in owner
                    continue
                event = model.objects[pid]["history"][-1]
                counts["detections"] += 1
                counts["ambiguous"] += event["association"]["ambiguous"]
                if key not in last:
                    counts["correct"] += pid not in owner
                else:
                    counts["correct"] += last[key] == pid and owner[pid] == key
                    counts["switches"] += last[key] != pid
                    counts["splits"] += pid not in owner
                counts["merges"] += pid in owner and owner[pid] != key
            owner.update(updates)
            last.update({key: pid for pid, key in updates.items() if key is not None})
    return dict(counts, median_frame_us=round(median(timings)/1000, 1))


def stress_cases():
    """The first two cases deliberately share observations but differ in truth."""
    cup = ev.obj("a", 1)
    mug = ev.obj("b", 1, label="mug")
    return ev.prepare({
        "relabel": ev.local([cup], [ev.obj("a", 1, label="mug")]),
        "replacement": ev.local([cup], [mug]),
        "nearby_replacement": ev.local([cup], [ev.obj("b", 1.3, label="mug")]),
        "distinct_colour": ev.local([cup], [ev.obj("b", 1, "blue", "mug")]),
        "coexist": ev.local([cup, mug], [mug, cup]),
        "simultaneous": ev.local([cup, ev.obj("b", 1.3)],
                                 [ev.obj("b", 1.3, label="mug"), ev.obj("a", 1, label="mug")]),
    })


def replay(path, config):
    """Summarize observed label changes without assuming ground truth in recordings."""
    model = ev.wm.WorldModel()
    model.matching = config
    changes = []
    with path.open(encoding="utf8") as stream:
        for obs in map(json.loads, stream):
            if "location_id" not in obs:
                continue
            model.update_world_model(obs)
            for pid in model.current_detection_map.values():
                obj = model.objects[pid]
                event = obj["history"][-1]
                label = event["detection"]["label"]
                if obj["label"] != label:
                    changes.append([event["step"], pid, obj["label"], label])
    return dict(tracks=len(model.objects), relations=model.scene_graph.number_of_edges(),
                different_label_links=changes)


def main():
    # Select on development sequences only, breaking ties by merges then switches.
    dev = list(noisy(range(100, 140)))
    trials = {p: compare(dev, ev.wm.MatchingConfig(semantic_penalty=p))
              for p in (.15, .25, .35, .45, .55, .65, .75)}
    penalty = min(trials, key=lambda p: (-trials[p]["correct"], trials[p]["merges"],
                                        trials[p]["switches"], -p))
    result = dict(development=trials, selected_penalty=penalty)
    datasets = dict(development_noise=dev, previous_noise=list(noisy(range(200, 280))),
                    fresh_noise=list(noisy(range(300, 380))),
                    fixtures=list(ev.prepare(ev.TEST).values()))
    sources = [ev.SOURCE, *sorted((ev.HERE.parent / "manual_runs").glob("*/session.jsonl"))]
    for name, cfg in [("exact", ev.BASE), ("semantic", ev.wm.MatchingConfig(semantic_penalty=penalty))]:
        result[name] = {key: compare(data, cfg) for key, data in datasets.items()}
        result[name]["stress"] = {k: compare([seq], cfg) for k, seq in stress_cases().items()}
        result[name]["replays"] = {str(path.relative_to(ev.HERE.parent)): replay(path, cfg)
                                   for path in sources}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
