"""Read-only S2 benchmark. Truth keys are kept outside the tracker."""
import json
from collections import Counter

from semantic_matching import ev, noisy


def experiment():
    model = ev.wm.WorldModel()
    model.matching = ev.wm.MatchingConfig(semantic_penalty=.15)
    return model


def score_labels(sequences):
    """Compare the original track label with the current preferred label online."""
    results = Counter()
    for sequence in sequences:
        model = experiment()
        for obs, keys in sequence:
            model.update_world_model(obs)
            for det, key in zip(obs["detections"], keys, strict=True):
                if key is None:
                    continue
                obj = model.objects[model.current_detection_map[det["det_id"]]]
                expected = "cup" if key < 2 else "bottle"  # synthetic generator's truth
                preferred = obj["semantic"]["canonical_label"]
                before = obj["label"] == expected
                results["total"] += 1
                results["first_label_correct"] += before
                results["preferred_correct"] += preferred == expected
                results["preferred_wrong"] += preferred is not None and preferred != expected
                results["unresolved"] += preferred is None
                results["corrected"] += not before and preferred == expected
                results["new_error"] += before and preferred is not None and preferred != expected
                results["correct_to_unresolved"] += before and preferred is None
    return dict(results)


def shelf_case(gap, returning, replacement):
    """Pair replacements with identical observations of returns under label noise."""
    model = experiment()
    shelf = ev.obj("support", 1.2, label="shelf")
    def supported(label, key):
        _, detection = ev.obj(key, 1, label=label)
        return [(key, dict(detection, relations=[dict(type="on", target="1")])), shelf]

    start = supported("cup", "original")
    end = supported(returning, "other" if replacement else "original")
    frames = ev.local(start, start, *([[shelf]] * gap), end)
    for obs, _ in ev.prepare({"case": frames})["case"]:
        model.update_world_model(obs)
    obj = model.objects[model.current_detection_map["0"]]
    return dict(merged_replacement=replacement and obj["first_seen_step"] == 0,
                prior_warning=bool(obj["temporal"]["continuity_warning"]),
                additional_warning=bool(obj["semantic"]["replacement_warning"]))


def recordings():
    for path in sorted((ev.HERE.parent / "manual_runs").glob("*/session.jsonl")):
        model = experiment()
        with path.open(encoding="utf8") as stream:
            for obs in map(json.loads, stream):
                if "location_id" in obs:
                    model.update_world_model(obs)
        yield path.parent.name, {pid: obj["semantic"] for pid, obj in model.objects.items()
                                 if len(obj["semantic"]["label_counts"]) > 1}


if __name__ == "__main__":
    print(json.dumps(dict(
        synthetic=score_labels(noisy(range(400, 480))),
        shelf=[dict(gap=gap, label=label, replacement=replacement,
                    **shelf_case(gap, label, replacement))
               for gap in (0, 1, 2, 3, 5) for label in ("cup", "mug")
               for replacement in (False, True)],
        recordings=dict(recordings())), indent=2))
