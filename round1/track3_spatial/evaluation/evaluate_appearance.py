"""B2 one-step comparison on frozen S1 histories. Print JSON, never write runs."""
import json
import math
import random
from collections import Counter
from types import SimpleNamespace

from appearance_likelihood import Channel, probabilities
from association_calibration import FakeVision, ev, noisy
from evaluate_visibility import VisibilityProfile, training_samples

CFG = ev.wm.MatchingConfig(semantic_penalty=.15)
MODES = ("s1_gate", "s1_both", "spatial", "label", "color", "both")


def scenes(seeds):
    """Close cup/mug pair, another cup and a bottle. One potential replacement."""
    for seed in seeds:
        rng = random.Random(seed + 60000)
        env = SimpleNamespace(_image_registry={})
        sensor = FakeVision(env, noise="noisy", seed=seed)
        labels = ["cup", "mug", "cup", "bottle"]
        colors = rng.choices(["red", "green", "blue"], k=4)
        centers = [1., rng.uniform(1.1, 1.6), 1.7, 2.1]
        sequence = []
        for t in range(12):
            if t == 6:
                labels[0] = "mug"
                if seed % 2:
                    colors[0] = rng.choice([c for c in ("red", "green", "blue") if c != colors[0]])
            order = [i for i in range(4) if rng.random() > .15]
            rng.shuffle(order)
            raw, truth = [], []
            for i in order:
                partial = rng.random() < .2
                _, d = ev.obj(i, centers[i]+rng.gauss(0, .09), None if partial else colors[i], labels[i])
                d.update(det_id=f"d{len(raw)}", confidence=rng.uniform(
                    .35, .55) if partial else rng.uniform(.80, .97))
                raw.append(d)
                truth.append((4 if i == 0 and t >= 6 else i, labels[i], colors[i]))
            env._image_registry["frame"] = raw
            detected = sensor.detect("frame")
            truth.extend([None] * (len(detected)-len(raw)))
            sequence.append((dict(t=t, location_id="A", pose=dict(x=0, y=0, heading="E"),
                                  detections=detected), truth))
        yield sequence


def fit(seeds):
    labels, colors = [], []
    for sequence in scenes(seeds):
        for obs, truth in sequence:
            for d, key in zip(obs["detections"], truth, strict=True):
                if key is not None:
                    labels.append((key[1], d["label"]))
                    colors.append((key[2], d["attributes"].get("color")))
    return Channel(labels), Channel(colors)


def predict(model, obs, channels, visibility):
    """Read only pre-frame registry, sensor fields and pose. No truth argument."""
    outputs = []
    for d in obs["detections"]:
        xy = ev.wm.to_world_xy(obs["pose"], d["bearing_deg"], d["distance_m"])
        broad, gated = {}, {}
        for pid, obj in model.objects.items():
            dist = math.dist(xy, obj["xy"]) / CFG.radius_m
            if obj["location"] != obs["location_id"] or dist >= 1:
                continue
            broad[pid] = dist, obj["label"], obj["state"]["attributes"].get("color")
            if ev.wm._candidate(d, xy, obs["location_id"], obj, CFG):
                gated[pid] = broad[pid]
        real = visibility.evidence(d)["real_probability"]
        outputs.append({mode: probabilities(d, gated if mode.startswith("s1_") else broad,
                                            channels, real, "both" if mode == "s1_both" else mode)
                        for mode in MODES})
    return outputs


def evaluate(sequences, channels, visibility, mixed=True):
    metrics = {name: Counter() for name in (*MODES, "s1_hungarian")}
    calibration = {mode: [[0, 0., 0] for _ in range(10)] for mode in MODES}
    for sequence in sequences:
        model = ev.wm.WorldModel()
        model.matching = CFG
        last, owner = {}, {}
        for obs, truth in sequence:
            outputs = predict(model, obs, channels, visibility)
            model.update_world_model(obs)
            updates = {}
            for d, key, reports in zip(obs["detections"], truth, outputs, strict=True):
                pid = model.current_detection_map[d["det_id"]]
                if mixed and key is not None:
                    key = key[0]
                updates[pid] = key
                if key is None:
                    continue  # Clutter remains in the history. B2 scores genuine links.
                target = last.get(key, "new")
                if key in last and owner[target] != key:
                    target = "lost_predecessor"
                for mode, stats in metrics.items():
                    if mode == "s1_hungarian":
                        choice = pid if pid in owner else "new"
                    else:
                        p = reports[mode]
                        top = max(p.values())
                        winners = [k for k in p if abs(p[k]-top) < 1e-12]
                        choice = winners[0] if len(winners) == 1 else "tie"
                        stats["ties"] += len(winners) > 1
                        stats["unavailable"] += target not in p
                        stats["brier"] += 1 + sum(x*x for x in p.values()) - 2*p.get(target, 0.)
                        b = calibration[mode][min(9, int(top*10))]
                        b[0] += 1
                        b[1] += top
                        b[2] += choice == target
                    stats["n"] += 1
                    stats["correct"] += choice == target
                    stats["wrong_track"] += choice in owner and choice != target
                    stats["false_new"] += choice == "new" and key in last
                    stats["replacement_total"] += mixed and key == 4 and key not in last
                    stats["replacement_correct"] += mixed and key == 4 and key not in last and choice == "new"
                    stats["partial"] += d["partially_visible"]
                    stats["partial_correct"] += d["partially_visible"] and choice == target
            owner.update(updates)
            last.update({k: pid for pid, k in updates.items() if k is not None})
    for name, stats in metrics.items():
        stats["accuracy"] = stats["correct"]/stats["n"]
        if name in MODES:
            stats["brier"] /= stats["n"]
            stats["ece"] = sum(abs(s-y) for _, s, y in calibration[name])/stats["n"]
    return metrics


if __name__ == "__main__":
    channels = fit(range(1000, 1100))
    b1 = VisibilityProfile.fit(training_samples())
    print(json.dumps(dict(
        label_counts=channels[0].counts, color_counts=channels[1].counts,
        label_confusion=channels[0].confusion, color_confusion=channels[1].confusion,
        mixed=evaluate(scenes(range(2000, 2200)), channels, b1),
        transfer=evaluate(noisy(range(3000, 3200)), channels, b1, mixed=False)
    ), indent=2, allow_nan=False))
