"""Offline P4 benchmark. Run directly from round1. Writes only to stdout."""
import json
import random
import sys
from collections import Counter
from types import SimpleNamespace

import evaluate as ev

sys.path.insert(0, str(ev.HERE.parents[2]))
from curio_env.vision import FakeVision

FP = "false_positive"
TEMPERATURES = (1., .25, .5, .75, 1.25, 1.5, 2., 3., 4.)


def noisy(seeds):
    """Two nearby cups and a bottle, randomized spacing, order and visibility.

    Use FakeVision's actual noise process on synthetic detections. Source order
    identifies appended clutter only for scoring. Never send keys to the model.
    """
    for seed in seeds:
        rng = random.Random(seed + 10000)
        env = SimpleNamespace(_image_registry={})
        vision = FakeVision(env, noise="noisy", seed=seed)
        positions = [1., 1. + rng.uniform(.25, .95), 2.]
        sequence = []
        for t in range(12):
            keys = [i for i in range(3) if rng.random() > .15]
            rng.shuffle(keys)
            raw = []
            for i in keys:
                partial = rng.random() < .2
                _, det = ev.obj(i, positions[i] + rng.gauss(0, .09),
                                None if partial else "green", "cup" if i < 2 else "bottle")
                det.update(det_id=f"d{len(raw)}", confidence=rng.uniform(
                    .35, .55) if partial else rng.uniform(.80, .97))
                raw.append(det)
            env._image_registry["frame"] = raw
            detections = vision.detect("frame")
            keys.extend([None] * (len(detections) - len(keys)))
            sequence.append((dict(t=t, location_id="A", pose=dict(x=0, y=0, heading="E"),
                                  detections=detections), keys))
        yield sequence


def collect(sequences):
    """Score predecessor links on a fixed production history, including lost links."""
    frames = []
    for sequence in sequences:
        model = ev.wm.WorldModel()
        last, owner, labels = {}, {}, {}
        for obs, keys in sequence:
            model.update_world_model(obs)
            frame, updates = [], []
            for det, key in zip(obs["detections"], keys, strict=True):
                pid = model.current_detection_map[det["det_id"]]
                event = model.objects[pid]["history"][-1]
                truth = FP if key is None else last.get(key, "new")
                if key in last and owner[truth] != key:
                    truth = "lost_predecessor"
                prediction = pid if pid in owner else "new"
                report = dict(event["association_diagnostics"],
                              partial=bool(det.get("partially_visible")),
                              label_changed=key in labels and labels[key] != det["label"])
                frame.append((report, truth, prediction))
                if key is not None:
                    labels[key] = det["label"]
                updates.append((pid, key))
            for pid, key in updates:
                owner[pid] = key
                if key is not None:
                    last[key] = pid
            if frame:
                frames.append(frame)
    return frames


def score(frames, method, temperature):
    """Scale local odds before exclusivity so joint marginals remain feasible."""
    n = correct = omitted = ties = false_alarms = hits = clutter = 0
    brier = fp_brier = 0.
    for frame in frames:
        reports = []
        for report, _, _ in frame:
            weights = {k: p ** (1 / temperature) for k, p in report["local_probabilities"].items()}
            total = sum(weights.values())
            reports.append(dict(report, local_probabilities={k: w / total for k, w in weights.items()}))
        if method == "joint":
            ev.wm._joint_diagnostics(reports)
        for report, (_, truth, _) in zip(reports, frame):
            probs = report[method + "_probabilities"]
            if probs is None:
                raise RuntimeError("Joint budget exceeded; cannot score full sample")
            n += 1
            omitted += truth not in probs
            # Include the full unit penalty for an unavailable true predecessor.
            brier += 1 + sum(p*p for p in probs.values()) - 2*probs.get(truth, 0.)
            fp_brier += (probs[FP] - (truth == FP))**2
            top = max(probs.values())
            winners = [k for k, p in probs.items() if abs(p-top) < 1e-12]
            ties += len(winners) > 1
            correct += winners == [truth]
            clutter += truth == FP
            hits += truth == FP and probs[FP] >= .5
            false_alarms += truth != FP and probs[FP] >= .5
    return dict(n=n, brier=brier/n, fp_brier=fp_brier/n, omitted=omitted,
                unique_top_correct=correct, ties=ties, clutter=clutter,
                clutter_hits=hits, false_alarms=false_alarms)


def compare(dev, test):
    breakdown = Counter()
    for frame in test:
        for r, truth, pred in frame:
            p = r["local_probabilities"]
            breakdown["hungarian_correct"] += truth == pred
            if truth not in p:
                if truth == "lost_predecessor":
                    breakdown["lost_predecessor"] += 1
                elif r["label_changed"]:
                    breakdown["excluded_changed_label"] += 1
                else:
                    breakdown["other_exclusion"] += 1
            if truth != FP:
                group = "partial" if r["partial"] else "visible"
                breakdown[group] += 1
                breakdown[group + "_raw_local_alarms"] += p[FP] >= .5
    result = dict(breakdown)
    for method in ("local", "joint"):
        losses = {t: score(dev, method, t)["brier"] for t in TEMPERATURES}
        chosen = min(losses, key=losses.get)
        result[method] = dict(temperature=chosen, development_brier=losses,
                              raw=score(test, method, 1.), scaled=score(test, method, chosen))
    return result


if __name__ == "__main__":
    print(json.dumps({
        "fixtures": compare(collect(ev.prepare(ev.DEV).values()), collect(ev.prepare(ev.TEST).values())),
        "synthetic_noise": compare(collect(noisy(range(100, 140))), collect(noisy(range(200, 280))))
    }, indent=2, allow_nan=False))
