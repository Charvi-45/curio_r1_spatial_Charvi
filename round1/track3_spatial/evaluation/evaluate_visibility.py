"""B1 offline evaluation. No production overrides, session writes or robot actions."""
import json
import random
from collections import Counter
from statistics import mean, pstdev

from association_calibration import ev, noisy
from visibility_likelihood import VisibilityProfile

TRAIN = range(100, 140)
PREVIOUS = range(200, 280)
HELD_OUT = range(500, 700)
MODES = ("raw", "base_rate", "confidence", "visibility", "both")


def training_samples():
    for sequence in noisy(TRAIN):
        for obs, keys in sequence:
            for det, key in zip(obs["detections"], keys, strict=True):
                yield det, key is None


def predict(profile, confidence, partial, decision, matching, mode):
    """Only observable fields and original pre-assignment candidate geometry enter scoring."""
    if mode == "raw":
        real, fallback = confidence, False
    else:
        features = {}
        if mode in ("confidence", "both"):
            features["confidence"] = confidence
        if mode in ("visibility", "both"):
            features["partially_visible"] = partial
        evidence = profile.evidence(features)
        real, fallback = evidence["real_probability"], evidence["base_rate_fallback"]
    # Reuse P1's exact spatial normalization, changing only the confidence input
    # on a temporary dictionary. No modified observation goes to WorldModel.
    local = ev.wm._association_diagnostics({"confidence": real}, decision, matching)
    return 1 - real, local["local_probabilities"]["false_positive"], fallback


def metrics(rows):
    """Each row is (sequence, physical key or None, partial flag, clutter probability)."""
    bins = [[0, 0., 0] for _ in range(10)]
    genuine, retained = set(), set()
    tp = fp = positives = partial = missed_partial = 0
    errors = []
    for seq, key, hidden, p in rows:
        y = key is None
        alarm = p >= .5
        positives += y
        tp += y and alarm
        fp += not y and alarm
        if not y:
            genuine.add((seq, key))
            partial += hidden
            missed_partial += hidden and alarm
            if not alarm:
                retained.add((seq, key))
        b = bins[min(9, int(p * 10))]
        b[0] += 1
        b[1] += p
        b[2] += y
        errors.append((p - y)**2)
    negatives = len(rows) - positives
    return dict(n=len(rows), clutter=positives, tp=tp, fp=fp, fn=positives-tp,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/positives if positives else None,
                genuine_retention=1-fp/negatives if negatives else None,
                partial_count=partial, partial_alarms=missed_partial,
                objects=len(genuine), objects_retained=len(retained),
                brier=mean(errors), ece=sum(abs(s-y) for _, s, y in bins)/len(rows),
                calibration=[dict(bin=i, n=n, prediction=s/n, observed=y/n)
                             for i, (n,s,y) in enumerate(bins) if n])


def evaluate(profile, seeds):
    results = {stage: {mode: [] for mode in MODES} for stage in ("sensor", "local")}
    distributions = {k: [] for k in ("visible", "partial", "clutter")}
    fallback = Counter()
    stress = {"missing_10pct": [], "flipped_10pct": []}
    for seed, sequence in zip(seeds, noisy(seeds), strict=True):
        rng = random.Random(30000 + seed)
        model = ev.wm.WorldModel()
        for obs, keys in sequence:
            model.update_world_model(obs)
            for d, key in zip(obs["detections"], keys, strict=True):
                pid = model.current_detection_map[d["det_id"]]
                decision = model.objects[pid]["history"][-1]["association"]
                q, hidden = d["confidence"], d["partially_visible"]
                group = "clutter" if key is None else "partial" if hidden else "visible"
                distributions[group].append(q)
                for mode in MODES:
                    sensor, local, default = predict(profile, q, hidden, decision, model.matching, mode)
                    fallback[mode] += default
                    results["sensor"][mode].append((seed, key, hidden, sensor))
                    results["local"][mode].append((seed, key, hidden, local))
                # Same mask for both tests. Perturb B1's input only. Leave the
                # original observation, association history and truth untouched.
                perturb = rng.random() < .1
                for name, changed in (("missing_10pct", None), ("flipped_10pct", not hidden)):
                    _, local, _ = predict(profile, q, changed if perturb else hidden,
                                          decision, model.matching, "both")
                    stress[name].append((seed, key, hidden, local))
    summary = {stage: {mode: metrics(rows) for mode, rows in group.items()}
               for stage, group in results.items()}
    summary["confidence"] = {}
    for group, values in distributions.items():
        counts = Counter(min(9, int(q*10)) for q in values)
        summary["confidence"][group] = dict(n=len(values), mean=mean(values), sd=pstdev(values),
                                            deciles=[counts[i] for i in range(10)])
    summary["fallback"] = fallback
    summary["stress"] = {name: metrics(rows) for name, rows in stress.items()}
    return summary


if __name__ == "__main__":
    assert not (set(TRAIN) & set(HELD_OUT) or set(PREVIOUS) & set(HELD_OUT))
    profile = VisibilityProfile.fit(training_samples())
    print(json.dumps(dict(training_counts=profile.counts, previous=evaluate(profile, PREVIOUS),
                          held_out=evaluate(profile, HELD_OUT)), indent=2, allow_nan=False))
