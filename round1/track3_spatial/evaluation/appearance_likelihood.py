"""Offline B2 appearance evidence. No access to simulator state or physical IDs."""
from collections import Counter, defaultdict
import math


class Channel:
    """Estimate P(reading | latent value) with a half-count per category."""

    def __init__(self, pairs):
        counts = defaultdict(Counter)
        for truth, reading in pairs:
            if truth and reading and reading != "unknown":
                counts[truth][reading] += 1
        if not counts:
            raise ValueError("At least one labelled observation is required")
        vocabulary = sorted({x for row in counts.values() for x in row})
        self.counts = {k: dict(v) for k, v in counts.items()}
        self.confusion = {
            k: {x: (row[x] + .5) / (sum(row.values()) + .5 * len(vocabulary))
                for x in vocabulary} for k, row in counts.items()
        }
        total = sum(sum(row.values()) for row in counts.values())
        self.prior = {k: sum(row.values()) / total for k, row in counts.items()}
        self.background = {x: sum(p * self.confusion[k][x] for k, p in self.prior.items())
                           for x in vocabulary}

    def ratio(self, previous, current):
        """Bayes factor for shared versus independent latent values."""
        if previous not in self.background or current not in self.background:
            return 1.
        same = sum(p * self.confusion[k][previous] * self.confusion[k][current]
                   for k, p in self.prior.items())
        return same / (self.background[previous] * self.background[current])


def probabilities(det, candidates, channels, real, mode):
    """Hold B1 and spatial evidence fixed. Condition identity on genuine detection.

    candidates maps track IDs to (distance/radius, prior label, last known color).
    The comparison uses a common broad local gate except for the S1 reference.
    """
    label, color = channels
    weights = {"new": .5 if candidates else 1.}
    for pid, (distance, previous, shade) in candidates.items():
        spatial = 2 * math.exp(-2 * distance**2) / (-math.expm1(-2))
        w = spatial * .5 / len(candidates)
        if mode in ("label", "both"):
            w *= label.ratio(previous, det.get("label"))
        if mode in ("color", "both"):
            w *= color.ratio(shade, det.get("attributes", {}).get("color"))
        weights[pid] = w
    total = math.fsum(weights.values())
    return {**{key: real * w / total for key, w in weights.items()}, "false_positive": 1-real}
