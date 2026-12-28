"""B1: offline smoothed joint confidence/visibility evidence."""
from dataclasses import dataclass


def _bin(value):
    if type(value) in (int, float) and 0 <= value <= 1:
        return min(9, int(value * 10))
    return None


@dataclass(frozen=True)
class VisibilityProfile:
    """Twenty (real, clutter) counts: visible deciles, then partial deciles."""
    counts: tuple

    def __post_init__(self):
        rows = tuple(tuple(row) for row in self.counts)
        if len(rows) != 20 or any(len(row) != 2 or any(type(n) is not int or n < 0 for n in row)
                                  for row in rows):
            raise ValueError("Expected 20 pairs of nonnegative integer counts")
        if not all(sum(column) for column in zip(*rows)):
            raise ValueError("Training requires both genuine and false detections")
        object.__setattr__(self, "counts", rows)

    @classmethod
    def fit(cls, samples):
        rows = [[0, 0] for _ in range(20)]
        for det, clutter in samples:
            bucket = _bin(det.get("confidence"))
            partial = det.get("partially_visible")
            if bucket is None or type(partial) is not bool or type(clutter) is not bool:
                raise ValueError("Training requires valid confidence, visibility and truth")
            rows[10 * partial + bucket][int(clutter)] += 1
        return cls(rows)

    def evidence(self, det):
        bucket = _bin(det.get("confidence"))
        partial = det.get("partially_visible")
        if type(partial) is not bool:
            partial = None
        # Marginalize a missing feature by pooling its bins. Jeffreys smoothing
        # for the binary outcome in the selected cell, not 20 separate priors.
        selected = [row for i, row in enumerate(self.counts)
                    if (partial is None or i // 10 == partial)
                    and (bucket is None or i % 10 == bucket)]
        real, false = map(sum, zip(*selected))
        support = real + false
        fallback = not support or (partial is None and bucket is None)
        if fallback:
            real, false = map(sum, zip(*self.counts))
        return dict(confidence_bin=bucket, partial=partial, sample_count=support,
                    base_rate_fallback=fallback, real_probability=(real + .5) / (real + false + 1))
