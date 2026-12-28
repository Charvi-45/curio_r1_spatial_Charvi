"""B1 marginalization, scoring and read-only inference checks."""
from copy import deepcopy
import unittest

from evaluate_visibility import (MODES, VisibilityProfile, ev, metrics, noisy,
                                 predict, training_samples)


class VisibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = VisibilityProfile.fit(training_samples())

    def test_conditioning_and_missing_fields(self):
        profile = self.profile
        base = profile.evidence({})
        self.assertTrue(base["base_rate_fallback"])
        visible = profile.evidence(dict(confidence=.35, partially_visible=False))
        partial = profile.evidence(dict(confidence=.35, partially_visible=True))
        marginal = profile.evidence(dict(confidence=.35))
        self.assertLess(visible["real_probability"], marginal["real_probability"])
        self.assertLess(marginal["real_probability"], partial["real_probability"])
        self.assertEqual(marginal["sample_count"], visible["sample_count"] + partial["sample_count"])
        self.assertEqual(profile.evidence(dict(confidence=float("nan"), partially_visible=1)), base)
        self.assertTrue(profile.evidence(dict(confidence=1., partially_visible=True))["base_rate_fallback"])

    def test_invalid_training(self):
        for data in ([], [({}, True)], [(dict(confidence=.2, partially_visible=True), False)]):
            with self.assertRaises(ValueError):
                VisibilityProfile.fit(data)

    def test_metrics(self):
        r = metrics([(1, None, False, .5), (1, 0, True, .6), (1, 0, False, .1)])
        self.assertAlmostEqual(r["brier"], (.25+.36+.01)/3)
        self.assertAlmostEqual(r["ece"], (.5+.6+.1)/3)
        self.assertEqual(r["precision"], .5)
        self.assertEqual(r["genuine_retention"], .5)
        self.assertEqual(r["objects_retained"], 1)
        self.assertIsNone(metrics([(1, None, False, .1)])["precision"])

    def test_scoring_preserves_map_and_original_probabilities(self):
        for sequence in noisy([802, 803]):
            m = ev.wm.WorldModel()
            for obs, _ in sequence:
                m.update_world_model(obs)
                before = deepcopy(m.get_map())
                for det in obs["detections"]:
                    pid = m.current_detection_map[det["det_id"]]
                    event = m.objects[pid]["history"][-1]
                    for mode in MODES:
                        _, p, _ = predict(self.profile, det["confidence"], det["partially_visible"],
                                          event["association"], m.matching, mode)
                        self.assertTrue(0 <= p <= 1)
                        if mode == "raw":
                            self.assertEqual(p, event["association_diagnostics"]["local_probabilities"]["false_positive"])
                self.assertEqual(before, m.get_map())
