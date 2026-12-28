"""B2 likelihood and inference isolation tests."""
import unittest

from evaluate_appearance import CFG, Channel, ev, fit, predict, scenes
from evaluate_visibility import VisibilityProfile, training_samples


class AppearanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.channels = fit(range(1000, 1010))
        cls.visibility = VisibilityProfile.fit(training_samples())

    def test_learned_distributions_and_unseen(self):
        c = Channel([("a", "a"), ("a", "b"), ("b", "b")])
        self.assertAlmostEqual(c.prior["a"], 2/3)
        self.assertAlmostEqual(c.confusion["b"]["a"], .25)
        for row in c.confusion.values():
            self.assertAlmostEqual(sum(row.values()), 1.)
        for missing in (None, "", "unknown", "unseen"):
            self.assertEqual(c.ratio("a", missing), 1)
            self.assertEqual(c.ratio(missing, "a"), 1)
        with self.assertRaises(ValueError):
            Channel([])

    def test_appearance_ratios(self):
        label, color = self.channels
        self.assertGreater(label.ratio("cup", "mug"), label.ratio("cup", "bottle"))
        self.assertGreater(color.ratio("green", "green"), 1.)
        self.assertLess(color.ratio("green", "blue"), 1.)
        for c in self.channels:
            for old in c.background:
                self.assertAlmostEqual(sum(p*c.ratio(old, new) for new,p in c.background.items()), 1)

    def test_observable_fields_only_and_frozen_history(self):
        model, control = ev.wm.WorldModel(), ev.wm.WorldModel()
        control.matching = model.matching = CFG
        for obs, _ in next(scenes([9988])):
            rows = predict(model, obs, self.channels, self.visibility)
            for det, row in zip(obs["detections"], rows, strict=True):
                self.assertEqual(set(row["s1_gate"]), set(row["s1_both"]))
                for p in row.values():
                    self.assertAlmostEqual(sum(p.values()), 1.)
                    self.assertEqual(p["false_positive"], row["both"]["false_positive"])
                if not det["attributes"]:
                    self.assertEqual(row["both"], row["label"])
            model.update_world_model(obs)
            control.update_world_model(obs)
            self.assertEqual(model.get_map(), control.get_map())
            self.assertEqual(model.promising_unexplored(), control.promising_unexplored())
