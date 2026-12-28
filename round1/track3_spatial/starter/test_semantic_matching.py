"""Opt-in label compatibility, independent of the practice house."""
import unittest

from test_association import cup, frame, revisit
from world_model import MatchingConfig, WorldModel


def item(label, x=1, color="green"):
    return dict(cup(x, color), label=label)


class SemanticMatchingTests(unittest.TestCase):
    def setUp(self):
        self.model = WorldModel()
        self.model.matching = MatchingConfig(semantic_penalty=.35)

    def test_vote_reversal_tie_replay_and_snapshot(self):
        pid, = frame(self.model, 0, "A", item("mug"))
        obj = self.model.objects[pid]
        snapshot = self.model.get_map()
        frame(self.model, 1, "A", item("cup"))
        self.assertIsNone(obj["semantic"]["canonical_label"])
        frame(self.model, 2, "A", item("cup"))
        frame(self.model, 1, "A", item("cup"))
        self.assertEqual(obj["semantic"]["label_counts"], {"mug": 1, "cup": 2})
        self.assertEqual(obj["semantic"]["canonical_label"], "cup")
        self.assertEqual(obj["semantic"]["label_status"], "uncertain")
        self.assertEqual(obj["history"][-1]["semantic_change"]["new"], "cup")
        self.assertEqual(obj["label"], "mug")
        self.assertEqual(snapshot["objects"][0]["semantic"]["label_counts"], {"mug": 1})

    def test_ambiguous_observation_is_recorded_without_vote(self):
        pid, = frame(self.model, 0, "A", item("cup"))
        self.assertEqual(frame(self.model, 1, "A", item("mug", 1.47)), [pid])
        belief = self.model.objects[pid]["semantic"]
        self.assertEqual(belief["label_counts"], {"cup": 1, "mug": 1})
        self.assertEqual(belief["supporting_counts"], {"cup": 1})
        self.assertEqual(belief["last_observed_label"], "mug")

    def test_unknown_and_default(self):
        pid, = frame(self.model, 0, "A", item("unknown"))
        self.assertIsNone(self.model.objects[pid]["semantic"]["canonical_label"])
        baseline = WorldModel()
        pid, = frame(baseline, 0, "A", item("cup"))
        self.assertNotIn("semantic", baseline.objects[pid])

    def test_replacement_warning_requires_visible_absence(self):
        shelf = item("shelf", 1.2)
        def supported(label):
            return dict(item(label), relations=[dict(type="on", target="d1")])

        for room, objects, expected in [("A", [shelf], True), ("B", [], False),
                                        ("A", [], False), ("A", [dict(shelf, partially_visible=True)], False)]:
            with self.subTest(room=room, objects=objects):
                model = WorldModel()
                model.matching = self.model.matching
                pid, _ = frame(model, 0, "A", supported("cup"), shelf)
                frame(model, 1, "A", supported("cup"), shelf)
                frame(model, 2, room, *objects)
                self.assertEqual(frame(model, 3, "A", supported("mug"), shelf)[0], pid)
                obj = model.objects[pid]
                self.assertEqual("replacement_warning" in obj["history"][-1], expected)
                frame(model, 4, "A", supported("mug"), shelf)
                self.assertNotIn("replacement_warning", obj["history"][-1])
                if expected:
                    self.assertEqual(obj["semantic"]["replacement_warning"]["step"], 3)
                    self.assertEqual(obj["history"][-2]["replacement_warning"]["eligible_misses"], 1)

    def test_default_exact_and_evidence_retained(self):
        baseline = WorldModel()
        for model in (baseline, self.model):
            first, = frame(model, 0, "A", item("cup"))
            second, = frame(model, 1, "A", item("mug", 1.15))
            self.assertEqual(first == second, model is self.model)
        obj = self.model.objects[first]
        event = obj["history"][-1]
        self.assertEqual(obj["label"], "cup")
        self.assertEqual(event["detection"]["label"], "mug")
        self.assertAlmostEqual(event["association"]["cost"], .55)
        self.assertEqual(event["association"]["candidates"][0]["semantic_penalty"], .35)

    def test_gates(self):
        for det in (item("mug", color=None), item("mug", color="blue"),
                    item("chair"), item("mug", 1.6), item("mug", 2)):
            with self.subTest(det=det):
                model = WorldModel()
                model.matching = self.model.matching
                first, = frame(model, 0, "A", item("cup"))
                second, = frame(model, 1, "A", det)
                self.assertNotEqual(first, second)

    def test_no_semantic_relocation(self):
        first, = revisit(self.model, item("cup"))
        second, = frame(self.model, 4, "B", item("mug"))
        self.assertNotEqual(first, second)

    def test_coexisting_objects_and_reversed_detection_order(self):
        a, b = frame(self.model, 0, "A", item("cup"), item("mug", 1.1))
        self.assertEqual(frame(self.model, 1, "A", item("mug", 1.1), item("cup")), [b, a])

    def test_simultaneous_changes_keep_one_to_one(self):
        a, b = frame(self.model, 0, "A", item("cup"), item("cup", 1.3))
        self.assertEqual(frame(self.model, 1, "A", item("mug", 1.3), item("mug")), [b, a])

    def test_equal_cost_alternatives_are_ambiguous(self):
        ids = frame(self.model, 0, "A", item("cup", .75), item("cup", 1.25))
        pid, = frame(self.model, 1, "A", item("mug"))
        self.assertNotIn(pid, ids)
        self.assertTrue(self.model.objects[pid]["history"][-1]["association"]["ambiguous"])

    def test_custom_group(self):
        self.model.matching = MatchingConfig(semantic_penalty=.2, semantic_groups=(("seat", "chair"),))
        first, = frame(self.model, 0, "A", item("seat"))
        self.assertEqual([first], frame(self.model, 1, "A", item("chair")))

    def test_invalid_configuration(self):
        for penalty in (-1, 0, 1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                MatchingConfig(semantic_penalty=penalty)
        with self.assertRaises(ValueError):
            MatchingConfig(semantic_groups=("chair", "seat"))
