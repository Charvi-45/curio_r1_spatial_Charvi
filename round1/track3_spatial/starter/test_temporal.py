"""Visibility counters must not turn uncertain absence into an eligible miss."""
import unittest
from copy import deepcopy

from world_model import WorldModel


def item(did, label, distance, **extra):
    return dict(det_id=did, label=label, distance_m=distance, bearing_deg=0,
                attributes={}, **extra)


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.model = WorldModel()
        self.shelf = item("s", "shelf", 1.2)
        self.cup = item("c", "cup", 1, relations=[dict(type="on", target="s")])
        self.frame(0, [self.cup, self.shelf])
        self.obj = self.model.objects[self.model.current_detection_map["c"]]
        self.stats = self.obj["temporal"]

    def frame(self, t, detections, room="A"):
        self.model.update_world_model(dict(step=t, location_id=room, detections=detections,
                                           pose=dict(x=0, y=0, heading="N")))

    def test_lifecycle_and_recovery(self):
        self.assertEqual(self.stats["lifecycle"], "tentative")
        self.frame(0, [self.cup, self.shelf])
        self.assertEqual(self.stats["unambiguous_sightings"], 1)
        self.frame(1, [self.cup, self.shelf])
        self.assertEqual(self.stats["lifecycle"], "confirmed")
        self.frame(2, [])
        self.frame(3, [], "B")
        self.frame(4, None)
        self.assertEqual(self.stats["lifecycle"], "confirmed")
        for step in range(5, 9):
            self.frame(step, [self.shelf])
            self.assertEqual(self.stats["lifecycle"], "missing")
        self.frame(9, [self.shelf])
        self.assertEqual(self.stats["lifecycle"], "dormant")
        self.frame(10, [self.cup, self.shelf])
        self.assertEqual(self.stats["lifecycle"], "confirmed")
        self.assertIsNotNone(self.stats["continuity_warning"])
        self.assertEqual([(e["step"], e["lifecycle_change"]["new"])
                          for e in self.obj["history"] if "lifecycle_change" in e],
                         [(1, "confirmed"), (5, "missing"), (9, "dormant"), (10, "confirmed")])

    def test_ambiguous_match_does_not_confirm(self):
        self.frame(1, [dict(self.cup, distance_m=1.72), self.shelf])
        self.assertTrue(self.obj["history"][-1]["association"]["ambiguous"])
        self.assertEqual(self.stats["lifecycle"], "tentative")
        self.assertEqual(self.stats["unambiguous_sightings"], 1)

    def test_singleton_retained(self):
        for step in range(1, 6):
            self.frame(step, [])
        self.assertEqual(self.stats["lifecycle"], "tentative")
        self.assertEqual(len(self.obj["history"]), 6)
        for step in range(6, 11):
            self.frame(step, [self.shelf])
        self.assertEqual(self.stats["lifecycle"], "dormant")

    def test_streaks_and_reappearance(self):
        self.frame(1, [self.cup, self.shelf])
        self.assertEqual(self.stats["consecutive_sightings"], 2)
        self.frame(2, [self.shelf])
        self.frame(3, [self.shelf])
        self.assertEqual(self.stats["consecutive_sightings"], 0)
        self.assertEqual(self.stats["consecutive_misses"], 2)
        self.frame(4, [self.cup, self.shelf])
        self.assertEqual(self.stats["eligible_misses"], 2)
        self.assertEqual(self.stats["consecutive_misses"], 0)
        self.assertEqual(self.stats["consecutive_sightings"], 1)
        self.assertEqual(self.obj["history"][-1]["preceding_eligible_misses"], 2)
        self.assertAlmostEqual(self.obj["history"][-1]["preceding_gap_uncertainty"], 0.39346934)
        self.assertIsNone(self.stats["continuity_warning"])

    def test_continuity_warning_is_separate_from_matching(self):
        for step in range(1, 4):
            self.frame(step, [self.shelf])
        self.assertAlmostEqual(self.stats["gap_uncertainty"], 0.52763345)
        self.assertIsNone(self.stats["continuity_warning"])
        self.frame(4, [self.cup, self.shelf])
        warning = deepcopy(self.stats["continuity_warning"])
        self.assertEqual(warning["eligible_misses"], 3)
        self.assertEqual(warning["step"], 4)
        self.assertEqual(self.stats["gap_uncertainty"], 0)
        self.assertEqual(self.model.current_detection_map["c"], self.obj["id"])
        match = self.obj["history"][-1]["association"]
        self.assertFalse(match["ambiguous"])
        self.assertEqual(match["cost"], 0)
        self.frame(5, [self.cup, self.shelf])
        self.frame(4, [self.cup, self.shelf])
        self.assertEqual(self.stats["continuity_warning"], warning)
        self.assertEqual(self.obj["history"][-2]["continuity_warning"], warning)

    def test_long_gap_and_repeated_returns(self):
        for step in range(1, 21):
            self.frame(step, [self.shelf])
        self.assertAlmostEqual(self.stats["gap_uncertainty"], 0.99326205)
        self.frame(21, [self.cup, self.shelf])
        for step in range(22, 25):
            self.frame(step, [self.shelf])
        self.frame(25, [self.cup, self.shelf])
        self.assertEqual([h["step"] for h in self.obj["history"] if "continuity_warning" in h],
                         [21, 25])
        self.assertEqual(self.stats["continuity_warning"]["step"], 25)

    def test_unavailable_away_replay_and_conflict(self):
        self.frame(1, [self.shelf])
        before = deepcopy(self.stats)
        self.frame(2, None)
        self.frame(3, [], "B")
        self.frame(1, [self.shelf])
        with self.assertRaises(ValueError):
            self.frame(1, [])
        self.assertEqual(self.stats, before)

    def test_weak_evidence(self):
        self.frame(1, [])
        self.frame(2, [dict(self.shelf, partially_visible=True)])
        self.frame(3, [dict(self.cup, label="mug"), self.shelf])
        self.assertEqual(self.stats["weak_misses"], 3)
        self.assertEqual(self.stats["gap_uncertainty"], 0)
        self.assertEqual(self.stats["eligible_misses"], 0)
        self.assertEqual(self.obj["history"][-1]["visibility_reason"], "nearby_item_on_support")

    def test_stale_support(self):
        self.frame(1, [dict(self.cup, relations=[]), self.shelf])
        self.frame(2, [self.shelf])
        self.assertIsNone(self.stats["support_id"])
        self.assertEqual(self.stats["eligible_misses"], 0)

    def test_tied_candidates_do_not_count_as_absent(self):
        self.frame(1, [self.cup, dict(self.cup, det_id="second", distance_m=1.5), self.shelf])
        before = deepcopy(self.stats)
        self.frame(2, [dict(self.cup, distance_m=1.25), self.shelf])
        self.assertEqual(self.stats, before)
