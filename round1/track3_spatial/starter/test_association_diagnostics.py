"""P1 scores describe one detection before joint assignment constraints."""
import json
import math
import unittest
from itertools import product

from world_model import MatchingConfig, WorldModel, _association_diagnostics, _joint_diagnostics


def candidate(pid, distance=0, remote=False, excluded=()):
    return dict(id=pid, distance_m=distance, remote=remote, excluded=excluded)


class DiagnosticTests(unittest.TestCase):
    def score(self, confidence, *items):
        result = _association_diagnostics(dict(confidence=confidence),
                                          dict(candidates=items), MatchingConfig())
        json.dumps(result, allow_nan=False)
        p = result["local_probabilities"]
        self.assertAlmostEqual(sum(p.values()), 1)
        self.assertTrue(all(0 <= x <= 1 for x in p.values()))
        self.assertFalse(result["calibrated"])
        return result

    def test_joint_matches_enumeration(self):
        reports = [self.score(.9, candidate("a"), candidate("private")),
                   self.score(.6, candidate("a", .2), candidate("b")),
                   self.score(1, candidate("b", .4)), self.score(.8)]
        rows = [r["local_probabilities"] for r in reports]
        expected = [dict.fromkeys(row, 0.) for row in rows]
        for choices in product(*rows):
            ids = [p for p in choices if p not in ("new", "false_positive")]
            if len(ids) != len(set(ids)):
                continue
            weight = math.prod(row[p] for row, p in zip(rows, choices))
            for totals, key in zip(expected, choices):
                totals[key] += weight
        _joint_diagnostics(reports)
        for totals, report in zip(expected, reports):
            for pid, value in totals.items():
                self.assertAlmostEqual(report["joint_probabilities"][pid], value / sum(totals.values()))
        self.assertEqual(reports[-1]["joint_status"], "independent")

    def test_budget_isolated_to_competing_group(self):
        reports = [self.score(.8, candidate("a")), self.score(.9, candidate("a")),
                   self.score(0, candidate("b"))]
        _joint_diagnostics(reports, budget=1)
        self.assertIsNone(reports[0]["joint_probabilities"])
        self.assertEqual(reports[1]["joint_status"], "budget_exceeded")
        self.assertEqual(reports[2]["joint_probabilities"]["false_positive"], 1)

    def test_two_detections_cannot_both_claim_one_track(self):
        model = WorldModel()
        for step in (0, 1):
            model.update_world_model(dict(step=step, location_id="A", pose=dict(x=0,y=0,heading="N"),
                detections=[dict(det_id=str(i), label="cup", confidence=1, attributes={},
                                 bearing_deg=0, distance_m=1) for i in range(step+1)]))
        first = model.detection_history[0]["0"]
        reports = [model.objects[pid]["history"][-1]["association_diagnostics"]
                   for pid in model.current_detection_map.values()]
        self.assertEqual(len(reports), 2)
        for r in reports:
            self.assertEqual(r["joint_status"], "exact")
            self.assertGreater(r["local_probabilities"][first], .5)
            self.assertLess(r["joint_probabilities"][first], .5)
            self.assertAlmostEqual(sum(r["joint_probabilities"].values()), 1)

    def test_first_sighting_and_confidence_limits(self):
        for c in [0, .21, 1]:
            p = self.score(c)["local_probabilities"]
            self.assertEqual(p, {"new": c, "false_positive": 1-c})

    def test_invalid_or_missing_confidence(self):
        for c in [None, True, "high", -1, 1.1, math.nan, math.inf]:
            d = self.score(c, candidate("a"))
            self.assertTrue(d["used_default_prior"])
            self.assertEqual(d["real_prior"], .5)

    def test_distance_symmetry_and_crowding(self):
        a, b = candidate("a"), candidate("b")
        single = self.score(.8, a)["local_probabilities"]
        tied = self.score(.8, a, b)["local_probabilities"]
        self.assertEqual(tied["a"], tied["b"])
        self.assertAlmostEqual(tied["a"] + tied["b"], single["a"])
        p = self.score(.8, a, candidate("b", .375))["local_probabilities"]
        self.assertAlmostEqual(p["a"] / p["b"], math.exp(.5))

    def test_remote_and_excluded(self):
        d = self.score(.8, candidate("remote", 100, True),
                       candidate("blocked", excluded=["local_candidate"]))
        self.assertEqual(d["spatial_likelihood_ratios"], {"remote": 1})
        self.assertNotIn("blocked", d["local_probabilities"])
        self.assertEqual(d["local_probabilities"]["remote"], .4)

    def test_diagnostics_do_not_override_matching_or_label_gate(self):
        model = WorldModel()
        for step, label in enumerate(["cup", "cup", "mug"]):
            frame = dict(step=step, location_id="A", pose=dict(x=0, y=0, heading="N"),
                         detections=[dict(det_id="d", label=label, confidence=.21,
                                          bearing_deg=0, distance_m=1, attributes={})])
            model.update_world_model(frame)
            model.update_world_model(frame)
            pid = model.current_detection_map["d"]
            event = model.objects[pid]["history"][-1]
            p = event["association_diagnostics"]["local_probabilities"]
            if step == 0:
                first = pid
            elif step == 1:
                self.assertEqual(first, pid)
                self.assertGreater(p["false_positive"], p[first])
                self.assertEqual(event["association"]["cost"], 0)
            else:
                self.assertNotEqual(first, pid)
                self.assertNotIn(first, p)
        self.assertEqual(len(model.objects[first]["history"]), 3)
