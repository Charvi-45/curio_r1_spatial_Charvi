"""Run with unittest discovery from the starter directory."""
import itertools
import json
import unittest
from pathlib import Path

from world_model import WorldModel, MatchingConfig, _cost_matrix, _assign


def cup(x, color="red"):
    return {"label": "cup", "distance_m": x, "bearing_deg": 0,
            "attributes": {"color": color} if color else {},
            "partially_visible": not color, "confidence": 0.97}


def frame(model, step, room, *items):
    detections = [dict(item, det_id=f"d{i}") for i, item in enumerate(items)]
    model.update_world_model({"t": step, "location_id": room, "detections": detections,
                              "pose": {"x": 0, "y": 0, "heading": "E"}})
    return list(model.current_detection_map.values())


def revisit(model, *items):
    ids = frame(model, 0, "A", *items)
    frame(model, 1, "A", *items)
    frame(model, 2, "B")
    frame(model, 3, "A")
    return ids


def sensitivity(config):
    """Count stationary splits, local merges, missed moves and false moves."""
    model = WorldModel()
    model.matching = config
    original, = frame(model, 0, "A", cup(1))
    same, = frame(model, 1, "A", cup(1.6))
    other, = frame(model, 2, "A", cup(2.42))  # distinct identical-looking cup
    move = WorldModel()
    move.matching = config
    before, = revisit(move, cup(1))
    after, = frame(move, 4, "B", cup(9))
    # A hidden original and a separate lookalike produce identical evidence.
    hidden = WorldModel()
    hidden.matching = config
    original_hidden, = revisit(hidden, cup(1))
    lookalike, = frame(hidden, 4, "B", cup(9))
    return (int(original != same), int(other == same), int(before != after),
            int(original_hidden == lookalike))


class AssociationTests(unittest.TestCase):
    def setUp(self):
        self.w = WorldModel()

    def test_identical_objects_reordered_and_simultaneous_new(self):
        a, b = frame(self.w, 0, "A", cup(1), cup(2))
        self.assertNotEqual(a, b)
        self.assertEqual(frame(self.w, 1, "A", cup(1.9), cup(1.1)), [b, a])
        self.assertEqual(self.w.detection_history[0], {"d0": a, "d1": b})

    def test_attribute_conflicts_partial_and_missing(self):
        a, = frame(self.w, 0, "A", cup(1, None))
        self.assertEqual(frame(self.w, 1, "A", cup(1)), [a])
        self.assertEqual(frame(self.w, 2, "A", cup(1, None)), [a])
        state = self.w.objects[a]["state"]
        self.assertEqual(state["attributes"]["color"], "red")
        self.assertTrue(state["partially_visible"])
        b, c = frame(self.w, 3, "A", cup(1, "blue"), dict(cup(1), label="plate"))
        self.assertEqual(len({a, b, c}), 3)

    def test_global_beats_greedy(self):
        a, b = frame(self.w, 0, "A", cup(1), cup(1.5))
        dets = [cup(1.2), cup(1)]
        matrix, rows = _cost_matrix(dets, [[1.2, 0], [1, 0]], "A",
                                    list(self.w.objects.values()), self.w.matching)
        self.assertEqual(matrix.shape, (2, 4))
        optimum = min(sum(matrix[i, j] for i, j in enumerate(cols))
                      for cols in itertools.permutations(range(4), 2))
        self.assertAlmostEqual(sum(d["cost"] for d in _assign(matrix, rows, self.w.matching)),
                               optimum)
        self.assertEqual(frame(self.w, 1, "A", *dets), [b, a])

    def test_exact_and_near_ties(self):
        for x in (1.5, 1.51):
            w = WorldModel()
            ids = frame(w, 0, "A", cup(1), cup(2))
            result, = frame(w, 1, "A", cup(x))
            obj = w.objects[result]
            association = obj["history"][-1]["association"]
            self.assertTrue(association["ambiguous"])
            self.assertEqual(obj["identity_status"], "unknown")
            self.assertEqual(obj["detector_confidence"], 0.97)
            self.assertAlmostEqual(association["global_gap"], 2 * (x - 1.5) / 0.75)
            self.assertEqual(result not in ids, x == 1.5)

    def test_absence_and_relocation(self):
        a, = revisit(self.w, cup(1))
        obj = self.w.objects[a]
        self.assertEqual((obj["location"], obj["last_seen_step"]), ("A", 1))
        self.assertEqual(obj["current_location_status"], "unknown")
        self.assertEqual(frame(self.w, 4, "B", cup(9)), [a])
        self.assertEqual(obj["history"][-1]["event"], "possible_relocation")
        self.assertEqual(obj["history"][-1]["missed_revisit"], 3)
        self.assertEqual(obj["identity_status"], "inferred")
        self.assertNotEqual(frame(self.w, 5, "A", cup(1)), [a])

    def test_insufficient_relocation_evidence(self):
        a, = frame(self.w, 0, "A", cup(1))
        frame(self.w, 1, "A", cup(1))
        frame(self.w, 2, "B")
        self.w.update_world_model({"t": 3, "location_id": "A"})
        self.assertEqual(self.w.current_detection_map, {})
        self.assertIsNone(self.w.objects[a]["missed_revisit"])
        self.assertNotEqual(frame(self.w, 4, "B", cup(9)), [a])
        for old, new in [([cup(1), cup(2)], [cup(9)]),
                         ([cup(1)], [cup(9), cup(10)]),
                         ([cup(1)], [cup(9, None)])]:
            w = WorldModel()
            ids = revisit(w, *old)
            result = frame(w, 4, "B", *new)
            self.assertTrue(set(ids).isdisjoint(result))
            if len(old) + len(new) > 2:
                self.assertTrue(w.objects[result[0]]["history"][-1]["association"]["ambiguous"])

    def test_sensitivity(self):
        for config, expected in [
                (MatchingConfig(), (0, 0, 0, 1)),
                (MatchingConfig(radius_m=0.5), (1, 0, 0, 1)),
                (MatchingConfig(radius_m=1), (0, 1, 0, 1)),
                (MatchingConfig(new_cost=0.7), (1, 0, 1, 0)),
                (MatchingConfig(cross_cost=1.1), (0, 0, 1, 0))]:
            with self.subTest(config=config):
                self.assertEqual(sensitivity(config), expected)

    def test_one_sighting_and_local_precedence(self):
        a, = frame(self.w, 0, "A", cup(1))
        frame(self.w, 1, "B")
        frame(self.w, 2, "A")
        self.assertNotEqual(frame(self.w, 3, "B", cup(9)), [a])
        w = WorldModel()
        frame(w, 0, "A", cup(1))
        frame(w, 1, "A", cup(1))
        b, = frame(w, 2, "B", cup(9))
        frame(w, 3, "A")
        self.assertEqual(frame(w, 4, "B", cup(9.72)), [b])

    def test_config_and_boundary(self):
        for kwargs in ({"radius_m": 0}, {"new_cost": -1}, {"cross_cost": float("nan")}):
            with self.assertRaises(ValueError):
                MatchingConfig(**kwargs)
        a, = frame(self.w, 0, "A", cup(1))
        self.assertNotEqual(frame(self.w, 1, "A", cup(1.75)), [a])

    def test_replay_and_room_regression(self):
        control = WorldModel()
        path = Path(__file__).resolve().parents[1] / "observations.jsonl"
        count = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            obs = json.loads(line)
            self.w.update_world_model(obs)
            detections = obs.pop("detections")
            count += len(detections)
            control.update_world_model(obs)
            mapping = self.w.current_detection_map
            self.assertEqual(set(mapping), {d["det_id"] for d in detections})
            self.assertEqual(len(set(mapping.values())), len(detections))
            actual, reference = self.w.get_map(), control.get_map()
            for key in ("rooms", "connections", "doorways", "current_room"):
                self.assertEqual(actual[key], reference[key])
            json.dumps(actual, allow_nan=False)
        objects = self.w.objects
        self.assertEqual(count, sum(obj["observation_count"] for obj in objects.values()))
        self.assertEqual(len(objects), 14)
        self.assertEqual(self.w.detection_history[6]["d1"], self.w.detection_history[19]["d1"])
        self.assertEqual(self.w.detection_history[7]["d2"], self.w.detection_history[15]["d1"])
        actual["objects"][0]["history"].clear()
        self.assertTrue(next(iter(objects.values()))["history"])
