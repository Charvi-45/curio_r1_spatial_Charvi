"""Replay must preserve the complete model, including non-exported histories."""
import json
import unittest
from copy import deepcopy
from pathlib import Path

import networkx as nx

from world_model import WorldModel


def state(model):
    return deepcopy({key: nx.node_link_data(value) if isinstance(value, nx.Graph) else value
                     for key, value in vars(model).items()})


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "observations.jsonl"
        cls.frames = list(map(json.loads, path.read_text(encoding="utf8").splitlines()))

    def test_immediate_and_delayed_replay(self):
        for end in (8, 10, len(self.frames)):
            with self.subTest(end=end):
                model = WorldModel()
                for frame in self.frames[:end]:
                    model.update_world_model(frame)
                before = state(model)
                for _ in range(10):
                    model.update_world_model(json.loads(json.dumps(self.frames[7])))
                self.assertEqual(before, state(model))

    def test_interleaved_replay_matches_clean_run(self):
        clean, replay = WorldModel(), WorldModel()
        for index, frame in enumerate(self.frames):
            clean.update_world_model(frame)
            replay.update_world_model(frame)
            replay.update_world_model(self.frames[index // 2])
        self.assertEqual(state(clean), state(replay))

    def test_aliases_and_missing_detections(self):
        model = WorldModel()
        model.update_world_model(dict(t=0, location_id="A", exits=["N"]))
        before = state(model)
        model.update_world_model(dict(exits=["N"], location_id="A", step=0))
        self.assertEqual(before, state(model))

    def test_unresolved_report(self):
        model = WorldModel()
        frame = deepcopy(self.frames[7])
        frame["detections"][0]["relations"] = [{"type": "on", "target": "missing"}]
        model.update_world_model(frame)
        self.assertTrue(model.unresolved_relations)
        before = state(model)
        model.update_world_model(frame)
        self.assertEqual(before, state(model))

    def test_invalid_conflicting_and_out_of_order(self):
        model = WorldModel()
        model.update_world_model(dict(t=2, location_id="A"))
        before = state(model)
        for fields in ({}, {"t": True}, {"step": "3"}, {"t": None}, {"t": 1},
                       {"t": 2}, {"t": 3, "step": 4}, {"t": 3, "detections": [{}]}):
            with self.subTest(fields=fields):
                with self.assertRaises(ValueError):
                    model.update_world_model(dict(location_id="B", **fields))
                self.assertEqual(before, state(model))
        model.update_world_model(dict(t=3, location_id="B"))
        self.assertEqual(model.previous_room, "B")
