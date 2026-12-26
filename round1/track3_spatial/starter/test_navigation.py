import json
import unittest
from pathlib import Path

import networkx as nx

from world_model import WorldModel


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.model = WorldModel()

    def check_queries(self, expected):
        before = self.model.get_map()
        actual = self.model._navigation_graph()
        self.assertTrue(actual.is_directed())
        self.assertEqual(set(actual), set(expected))
        self.assertEqual(set(actual.edges), set(expected.edges))
        for start in expected:
            self.assertEqual(self.model.reachable_rooms(start),
                             sorted(nx.descendants(expected, start)))
            distances = nx.single_source_shortest_path_length(expected, start)
            for end in expected:
                with self.subTest(start=start, end=end):
                    route = self.model.shortest_known_route(start, end)
                    if end not in distances:
                        self.assertIsNone(route)
                        continue
                    self.assertEqual((route[0], route[-1]), (start, end))
                    self.assertEqual(len(route) - 1, distances[end])
                    self.assertTrue(all(expected.has_edge(a, b)
                                        for a, b in zip(route, route[1:])))
        self.assertEqual(self.model.get_map(), before)

    def test_unknown_and_isolated(self):
        self.assertEqual(self.model.reachable_rooms("X"), [])
        self.assertIsNone(self.model.shortest_known_route("X", "X"))
        self.model.update_world_model({"t": 0, "location_id": "A"})
        self.assertIsNone(self.model.shortest_known_route("A", "X"))
        self.assertIsNone(self.model.shortest_known_route("X", "A"))
        expected = nx.DiGraph()
        expected.add_node("A")
        self.check_queries(expected)

    def test_filter_cycle_and_blocked_shortcut(self):
        expected = nx.DiGraph()
        expected.add_nodes_from("ABCDE")
        expected.add_edges_from([("A", "C"), ("A", "B"), ("C", "D"),
                                 ("B", "D"), ("D", "A")])
        self.model.graph.add_nodes_from(expected)

        def door(a, heading, b, status="known", state="open", certainty="known"):
            self.model.doorways[a, heading] = {
                "destination": b, "destination_status": status,
                "traversability": state, "traversability_status": certainty,
            }

        for a, b in expected.edges:
            door(a, "N" if b == "C" else "E", b)
        door("A", "S", "D", state="blocked")
        door("B", "W", "A", status="inferred")
        door("C", "S", "E", certainty="unknown")
        door("D", "W", "E", state="unknown")
        door("E", "N", None, status="unknown")
        door("E", "S", "unvisited")
        self.check_queries(expected)

    def test_lock_and_reopening(self):
        self.model.update_world_model({"t": 0, "location_id": "A"})

        def move(t, direction, room, status="success"):
            outcome = {"status": status}
            if status == "failed":
                outcome["reason"] = "door_locked"
            self.model.update_world_model({
                "t": t, "location_id": room, "last_outcome": outcome,
                "last_action": {"action": "MOVE_TO_ADJACENT_LOCATION",
                                "direction": direction},
            })

        move(1, "E", "B")
        expected = nx.DiGraph([("A", "B")])
        self.check_queries(expected)
        move(2, "W", "A")
        expected.add_edge("B", "A")
        self.check_queries(expected)
        move(3, "E", "A", "failed")
        expected.clear_edges()
        self.check_queries(expected)
        self.assertTrue(self.model.graph.has_edge("A", "B"))
        move(4, "E", "B")
        expected.add_edge("A", "B")
        self.check_queries(expected)
        history = self.model.doorways["A", "E"]["history"]
        self.assertEqual([h["new"] for h in history if h["field"] == "traversability"],
                         ["open", "blocked", "open"])

    def test_replay(self):
        # Derive crossings directly from successive locations, independently
        # of the model's doorway registry. A lock invalidates both directions.
        expected = nx.DiGraph()
        crossings = {}
        previous = None
        path = Path(__file__).resolve().parents[1] / "observations.jsonl"
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                obs = json.loads(line)
                room = obs["location_id"]
                expected.add_node(room)
                action = obs.get("last_action") or {}
                outcome = obs.get("last_outcome") or {}
                if action.get("action") == "MOVE_TO_ADJACENT_LOCATION":
                    key = previous, action["direction"]
                    if outcome["status"] == "success" and previous != room:
                        crossings[key] = room
                        expected.add_edge(previous, room)
                    elif outcome.get("reason") == "door_locked" and key in crossings:
                        other = crossings[key]
                        expected.remove_edges_from([(previous, other), (other, previous)])
                self.model.update_world_model(obs)
                with self.subTest(step=obs["t"]):
                    self.check_queries(expected)
                previous = room


if __name__ == "__main__":
    unittest.main()
