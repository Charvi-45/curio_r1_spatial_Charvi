import json
import unittest
from pathlib import Path

import networkx as nx

from frontier_exploration import ExplorationConfig
from world_model import WorldModel


class FrontierTests(unittest.TestCase):
    def setUp(self):
        self.w = WorldModel()
        self.t = 0

    def step(self, room, exits=(), glimpses=None, move=None, failure=None):
        obs = dict(t=self.t, location_id=room, exits=exits)
        if move:
            obs.update(last_action=dict(action="MOVE_TO_ADJACENT_LOCATION",direction=move),
                       last_outcome=dict(status="failed" if failure else "success",reason=failure))
        elif glimpses is not None:
            obs.update(last_action=dict(action="EXPLORE"),
                       last_outcome=dict(status="success",glimpses=glimpses))
        self.w.update_world_model(obs)
        self.t += 1

    def choices(self):
        return self.w.promising_unexplored()["recommendations"]

    def test_empty_and_untested_ties(self):
        self.assertFalse(self.choices())
        self.step("A","WSEN")
        self.assertEqual([c["direction"] for c in self.choices()],list("NESW"))
        self.assertTrue(all(c["suggested_action"]["action"]=="EXPLORE" and c["utility"]>0
                            for c in self.choices()))

    def test_repeats_and_attributes(self):
        self.step("A","NS",{"N":["cup","cup"],"S":[]})
        for _ in range(5):
            self.step("A","NS",{"N":["cup"],"S":[]})
        n,s = self.choices()
        self.assertEqual(n["information_components"]["novelty"],1)
        self.assertEqual(n["information_components"]["repeat_penalty"],.75)
        self.assertGreater(s["utility"],0)
        self.step("A","N",{"N":[{"label":"cup","attributes":{"color":"red"}}]})
        self.assertEqual(self.choices()[0]["information_components"]["novelty"],2)

    def test_lock_and_reopening(self):
        self.step("A","E")
        self.step("A","E",move="E",failure="door_locked")
        self.assertFalse(self.choices())
        self.assertEqual(self.w.unverified_connections()[0]["traversability"],"blocked")
        self.step("B","W",move="E")
        self.assertEqual(self.w.shortest_known_route("A","B"),["A","B"])
        self.assertTrue(self.choices()[0]["inferred_reverse"])
        self.step("A","E",move="W")
        self.assertFalse(self.choices())
        self.assertTrue(self.w.promising_unexplored()["explanation"])

    def test_contradiction_and_renewed_evidence(self):
        self.step("A","E")
        self.step("A",move="E",failure="no_doorway")
        self.assertEqual(self.w.unverified_connections()[0]["existence_status"],"contradicted")
        self.assertFalse(self.choices())
        self.step("A","E")
        self.assertEqual(self.choices()[0]["traversability"],"unknown")

    def test_directional_and_inferred_only(self):
        self.step("A","EN")
        self.step("B",move="E")
        self.assertFalse(self.choices())
        self.assertEqual({d["exclusion"] for d in self.w.promising_unexplored()["deferred"]},
                         {"unreachable_origin","no_local_exit_observation"})
        self.step("B","W")
        self.assertEqual(self.choices()[0]["destination"],"A")

    def test_distance_weights_and_novelty(self):
        self.step("A","NE",{"N":[],"E":[]})
        self.step("B","WN",move="E")
        self.step("A","NE",move="W")
        self.assertEqual([d["travel_cost"] for d in self.choices()],[0,1])
        self.step("B","WN",move="E")
        self.step("B","WN",{"N":["box"]})
        self.step("A","NE",move="W")
        self.assertEqual(self.choices()[0]["origin"],"B")
        self.w.exploration = ExplorationConfig(beta=5)
        self.assertEqual(self.choices()[0]["origin"],"A")
        self.assertLess(self.choices()[1]["utility"],0)
        with self.assertRaises(ValueError):
            ExplorationConfig(beta=-1)

    def test_all_routes_against_networkx(self):
        path = Path(__file__).resolve().parents[1] / "observations.jsonl"
        for obs in map(json.loads,path.read_text(encoding="utf8").splitlines()):
            self.w.update_world_model(obs)
            g = self.w._navigation_graph()
            distances = nx.single_source_shortest_path_length(g,obs["location_id"])
            for d in self.choices():
                route = d["route"]
                self.assertEqual(route[0],obs["location_id"])
                self.assertEqual(route[-1],d["origin"])
                self.assertEqual(len(route)-1,distances[d["origin"]])
                self.assertEqual(len(route)-1,d["travel_cost"])
                self.assertTrue(all(g.has_edge(u,v) for u,v in zip(route,route[1:])))
                self.assertEqual(d["utility"],d["information_value"]-.5*d["travel_cost"])
            if obs["t"]==3:
                self.assertEqual(self.choices()[0]["unfamiliar_tokens"],["counter","fridge"])
        final, = self.choices()
        self.assertEqual((final["origin"],final["direction"],final["utility"]),("R4","S",2))
        self.assertFalse(final["unfamiliar_tokens"])
        self.assertEqual({d["exclusion"] for d in self.w.promising_unexplored()["deferred"]},
                         {"blocked","needs_revalidation","unreachable_origin"})
