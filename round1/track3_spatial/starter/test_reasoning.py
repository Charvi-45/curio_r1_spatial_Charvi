import json
import unittest
from pathlib import Path

from world_model import WorldModel
from test_association import cup, frame


def replay(stop=23):
    model = WorldModel()
    path = Path(__file__).resolve().parents[1] / "observations.jsonl"
    for line in path.read_text(encoding="utf8").splitlines()[:stop]:
        model.update_world_model(json.loads(line))
    return model


class ReasoningTests(unittest.TestCase):
    def test_directional_connection(self):
        w = replay(10)
        r = w.connection_between("R2","R4")
        self.assertEqual(r["physical_connection"]["source"], [6])
        self.assertEqual(r["a_to_b"]["traversability"], "open")
        self.assertEqual(r["b_to_a"]["traversability"], "unknown")
        self.assertEqual(r["b_to_a"]["doorways"][0]["destination_status"], "inferred")
        self.assertEqual(w.connection_between("R0","R4")["physical_connection"]["status"], "unknown")
        self.assertEqual(w.connection_between("X","Y")["physical_connection"]["status"], "unknown")

    def test_multiple_doors(self):
        w = replay()
        w.doorways["R2","E"] = dict(w.doorways["R2","N"], traversability="blocked")
        forward = w.connection_between("R2","R4")["a_to_b"]
        self.assertEqual(len(forward["doorways"]), 2)
        self.assertEqual(forward["traversability"], "open")

    def test_lock_and_revision(self):
        r = replay().connection_between("R5","R4")
        self.assertEqual(r["physical_connection"]["status"], "known")
        self.assertEqual(r["a_to_b"]["traversability"], "blocked")
        self.assertEqual(r["b_to_a"]["traversability"], "unknown")
        self.assertEqual(r["a_to_b"]["doorways"][0]["history"][-1]["prior_belief"], "contradicted")

    def test_inventory(self):
        early = replay(10).unverified_connections()
        self.assertEqual(len(early),7)
        self.assertEqual(sum(d["inferred_reverse"] for d in early),4)
        self.assertEqual(sum(d["destination"] is None for d in early),3)
        self.assertEqual(len(replay().unverified_connections()),3)

    def test_relocation_and_context(self):
        w = replay()
        cup_result = w.last_seen("cup",color="red")["matches"][0]
        self.assertEqual((cup_result["last_seen_step"],cup_result["last_observed_room"],
                          cup_result["previous_location"],cup_result["detector_confidence"]),
                         (19,"R3","R4",.97))
        self.assertEqual(cup_result["identity_status"],"inferred")
        r = w.get_spatial_context("R4")
        self.assertEqual([x["label"] for x in r["historical_objects"]],["cup"])
        self.assertEqual(len(r["objects"]),3)
        self.assertEqual(len(r["relationships"]),3)
        self.assertEqual({n["room_id"] for n in r["neighbours"]},{"R2","R5"})
        self.assertEqual(w.get_spatial_context("X")["location_status"],"unknown")
        w.doorways["R1","S"]["destination"] = "X"
        self.assertEqual(w.get_spatial_context("X")["location_status"],"inferred")
        self.assertEqual(w.connection_between("R1","X")["physical_connection"]["status"],"inferred")
        self.assertNotIn("X",w.graph)

    def test_partial_and_ambiguous(self):
        w = WorldModel()
        frame(w,0,"A",cup(1,None))
        self.assertEqual(w.last_seen("cup",color="red")["resolution"],"unknown")
        frame(w,1,"A",cup(1),cup(2))
        self.assertEqual(w.last_seen("cup",color="blue")["resolution"],"not_found")
        frame(w,2,"A",cup(1.51,None))
        result = w.last_seen("cup",color="red")
        self.assertEqual(result["resolution"],"ambiguous")
        self.assertEqual(len(result["matches"]),2)
        self.assertTrue(result["matches"][0]["association"]["ambiguous"])
        self.assertEqual(result["matches"][0]["attribute_sources"]["color"],1)
        self.assertEqual(w.last_seen("book")["resolution"],"not_found")

    def test_detached_and_repeatable(self):
        w = replay()
        before = w.get_map()
        def queries():
            return [w.connection_between("R4","R5"), w.unverified_connections(),
                    w.last_seen("cup"), w.get_spatial_context("R4"), w.promising_unexplored()]
        data = queries()
        self.assertEqual(json.loads(json.dumps(data,allow_nan=False)),queries())
        data[0]["a_to_b"]["doorways"][0]["history"].clear()
        data[1][0]["evidence"].clear()
        data[2]["matches"][0]["xy"].clear()
        data[3]["relationships"][0]["history"].clear()
        data[4]["recommendations"][0]["glimpses"][0]["labels"].clear()
        self.assertEqual(before,w.get_map())
