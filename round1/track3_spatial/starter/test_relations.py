"""Stage 4 checks against synthetic frames and the raw observation log."""
import json
import unittest
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import networkx as nx

from world_model import WorldModel, scene_relations


def det(key, label, *relations, x=1):
    return dict(det_id=key, label=label, confidence=.96, distance_m=x, bearing_deg=0,
                attributes={"color": "red"}, relations=[
                    dict(type=kind, target=target) for kind, target in relations])


class RelationTests(unittest.TestCase):
    def setUp(self):
        self.w = WorldModel()
        self.g = self.w.scene_graph
        self.a = det("a", "cup", ("on", "b"))
        self.b = det("b", "table")

    def frame(self, step, *items, room="A"):
        self.w.update_world_model(dict(step=step, location_id=room,
                                       pose=dict(x=0, y=0, heading="E"), detections=items))
        self.assertEqual(set(self.g), set(self.w.objects))
        return list(self.w.current_detection_map.values())

    def pair(self, a="cup", b="table"):
        return self.w.relation_between(a, b)["pairs"][0]

    def test_empty_and_isolated(self):
        self.frame(0)
        self.assertIsInstance(self.g, nx.MultiDiGraph)
        self.assertEqual(self.w.relation_between("cup", "table")["missing"], ["obj_a","obj_b"])
        a, b = self.frame(1, det("a","cup"), self.b)
        self.assertEqual(self.pair(a,b)["relationship_status"], "unknown")
        self.assertFalse(self.pair(a,a)["has_record"])
        self.assertEqual(self.w.relation_between("cup","book")["resolution"], "not_found")
        self.assertEqual(self.g.number_of_edges(), 0)

    def test_parallel_orientation_reciprocal_and_reordered_ids(self):
        a, b = self.frame(0, det("a","cup", ("on","b"), ("next_to","b")),
                          det("b","table", ("next_to","a")))
        self.frame(1, det("x","table", ("next_to","y")), det("y","cup", ("on","x")))
        self.assertEqual(self.g.number_of_edges(), 2)
        record = self.g.edges[a,b,"next_to"]
        self.assertEqual((record["observation_count"],record["observed_frame_count"]), (2,2))
        self.assertEqual(record["directed_detection_count"], 3)
        self.assertEqual([(e["source_det_id"],e["target_det_id"]) for e in record["evidence"]],
                         [("a","b"),("b","a"),("x","y")])
        for src, dst, orient in [(a,"table","a_to_b"), (b,a,"b_to_a")]:
            links = self.pair(src,dst)["relationships"]
            self.assertEqual({r["type"]:r["orientation"] for r in links},
                             {"on":orient, "next_to":"symmetric"})
            self.assertTrue(all(r["source_id"] == a for r in links))

    def test_repeated_annotations_and_identical_new_frames(self):
        cup = det("a", "cup", ("next_to", "b"), ("next_to", "b"))
        table = det("b", "table", ("next_to", "a"))
        for step in (1, 2):
            self.frame(step, cup, table)
            edge, = self.pair()["relationships"]
            self.assertEqual(edge, self.pair("table", "cup")["relationships"][0])
            self.assertEqual(edge["observation_count"], step)
            self.assertEqual(edge["observed_frame_count"], step)
            self.assertEqual(edge["directed_detection_count"], 3 * step)
            self.assertEqual(len(edge["evidence"]), 3 * step)

    def test_multiple_labels(self):
        self.frame(0, self.a, self.b, det("c","cup", x=3), det("d","table", x=4))
        result = self.w.relation_between("cup","table")
        self.assertEqual(result["resolution"], "ambiguous")
        self.assertEqual(len(result["pairs"]), 4)
        self.assertEqual(sum(p["has_record"] for p in result["pairs"]), 1)
        self.assertEqual(len(self.w.relation_between("cup","cup")["pairs"]), 1)

    def test_unresolved_and_malformed(self):
        self.frame(0, self.b)
        self.a["relations"] += [None, {"type":"on"}, {"type":"on","target":[]},
                                {"type":"invented","target":"b"}, {"type":"on","target":"a"}]
        self.frame(1, self.a)
        self.assertEqual(len(self.w.unresolved_relations), 6)
        self.assertEqual(len(self.w.objects), 2)
        self.frame(2, det("a","cup",("on","b")), self.b, det("b","box"))
        self.assertEqual(self.w.unresolved_relations[-1]["reason"], "duplicate_detection_id")
        self.assertEqual(self.g.number_of_edges(), 0)
        json.dumps(self.w.get_map(), allow_nan=False)

    def test_omission_absence_and_restoration(self):
        a,b = self.frame(0,self.a,self.b)
        edge = self.g.edges[a,b,"on"]
        self.assertEqual(edge["belief"]["status"], "known")
        self.frame(1,self.a,self.b)
        self.frame(2,self.a,self.b)
        self.frame(3,room="B")
        self.w.update_world_model({"t":4,"location_id":"A"})
        self.assertEqual(len(edge["history"]), 2)
        self.frame(5,dict(self.a,relations=[],partially_visible=True),self.b)
        self.assertEqual(edge["belief"]["status"], "unknown")
        self.frame(6)
        self.assertEqual(edge["last_seen_step"], 2)
        self.frame(7,self.a,self.b)
        self.assertEqual([h["new_status"] for h in edge["history"]],
                         ["known","inferred","unknown","inferred"])
        self.assertEqual(edge["observation_count"], 4)

    def test_explicit_revision_and_restoration(self):
        a,b = self.frame(0,self.a,self.b)
        edge = self.g.edges[a,b,"on"]
        # Inject a verified negative at the revision boundary only. The input
        # schema provides positive reports and omissions, never a negative.
        scene_relations.revise(edge, 1, "contradicted", "synthetic_verified_negative")
        self.frame(2)
        self.assertEqual(self.pair()["relationships"][0]["status"], "contradicted")
        self.frame(3,self.a,self.b)
        self.assertEqual(edge["belief"]["status"], "inferred")
        self.assertEqual(edge["history"][-1]["old_status"], "contradicted")
        self.assertEqual([e["source"] for e in edge["evidence"]], [0,3])

    def test_opposing_reports(self):
        self.frame(0,self.a,det("b","table",("on","a")))
        self.assertEqual([r["status"] for r in self.pair()["relationships"]], ["unknown"]*2)

    def test_ambiguous_and_provisional(self):
        for x in (1.5,1.51):
            self.setUp()
            self.frame(0,det("a","cup"),det("c","cup",x=2),self.b)
            a,b = self.frame(1,dict(self.a,distance_m=x),self.b)
            edge = self.g.edges[a,b,"on"]
            self.assertEqual(edge["belief"]["status"],"unknown")
            self.assertTrue(edge["evidence"][0]["source_association"]["ambiguous"])
            self.assertEqual(self.w.objects[a]["provisional"], x == 1.5)

    def test_tie_does_not_leave_previous_edges_confirmed(self):
        a,c,b = self.frame(0,self.a,det("c","cup",("on","b"),x=2),self.b)
        self.frame(1,dict(self.a,distance_m=1.5),self.b)
        for pid in (a,c):
            self.assertEqual(self.g.edges[pid,b,"on"]["belief"]["status"], "unknown")

    def test_snapshot_and_query_isolation(self):
        a,b = self.frame(0,self.a,self.b)
        saved = self.w.get_map()
        self.assertEqual(saved, json.loads(json.dumps(saved,allow_nan=False)))
        self.assertEqual(saved, self.w.get_map())
        self.a["relations"].clear()
        self.pair()["relationships"][0]["evidence"].clear()
        copy = self.w.get_map()
        copy["scene_graph"]["nodes"].clear()
        copy["scene_graph"]["relationships"][0]["evidence"][0]["source_association"].clear()
        copy["objects"][0]["relations"].clear()
        self.assertEqual(saved,self.w.get_map())
        self.frame(1,self.a,self.b)
        self.assertEqual(saved["scene_graph"]["relationships"][0]["belief"]["status"],"known")
        self.g.remove_edge(a,b,"on")
        self.assertEqual(len(saved["scene_graph"]["relationships"]),1)

    def test_supplied_replay(self):
        expected = defaultdict(list)
        path = Path(__file__).resolve().parents[1] / "observations.jsonl"
        for obs in map(json.loads,path.read_text(encoding="utf8").splitlines()):
            before = deepcopy(obs)
            self.w.update_world_model(obs)
            self.assertEqual(obs,before)
            ids = self.w.current_detection_map
            for d in obs["detections"]:
                for rel in d["relations"]:
                    x,y = d["det_id"],rel["target"]
                    u,v = ids[x],ids[y]
                    if rel["type"] == "next_to":
                        u,v = sorted((u,v))
                    expected[u,v,rel["type"]].append((obs["t"],x,y,ids[x],ids[y]))
            self.assertEqual(set(self.g),set(self.w.objects))
            self.assertEqual(set(self.g.edges(keys=True)),set(expected))
            for key, events in expected.items():
                edge = self.g.edges[key]
                self.assertEqual(edge["observation_count"], len({e[0] for e in events}))
                self.assertEqual(edge["directed_detection_count"], len(events))
                self.assertEqual([(e["source"],e["source_det_id"],e["target_det_id"],
                                   e["observed_source_id"],e["observed_target_id"])
                                  for e in edge["evidence"]],events)
                self.assertEqual((edge["first_seen_step"],edge["last_seen_step"]),
                                 (events[0][0], events[-1][0]))
            if obs["t"] == 9:
                early = self.pair("cup","saucer")["relationships"][0]
            if obs["t"] == 15:
                self.assertEqual(self.pair("cup","saucer")["relationships"][0]["status"],"unknown")
        self.assertEqual((len(self.g),len(expected),sum(map(len,expected.values()))),(14,7,18))
        self.assertFalse(self.w.unresolved_relations)
        self.assertEqual((early["status"],early["observation_count"]),("inferred",2))
        self.assertEqual(early["directed_detection_count"], 4)
        self.assertEqual(Counter(e["belief"]["status"] for _,_,e in self.g.edges(data=True)),
                         {"unknown":2,"inferred":5})
        old = self.pair("cup","saucer")["relationships"][0]
        self.assertEqual([h["source"] for h in old["history"]],[6,7,15])
        self.assertIn("endpoint_possible_relocation",[e["event"] for e in old["context"]])
        new = self.pair("cup","counter")["relationships"][0]
        self.assertEqual(new["status"],"inferred")
        self.assertEqual(new["evidence"][0]["source_association"]["event"],"possible_relocation")
