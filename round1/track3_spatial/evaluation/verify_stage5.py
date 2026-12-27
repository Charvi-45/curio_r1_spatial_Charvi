"""Check saved demo contents and the frozen Stage 3 identity predictions."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import evaluate as ev

HERE = Path(__file__).resolve().parent


def verify():
    demos = {}
    for path in (HERE.parent / "outputs").glob("demo_*.json"):
        record = json.loads(path.read_text(encoding="utf8"))
        assert record["status"] == "ok", (path, record["note"])
        json.dumps(record, allow_nan=False)
        demos[record["demo"]] = record["output"]

    assert demos["1_map_first_10"]["current_room"] == "R5"
    assert len(demos["1b_unverified_after_10"]) == 7
    relation, = demos["2_relation"]["pairs"][0]["relationships"]
    assert relation["type"] == "next_to" and relation["observation_count"] == 2
    assert relation["observed_frame_count"] == 2
    assert relation["directed_detection_count"] == len(relation["evidence"]) == 4
    connection = demos["3_connection"]
    assert connection["physical_connection"]["source"] == [6]
    assert connection["a_to_b"]["traversability"] == "open"
    assert connection["b_to_a"]["traversability"] == "unknown"
    before, after = demos["4_new_room"]
    assert {r["room_id"] for r in after["rooms"]} - {r["room_id"] for r in before["rooms"]} == {"R3"}
    final = demos["5_contradiction"]
    assert any(h.get("prior_belief") == "contradicted" and h["source"] == 17
               for d in final["doorways"] for h in d["history"])
    assert len(final["scene_graph"]["relationships"]) == 7
    queries = demos["6_queries"]
    assert queries["reachable_from_R0"] == ["R1","R2","R3","R4","R5"]
    assert queries["route_R0_to_R4"] == ["R0","R1","R2","R4"]
    cup, = queries["red_cup_last_seen"]["matches"]
    assert (cup["last_observed_room"],cup["last_seen_step"],cup["identity_status"]) == ("R3",19,"inferred")
    choice, = demos["7_promising_unexplored"]["recommendations"]
    assert (choice["origin"],choice["direction"],choice["destination_status"]) == ("R4","S","inferred")
    assert choice["route"] == ["R4"] and choice["traversability"] == "unknown"
    print("Eight demo payloads verified")

    baseline = json.loads((HERE / "results.json").read_text())["datasets"]
    for name, cases in (("dev", ev.DEV), ("heldout", ev.TEST)):
        stats, predictions = ev.run(ev.prepare(cases), ev.BASE)
        assert predictions == baseline[name]["baseline_cases"]
        print(name, "predictions unchanged", stats["correct"], "/", stats["detections"])
    ET.parse(HERE / "frontier_comparison.svg")
    trials = json.loads((HERE / "frontier_trials.json").read_text())
    assert len(trials) == 56
    print("Frontier plot and trial count verified")


if __name__ == "__main__":
    verify()
