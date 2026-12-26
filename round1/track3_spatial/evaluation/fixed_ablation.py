"""Replay frozen ablations without grid search or parameter selection."""
import json
import sys
from xml.etree import ElementTree as ET

import evaluate as ev


def trace(frames):
    model = ev.wm.WorldModel()
    events = []
    for obs, _ in frames:
        model.update_world_model(obs)
        for det, pid in model.current_detection_map.items():
            obj = model.objects[pid]
            events.append(dict(track=pid, label=obj["label"], det_id=det,
                               **obj["history"][-1]))
    misses = [e for obj in model.objects.values() for e in obj["history"]
              if e["event"] == "not_observed"]
    report = dict(parameters=vars(model.matching), observations=len(frames),
                  tracks=len(model.objects), detections=len(events), misses=misses,
                  relocations=[e for e in events if e["event"] == "possible_relocation"],
                  ambiguous=[e for e in events if e["association"]["ambiguous"]],
                  events=events)
    (ev.HERE / "supplied_trace.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print("Misses", misses, "ambiguous", len(report["ambiguous"]))
    for e in report["relocations"]:
        print(e["track"], e["previous_step"], e["step"], e["association"])


def plot(rows):
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="980", height="470")
    ET.SubElement(svg, "rect", width="980", height="470", fill="white")
    def label(x, y, value, size=15):
        ET.SubElement(svg, "text", x=str(x), y=str(y), fill="#14334a",
                      style=f"font: {size}px sans-serif").text = str(value)
    label(28, 35, "Stage 3   /   Fixed-parameter ablations", 23)
    for k, dataset in enumerate(("dev", "heldout")):
        y = 75 + 193*k
        label(28, y, ("Development", "Held-out")[k], 18)
        for x, title in zip((223,590,685,770,865), ("Correct links", "Merges", "Splits", "Switches", "Time (ms)")):
            label(x, y, title)
        for i, r in enumerate(a for a in rows if a["dataset"] == dataset):
            h = y + 29*(i+1)
            label(28, h, r["method"].replace("_", " "))
            ET.SubElement(svg, "rect", x="223", y=str(h-13), width=str(300*r["accuracy"]),
                          height="14", fill="#007568" if not i else "#567da4")
            label(526, h, f'{r["accuracy"]:.1%}')
            for x, key in zip((612,701,795), ("merges","splits","switches")):
                label(x, h, r[key])
            label(872, h, f'{r["median_ms"]:.3f}')
    label(28, 451, "Accuracy includes first sightings. Time is the median total update time over five replays.", 13)
    ET.ElementTree(svg).write(ev.HERE / "ablation.svg", encoding="utf-8")


if __name__ == "__main__":
    if (sys.version_info[:3], ev.networkx.__version__, ev.scipy.__version__) != (
            (3,10,10), "3.4.2", "1.15.3"):
        raise RuntimeError("Verify soil_env before benchmarking")
    print(sys.executable, ev.BASE)
    supplied = [(json.loads(line), None) for line in ev.SOURCE.read_text().splitlines()]
    rows = []
    for name, data in [("dev", ev.prepare(ev.DEV)), ("heldout", ev.prepare(ev.TEST)),
                       ("supplied", {"log": supplied})]:
        for row in ev.ablate(data, name != "supplied"):
            if row["method"] == "greedy":
                row["ambiguous"] = None
            rows.append(dict(dataset=name, **row))
    ev.write_csv("fixed_ablation", rows)
    plot(rows)
    trace(supplied)
