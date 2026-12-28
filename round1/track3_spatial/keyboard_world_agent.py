"""Manual practice session or offline replay of recorded sensor frames."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import mkdtemp

HERE = Path(__file__).resolve().parent
KIT = HERE.parents[1]
sys.path[:0] = [str(HERE / "starter"), str(KIT)]

from world_model import MatchingConfig, WorldModel
from curio_env import CurioEnv, FakeVision
from example_agents import keyboard_agent
from unittest.mock import patch
from run_agent import MISSION


def show_map(view):
    print("Map (* current)")
    for room in view["rooms"]:
        name = room["room_id"]
        links = []
        for edge in view["connections"]:
            a, b = edge["room_a"], edge["room_b"]
            if name in (a, b):
                links.append(f"{b if a == name else a} ({edge['status']})")
        print("*" if name == view["current_room"] else " ", name, "--", ", ".join(links) or "?")

    for door in view["doorways"]:
        print(" ", door["room_id"], door["direction"], "->", door["destination"] or "?",
              door["destination_status"], "/", door["traversability"], door["traversability_status"])


def display(model, frame, previous):
    model.update_world_model(frame)
    view = model.get_map()
    step = frame["step"]
    print(f"\n=== Step {step} | Room {view['current_room']} ===")
    print("Action / outcome", frame.get("last_action"), frame.get("last_outcome"))
    show_map(view)
    changes = []
    current = {}

    def track(key, value):
        current[key] = value
        if key not in previous:
            changes.append(f"+ {key} {value}")
        elif previous[key] != value:
            changes.append(f"{key} {previous[key]} -> {value}")

    for door in view["doorways"]:
        key = f"{door['room_id']} {door['direction']}"
        state = (f"{door['destination'] or '?'} ({door['destination_status']}), "
                 f"{door['traversability']} ({door['traversability_status']})")
        track(key, state)
        for event in door["history"]:
            if event["source"] == step:
                changes.append(f"{key} {event['reason']} {event.get('prior_belief', '')}")

    print("Objects and current associations")
    for obj in view["objects"]:
        pid = obj["id"]
        temporal = obj["temporal"]
        track(f"{pid} lifecycle", temporal["lifecycle"])
        if temporal["consecutive_misses"]:
            print(pid, "eligible misses", temporal["consecutive_misses"],
                  f"gap uncertainty {temporal['gap_uncertainty']:.3f}")
        warning = temporal["continuity_warning"]
        if warning:
            print(pid, "CONTINUITY UNKNOWN since step", warning["step"],
                  f"({warning['eligible_misses']} eligible misses, score {warning['uncertainty']:.3f})")
        print(pid, obj["label"], temporal["lifecycle"], "last seen", obj["location"], obj["last_seen_step"],
              "location", obj["current_location_status"], "identity", obj["identity_status"])
        if "semantic" in obj:
            belief = obj["semantic"]
            preferred = belief["canonical_label"] or "unresolved"
            track(f"{pid} label belief", (preferred, belief["label_status"]))
            if len(belief["label_counts"]) > 1 or preferred != obj["label"]:
                print("  Preferred label", preferred, belief["label_status"],
                      "| latest", belief["last_observed_label"], "| counts", belief["label_counts"])
            alert = belief["replacement_warning"]
            if alert:
                print("  Possible replacement or label noise at step", alert["step"],
                      alert["prior_label"], "->", alert["observed_label"],
                      "after", alert["eligible_misses"], "eligible misses")
        for field in ("location", "current_location_status", "identity_status", "xy", "state"):
            track(f"{pid} {field}", obj[field])
        sighting = obj["history"][-1]
        if sighting["step"] != step or "association" not in sighting:
            continue
        match = sighting["association"]
        print(" ", sighting["detection"]["det_id"], "->", pid, sighting["event"],
              "cost", match["cost"], "gap", match["global_gap"],
              "AMBIGUOUS" if match["ambiguous"] else "", "alternative", match["alternative"])
        report = sighting["association_diagnostics"]
        joint = report["joint_probabilities"]
        print(f"    Uncalibrated ({report['joint_status']})   local    joint")
        for hypothesis, prob in report["local_probabilities"].items():
            estimate = f"{joint[hypothesis]:7.2%}" if joint is not None else "    n/a"
            print(f"    {hypothesis:30} {prob:7.2%}  {estimate}")
        for candidate in match["candidates"]:
            if "semantic_penalty" in candidate:
                print("   ", candidate["id"], candidate["track_label"], "->",
                      candidate["observed_label"], "label penalty", candidate["semantic_penalty"])
            print("   ", candidate["id"], "cost", candidate["cost"],
                  "excluded", candidate["excluded"] or "-")

    for rel in view["scene_graph"]["relationships"]:
        track(f"{rel['source_id']} {rel['type']} {rel['target_id']}", rel["belief"])
    for key in previous.keys() - current.keys():
        changes.append(f"- {key} previously {previous[key]}")
    print("Belief changes")
    print("\n".join(changes) or "None")
    return current


def name(row):
    return f"{row['origin']} {row['direction']}"


def deferred(snapshot):
    print("Deferred frontiers:", len(snapshot["deferred"]))
    for row in snapshot["deferred"]:
        print(" ", name(row), row["exclusion"])


def rankings(snapshot):
    print("Frontiers | rank  exit      info   travel   risk  utility")
    rows = snapshot["recommendations"]
    for r in rows:
        print(f"            {r['rank']:4}  {name(r):8} {r['information_value']:6.3f}"
              f" {r['travel_cost']:6} {r['risk_penalty']:6.3f} {r['utility']:8.3f}")
    if rows:
        top = rows[0]
        print("Top route:", " -> ".join(top["route"]), "| At", top["origin"],
              "suggested:", top["suggested_action"])
        print(top["reason"])
    print(snapshot["explanation"])
    deferred(snapshot)


def observe_frontiers(model, step, history, log=None):
    snapshot = dict(step=step, **model.promising_unexplored())
    if log is not None:
        print(json.dumps(snapshot), file=log, flush=True)
    rankings(snapshot)
    scores = {name(r): (r["rank"], r["utility"]) for r in snapshot["recommendations"]}
    if history:
        before = history[-1][1]
        print("Changes (rank, utility)")
        changes = [f"{key}: {before.get(key, 'unranked')} -> {scores.get(key, 'unranked')}"
                   for key in sorted(before.keys() | scores.keys()) if before.get(key) != scores.get(key)]
        print("\n".join(changes) or "None")
    history.append((step, scores))
    return snapshot


def read_command(prompt, model, snapshot, history):
    # Only intercept the keyboard agent's command prompt, never its report text.
    if prompt != "> ":
        return input(prompt)
    while True:
        raw = input(prompt)
        parts = raw.lower().split()
        if parts == ["map"]:
            show_map(model.get_map())
        elif parts == ["fh"]:
            print("Step | exit: (rank, utility)")
            for step, scores in history:
                print(step, scores)
        elif parts == ["fd"]:
            deferred(snapshot)
        elif parts == ["f"]:
            rankings(snapshot)
        elif parts[:1] == ["f"]:
            try:
                rank = int(parts[1]) if len(parts) == 2 else 0
            except ValueError:
                rank = 0
            if 1 <= rank <= len(snapshot["recommendations"]):
                print(json.dumps(snapshot["recommendations"][rank - 1], indent=2))
                print("Weights", snapshot["weights"])
            else:
                print("Use f followed by a displayed rank, e.g. f 1")
        else:
            return raw


def play(env, vision, agent, stream, log, matching=None):
    model = WorldModel()
    if matching is not None:
        model.matching = matching
    history = []
    previous = {}
    obs = env.reset()
    try:
        agent.reset(MISSION)
        while True:
            detections = vision.detect(obs["image"])
            frame = dict(obs, detections=detections)
            print(json.dumps(frame), file=stream, flush=True)
            previous = display(model, frame, previous)
            snapshot = observe_frontiers(model, obs["step"], history, log)
            if obs["done"]:
                break
            print("Diagnostics: f rankings | f 1 details | fd deferred | fh history | map")
            def reader(prompt):
                return read_command(prompt, model, snapshot, history)

            with patch.object(keyboard_agent, "input", reader, create=True):
                action = agent.act(obs, detections)
            print(json.dumps({"requested_at": obs["step"], "command": action}),
                  file=stream, flush=True)
            obs = env.step(action)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise", choices=("clean", "noisy"), default="clean")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replay", type=Path, help="Saved session directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--semantic-penalty", type=float,
                      help="Enable experimental local label compatibility (0 < penalty < 1)")
    mode.add_argument("--exact-labels", action="store_true",
                      help="Force baseline matching even for a semantic replay")
    args = parser.parse_args()
    try:
        matching = MatchingConfig(semantic_penalty=args.semantic_penalty)
    except ValueError as exc:
        parser.error(str(exc))
    if args.replay:
        model = WorldModel()
        model.matching = matching
        history = []
        previous = {}
        with (args.replay / "session.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                record = json.loads(line)
                if "step" in record:
                    previous = display(model, record, previous)
                    observe_frontiers(model, record["step"], history)
                else:
                    if ("semantic_penalty" in record and args.semantic_penalty is None
                            and not args.exact_labels):
                        model.matching = MatchingConfig(semantic_penalty=record["semantic_penalty"])
                    print(record)
        return

    root = HERE / "manual_runs"
    root.mkdir(exist_ok=True)
    folder = Path(mkdtemp(dir=root, prefix=f"{args.noise}_{args.seed}_"))
    print("Session directory", folder)
    env = CurioEnv(str(KIT / "layouts/practice.json"), run_dir=folder, seed=args.seed)
    vision = FakeVision(env, noise=args.noise, seed=args.seed)
    with (folder / "session.jsonl").open("x", encoding="utf8") as stream, \
            (folder / "frontiers.jsonl").open("x", encoding="utf8") as log:
        print(json.dumps(vars(args)), file=stream, flush=True)
        try:
            play(env, vision, keyboard_agent.Agent(), stream, log, matching)
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended. Recorded frames are saved.")


if __name__ == "__main__":
    main()
