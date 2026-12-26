"""Topological exploration. Only verified travel to the origin contributes distance."""
from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
from math import isfinite

if __package__:
    from .spatial_reasoning import doorway
else:
    from spatial_reasoning import doorway


@dataclass(frozen=True)
class ExplorationConfig:
    alpha: float = 1.0
    beta: float = 0.5
    gamma: float = 0.0
    novelty_cap: int = 3
    repeat_cost: float = 0.25
    repeat_cap: float = 0.75

    def __post_init__(self):
        if any(not isfinite(v) or v < 0 for v in asdict(self).values()) or self.repeat_cap >= 1:
            raise ValueError("Use finite nonnegative parameters and a repeat cap below one")


def _bfs(graph, current):
    if current not in graph:
        return {}, {}
    distances, parents = {current: 0}, {current: None}
    queue = deque([current])
    while queue:
        room = queue.popleft()
        for neighbour in graph.successors(room):
            if neighbour not in parents:
                parents[neighbour] = room
                distances[neighbour] = distances[room] + 1
                queue.append(neighbour)
    return distances, parents


def _route(parents, origin):
    path = []
    while origin is not None:
        path.append(origin)
        origin = parents[origin]
    return path[::-1]


def _defer(d, distances):
    if d["existence_status"] == "contradicted":
        return "contradicted_opening"
    if d["traversability"] == "blocked" and d["traversability_status"] == "known":
        return "blocked"
    if d["ever_traversed"]:
        return "needs_revalidation"
    if d["first_seen"] is None:
        return "no_local_exit_observation"
    if d["origin"] not in distances:
        return "unreachable_origin"
    return None


def _tokens(item, reliable):
    if isinstance(item, str):
        return {item} if item else set()
    if not isinstance(item, dict) or not isinstance(item.get("label"), str):
        return set()
    label = item["label"]
    attrs = item.get("attributes") or {}
    return {label} | {f"{label}.{key}={attrs[key]}" for key in reliable
                      if attrs.get(key) is not None}


def _information(d, familiar, reliable, cfg):
    seen, repeats = set(), 0
    for index, observation in enumerate(d["glimpses"]):
        tokens = set()
        for item in observation["labels"]:
            tokens.update(_tokens(item, reliable))
        if index and tokens <= seen:
            repeats += 1
        seen.update(tokens)
    novel = sorted(seen - familiar)
    topology = {"unknown": 2, "inferred": 1, "known": 0}.get(d["destination_status"], 0)
    parts = dict(baseline=1, topology=topology, novelty=min(cfg.novelty_cap, len(novel)),
                 repeat_penalty=min(cfg.repeat_cap, repeats * cfg.repeat_cost))
    return parts, novel


def _score(d, familiar, reliable, cfg, distances):
    parts, novel = _information(d, familiar, reliable, cfg)
    info = parts["baseline"] + parts["topology"] + parts["novelty"] - parts["repeat_penalty"]
    origin, direction = d["origin"], d["direction"]
    distance = distances[origin]
    # Blocked and disputed openings are excluded before scoring. No calibrated risk data.
    risk = 0.0
    utility = cfg.alpha * info - cfg.beta * distance - cfg.gamma * risk
    if d["destination_status"] == "unknown":
        reason = "The destination is unknown."
    elif d["inferred_reverse"]:
        reason = (f"A prior crossing suggests a return to {d['destination']}. "
                  "This direction has never been verified.")
    else:
        reason = f"Check directional access to {d['destination']}."
    if novel:
        reason += " Unfamiliar glimpse evidence includes " + ", ".join(novel) + "."
    if distance:
        unit = "crossing" if distance == 1 else "crossings"
        reason += f" Reach {origin} in {distance} verified {unit}."
    elif len(distances) == 1:
        reason += " This room has no verified outgoing route. Checking the doorway could establish one."
    else:
        reason += " The doorway is in the current room."
    if parts["repeat_penalty"]:
        reason += " Repeated checks supplied no additional clues."
    action = (dict(action="EXPLORE") if d["investigation"] == "untested" else
              dict(action="MOVE_TO_ADJACENT_LOCATION", direction=direction))
    return dict(d, unfamiliar_tokens=novel, travel_cost=distance, information_components=parts,
                information_value=info, risk_penalty=risk, utility=utility,
                suggested_action=action, reason=reason)


def rank(w):
    cfg = w.exploration
    current = w.previous_room
    distances, parents = _bfs(w._navigation_graph(), current)
    familiar = set()
    for obj in w.objects.values():
        familiar.update(_tokens(dict(label=obj["label"], attributes=obj["state"]["attributes"]),
                                w.matching.reliable))
    ranked, deferred = [], []
    for key, record in sorted(w.doorways.items()):
        if (record["ever_traversed"] and record["traversability"] == "open"
                and record["traversability_status"] == "known"):
            continue
        d = doorway(*key, record)
        reason = _defer(d, distances)
        if reason:
            deferred.append(dict(d, exclusion=reason))
        else:
            ranked.append(_score(d, familiar, w.matching.reliable, cfg, distances))
    ranked.sort(key=lambda d: (-d["utility"], -d["information_value"], d["travel_cost"],
                               d["origin"], "NESW".index(d["direction"])))
    for position, item in enumerate(ranked, 1):
        item.update(rank=position, route=_route(parents, item["origin"]))
    if ranked:
        explanation = "Follow the verified route before considering the suggested action at its origin."
    elif current is None:
        explanation = "No current room has been observed."
    elif deferred:
        reasons = sorted({d["exclusion"].replace("_", " ") for d in deferred})
        explanation = "No immediate recommendation. Deferred reasons include " + ", ".join(reasons) + "."
    else:
        explanation = "No unresolved observed doorways remain in the current evidence."
    return deepcopy(dict(current_room=current, recommendations=ranked, deferred=deferred,
                         weights=dict(alpha=cfg.alpha, beta=cfg.beta, gamma=cfg.gamma),
                         explanation=explanation))
