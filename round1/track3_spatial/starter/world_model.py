"""Track 3 starter. Coordinate maths and replay are done. The world model is yours.

Keep update_world_model / get_spatial_context / get_map for Round 2.
Store each object with separate identity, location, state and relations, e.g.
    {"id": "cup_A", "label": "cup", "location": "R4", "xy": [4.1, 8.8],
     "state": {"partially_visible": False, "attributes": {"color": "red"}},
     "relations": [("next_to", "saucer_B")], "last_seen_step": 7,
     "status": "known", "history": [...]}
"""
import hashlib
import json
import math
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from . import frontier_exploration, scene_relations, spatial_reasoning
else:
    import frontier_exploration
    import scene_relations
    import spatial_reasoning

HEADING_DEG = {"N": 90.0, "E": 0.0, "S": -90.0, "W": 180.0}


def to_world_xy(pose, bearing_deg, distance_m):
    """Detection (relative to the agent) -> world x, y in metres. North = +y, bearing positive = left."""
    a = math.radians(HEADING_DEG[pose["heading"]] + bearing_deg)
    return pose["x"] + distance_m * math.cos(a), pose["y"] + distance_m * math.sin(a)


@dataclass(frozen=True)
class MatchingConfig:
    """Experimental scales, not probabilities. Replace model.matching to tune."""
    radius_m: float = 0.75
    new_cost: float = 1.0
    cross_cost: float = 0.90
    ambiguity_gap: float = 0.05
    reliable: tuple = ("color",)

    def __post_init__(self):
        values = (self.radius_m, self.new_cost, self.cross_cost, self.ambiguity_gap)
        if not all(math.isfinite(v) for v in values) or min(values) < 0 or not self.radius_m:
            raise ValueError("Expected finite nonnegative costs and a positive radius")


def _attributes(detection):
    """Omitted and null attributes carry no evidence."""
    return {k: v for k, v in (detection.get("attributes") or {}).items() if v is not None}


def _candidate(detection, xy, room, obj, config):
    """Return compatible local or remote evidence before frame-wide exclusions."""
    if detection["label"] != obj["label"]:
        return None
    attrs = _attributes(detection)
    previous = obj["state"]["attributes"]
    shared = sorted(attrs.keys() & previous.keys() & set(config.reliable))
    if any(attrs[k] != previous[k] for k in shared):
        return None
    distance = math.dist(xy, obj["xy"])
    remote = room != obj["location"]
    if remote:
        if not shared:
            return None
        cost = config.cross_cost
    else:
        if distance >= config.radius_m:
            return None
        cost = distance / config.radius_m
    return {"id": obj["id"], "distance_m": distance, "cost": cost,
            "remote": remote, "shared": shared}


def _cost_matrix(detections, positions, room, objects, config):
    """Rows are detections. Only row i can use new-object column n+i."""
    m, n = len(detections), len(objects)
    matrix = np.full((m, n + m), np.inf)
    np.fill_diagonal(matrix[:, n:], config.new_cost)
    rows = []
    for det, xy in zip(detections, positions):
        rows.append({j: evidence for j, obj in enumerate(objects)
                     if (evidence := _candidate(det, xy, room, obj, config))})

    competitors = Counter(j for row in rows for j in row)
    for i, row in enumerate(rows):
        local = any(not item["remote"] for item in row.values())
        for j, item in row.items():
            obj = objects[j]
            reasons = []
            if item["remote"]:
                if local:
                    reasons.append("local_candidate")
                if len(row) > 1 and not local:
                    reasons.append("multiple_remote_candidates")
                if competitors[j] > 1:
                    reasons.append("competing_detections")
                if obj["location_sightings"] < 2:
                    reasons.append("insufficient_sightings")
                if obj["missed_revisit"] is None:
                    reasons.append("no_missed_revisit")
                if obj["provisional"]:
                    reasons.append("unresolved_identity")
            if item["cost"] >= config.new_cost:
                reasons.append("new_object_preferred")
            item["excluded"] = reasons
            if not reasons:
                matrix[i, j] = item["cost"]
    return matrix, rows


def _assign(matrix, rows, config):
    """Measure global alternatives by forbidding one selected edge at a time."""
    m, width = matrix.shape
    n = width - m
    indices, columns = linear_sum_assignment(matrix)
    total = matrix[indices, columns].sum()
    decisions = []
    for i, chosen in enumerate(columns):
        gap = alternative = None
        if np.isfinite(matrix[i, :n]).any():
            # Even if the selected edge is a dummy, another row can fall back
            # to its own dummy, so a feasible alternative always exists here.
            other = matrix.copy()
            other[i, chosen] = np.inf
            _, alt = linear_sum_assignment(other)
            gap = max(0.0, float(other[indices, alt].sum() - total))
            alternative = rows[i][alt[i]]["id"] if alt[i] < n else "new"
        tie = gap is not None and gap <= 1e-10
        ambiguous = tie or (gap is not None and gap <= config.ambiguity_gap + 1e-10)
        unresolved_remote = any(
            reason in ("multiple_remote_candidates", "competing_detections")
            for item in rows[i].values() for reason in item["excluded"])
        # A candidate at the new-object boundary is gated out before solving.
        # Keep that uncertainty even when the solver has only a dummy column.
        boundary = any(item["excluded"] == ["new_object_preferred"]
                       and item["cost"] - config.new_cost <= config.ambiguity_gap + 1e-10
                       for item in rows[i].values())
        ambiguous = ambiguous or (int(chosen) >= n and (unresolved_remote or boundary))
        selected = rows[i].get(chosen)
        accepted = None if tie else selected
        decisions.append({
            "object_id": accepted["id"] if accepted else None,
            "solver_choice": selected["id"] if selected else "new",
            "cost": accepted["cost"] if accepted else config.new_cost,
            "alternative": alternative, "global_gap": gap, "ambiguous": ambiguous,
            "candidates": list(rows[i].values()),
        })
    return decisions


class WorldModel:
    def __init__(self):
        self.matching = MatchingConfig()
        self.exploration = frontier_exploration.ExplorationConfig()
        self.objects = {}
        self.scene_graph = nx.MultiDiGraph()
        self.unresolved_relations = []
        self.current_detection_map = {}
        self.detection_history = {}
        self.next_object_id = 1
        self.graph = nx.Graph()  # Physical connections, independent of door state.
        self.doorways = {}  # (origin, direction) -> directional evidence
        self.previous_room = None
        self.pose_history = []
        self._processed_frames = {}  # Ordered step -> normalized payload digest
        self.snapshots = {}  # step -> copy of get_map(), handy for before/after demos

    # ---------------------------------------------------------- Round 2 API
    def update_world_model(self, observation):
        """Accept increasing integer steps. Exact retries are harmless, even later."""
        step = observation.get("t", observation.get("step"))
        alias = observation.get("step", step)
        if type(step) is not int or type(alias) is not int or alias != step:
            raise ValueError("Expected an integer t or step with matching aliases")
        payload = {k: v for k, v in observation.items() if k not in ("t", "step")}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(encoded.encode("utf8")).digest()
        if step in self._processed_frames:
            if self._processed_frames[step] != digest:
                raise ValueError(f"Conflicting observation for step {step}")
            return
        if self._processed_frames and step < next(reversed(self._processed_frames)):
            raise ValueError(f"Out-of-order observation at step {step}")

        # Resolve required sensor fields before recording movement or exits.
        detections = observation.get("detections")
        positions = []
        for det in detections or ():
            if not isinstance(det, dict) or not {"label", "det_id"} <= det.keys():
                raise ValueError(f"Invalid detection at step {step}")
            try:
                positions.append(list(to_world_xy(observation["pose"], det["bearing_deg"],
                                                  det["distance_m"])))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid detection geometry at step {step}") from exc
        room = observation["location_id"]
        origin = self.previous_room
        action = observation.get("last_action") or {}
        outcome = observation.get("last_outcome") or {}
        direction = action.get("direction")
        opposite = {"N": "S", "S": "N", "E": "W", "W": "E"}

        def doorway(start, heading):
            key = (start, heading)
            if key not in self.doorways:
                self.doorways[key] = {
                    "destination": None, "destination_status": "unknown",
                    "traversability": "unknown", "traversability_status": "unknown",
                    "ever_traversed": False, "first_seen": None, "last_seen": None,
                    "last_success": None, "last_failure": None,
                    "evidence": [], "history": [],
                }
            return self.doorways[key]

        def revise(door, field, value, status, reason):
            old, old_status = door[field], door[field + "_status"]
            if (old, old_status) == (value, status):
                return
            change = {"source": step, "field": field, "reason": reason,
                      "old": old, "old_status": old_status,
                      "new": value, "new_status": status}
            if old_status in ("known", "inferred") and old != value and status == "known":
                change["prior_belief"] = "contradicted"
            door["history"].append(change)
            door[field], door[field + "_status"] = value, status

        if room not in self.graph:
            self.graph.add_node(room, first_seen=step, visit_count=0, failed_attempts=[])
        node = self.graph.nodes[room]
        node["last_seen"] = step
        if origin != room:
            node["visit_count"] += 1

        if (origin is not None and action.get("action") == "MOVE_TO_ADJACENT_LOCATION"
                and direction in opposite):
            if outcome.get("status") == "success" and origin != room:
                if not self.graph.has_edge(origin, room):
                    self.graph.add_edge(origin, room, first_verified=step, source=[],
                                        status="known", traversal_count=0)
                edge = self.graph[origin][room]
                edge["source"].append(step)
                edge["last_verified"] = step
                edge["traversal_count"] += 1

                door = doorway(origin, direction)
                door["evidence"].append({"source": step, "event": "crossed", "to": room})
                door["ever_traversed"] = True
                door["last_success"] = step
                revise(door, "destination", room, "known", "crossed")
                revise(door, "traversability", "open", "known", "crossed")

                # Crossing establishes only the forward direction.
                reverse = doorway(room, opposite[direction])
                reverse["evidence"].append({"source": step, "event": "reverse_crossing",
                                            "from": origin})
                if reverse["destination_status"] == "unknown":
                    revise(reverse, "destination", origin, "inferred", "reverse_crossing")

            elif outcome.get("status") == "failed":
                reason = outcome.get("reason")
                failure = {"source": step, "event": "failed", "direction": direction,
                           "reason": reason}
                if reason == "door_locked":
                    door = doorway(origin, direction)
                    revise(door, "traversability", "blocked", "known", reason)
                    # A shared lock is possible, but reverse blockage is unverified.
                    reverse = self.doorways.get((door["destination"], opposite[direction]))
                    if (reverse and reverse["destination"] == origin
                            and reverse["traversability"] == "open"):
                        revise(reverse, "traversability", "unknown", "unknown",
                               "possible_shared_lock")
                else:
                    self.graph.nodes[origin]["failed_attempts"].append(failure)
                    door = self.doorways.get((origin, direction))
                    if door and reason == "no_doorway":
                        failure["prior_existence"] = "contradicted"
                        revise(door, "traversability", "unknown", "unknown", reason)
                if door is not None:
                    door["last_failure"] = step
                    door["evidence"].append(failure)

        glimpses = outcome.get("glimpses") or {}
        for entry in observation.get("exits", []):
            if isinstance(entry, dict):
                if not entry.get("doorway", True):
                    continue
                entry = entry.get("direction")
            if entry not in opposite:
                continue
            door = doorway(room, entry)
            if door["first_seen"] is None:
                door["first_seen"] = step
            door["last_seen"] = step
            door["evidence"].append({"source": step, "event": "exit_observed"})
            if action.get("action") == "EXPLORE" and entry in glimpses:
                door["evidence"].append({"source": step, "event": "explore",
                                         "glimpses": list(glimpses[entry])})
        self._update_objects(detections, positions, step, room)
        self.scene_graph.add_nodes_from(self.objects)
        scene_relations.update(self.scene_graph, observation.get("detections"),
                               self.current_detection_map, self.objects, step, room,
                               self.unresolved_relations)
        self.previous_room = room
        self.pose_history.append(dict(step=step, room=room, pose=deepcopy(observation.get("pose")),
                                      action=deepcopy(action), outcome=deepcopy(outcome)))
        self._processed_frames[step] = digest

    def _update_objects(self, detections, positions, step, room):
        """Solve against the pre-frame registry before changing any identities."""
        self.current_detection_map = {}
        if detections is None:
            return
        objects = list(self.objects.values())
        possible = set()
        if detections:
            matrix, rows = _cost_matrix(detections, positions, room, objects, self.matching)
            decisions = _assign(matrix, rows, self.matching)
            for det, xy, decision in zip(detections, positions, decisions):
                possible.update(c["id"] for c in decision["candidates"] if not c["remote"])
                obj_id = self._record_sighting(det, xy, decision, room, step)
                self.current_detection_map[det["det_id"]] = obj_id
        self.detection_history[step] = self.current_detection_map.copy()

        # A plausible but unresolved local detection is not absence evidence.
        for obj in objects:
            if obj["location"] != room or obj["id"] in possible or obj["last_seen_step"] == step:
                continue
            revisit = self.previous_room != room
            if revisit:
                obj["missed_revisit"] = step
            obj["current_location_status"] = "unknown"
            obj["history"].append({"step": step, "room": room, "event": "not_observed",
                                   "revisit": revisit})

    def _record_sighting(self, det, xy, decision, room, step):
        """Keep raw detector evidence separate from inferred identity links."""
        obj_id = decision["object_id"]
        event = "matched"
        if obj_id is None:
            obj_id = f"obj_{self.next_object_id:04d}"
            self.next_object_id += 1
            self.objects[obj_id] = {
                "id": obj_id, "label": det["label"], "first_seen_step": step,
                "location": None, "location_sightings": 0, "observation_count": 0,
                "state": {"attributes": {}}, "history": [], "relations": [],
                "provisional": decision["ambiguous"],
            }
            event = "created"
        obj = self.objects[obj_id]
        evidence = {"step": step, "room": room, "xy": xy.copy(),
                    "detection": deepcopy(det), "association": decision}
        if obj["location"] != room:
            if obj["location"] is not None:
                event = "possible_relocation"
                evidence.update(previous_room=obj["location"], previous_xy=obj["xy"],
                                previous_step=obj["last_seen_step"],
                                missed_revisit=obj["missed_revisit"], status="inferred")
            obj["location_sightings"] = 0
        obj["location_sightings"] += 1
        obj["observation_count"] += 1
        obj["state"]["attributes"].update(deepcopy(_attributes(det)))
        obj["state"]["partially_visible"] = det.get("partially_visible", False)
        identity = ("unknown" if decision["ambiguous"] or obj["provisional"]
                    or event == "created" else "inferred")
        obj.update(location=room, xy=xy, last_seen_step=step, missed_revisit=None,
                   current_location_status="known", identity_status=identity,
                   detector_confidence=det.get("confidence"))
        evidence.update(event=event, identity_status=identity)
        obj["history"].append(evidence)
        return obj_id

    def get_spatial_context(self, location):
        """-> neighbours (with status), objects here, relations, unknown exits"""
        return spatial_reasoning.context(self, location)

    def get_map(self):
        """Export a detached, deterministic map with JSON-compatible keys."""
        edges = sorted(tuple(sorted(pair)) for pair in self.graph.edges)
        # Derive lightweight references only for export. The graph owns all revisions.
        nodes = sorted(self.scene_graph)
        references = {pid: [] for pid in nodes}
        relationships = []
        for a, b, kind in sorted(self.scene_graph.edges(keys=True)):
            record = self.scene_graph.edges[a, b, kind]
            relationships.append(record)
            for pid in (a, b):
                references[pid].append(dict(source_id=a, target_id=b, type=kind,
                                            status=record["belief"]["status"]))
        return deepcopy({
            "current_room": self.previous_room,
            "pose_history": self.pose_history,
            "objects": [dict(self.objects[pid], relations=references[pid]) for pid in nodes],
            "scene_graph": dict(directed=True, multigraph=True, nodes=nodes,
                                relationships=relationships),
            "unresolved_relations": self.unresolved_relations,
            "current_detection_map": self.current_detection_map,
            "rooms": [{"room_id": room, **self.graph.nodes[room]}
                      for room in sorted(self.graph)],
            "connections": [{"room_a": a, "room_b": b, **self.graph[a][b]}
                            for a, b in edges],
            "doorways": [{"room_id": room, "direction": direction, **record}
                         for (room, direction), record in sorted(self.doorways.items())],
        })

    # ---------------------------------------------------------- reasoning queries
    def relation_between(self, obj_a, obj_b):
        """Return detached candidates and oriented relationship histories for IDs or labels."""
        return scene_relations.query(self.scene_graph, self.objects, obj_a, obj_b)

    def connection_between(self, room_a, room_b):
        return spatial_reasoning.connection(self, room_a, room_b)

    def _navigation_graph(self):
        """Build a directed snapshot of verified, currently open crossings."""
        navigation = nx.DiGraph()
        navigation.add_nodes_from(self.graph)
        for (origin, _), door in self.doorways.items():
            destination = door["destination"]
            if (origin in navigation and destination in navigation
                    and door["destination_status"] == "known"
                    and door["traversability"] == "open"
                    and door["traversability_status"] == "known"):
                navigation.add_edge(origin, destination)
        return navigation

    def reachable_rooms(self, start):
        """Return sorted reachable rooms excluding start, or [] for unknown start."""
        graph = self._navigation_graph()
        if start not in graph:
            return []

        visited = {start}
        queue = deque([start])
        while queue:
            room = queue.popleft()
            for neighbour in graph.successors(room):
                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append(neighbour)
        return sorted(visited - {start})

    def shortest_known_route(self, room_a, room_b):
        """Return a minimum-crossing route including both endpoints, or None."""
        graph = self._navigation_graph()
        if room_a not in graph or room_b not in graph:
            return None

        # Each first discovery records both visitation and a shortest predecessor.
        parent = {room_a: None}
        queue = deque([room_a])
        while queue and room_b not in parent:
            room = queue.popleft()
            for neighbour in graph.successors(room):
                if neighbour not in parent:
                    parent[neighbour] = room
                    queue.append(neighbour)
                    if neighbour == room_b:
                        break

        if room_b not in parent:
            return None
        route = []
        room = room_b
        while room is not None:
            route.append(room)
            room = parent[room]
        return route[::-1]

    def unverified_connections(self):
        """Doorways seen but never walked through."""
        return spatial_reasoning.unverified(self)

    def last_seen(self, label, **attributes):
        """-> where an object was last observed, when, and with what confidence"""
        return spatial_reasoning.last_seen(self, label, attributes)

    def promising_unexplored(self):
        """Unexplored places worth a visit, each with a reason (curiosity hook)."""
        return frontier_exploration.rank(self)
