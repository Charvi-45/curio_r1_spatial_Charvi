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
    semantic_penalty: float | None = None
    semantic_groups: tuple = (("cup", "mug", "glass"), ("chair", "stool"),
                              ("cabinet", "cupboard"), ("plate", "saucer"))

    def __post_init__(self):
        values = (self.radius_m, self.new_cost, self.cross_cost, self.ambiguity_gap)
        if not all(math.isfinite(v) for v in values) or min(values) < 0 or not self.radius_m:
            raise ValueError("Expected finite nonnegative costs and a positive radius")
        penalty = self.semantic_penalty
        if penalty is not None and (type(penalty) not in (float, int)
                                    or not 0 < penalty < self.new_cost):
            raise ValueError("Semantic penalty must be positive and below new_cost")
        for group in self.semantic_groups:
            if (not isinstance(group, tuple) or len(group) < 2
                    or any(not isinstance(label, str) or not label.strip() for label in group)):
                raise ValueError("Expected tuples of compatible labels")


def _association_diagnostics(detection, decision, config):
    """Local hypotheses only. These weights never enter the assignment matrix.

    Use detector confidence as a provisional prior for a real detection. If
    tracks qualify, split that prior equally between new and existing, then
    uniformly among eligible tracks. Compare a 2D Gaussian (sigma = radius/2,
    conditioned on the gate) with uniform position in the same disk. New,
    clutter and cross-room hypotheses have neutral spatial evidence.
    """
    confidence = detection.get("confidence")
    valid = (type(confidence) in (int, float) and 0 <= confidence <= 1)
    real = float(confidence) if valid else 0.5
    candidates = [item for item in decision["candidates"] if not item["excluded"]]
    existing = real / 2 if candidates else 0.0
    weights = {"new": real - existing, "false_positive": 1.0 - real}
    ratios = {}
    for item in candidates:
        ratio = 1.0
        if not item["remote"]:
            scaled = item["distance_m"] / config.radius_m
            ratio = 2 * math.exp(-2 * scaled**2) / (-math.expm1(-2))
        ratios[item["id"]] = ratio
        weights[item["id"]] = existing * ratio / len(candidates)
    total = math.fsum(weights.values())
    return {
        "method": "local_gate_v1", "calibrated": False,
        "real_prior": real, "used_default_prior": not valid,
        "radius_m": config.radius_m, "spatial_likelihood_ratios": ratios,
        "local_probabilities": {key: value / total for key, value in weights.items()},
    }


def _exclusive_marginals(rows, shared, budget):
    """Sum products of local weights over assignments using each shared ID at most once.

    A bitmask records occupied IDs. Private alternatives (including new and
    false positive) consume no bits. Rescaling each layer cancels in the ratios.
    """
    bits = {pid: 1 << i for i, pid in enumerate(sorted(shared))}
    layers = [{0: 1.0}]
    for row in rows:
        budget -= len(layers[-1]) * len(row)
        if budget < 0:
            return None
        following = {}
        for used, mass in layers[-1].items():
            for pid, weight in row.items():
                bit = bits.get(pid, 0)
                if not used & bit and weight:
                    dest = used | bit
                    following[dest] = following.get(dest, 0.0) + mass * weight
        scale = math.fsum(following.values())
        layers.append({mask: mass / scale for mask, mass in following.items()})

    suffix = dict.fromkeys(layers.pop(), 1.0)
    result = []
    for row, prefix in zip(reversed(rows), reversed(layers)):
        marginal = dict.fromkeys(row, 0.0)
        backward = {}
        for used, mass in prefix.items():
            total = 0.0
            for pid, weight in row.items():
                bit = bits.get(pid, 0)
                if not used & bit and weight:
                    term = weight * suffix[used | bit]
                    total += term
                    marginal[pid] += mass * term
            backward[used] = total
        scale = max(backward.values())
        suffix = {mask: value / scale for mask, value in backward.items()}
        norm = math.fsum(marginal.values())
        result.append({pid: value / norm for pid, value in marginal.items()})
    return result[::-1]


def _joint_diagnostics(reports, budget=100_000):
    """Condition P1 on one-to-one identity use, independently per conflict group."""
    owners = {}
    graph = nx.Graph()
    for i, report in enumerate(reports):
        report.update(joint_probabilities=report["local_probabilities"].copy(),
                      joint_status="independent")
        for pid in report["spatial_likelihood_ratios"]:
            group = owners.setdefault(pid, [])
            if group:
                graph.add_edge(group[0], i)
            group.append(i)
    for component in nx.connected_components(graph):
        indices = sorted(component)
        shared = {pid for i in indices for pid in reports[i]["spatial_likelihood_ratios"]
                  if len(owners[pid]) > 1}
        joint = _exclusive_marginals([reports[i]["local_probabilities"] for i in indices],
                                     shared, budget)
        for j, i in enumerate(indices):
            reports[i].update(joint_probabilities=None if joint is None else joint[j],
                              joint_status="budget_exceeded" if joint is None else "exact")


def _attributes(detection):
    """Omitted and null attributes carry no evidence."""
    return {k: v for k, v in (detection.get("attributes") or {}).items() if v is not None}


def _candidate(detection, xy, room, obj, config):
    """Return compatible local or remote evidence before frame-wide exclusions."""
    mismatch = detection["label"] != obj["label"]
    if mismatch:
        if config.semantic_penalty is None or room != obj["location"]:
            return None
        if not any(detection["label"] in group and obj["label"] in group
                   for group in config.semantic_groups):
            return None
    attrs = _attributes(detection)
    previous = obj["state"]["attributes"]
    shared = sorted(attrs.keys() & previous.keys() & set(config.reliable))
    if any(attrs[k] != previous[k] for k in shared):
        return None
    if mismatch and not any(str(attrs[k]).strip() for k in shared):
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
        if mismatch:
            cost += config.semantic_penalty
            # An unusable semantic alternative must not block a remote match
            # or suppress absence evidence for a nearby object.
            if cost >= config.new_cost:
                return None
            return dict(id=obj["id"], distance_m=distance, cost=cost, remote=False,
                        shared=shared, semantic_penalty=config.semantic_penalty,
                        track_label=obj["label"], observed_label=detection["label"])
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


# Diagnostic defaults only. This score is not a replacement probability.
TEMPORAL_RATE = 0.25
CONTINUITY_THRESHOLD = 0.5
CONFIRM_SIGHTINGS = 2
DORMANT_MISSES = 5


def _record_label(obj, event):
    """Summarize detector votes without feeding the result back into matching."""
    label = event["detection"]["label"]
    belief = obj.setdefault("semantic", dict(
        label_counts={}, supporting_counts={}, last_observed_label=None,
        canonical_label=None, label_status="unknown", replacement_warning=None))
    raw = belief["label_counts"]
    raw[label] = raw.get(label, 0) + 1
    belief["last_observed_label"] = label
    votes = belief["supporting_counts"]
    if not event["association"]["ambiguous"] and label not in (None, "", "unknown"):
        # Called before the current sighting resets the visibility counters.
        # Preserve the prior belief and alert once per newly supported label.
        misses = obj["temporal"]["consecutive_misses"]
        previous = belief["canonical_label"]
        if misses and previous is not None and votes[previous] >= CONFIRM_SIGHTINGS and label not in votes:
            warning = dict(step=event["step"], prior_label=previous, observed_label=label,
                           eligible_misses=misses, reason="novel_label_after_visible_absence")
            belief["replacement_warning"] = warning
            event["replacement_warning"] = warning.copy()
        votes[label] = votes.get(label, 0) + 1

    most = max(votes.values(), default=0)
    leaders = [key for key, count in votes.items() if count == most]
    preferred = leaders[0] if len(leaders) == 1 else None
    status = "unknown" if not votes else "uncertain" if len(votes) > 1 else "inferred"
    if (preferred, status) != (belief["canonical_label"], belief["label_status"]):
        event["semantic_change"] = dict(old=belief["canonical_label"], new=preferred,
                                        old_status=belief["label_status"], new_status=status)
        belief.update(canonical_label=preferred, label_status=status)


def _update_lifecycle(stats, event):
    """Track evidence of existence independently of physical identity continuity."""
    old = stats["lifecycle"]
    new = old
    if "association" in event:
        if event["association"]["ambiguous"]:
            return
        stats["unambiguous_sightings"] += 1
        new = ("confirmed" if stats["unambiguous_sightings"] >= CONFIRM_SIGHTINGS
               else "tentative")
        reason = "unambiguous_sighting"
    elif event["visibility_reason"] == "support_visible":
        if stats["consecutive_misses"] >= DORMANT_MISSES:
            new = "dormant"
        elif old == "confirmed":
            new = "missing"
        reason = "eligible_absence"
    else:
        return
    if old != new:
        event["lifecycle_change"] = dict(old=old, new=new, reason=reason)
        stats["lifecycle"] = new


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
        if detections is not None:
            self._update_temporal(step)
        self.previous_room = room
        self.pose_history.append(dict(step=step, room=room, pose=deepcopy(observation.get("pose")),
                                      action=deepcopy(action), outcome=deepcopy(outcome)))
        self._processed_frames[step] = digest

    def _update_temporal(self, step):
        """Summarize evidence after association. Only eligible observations advance streaks."""
        visible = set(self.current_detection_map.values())
        for pid in visible:
            obj = self.objects[pid]
            stats = obj["temporal"]
            event = obj["history"][-1]
            event["preceding_eligible_misses"] = stats["consecutive_misses"]
            score = stats["gap_uncertainty"]
            if stats["consecutive_misses"]:
                event["preceding_gap_uncertainty"] = score
                if score >= CONTINUITY_THRESHOLD:
                    # Later sightings cannot resolve whether an identical item replaced it.
                    warning = dict(step=step, eligible_misses=stats["consecutive_misses"],
                                   uncertainty=score, threshold=CONTINUITY_THRESHOLD,
                                   reason="return_after_visible_absence")
                    stats["continuity_warning"] = warning
                    event["continuity_warning"] = warning.copy()
            stats["gap_uncertainty"] = 0.0
            stats["consecutive_misses"] = 0
            stats["consecutive_sightings"] += 1
            _update_lifecycle(stats, event)
            # Require a unique, resolved support in the latest sighting.
            supports = [dst for _, dst, kind, edge in
                        self.scene_graph.out_edges(pid, keys=True, data=True)
                        if kind == "on" and edge["last_seen_step"] == step
                        and edge["belief"]["status"] in ("known", "inferred")]
            stats["support_id"] = supports[0] if len(supports) == 1 else None

        for obj in self.objects.values():
            event = obj["history"][-1]
            if event["step"] != step or event["event"] != "not_observed":
                continue
            stats = obj["temporal"]
            support = stats["support_id"]
            reason = self._miss_evidence(obj, support, visible)
            event.update(visibility_reason=reason, support_id=support)
            if reason == "support_visible":
                stats["eligible_misses"] += 1
                stats["consecutive_misses"] += 1
                stats["gap_uncertainty"] = -math.expm1(-TEMPORAL_RATE * stats["consecutive_misses"])
                event["gap_uncertainty"] = stats["gap_uncertainty"]
                stats["consecutive_sightings"] = 0
            else:
                stats["weak_misses"] += 1
            _update_lifecycle(stats, event)

    def _miss_evidence(self, obj, support, visible):
        if support not in visible:
            return "support_unverified"
        base = self.objects[support]
        if (base["state"]["partially_visible"] or base["identity_status"] == "unknown"
                or base["history"][-1]["event"] == "possible_relocation"):
            return "support_uncertain"
        # An apparent replacement (including label noise) is not an empty shelf.
        for other, _, kind, edge in self.scene_graph.in_edges(support, keys=True, data=True):
            if (kind == "on" and other in visible and edge["last_seen_step"] == base["last_seen_step"]
                    and math.dist(self.objects[other]["xy"], obj["xy"]) < self.matching.radius_m):
                return "nearby_item_on_support"
        return "support_visible"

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
            reports = [_association_diagnostics(d, choice, self.matching)
                       for d, choice in zip(detections, decisions)]
            _joint_diagnostics(reports)
            for det, xy, decision, report in zip(detections, positions, decisions, reports):
                possible.update(c["id"] for c in decision["candidates"] if not c["remote"])
                obj_id = self._record_sighting(det, xy, decision, room, step, report)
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

    def _record_sighting(self, det, xy, decision, room, step, report):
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
                "temporal": dict(lifecycle="tentative", unambiguous_sightings=0,
                                 consecutive_sightings=0, eligible_misses=0,
                                 consecutive_misses=0, weak_misses=0, support_id=None,
                                 gap_uncertainty=0.0, continuity_warning=None),
            }
            event = "created"
        obj = self.objects[obj_id]
        evidence = {"step": step, "room": room, "xy": xy.copy(),
                    "detection": deepcopy(det), "association": decision}
        evidence["association_diagnostics"] = report
        if self.matching.semantic_penalty is not None:
            _record_label(obj, evidence)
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
