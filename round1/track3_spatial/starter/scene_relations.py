"""Object relations. Graph nodes refer to the object registry by ID only."""
from collections import Counter, defaultdict
from copy import deepcopy

SYMMETRIC = {"on": False, "next_to": True}


def relation_key(source, target, kind):
    if SYMMETRIC[kind] and target < source:
        source, target = target, source
    return source, target, kind


def _endpoint(obj):
    event = obj["history"][-1]
    decision = event["association"]
    return {
        "event": event["event"], "identity_status": event["identity_status"],
        "provisional": obj["provisional"], "detector_confidence": obj["detector_confidence"],
        **{k: decision[k] for k in ("ambiguous", "cost", "alternative", "global_gap")},
    }


def extract(detections, mapping, objects, step, room, unresolved):
    """Resolve only unique IDs from this frame, retaining both reporting directions."""
    counts = Counter(d["det_id"] for d in detections)
    groups = defaultdict(list)
    for det in detections:
        src = det["det_id"]
        annotations = det.get("relations")
        if annotations is None:
            continue
        if not isinstance(annotations, list):
            unresolved.append(dict(source=step, room=room, source_det_id=src,
                                   raw=deepcopy(annotations), reason="invalid_collection"))
            continue
        for raw in annotations:
            item = raw if isinstance(raw, dict) else {}
            dst, kind = item.get("target"), item.get("type")
            evidence = dict(source=step, room=room, source_det_id=src,
                            target_det_id=deepcopy(dst), type=deepcopy(kind))
            if not isinstance(kind, str) or kind not in SYMMETRIC:
                reason = "unsupported_or_missing_type"
            elif not isinstance(dst, str) or dst not in mapping:
                reason = "target_not_in_current_frame"
            elif counts[src] != 1 or counts[dst] != 1:
                reason = "duplicate_detection_id"
            elif mapping.get(src) not in objects or mapping[dst] not in objects:
                reason = "unresolved_identity"
            elif mapping[src] == mapping[dst]:
                reason = "self_reference"
            else:
                a, b = mapping[src], mapping[dst]
                evidence.update(observed_source_id=a, observed_target_id=b,
                                observation_status="known",
                                source_association=_endpoint(objects[a]),
                                target_association=_endpoint(objects[b]))
                groups[relation_key(a, b, kind)].append(evidence)
                continue
            unresolved.append(dict(evidence, raw=deepcopy(raw), reason=reason))
    return groups


def revise(record, step, status, reason):
    """Only transitions enter history. Evidence is retained separately."""
    old = record["belief"].get("status")
    if old != status:
        record["history"].append(dict(source=step, old_status=old,
                                      new_status=status, reason=reason))
        record["belief"] = dict(status=status, last_revision_step=step, reason=reason)


def _support(evidence):
    endpoints = (evidence["source_association"], evidence["target_association"])
    if any(e["ambiguous"] or e["provisional"] for e in endpoints):
        return "unknown", "ambiguous_identity"
    if all(e["event"] == "created" for e in endpoints):
        return "known", "direct_observation_new_objects"
    if any(e["identity_status"] == "unknown" for e in endpoints):
        return "unknown", "unresolved_identity"
    return "inferred", "observed_with_inferred_identity"


def _observe(graph, key, annotations, step, conflict):
    a, b, kind = key
    if not graph.has_edge(a, b, key=kind):
        graph.add_edge(a, b, key=kind, source_id=a, target_id=b, type=kind,
                       symmetric=SYMMETRIC[kind], first_seen_step=step,
                       observed_frame_count=0, belief={}, evidence=[], context=[], history=[])
    record = graph.edges[key]
    record["evidence"].extend(annotations)
    # WorldModel admits each frame once and extract groups reciprocal reports
    # under one key. Keep every directed report for provenance.
    record["directed_detection_count"] = len(record["evidence"])
    record["observed_frame_count"] += 1
    record["observation_count"] = record["observed_frame_count"]
    record["last_seen_step"] = step
    # All annotations in the group resolve to the same two frame associations.
    status, reason = _support(annotations[0])
    if conflict:
        status, reason = "unknown", "opposing_on_reports"
        record["context"].append(dict(source=step, event=reason))
    revise(record, step, status, reason)


def update(graph, detections, mapping, objects, step, room, unresolved):
    """Record positives first. Only relevant omissions can weaken older beliefs."""
    if detections is None:
        return
    groups = extract(detections, mapping, objects, step, room, unresolved)
    for key, annotations in groups.items():
        a, b, kind = key
        conflict = kind == "on" and (b, a, kind) in groups
        _observe(graph, key, annotations, step, conflict)

    changed = {}
    visible = set(mapping.values())
    for pid, obj in objects.items():
        event = obj["history"][-1]
        if event["step"] != step:
            continue
        if event["event"] == "not_observed":
            changed[pid] = "endpoint_not_observed"
        elif event["event"] == "possible_relocation":
            changed[pid] = "endpoint_possible_relocation"
        elif event["association"]["ambiguous"] or obj["provisional"]:
            changed[pid] = "ambiguous_identity"
        # An exact tie can produce a new provisional track. Stage 3 deliberately
        # skips absence events for the plausible but unassigned local tracks.
        if event.get("association", {}).get("ambiguous"):
            for candidate in event["association"]["candidates"]:
                if not candidate["remote"] and candidate["id"] not in visible:
                    changed[candidate["id"]] = "ambiguous_identity"

    incident = set()
    for pid in visible.union(changed):
        incident.update(graph.in_edges(pid, keys=True))
        incident.update(graph.out_edges(pid, keys=True))

    for key in incident.difference(groups):
        a, b, _ = key
        causes = {p: changed[p] for p in (a, b) if p in changed}
        if not causes and not (a in visible and b in visible):
            continue
        reason = next(iter(causes.values()), "relation_omitted")
        record = graph.edges[key]
        record["context"].append(dict(source=step, room=room, event=reason, endpoints=causes))
        # The detector supplies no explicit negatives. Absence never refutes an edge.
        if record["belief"]["status"] != "contradicted":
            revise(record, step, "unknown", reason)


def _resolve(objects, value):
    ids = [value] if value in objects else sorted(
        pid for pid, obj in objects.items() if obj["label"] == value)
    return [{k: objects[pid][k] for k in ("id", "label", "location", "identity_status")}
            for pid in ids]


def _between(graph, a, b):
    relationships = []
    for u, v, orientation in ((a, b, "a_to_b"), (b, a, "b_to_a")):
        for kind, record in sorted(graph.get_edge_data(u, v, default={}).items()):
            relationships.append(dict(record, status=record["belief"]["status"],
                                      orientation="symmetric" if SYMMETRIC[kind] else orientation))
    pair = dict(object_a_id=a, object_b_id=b, has_record=bool(relationships),
                relationships=relationships)
    if not relationships:
        pair["relationship_status"] = "unknown"
    return pair


def query(graph, objects, obj_a, obj_b):
    """Resolve exact IDs before labels. Report both directions with original endpoints."""
    left, right = _resolve(objects, obj_a), _resolve(objects, obj_b)
    missing = [k for k, candidates in (("obj_a", left), ("obj_b", right)) if not candidates]
    ambiguous = len(left) > 1 or len(right) > 1
    resolution = "not_found" if missing else "ambiguous" if ambiguous else "unique"
    pairs = []
    for x in left:
        for y in right:
            a, b = x["id"], y["id"]
            if a == b and not (obj_a == obj_b == a):
                continue
            # Both orientations are already included within each pair.
            if obj_a == obj_b and b < a:
                continue
            pairs.append(_between(graph, a, b))
    return deepcopy(dict(query=dict(obj_a=obj_a, obj_b=obj_b), resolution=resolution,
                         ambiguous=ambiguous, missing=missing, candidates_a=left,
                         candidates_b=right, pairs=pairs))
