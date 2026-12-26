"""Read-only views over observed rooms, directional evidence and object histories."""
from copy import deepcopy


def doorway(origin, direction, door):
    """Summarize a registry entry. Copy at the public query boundary."""
    glimpses = []
    existence = "unknown"
    for e in door["evidence"]:
        event = e["event"]
        if event == "explore":
            glimpses.append(dict(source=e["source"], labels=e["glimpses"]))
        elif event == "reverse_crossing" and existence == "unknown":
            existence = "inferred"
        elif event == "failed" and e.get("reason") == "no_doorway":
            existence = "contradicted"
        elif event in ("exit_observed", "crossed") or e.get("reason") == "door_locked":
            existence = "known"
    attempted = door["ever_traversed"] or door["last_failure"] is not None
    investigation = "attempted" if attempted else "glimpsed" if glimpses else "untested"
    return dict(door, origin=origin, direction=direction, existence_status=existence,
                inferred_reverse=door["destination_status"] == "inferred",
                investigation=investigation, glimpses=glimpses)


def unverified(w):
    return deepcopy([doorway(*key, d) for key, d in sorted(w.doorways.items())
                     if not d["ever_traversed"] and
                     (d["first_seen"] is not None or d["last_failure"] is not None)])


def _direction(w, origin, target):
    doors = []
    for direction in "ENSW":
        d = w.doorways.get((origin, direction))
        if d and target is not None and d["destination"] == target:
            doors.append(doorway(origin, direction, d))
    states = [d["traversability"] if d["traversability_status"] == "known"
              and d["destination_status"] == "known" else "unknown" for d in doors]
    state = "unknown"
    if "open" in states:
        state = "open"
    elif states and set(states) == {"blocked"}:
        state = "blocked"
    return dict(doorways=doors, traversability=state,
                traversability_status="unknown" if state == "unknown" else "known")


def connection(w, a, b):
    forward, reverse = _direction(w, a, b), _direction(w, b, a)
    physical = w.graph.get_edge_data(a, b)
    if physical is None:
        inferred = any(d["destination_status"] == "inferred"
                       and d["existence_status"] != "contradicted"
                       for d in forward["doorways"] + reverse["doorways"])
        physical = dict(status="inferred" if inferred else "unknown", source=[])
    return deepcopy(dict(room_a=a, room_b=b, physical_connection=physical,
                         a_to_b=forward, b_to_a=reverse))


def _sighting(obj):
    sources, moves, uncertain = {}, [], []
    for e in obj["history"]:
        if "detection" not in e:
            continue
        latest = e
        for name, value in (e["detection"].get("attributes") or {}).items():
            if value is not None:
                sources[name] = e["step"]
        if e["event"] == "possible_relocation":
            moves.append({k: e[k] for k in ("step", "room", "previous_room",
                                            "previous_step", "missed_revisit", "status")})
        if e["association"]["ambiguous"]:
            uncertain.append(e["step"])
    result = dict(id=obj["id"], label=obj["label"], attributes=obj["state"]["attributes"],
                  attribute_sources=sources, last_seen_step=latest["step"],
                  last_observed_room=latest["room"], xy=latest.get("xy"),
                  detector_confidence=latest["detection"].get("confidence"),
                  identity_status=obj["identity_status"], provisional=obj["provisional"],
                  current_location_status=obj["current_location_status"],
                  association=dict(latest["association"], event=latest["event"]),
                  ambiguous_steps=uncertain, relocations=moves, source=latest["step"],
                  detection_id=latest["detection"]["det_id"])
    if moves:
        result.update(previous_location=moves[-1]["previous_room"],
                      previous_seen_step=moves[-1]["previous_step"])
    return result


def last_seen(w, label, attributes):
    matches, unresolved = [], []
    for obj in w.objects.values():
        if obj["label"] != label:
            continue
        known = obj["state"]["attributes"]
        if any(k in known and known[k] != v for k, v in attributes.items()):
            continue
        record = _sighting(obj)
        missing = sorted(attributes.keys() - known.keys())
        if missing:
            unresolved.append(dict(record, missing_attributes=missing))
        else:
            matches.append(record)
    for group in (matches, unresolved):
        group.sort(key=lambda r: (-r["last_seen_step"], r["id"]))
    resolution = ("ambiguous" if len(matches) > 1 else "unique" if matches
                  else "unknown" if unresolved else "not_found")
    return deepcopy(dict(query=dict(label=label, attributes=attributes), matches=matches,
                         unresolved_candidates=unresolved, resolution=resolution,
                         ambiguous=len(matches) > 1))


def context(w, location):
    visited = location in w.graph
    doors, incoming = [], []
    for key, d in sorted(w.doorways.items()):
        if key[0] == location:
            doors.append(doorway(*key, d))
        if d["destination"] == location and location is not None:
            incoming.append(doorway(*key, d))
    status = "known" if visited else "inferred" if incoming else "unknown"
    neighbours = [dict(w.graph[location][other], room_id=other)
                  for other in sorted(w.graph[location])] if visited else []
    current, historical, uncertainties = [], [], []
    if not visited:
        uncertainties.append(dict(reason="location_not_visited", status=status))
    if visited:
        for failure in w.graph.nodes[location].get("failed_attempts", []):
            if failure.get("reason") == "no_doorway":
                uncertainties.append(dict(reason="past_no_doorway", evidence=failure))
    for d in doors:
        if (d["destination_status"] != "known" or d["traversability_status"] != "known"
                or d["existence_status"] == "contradicted"):
            uncertainties.append(dict(direction=d["direction"], reason="unresolved_doorway"))
    for pid, obj in sorted(w.objects.items()):
        if obj["location"] == location:
            current.append(_sighting(obj))
            if obj["current_location_status"] != "known" or obj["identity_status"] != "known":
                uncertainties.append(dict(object_id=pid, reason="location_or_identity_uncertain"))
        else:
            past = [e for e in obj["history"] if e["room"] == location and "detection" in e]
            if past:
                historical.append(dict(id=pid, label=obj["label"], last_in_room=past[-1],
                                       latest_sighting=_sighting(obj)))
    relationships = []
    for key in sorted(w.scene_graph.edges(keys=True)):
        record = w.scene_graph.edges[key]
        steps = sorted({e["source"] for e in record["evidence"] if e["room"] == location})
        if steps:
            relationships.append(dict(record, observed_here=steps))
            if record["belief"]["status"] != "known":
                uncertainties.append(dict(relationship=list(key), status=record["belief"]["status"]))
    return deepcopy(dict(location=location, location_status=status, visited=visited,
                         room=w.graph.nodes[location] if visited else None,
                         neighbours=neighbours, doorways=doors, incoming=incoming,
                         objects=current, historical_objects=historical,
                         relationships=relationships, uncertainties=uncertainties,
                         unverified_connections=[d for d in unverified(w) if d["origin"] == location]))
