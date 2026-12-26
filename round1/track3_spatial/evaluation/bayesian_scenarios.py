"""Independent one-decision environments. No hidden recruitment layout is used."""
import random

import networkx as nx
import numpy as np

from bayesian_frontiers import Ledger, features, _bfs, _information, ExplorationConfig

FAMILIES = {
    # New-direction and reverse success probabilities used by the generator only.
    "homogeneous": (.68,.68), "open": (.95,.95), "blocked": (.18,.18),
    "reverse_easy": (.25,.90), "reverse_hard": (.90,.18),
    "misleading": (.62,.62), "drift": (.85,.75), "shared_lock": (.55,.92),
}
SEEDS = {"development": 8101, "heldout": 19217}


def clue(topology, novelty, repeats, distance):
    labels = ["lamp","bed","desk"][:novelty] or ["sofa"]
    glimpses = [dict(labels=labels) for _ in range(repeats+1)]
    status = "inferred" if topology==1 else "unknown"
    parts, _ = _information(dict(glimpses=glimpses,destination_status=status),
                            {"sofa"},("color",),ExplorationConfig())
    g = 1+parts["topology"]+parts["novelty"]-parts["repeat_penalty"]
    return dict(information_components=parts,information_value=g,
                inferred_reverse=topology==1,travel_cost=distance)


def scenario(rng, family):
    p, q = FAMILIES[family]
    history = Ledger()
    # Sample prior tests on separate physical openings. A known-open door can
    # be re-crossed many times. A failed attempt does not expose its other end.
    for j in range(rng.choice((4,10,24))):
        a,b = f"A{j}",f"B{j}"
        success = rng.random() < p
        history.observe(a,"N",success,b if success else None)
        if success:
            if rng.random() < .35:
                for _ in range(rng.randint(2,12)):
                    history.observe(a,"N",True,b)
            if rng.random() < .72:
                reverse = rng.random() < q
                history.observe(b,"S",reverse,a if reverse else None)
            if family=="drift" and rng.random() < .65:
                history.observe(a,"N",False)
    # Verified directed approach corridor. North-facing candidate openings
    # lead off this corridor. Prior inbound crossings certify reverse clues.
    graph = nx.DiGraph()
    graph.add_node("S0")
    origins = sorted(rng.sample(range(6),4))
    for i in range(max(origins)):
        a,b = f"S{i}",f"S{i+1}"
        graph.add_edge(a,b)
        history.observe(a,"E",True,b)
    distances,_ = _bfs(graph,"S0")
    kinds = [1,2,1,2]
    rng.shuffle(kinds)
    choices, hidden = [], []
    for i, kind in zip(origins,kinds):
        if kind == 1:
            history.observe(f"R{i}","S",True,f"S{i}")
        probability = q if kind==1 else p
        if family=="drift":
            probability = .25
        if family=="shared_lock" and kind==1:
            probability = .98
        novelty = rng.randrange(4)
        if family=="misleading":
            probability = .94-.27*novelty
        repeats = rng.choice((0,0,0,1,2,3))
        choices.append(clue(kind,novelty,repeats,distances[f"S{i}"]))
        open_now = rng.random() < probability
        # Only unknown destinations can reveal new rooms. Reverse destinations
        # may still reveal previously unseen labels.
        new_room = kind==2 and rng.random()<.64
        useful = 3-novelty if family=="misleading" else novelty
        labels = sum(rng.random()<.62 for _ in range(useful)) + int(rng.random()<.28)
        hidden.append((int(open_now), int(open_now and new_room), labels*int(open_now),
                       int(open_now and kind==2)))
    return features(choices,history.counts()), hidden


def generate(split, n):
    rng = random.Random(SEEDS[split])
    cases = [scenario(rng,f) for f in FAMILIES for _ in range(n)]
    x = {k:np.stack([obs[k] for obs,_ in cases]) for k in cases[0][0]}
    return x, np.array([truth for _,truth in cases],float)


def diagnostics():
    # Three independently specified category histories x eight choice conflicts.
    # Each row gives topology points, novel labels, stale checks, verified hops.
    pairs = {
        "semantic_risk": ((2,2,0,1),(1,1,0,1)),
        "uncertainty": ((2,0,0,0),(1,0,0,0)),
        "detour": ((2,0,0,0),(2,2,0,3)),
        "familiar_topology": ((2,0,0,0),(1,2,0,1)),
        "far_reverse": ((2,0,0,0),(1,3,0,4)),
        "empty": ((1,0,0,0),(2,0,0,1)),
        "repeated": ((2,0,3,0),(1,1,0,0)),
        "tie": ((2,0,0,1),(1,1,0,1)),
    }
    for name, (s,b,r,t) in {"uniform":(4,4,4,4),"reverse_easy":(8,35,8,0),
                             "entropy_test":(8,8,8,0)}.items():
        history = Ledger()
        for i in range(s+b):
            history.observe(f"A{i}","N",i<s,f"B{i}" if i<s else None)
            if i<r+t:
                history.observe(f"B{i}","S",i<r,f"A{i}" if i<r else None)
        for case, pair in pairs.items():
            yield name,case,features([clue(*v) for v in pair],history.counts())
