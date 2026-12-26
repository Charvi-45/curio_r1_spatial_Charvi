"""Experimental only. Counts are rebuilt from a prefix, never from future evidence."""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import digamma, xlogy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "starter"))
from world_model import WorldModel
from frontier_exploration import _bfs, _information, ExplorationConfig

OPPOSITE = dict(N="S", S="N", W="E", E="W")
ESTIMATORS = ("physical", "first", "directional", "attempts", "context")


def entropy(p):
    return -(xlogy(p,p) + xlogy(1-p,1-p)) / math.log(2)


def posterior(counts, prior=(1.,1.)):
    if len(prior) != 2 or any(not math.isfinite(x) or x <= 0 for x in prior):
        raise ValueError("Beta shapes must be finite and positive")
    a, b = counts[0]+prior[0], counts[1]+prior[1]
    return a/(a+b)


def mutual_information(counts, prior=(1.,1.)):
    p = posterior(counts, prior)
    a,b = counts[0]+prior[0], counts[1]+prior[1]
    expected = (digamma(a+b+1)-p*digamma(a+1)-(1-p)*digamma(b+1))/math.log(2)
    return entropy(p)-expected


def tally(values):
    values = list(values)
    return (sum(values), len(values)-sum(values))


class Ledger:
    """Pair opposite endpoints only after crossing. Latest refers to the last direct test."""
    def __init__(self):
        self.peer = {}
        self.attempts = []
        self.category = {}

    def observe(self, origin, heading, success, destination=None):
        key = origin, heading
        self.category.setdefault(key, "reverse" if key in self.peer else "unknown")
        if success:
            if destination is None:
                raise ValueError("Successful crossing needs an observed arrival")
            other = destination, OPPOSITE[heading]
            if self.peer.get(key,other) != other or self.peer.get(other,key) != key:
                raise ValueError("Physical endpoints changed. Resolve before pooling.")
            self.peer[key], self.peer[other] = other, key
        self.attempts.append((key, int(success)))

    def counts(self):
        first, last, directional = {}, {}, {}
        for key, outcome in self.attempts:
            physical = min(key, self.peer.get(key,key))
            first.setdefault(physical,outcome)
            last[physical] = directional[key] = outcome
        result = dict(first=tally(first.values()), physical=tally(last.values()),
                      directional=tally(directional.values()),
                      attempts=tally(y for _,y in self.attempts))
        for category in ("unknown", "reverse"):
            result[category] = tally(y for k,y in directional.items() if self.category[k]==category)
        return result


def features(choices, counts):
    """Every array is observable at selection time. Columns follow origin/heading order."""
    result = {key: np.array([c["information_components"][key] for c in choices],float)
              for key in ("baseline","topology","novelty","repeat_penalty")}
    result["G"] = np.array([c["information_value"] for c in choices],float)
    result["D"] = np.array([c["travel_cost"] for c in choices],float)
    for method in ESTIMATORS:
        result[method] = np.array([counts[("reverse" if c["inferred_reverse"] else "unknown")
                                         if method=="context" else method] for c in choices],float)
    return result


def probability(x, method, prior=(1.,1.)):
    return posterior(np.moveaxis(x[method],-1,0),prior)


def policies(x):
    g, d = x["G"], x["D"]
    p, q = probability(x,"physical"), probability(x,"context")
    mi = mutual_information(np.moveaxis(x["context"],-1,0))
    cost = .5*d
    full = entropy(q)+q*g-cost
    scores = dict(nearest=-d, information=g, production=g-cost,
                  global_expected=p*g-cost, global_entropy=entropy(p)+p*g-cost,
                  adaptive=g-cost/p, contextual_expected=q*g-cost,
                  contextual_entropy=full, parameter_ig=mi+q*g-cost,
                  no_probability=entropy(q)+g-cost, no_travel=full+cost,
                  no_novelty=full-q*x["novelty"], no_topology=full-q*x["topology"],
                  no_baseline=full-q, no_repeat_penalty=full+q*x["repeat_penalty"])
    for method in ("first","attempts","directional"):
        r = probability(x,method)
        scores[method] = entropy(r)+r*g-cost
    return scores


def order(scores, g, d):
    """Utility, then G, then fewer hops, then canonical input order."""
    return np.lexsort((d,-g,-np.round(scores,11)),axis=-1)


def rankings(x):
    ranked = {k:order(v,x["G"],x["D"]) for k,v in policies(x).items()}
    for comparator in ("global_expected","adaptive"):
        np.testing.assert_array_equal(ranked["global_entropy"],ranked[comparator])
    return ranked
