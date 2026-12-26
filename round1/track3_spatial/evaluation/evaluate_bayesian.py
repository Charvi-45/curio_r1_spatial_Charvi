"""Run paired one-step experiments. Never writes production code or demo outputs."""
import argparse
import csv
import hashlib
import itertools
import json
import sys
import time
from statistics import median

import numpy as np
import networkx as nx
import scipy

from bayesian_frontiers import (HERE, WorldModel, ESTIMATORS, Ledger, entropy, features,
                                order, mutual_information, posterior, probability, rankings)
from bayesian_scenarios import diagnostics, generate, SEEDS, FAMILIES

SOURCE = HERE.parent/"observations.jsonl"
PRIORS = ((.5,.5),(1,1),(2,2),(5,5),(2,1),(1,2))
ETAS = (0,.25,.5,1,2)
LAMBDAS = (0,.25,.5,.75,1,1.5,2)


def save(name,rows):
    with (HERE/("bayesian_"+name+".csv")).open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def replay():
    model,ledger = WorldModel(), Ledger()
    rows, tests = [], []
    for obs in map(json.loads,SOURCE.read_text(encoding="utf8").splitlines()):
        act, out = obs["last_action"] or {}, obs["last_outcome"] or {}
        if act.get("action")=="MOVE_TO_ADJACENT_LOCATION" and (
                out["status"]=="success" or out.get("reason")=="door_locked"):
            origin, direction = model.previous_room,act["direction"]
            unit = origin,direction
            success = out["status"]=="success"
            c = ledger.counts()
            category = ledger.category.get(unit,"reverse" if unit in ledger.peer else "unknown")
            tests.append(dict(step=obs["t"],origin=origin,direction=direction,category=category,
                              new_direction=unit not in ledger.category,
                              new_physical=unit not in ledger.peer and unit not in ledger.category,
                              outcome=int(success), **{m:posterior(c[category if m=="context" else m])
                                                       for m in ESTIMATORS}))
            ledger.observe(origin,direction,success,obs["location_id"] if success else None)
        model.update_world_model(obs)
        before = model.get_map()
        candidates = model.promising_unexplored()["recommendations"]
        choices = sorted(candidates,key=lambda d:(d["origin"],"NESW".index(d["direction"])))
        counts = ledger.counts()
        p = posterior(counts["physical"])
        row = dict(step=obs["t"],room=obs["location_id"],eligible=len(choices),
                   open=counts["physical"][0],blocked=counts["physical"][1],bits=entropy(p),
                   **{k:posterior(v) for k,v in counts.items()})
        if choices:
            x = features(choices,counts)
            result = rankings(x)
            assert choices[result["production"][0]] == candidates[0]
            for name, ranking in result.items():
                d = choices[ranking[0]]
                row[name+"_choice" if name in counts else name] = d["origin"]+" "+d["direction"]
        assert before==model.get_map()
        rows.append(row)
    return rows, tests


def metrics(y,d):
    ok,rooms,labels,resolved = np.moveaxis(y,-1,0)
    facts = ok+rooms+labels+resolved
    rate = facts/(1+d)
    return dict(success=ok,failure=1-ok,new_rooms=rooms,new_labels=labels,
                verified=ok,resolved=resolved,travel=d,facts_per_action=rate,
                regret=rate.max(axis=1,keepdims=True)-rate)


def select(matrix, idx):
    return matrix.mean(axis=1) if idx is None else matrix[np.arange(len(matrix)),idx]


def tune(x,y):
    # Only called with development outcomes. No held-out optimization.
    rates = metrics(y,x["D"])["facts_per_action"]
    rows,locked = [],{}
    for method in ESTIMATORS:
        best = None
        for prior in PRIORS:
            p = probability(x,method,prior)
            h = entropy(p)
            for eta,lam in itertools.product(ETAS,LAMBDAS):
                scores = eta*h + p*x["G"] - lam*x["D"]
                idx = order(scores,x["G"],x["D"])[:,0]
                value = float(select(rates,idx).mean())
                row = dict(estimator=method,a=prior[0],b=prior[1],eta=eta,travel_weight=lam,
                           facts_per_action=value,success=float(select(y[:,:,0],idx).mean()),
                           travel=float(select(x["D"],idx).mean()))
                rows.append(row)
                key = (-value,abs(lam-.5),abs(eta-1),abs(prior[0]-1)+abs(prior[1]-1))
                if best is None or key<best:
                    best,locked[method] = key,row
    return rows,locked


def travel_control(x,y):
    """Secondary diagnostic: same development-only lambda grid, no probability."""
    rate = metrics(y,x["D"])["facts_per_action"]
    rows = []
    for lam in LAMBDAS:
        idx = order(x["G"]-lam*x["D"],x["G"],x["D"])[:,0]
        rows.append(dict(travel_weight=lam,facts_per_action=float(select(rate,idx).mean())))
    save("travel_control",rows)
    return max(rows,key=lambda r:(r["facts_per_action"],-abs(r["travel_weight"]-.5)))


def scored(x,locked):
    ranks = rankings(x)
    chosen = {k:v[:,0] for k,v in ranks.items()}
    for method,params in locked.items():
        if method=="deterministic":
            score = x["G"] - params["travel_weight"]*x["D"]
            chosen["dev_deterministic"] = order(score,x["G"],x["D"])[:,0]
            continue
        p = probability(x,method,(params["a"],params["b"]))
        score = params["eta"]*entropy(p)+p*x["G"]-params["travel_weight"]*x["D"]
        chosen["dev_"+method] = order(score,x["G"],x["D"])[:,0]
    return {"random":None, **chosen}


def calibration(split,family,x,y):
    scores, bins = [],[]
    for m in ESTIMATORS:
        p = probability(x,m)
        scores.append(dict(split=split,family=family,estimator=m,
                           brier=float(((p-y)**2).mean()),
                           nll=float(-(y*np.log(p)+(1-y)*np.log1p(-p)).mean())))
        for i in range(10):
            mask = (p>=i/10)&(p<(i+1)/10)
            if mask.any():
                bins.append(dict(split=split,family=family,estimator=m,lower=i/10,
                                 count=int(mask.sum()),predicted=float(p[mask].mean()),
                                 observed=float(y[mask].mean())))
    return scores,bins


def evaluate(split,x,y,n,locked):
    ranked = scored(x,locked)
    results,cal,bins,paired = [],[],[],[]
    outcome = metrics(y,x["D"])
    rates = {k:select(outcome["facts_per_action"],idx) for k,idx in ranked.items()}
    for model in ranked:
        idx = ranked[model]
        observed = {k:select(v,idx) for k,v in outcome.items()}
        observed["disagree"] = (np.full(len(y),.75) if idx is None else
                                (idx!=ranked["production"]).astype(float))
        for j,family in enumerate([*FAMILIES,"all"]):
            s = slice(j*n,(j+1)*n) if family!="all" else slice(None)
            results.append(dict(split=split,family=family,policy=model,n=len(rates[model][s]),
                                **{k:float(v[s].mean()) for k,v in observed.items()},
                                rate_sd=float(rates[model][s].std(ddof=1))))
    # Each independently generated environment contributes one paired choice.
    # Stratify resampling by family. All policies share the draws.
    comparisons = [(k,"production") for k in ranked if k!="production"] + [
        ("contextual_entropy","contextual_expected"),("parameter_ig","contextual_entropy"),
        ("global_entropy","global_expected"),("dev_context","dev_deterministic"),
        ("dev_context","nearest"),("contextual_entropy","global_entropy")]
    diffs = np.stack([rates[a]-rates[b] for a,b in comparisons])
    rng = np.random.default_rng(SEEDS[split]+1)
    boot = np.zeros((len(comparisons),1000))
    for j in range(len(FAMILIES)):
        counts = rng.multinomial(n,np.full(n,1/n),size=1000)
        boot += diffs[:,j*n:(j+1)*n] @ counts.T.astype(float) / len(y)
    for i,(a,b) in enumerate(comparisons):
        lo,hi = np.quantile(boot[i],[.025,.975])
        paired.append(dict(split=split,policy=a,reference=b,mean=float(diffs[i].mean()),
                           ci_low=float(lo),ci_high=float(hi),win=float((diffs[i]>0).mean()),
                           tie=float((diffs[i]==0).mean()),loss=float((diffs[i]<0).mean()),
                           disagreement=float((ranked[a]!=ranked[b]).mean()) if ranked[a] is not None else .75))
    for j,family in enumerate([*FAMILIES,"all"]):
        s = slice(j*n,(j+1)*n) if family!="all" else slice(None)
        sc,bs = calibration(split,family,{k:v[s] for k,v in x.items()},y[s,:,0])
        cal.extend(sc)
        bins.extend(bs)
    return results,cal,bins,paired


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-family",type=int,default=1000)
    n = parser.parse_args().per_family
    if n<2 or not __debug__ or (sys.version_info[:3],nx.__version__,scipy.__version__) != (
            (3,10,10),"3.4.2","1.15.3"):
        raise RuntimeError("Use intended soil_env, assertions enabled, n >= 2")
    rows, tests = replay()
    save("replay",rows)
    save("prequential",tests)
    diag = []
    for history,case,x in diagnostics():
        ranks = rankings(x)
        q = probability(x,"context")
        diag.append(dict(history=history,case=case,p1=q[0],p2=q[1],
                         **{k:int(v[0])+1 for k,v in ranks.items()}))
    save("diagnostics",diag)
    summary,cal,bins,paired,times = [],[],[],[],[]
    for split in SEEDS:
        x,y = generate(split,n)
        if split=="development":
            grid,locked = tune(x,y)
            locked["deterministic"] = travel_control(x,y)
            save("sensitivity",grid)
        res,c,b,p = evaluate(split,x,y,n,locked)
        summary.extend(res)
        cal.extend(c)
        bins.extend(b)
        paired.extend(p)
        # Time observable features to ranking only. No simulation or evaluation.
        for name in ("production","global_entropy","contextual_entropy","parameter_ig"):
            samples = []
            for _ in range(21):
                t = time.perf_counter_ns()
                g,d = x["G"],x["D"]
                if name == "production":
                    score = g-.5*d
                else:
                    method = "physical" if name=="global_entropy" else "context"
                    prob = probability(x,method)
                    uncertainty = (mutual_information(np.moveaxis(x[method],-1,0))
                                   if name=="parameter_ig" else entropy(prob))
                    score = uncertainty+prob*g-.5*d
                order(score,g,d)
                samples.append((time.perf_counter_ns()-t)/1000/len(y))
            times.append(dict(split=split,policy=name,median_batch_us_per_case=median(samples[1:])))
    for name,records in [("summary",summary),("calibration",cal),("bins",bins),("paired",paired),
                         ("timing",times)]:
        save(name,records)
    report = dict(python=sys.version,executable=sys.executable,networkx=nx.__version__,
                  scipy=scipy.__version__,numpy=np.__version__,seeds=SEEDS,n_per_family=n,
                  source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  locked_on_development=locked,summary=[r for r in summary if r["family"]=="all"],
                  paired=paired,calibration=[r for r in cal if r["family"]=="all"],timing=times)
    (HERE/"bayesian_results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Scenarios per split",n*len(FAMILIES),"diagnostics",len(diag),"grid",len(grid))


if __name__=="__main__":
    main()
