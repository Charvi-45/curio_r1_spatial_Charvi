"""Generate the five experiment figures from saved CSV results."""
import csv
from pathlib import Path
import os
import tempfile

import numpy as np
from bayesian_frontiers import entropy, mutual_information

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / ("bayesian_"+name+".csv")).open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def main():
    out = HERE.parent / "outputs" / "visual"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HERE) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"svg.fonttype":"none","svg.hashsalt":"curio",
                             "axes.spines.top":False,"axes.spines.right":False,
                             "axes.titleweight":"bold","font.size":11,
                             "axes.prop_cycle":plt.cycler(color=["#146480","#d05a2b","#17856b","#80528f"])})
        def save(fig,name):
            fig.tight_layout(pad=1.6)
            fig.savefig(out/(name+".svg"),metadata={"Date":None})
            plt.close(fig)

        replay = read("replay")
        fig,ax = plt.subplots(figsize=(10,5))
        for col,name in [("physical","Latest physical"),("attempts","Every crossing"),
                         ("first","First outcome"),("reverse","Reverse direction")]:
            ax.step(range(len(replay)),[float(r[col]) for r in replay],where="post",label=name,lw=2)
        ax.axvline(17,color="0.4",ls=":")
        ax.text(16.7,.43,"Lock observed",ha="right")
        ax.set(xlim=(0,22),ylim=(.39,1),xlabel="Observation step",ylabel="Predicted probability of open")
        ax.set_title("Doorway predictions across the supplied replay",loc="left")
        ax.legend(ncol=2,loc="lower left",frameon=False,bbox_to_anchor=(0,1.07))
        save(fig,"posterior_evolution")

        fig,ax = plt.subplots(figsize=(9,5))
        p = np.linspace(.001,.999,300)
        ax.plot(p,entropy(p),label="Outcome entropy",lw=2.5)
        for n in (2,10,50):
            ax.plot(p,mutual_information((n*p-1,n*(1-p)-1)),label=f"Parameter information, a+b = {n}")
        ax.set(xlabel="Predictive probability of open",ylabel="Bits",xlim=(0,1))
        ax.set_title("A single observation teaches less about a concentrated Beta prior",loc="left")
        ax.legend(frameon=False,loc="upper right",bbox_to_anchor=(1.5,1))
        save(fig,"entropy_comparison")

        fig,ax = plt.subplots(figsize=(10,6))
        rows = {r["policy"]:r for r in read("summary") if r["family"]=="all" and r["split"]=="heldout"}
        keys = ["random","nearest","information","production","global_entropy","contextual_expected",
                "contextual_entropy","parameter_ig","dev_deterministic","dev_context"]
        labels = ["Uniform random","Nearest","Information only","Production","Global entropy",
                  "Context, no entropy","Context + entropy","Parameter information",
                  "Dev-selected deterministic","Dev-selected context"]
        values = [float(rows[k]["facts_per_action"]) for k in keys]
        bars=ax.barh(labels,values,color=["#16816e" if k.startswith("dev_") else "#d05a2b"
                                        if k=="production" else "#146480" for k in keys])
        ax.invert_yaxis()
        ax.bar_label(bars,fmt="%.3f",padding=5)
        ax.set(xlim=(0,1.65),xlabel="Mean facts per action across 8,000 one-step decisions")
        ax.set_title("Held-out synthetic decisions",loc="left")
        save(fig,"policy_comparison")

        fig,ax = plt.subplots(figsize=(8,6))
        ax.plot([0,1],[0,1],ls=":",color="0.5",label="Perfect calibration")
        for method in ("physical","attempts","context","first"):
            bins = [r for r in read("bins") if r["estimator"]==method and r["split"]=="heldout"
                    and r["family"]=="all"]
            ax.plot([float(b["predicted"]) for b in bins],[float(b["observed"]) for b in bins],
                    "o-",label=method)
        ax.set(xlabel="Mean predicted probability in bin",ylabel="Observed open fraction",xlim=(0,1),ylim=(0,1))
        ax.legend(frameon=False)
        ax.set_title("Calibration across 32,000 held-out candidate outcomes",loc="left")
        save(fig,"calibration")

        fig,axes = plt.subplots(1,2,figsize=(13,5),layout="constrained")
        for method,ax in zip(("physical","context"),axes):
            rows = [r for r in read("sensitivity") if r["estimator"]==method and float(r["a"])==float(r["b"])==1]
            z = np.array([float(r["facts_per_action"]) for r in rows]).reshape(5,7)
            im = ax.imshow(z,cmap="YlGnBu",vmin=.8,vmax=1.45,aspect="auto")
            for (i,j),v in np.ndenumerate(z):
                ax.text(j,i,f"{v:.3f}",ha="center",va="center",fontsize=9,color="white" if v>1.21 else "#103345")
            ax.set_xticks(range(7),[0,.25,.5,.75,1,1.5,2])
            ax.set_yticks(range(5),[0,.25,.5,1,2])
            ax.set(xlabel="Travel weight",ylabel="Entropy weight")
            ax.set_title("Global physical doors" if method=="physical" else "Directional context")
        fig.suptitle("Development facts per action with a uniform Beta prior")
        fig.savefig(out/"sensitivity_heatmap.svg",metadata={"Date":None})
        plt.close(fig)


if __name__ == "__main__":
    main()
