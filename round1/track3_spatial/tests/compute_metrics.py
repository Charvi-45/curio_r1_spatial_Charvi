"""Print metrics, ablations or failed scenario traces without overwriting reports."""
import argparse
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from scenarios import datasets, ev


def report(mode):
    result = {}
    for name, data, labelled in datasets():
        if mode == "ablation":
            rows = ev.ablate(data, labelled)
            for row in rows:
                if row["method"] == "greedy":
                    row["ambiguous"] = None
            result[name] = rows
        elif mode == "failures":
            if labelled:
                _, cases = ev.run(data, ev.BASE)
                result[name] = {key: dict(case, inputs=[obs for obs, _ in data[key]])
                                for key, case in cases.items() if not case["passed"]}
        else:
            stats, cases = ev.run(data, ev.BASE, labelled)
            if labelled:
                stats["scenarios"] = len(cases)
                stats["passed"] = sum(case["passed"] for case in cases.values())
            else:
                import build_results
                with TemporaryDirectory() as tmp, patch.object(build_results, "OUT", Path(tmp)):
                    scores, correct, total, relations = build_results.replay()
                stats.update(replay=scores, routes_correct=correct, routes_total=total,
                             relation_status=relations)
            result[name] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=["metrics", "ablation", "failures"], default="metrics")
    print(json.dumps(report(parser.parse_args().mode), indent=2, allow_nan=False))
