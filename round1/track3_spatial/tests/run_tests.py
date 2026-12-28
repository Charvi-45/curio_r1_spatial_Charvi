"""Run both suites and the existing demo verifier. Archive reports only on request."""
import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true", help="Refresh results/tests/*.txt")
    args = parser.parse_args()
    checks = {suite: ["-m", "unittest", "discover", "-s", suite, "-v"]
              for suite in ("starter", "evaluation")}
    checks["verification"] = ["evaluation/verify_stage5.py"]
    failed = []
    for name, command in checks.items():
        run = subprocess.run([sys.executable, "-B", "-E", "-X", "utf8", *command],
                             cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             encoding="utf8", errors="replace")
        output = run.stdout.replace(str(ROOT), "<track3_spatial>")
        output = output.replace(str(Path.home()), "[REDACTED]")
        output = "\n".join(line.rstrip() for line in output.splitlines()) + "\n"
        if name != "verification" and not re.search(r"Ran [1-9]\d* tests?", output):
            output += "\nERROR: test discovery did not report a positive test count.\n"
            failed.append(name)
        elif run.returncode:
            failed.append(name)
        print(name, output, sep="\n")
        if args.archive:
            target = ROOT / "results" / "tests" / (name + ".txt")
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_text(output, encoding="utf8")
    if failed:
        raise SystemExit("Failed checks: " + ", ".join(failed))


if __name__ == "__main__":
    main()
