"""Expose the original labelled fixtures without copying their observations."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation"))
import evaluate as ev


def datasets():
    frames = [(json.loads(line), None) for line in ev.SOURCE.read_text(encoding="utf8").splitlines()]
    yield "supplied", {"log": frames}, False
    yield "development", ev.prepare(ev.DEV), True
    yield "heldout", ev.prepare(ev.TEST), True
