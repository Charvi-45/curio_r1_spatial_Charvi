# Curio Round 1 - Track 3 Spatial World Modelling

**Chosen track: Spatial World Modelling (Track 3).**

The model builds a room graph and tracks objects from partial observations. It keeps evidence when a door locks or an object disappears. The required replay uses 23 supplied frames and reads no simulator layout.

[Write-up](writeup.md) | [First map](round1/track3_spatial/outputs/visual/map_first_10.png) | [Final map](round1/track3_spatial/outputs/visual/map_final.png) | [Failures](round1/track3_spatial/tests/FAILURES.md) | [AI use](AI_USE.md)

**Screen recording:** Pending. Add the reviewer-accessible video URL here when available. The [recording plan](agent/RECORDING.md) describes the walkthrough.

## Reproduce the submission

Start in the repository root after cloning. The verified environment is Windows PowerShell with Python 3.10.10 and a CPU. Install the five [pinned dependencies](requirements.txt) in a new environment. No API key, language model or GPU is needed to run Track 3.

```powershell
py -3.10 -m venv .venv
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py -m pip install -r requirements.txt
& $py -m pip check
Set-Location round1/track3_spatial
& $py starter/run_demos.py
& $py tests/run_tests.py
& $py tests/compute_metrics.py
& $py tests/compute_metrics.py ablation
& $py tests/compute_metrics.py failures
```

With an activated environment, use `python` in place of `& $py`. Run all remaining commands from `round1/track3_spatial`. The official demo command is `python starter/run_demos.py`. It replaces the eight demo JSON files in [outputs](round1/track3_spatial/outputs/). The tests verify saved outputs, so run the demos first. The [test guide](round1/track3_spatial/tests/README.md) lists the 26 custom scenarios, expectations and scoring rules.

## What to inspect

| Demo | Result to look for |
|---|---|
| [1](round1/track3_spatial/outputs/demo_1_map_first_10.json) | Five rooms and 11 tracks through step 9 |
| [1b](round1/track3_spatial/outputs/demo_1b_unverified_after_10.json) | Seven unverified doorways |
| [2](round1/track3_spatial/outputs/demo_2_relation.json) | Cup next to saucer, observed in two distinct frames |
| [3](round1/track3_spatial/outputs/demo_3_connection.json) | R2 to R4 crossed at step 6 |
| [4](round1/track3_spatial/outputs/demo_4_new_room.json) | R3 enters the map |
| [5](round1/track3_spatial/outputs/demo_5_contradiction.json) | R5 east becomes blocked at step 17. The red cup track moves from R4 to R3 by inference at step 19 |
| [6](round1/track3_spatial/outputs/demo_6_queries.json) | Reachability, shortest route R0 -> R1 -> R2 -> R4, and last red cup sighting |
| [7](round1/track3_spatial/outputs/demo_7_promising_unexplored.json) | R4 south is an inferred return toward R2, unverified in that direction |

## Interfaces and limitations

[WorldModel](round1/track3_spatial/starter/world_model.py) retains the ten required method signatures. The observation contract and demo envelope are unchanged. Map exports include pose history, relationship evidence, per-track temporal counters and diagnostic association estimates. A repeated identical frame is idempotent. A conflicting retry or unseen older frame raises `ValueError`.

The default uses exact labels and one-to-one Hungarian assignment. It can split a track after a label change or merge a replacement into a prior track. The supplied data supports observable replay checks, with no independent identity truth. The [results](round1/track3_spatial/results/README.md) include the baseline and archived experiments. Passing regression tests includes reproducing known mistakes.

## Optional manual inspection

```powershell
& $py keyboard_world_agent.py --noise noisy --seed 42
& $py keyboard_world_agent.py --replay tests/recordings/noisy_42_jndv5m17 --exact-labels
& $py keyboard_world_agent.py --replay tests/recordings/noisy_42_jndv5m17 --semantic-penalty 0.15
```

The first command opens interactive exploration. Use `--noise clean` for clean detections. Enter `map` for the graph, `f` for frontier rankings and `f 1` for score details. The agent never takes a suggested action automatically. Live sessions write to a unique local directory under `manual_runs/`. The other two commands replay saved sensor records without interacting with a simulator.

Semantic matching is opt-in. Association probabilities are diagnostic. [B1 visibility](round1/track3_spatial/evaluation/B1_VISIBILITY.md) and [B2 appearance](round1/track3_spatial/evaluation/B2_APPEARANCE.md) are separate offline evaluations. Their results do not change the default matcher.

[Development log](DEVLOG.md) ? [Decisions](DECISIONS.md) ? [Agent setup](agent/SETUP.md) ? [Session inventory](agent/logs/curio_manifest.json)
