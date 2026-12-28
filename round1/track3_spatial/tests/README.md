# Track 3 tests and scoring

Install the repository's requirements with Python 3.10.10. From the repository root run:

```text
cd round1/track3_spatial
python starter/run_demos.py
python tests/run_tests.py
python tests/compute_metrics.py
python tests/compute_metrics.py ablation
python tests/compute_metrics.py failures
```

The test runner executes both existing unit suites and [the demo verifier](../evaluation/verify_stage5.py). Add `--archive` to replace the three reports in [results/tests](../results/tests/). The metrics commands print JSON and leave archived results alone.

The [scenario loader](scenarios/__init__.py) reuses the labelled inputs in [evaluate.py](../evaluation/evaluate.py). Each physical key stays outside the model. A correct link leads to the same physical object's immediately preceding sighting, or creates a track on first sight. The failures command prints the input and expected and actual ID sequences, with IDs relabelled by order of appearance. An empty frame is a blank list. A scenario passes only if its whole sequence agrees. The verifier separately checks reproducibility against saved predictions, including known failures.

The supplied [23 frames](../observations.jsonl) have no independent identity labels. [Replay scoring](../evaluation/build_results.py) compares rooms, crossings, lock revisions and shortest routes with the observation record. Compare track and inferred relocation counts across all datasets. Only the custom fixtures have identity accuracy. The ablation command runs full, no color, no distance, no room and greedy variants on the same inputs. Timing is the median of five runs. Greedy ambiguity is unavailable.

## Development scenarios

| Case | Expected behavior |
|---|---|
| noise | Keep the same ID through coordinate jitter. |
| twins | Preserve both IDs after detection order reverses. |
| labels | A different object class at the same position gets a new ID. |
| new | Create three distinct tracks, including the unknown class. |
| competition | Preserve the original for the closer detection and register the newcomer. |
| attributes | Retain identity without color, then split a conflicting blue object. |
| partial | Recover the track after an empty frame and missing color. |
| relocation | Preserve identity after two sightings and a missed revisit. |
| lookalike | A different object in another room gets a new ID. |
| near_tie | Keep the original A despite the small distance advantage for B. |
| greedy_trap | Match both observations correctly despite the tempting first choice. |
| empty | Create no objects from empty frames. |
| crossing | Preserve both IDs when their positions cross. |
| replacement | Assign a new ID to a nearby replacement. |
| tie | Preserve the returning second object's ID despite equal distances. |
| adjacent_rooms | Distinguish objects in different rooms at similar coordinates. |

## Held-out scenarios

| Case | Expected behavior |
|---|---|
| jitter | Keep one ID through five noisy sightings. |
| crowd | Recover three nearby identities after reordering. |
| colour | Retain identities when differently colored objects exchange positions. |
| occlusion | Recover the original after two blank frames and missing color. |
| new_nearby | Create a new ID just inside the matching radius. |
| missed | Avoid assigning the absent object's ID to a lookalike elsewhere. |
| transport | Reidentify the moved object and register the blue newcomer. |
| rapid_move | Preserve identity across an immediate room change. |
| different_room | Keep similar sightings of distinct objects in separate rooms apart. |
| swap | Preserve both IDs through a position exchange. |

See [evaluation notes](../evaluation/README.md) for failure explanations. Baseline scoring uses the default matcher. Optional experiments remain separate.
