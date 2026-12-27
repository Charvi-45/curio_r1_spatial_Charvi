# Track 3 evaluation

Run `python -B evaluation/build_results.py` from Track 3 with the project dependencies and Matplotlib.
The first five rows measure agreement with the observation log through its final frame. Unvisited rooms and hidden connections are outside the reference. The last two rows use labelled synthetic identities.

| Metric | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Visited rooms | 6 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| Physical connections | 6 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| Directions ever crossed | 9 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| Verified open directions | 7 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| Lock transitions | 1 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| dev relocations | 1 | 1 | 0 | 50.0% | 100.0% | 66.7% |
| heldout relocations | 1 | 1 | 1 | 50.0% | 50.0% | 50.0% |

Precision divides correct predictions by predictions. Recall divides them by reference positives. F1 is their harmonic mean. Empty denominators appear as N/A or blank.
Physical edges count unique unordered successful crossings. Directed edges retain crossing history. A lock removes forward access and suspends reverse verification until new evidence arrives. Lock transitions count new blocked states.

**Navigation** — 567/567 ordered room pairs across all snapshots agreed with shortest paths on the replay reference, including unreachable pairs.
**Relation beliefs** — {'inferred': 5, 'unknown': 2}. Independent relation and object identities are unavailable for the supplied replay. See [relation evidence](spatial_relations/graph.json) and [door history](belief_revision/doorways.json).

## Object association

- dev — 39/45 predecessor decisions correct (86.7%), 5 merges, 1 splits and 4 switches. Only 1 true moves.
- heldout — 29/34 predecessor decisions correct (85.3%), 4 merges, 1 splits and 3 switches. Only 2 true moves.

## Verification

- [starter](tests/starter.txt) — passed
- [evaluation](tests/evaluation.txt) — passed
- [verification](tests/verification.txt) — passed

## Experiment archive

Fresh outputs include these scores, per-step room metrics, routes, door and relation evidence, labelled case predictions and tests. Other files are snapshots of prior experiments and demos. Historical timings depend on hardware.

![Comparison](figures/comparison.png)

[ablation_studies](ablation_studies/) | [bayesian_exploration](bayesian_exploration/) | [belief_revision](belief_revision/) | [demos](demos/) | [figures](figures/) | [frontier_exploration](frontier_exploration/) | [navigation](navigation/) | [object_association](object_association/) | [room_connections](room_connections/) | [sensitivity_analysis](sensitivity_analysis/) | [spatial_relations](spatial_relations/) | [tests](tests/)

[Maps and interactive replay](../outputs/visual/) · [Association methods](../evaluation/README.md) · [Navigation](../evaluation/NAVIGATION.md) · [Frontiers](../evaluation/FRONTIERS.md) · [Bayesian experiments](../evaluation/BAYESIAN_EXPLORATION.md)
