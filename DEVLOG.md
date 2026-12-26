# Development log

Copy this to `DEVLOG.md`. Write one dated entry for every day you work. A few lines is enough.

## 2026-12-21
- Did:
- Broke / got stuck on:
- Next:

## 2026-12-26 — Track 3 object association verification

Ran the fixed ablations with Python 3.10.10, NetworkX 3.4.2 and SciPy 1.15.3 in soil_env. Each run started fresh. Accuracy counts correct predecessor links including first sightings. Times are median total update milliseconds over five replays.

| Dataset | Method | Accuracy | False merges | False splits | Switches | ms |
|---|---|---:|---:|---:|---:|---:|
| Development | Full | 39/45 | 5 | 1 | 4 | 4.116 |
| Development | No colour | 38/45 | 5 | 2 | 5 | 6.113 |
| Development | No distance | 34/45 | 2 | 9 | 9 | 6.170 |
| Development | No room | 38/45 | 5 | 2 | 5 | 5.185 |
| Development | Greedy | 35/45 | 9 | 1 | 7 | 4.182 |
| Held-out | Full | 29/34 | 4 | 1 | 3 | 3.035 |
| Held-out | No colour | 27/34 | 5 | 2 | 6 | 2.745 |
| Held-out | No distance | 26/34 | 2 | 6 | 6 | 3.046 |
| Held-out | No room | 28/34 | 4 | 2 | 4 | 2.755 |
| Held-out | Greedy | 27/34 | 6 | 1 | 5 | 2.177 |

The supplied 23 frames contained 51 detections. The full model stored 14 tracks. The red cup obj_0007 appeared in R4 at steps 6 and 7, was missed on the step 15 revisit and was associated with a cup in R3 at step 19. Estimated displacement was 8.488 m. The new-ID alternative cost 0.10 more than relocation, above the 0.05 ambiguity threshold. No associations were flagged. This log has no independent identity truth. Removing colour or room produced 15 tracks and no relocation. Removing distance or using greedy produced 14 tracks and one relocation.

Five development failures remain reproducible. A hidden original and a moved cup give identical observations. An exact tie gives no unique identity and creates a provisional split. A near tie selects the wrong twin despite an ambiguity flag. Crossing twins exchange IDs because nearest positions favour the opposite pairing. A nearby replacement inherits an old ID inside the radius. The latter three illustrate limits of the available cues and model assumptions. The held-out rapid move also splits because it lacks the required history.

Reproduce from round1 with soil_env Python and -B -E track3_spatial/evaluation/fixed_ablation.py. See [metrics](round1/track3_spatial/evaluation/fixed_ablation.csv), [plot](round1/track3_spatial/evaluation/ablation.svg) and [trace](round1/track3_spatial/evaluation/supplied_trace.json). Production changes await approval.
