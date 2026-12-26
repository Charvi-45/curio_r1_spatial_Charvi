# Track 3 frontier evaluation

Run from round1 in PowerShell with Python 3.10.10, NetworkX 3.4.2 and SciPy 1.15.3.

```powershell
$python = "$env:USERPROFILE\soil_env\Scripts\python.exe"
& $python -B -E -m unittest discover -s track3_spatial/starter
Set-Location track3_spatial
& $python -B -E evaluation/evaluate_frontiers.py
& $python -B -E starter/run_demos.py
& $python -B -E evaluation/verify_stage5.py
```

The demo runner refreshes the eight JSON files under outputs. The verifier compares Stage 3 predictions with results.json from the previous evaluation. It does not tune parameters.

## What the ranking means

The query returns verified routes to doorway origins. Its suggested action applies on arrival and is never executed. Recheck the evidence after each observation. A door seen locally but never investigated gets a room-wide EXPLORE suggestion. A previously investigated door may be tried directionally. The destination can be inferred even when the direction has never been verified.

Information starts at one point. Unknown destinations add two, inferred ones add one. Each distinct unfamiliar token adds one up to three. Repeated investigations without additional clues subtract 0.25 each up to 0.75. The score subtracts 0.5 per verified crossing to the origin. Known blocks, contradicted openings, inaccessible origins and uncertain previously traversed connections are deferred. No risk probability is estimated. The default risk weight is zero.

## Experiment

The script defines six development and eight separate held-out one-step cases. Each policy gets a fresh model with the same verified corridor and north-facing clues. The choices all have prior glimpses, so each option costs one movement attempt after travel. The comparison isolates ranking among eligible options. Separate unit tests cover filtering, directional constraints, partial evidence, inferred reverses and reopening.

Synthetic outcomes stay outside the model. The evaluator supplies success, new room and new directly observed label counts independently of the ranking. A successful attempt here resolves one unknown destination and verifies one direction. Facts per action equals (new room indicator + new labels + resolved destinations + verified directions) / (verified approach crossings + 1). These counts overlap conceptually and reflect an explicit scoring preference. Failures receive zero facts, even though they could teach the model about a lock.

Uniform random scores use the exact mean over eligible options. The trial JSON also records 100 example choices per case from seed 501. Scenario means weight each case equally. Selection time measures only choosing from common precomputed features, using five batches of 100 selections. Timings vary by machine. The model receives no outcome data when ranking.

## Results and limitations

On held-out cases the combined policy averaged 0.75 approach crossings and 2.104 facts per action. Nearest averaged zero and 3.250. Information-only averaged 1.125 and 2.010, with the highest new-room rate at 62.5%. Uniform random averaged 0.813 and 2.287. The combined policy did not dominate. Empty glimpses can hide useful discoveries, familiar labels can occur in new rooms, and novel glimpses can lead to loops or locks.

These small constructed scenarios test single decisions. They cannot establish overall exploration efficiency. The supplied replay follows one fixed trajectory, so there is no observed outcome for an alternative action at the same time. In that replay the last immediate frontier is R4 south, inferred to return to R2. No new room or successful crossing is guaranteed.

[Summary CSV](frontier_summary.csv) · [Per-case trials](frontier_trials.json) · [Plot](frontier_comparison.svg)
