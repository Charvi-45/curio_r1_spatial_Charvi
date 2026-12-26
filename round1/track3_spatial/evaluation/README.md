# Stage 3 evaluation

Run these PowerShell commands from round1. The first regenerates the reports in this folder. The second runs the existing suite including room and navigation replay.

```powershell
& "$env:USERPROFILE\soil_env\Scripts\python.exe" -B -E track3_spatial/evaluation/evaluate.py
& "$env:USERPROFILE\soil_env\Scripts\python.exe" -B -E -m unittest discover -s track3_spatial/starter -v
```

## How to read the results

The script defines 16 development and 10 held-out sequences. Each object has a physical identity key hidden from the model. Coordinates are deterministic, along the positive x axis. The literal unknown label tests creation only. A missing class label is outside these fixtures. Aliases in results.json are assigned independently by first appearance for truth and predictions. Each case passes only if the entire sequence agrees. Empty frames appear as empty arrays. Expected tracking failures are reported as data so the sweep can finish.

Every run starts a fresh model per sequence. Each CSV row gives the median of five total update times in milliseconds for that dataset, excluding model construction, evaluation and file I/O. Timing varies by machine and run. The grid files contain all 125 triples per dataset. The SVGs use independent colour ranges. Compare numeric cell values across plots.

* Accuracy counts detections linked to the true immediately preceding observation of that physical object, including correct creation on first sight. This gives credit for recovery after a switch and includes easy first sightings.
* A merge links to a different object's preceding detection. A split creates a fresh track for a previously seen object. A switch changes the assigned ID since that object's last sighting, including after a gap. These counters can overlap.
* Recall counts correct cross-room links divided by actual room changes. False share counts wrong relocation predictions divided by all predicted relocations. Blank means no denominator. The supplied log has no independent identity annotations. Its CSVs report only observable behaviour and timing.
* Colour removal disables the shared-attribute requirement's only source of positive evidence. Distance removal sets candidate distances to zero, retaining tie handling. Room removal evaluates all candidates as local but still logs actual locations. Greedy chooses the cheapest unused eligible column in input order, without global ambiguity checks. Its ambiguity count is unavailable and the CSV zero is a placeholder.

## Findings

The unchanged baseline scored 39/45 on development and 29/34 on held-out detections. Selecting by development correctness, fewer merges, more correct moves and finally proximity to baseline picked 0.75 m, 0.75 new cost and 0.90 cross cost. It scored 30/34 held out but disabled relocation. Keep the baseline 0.75 m, 1.00 and 0.90 while relocation is required. The held-out grid is descriptive only. Use fresh cases before further tuning.

* The lookalike sequence should create a new ID. It reuses the old one because a hidden original provides the same evidence as a true move. Additional views or distinguishing marks could resolve this.
* The near-tie case should retain A. It picks B by a 0.02 m distance advantage while flagging ambiguity. Defer commitment until another view is available.
* Crossing twins should retain both IDs. Nearest positions swap them. Motion history or appearance features could help if available.
* The replacement should receive a fresh ID. It inherits the old one inside the distance gate. More evidence of continuity would help.
* An exact tie creates a third ID instead of preserving B. A provisional association could later be reconciled.
* The held-out rapid move splits one object because it lacks two sightings and a missed revisit. An independent strong identifier could justify an exception.

The small synthetic sets are stress tests. They do not establish field accuracy. No proposed fixes are enabled.
