# Track 3 failure evidence

Run these commands from `round1/track3_spatial` with the dependencies installed. The first two read identical [recorded observations](recordings/noisy_42_jndv5m17/session.jsonl). The simulator seed alone cannot reproduce a human action sequence.

```text
python keyboard_world_agent.py --replay tests/recordings/noisy_42_jndv5m17 --exact-labels
python keyboard_world_agent.py --replay tests/recordings/noisy_42_jndv5m17 --semantic-penalty 0.15
python tests/compute_metrics.py failures
```

The three [recordings](recordings/) contain sensor frames and manual commands. Only image paths changed to relative references for privacy. Replay uses recorded detections and needs no images. The original machine-local runs remain separate.

## F01 · A phantom bowl in L7

**Input.** Seed 42, step 3. Detection `d1` reports a bowl with confidence 0.21, distance 0.85 m and no attributes or relations. At step 4, inspecting `d1` returns `unknown_target`. Steps 4–7 contain only a box.

**Observed.** The tracker creates `obj_0004` at step 3 and records its location as known. Its location becomes unknown on the first miss at step 4, before the three subsequent explore actions.

**Expected.** Retain the evidence without treating a single noisy observation as confirmed existence. An inspection failure alone does not prove that an object never existed.

**Cause and status.** Every unmatched detection can create a track. The lifecycle now keeps this track tentative. The frontier policy still uses registered labels for familiarity, so the fix is partial. The [visibility experiment](../evaluation/B1_VISIBILITY.md) is offline.

## F02 · One green object, two IDs in L5

**Input.** Same recording, steps 15–20. Color stays green, the position stays near (2.601, 9.101) m and the supporting shelf stays `obj_0011`.

| Step | Label | Exact labels | Semantic penalty 0.15 |
|---|---|---|---|
| 15 | cup | obj_0009 | obj_0009 |
| 16 | mug | obj_0013 | obj_0009 |
| 17 | cup | obj_0009 | obj_0009 |
| 18 | mug | obj_0013 | obj_0009 |
| 19 | cup | obj_0009 | obj_0009 |
| 20 | cup | obj_0009 | obj_0009 |

**Expected.** Preserve one ID under temporary classifier noise. The physical interpretation uses the stable evidence and known detector behavior. The recording carries no hidden identity labels.

**Cause and status.** The exact-label gate excludes the old cup before comparing positions. The experimental compatibility rule reduced four switches in five transitions to zero on this sequence. It requires a shared reliable attribute. The default behavior remains unchanged because different physical objects can have similar appearances.

## Nearby replacement · two objects, one ID

**Input.** The development fixture `replacement` in [evaluate.py](../evaluation/evaluate.py) presents red cup A at 1 m followed by a different red cup B at 1.69 m. The hidden identity changes. The robot sees the same class, color, room and bearing.

**Observed and expected.** The output aliases are A → A. The correct sequence is A → B. The failure command prints both sequences and the observations used.

**Cause and status.** The local match costs 0.69 / 0.75 = 0.92, below the 1.00 cost of creating a track. There is no intervening visible absence and no distinguishing attribute. Unresolved. A second viewpoint or a distinct marking could help. If no evidence distinguishes replacement from motion, preserve the uncertainty.

## Further evidence

The failure command also exposes four other development failures and four held-out failures. The [test guide](README.md) lists the intended behavior for each. [B2](../evaluation/B2_APPEARANCE.md) shows why improving probability scores alone does not justify changing assignments.
