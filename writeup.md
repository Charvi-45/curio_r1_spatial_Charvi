# Track 3 - Building a map that can revise its beliefs

At step 17 a crossing fails at a door the robot used earlier. At step 19 a red cup appears in a different room. The first event establishes a blocked direction. The second supports a possible relocation, but another red cup could explain the observation. The model preserves both the original evidence and the reason for each revision.

## Representation and updates

## Architecture, tools and maps

```mermaid
flowchart LR
    O[Ordered observations] --> A[WorldModel update]
    A --> G[Room and doorway graph]
    A --> T[Object tracks and evidence]
    A --> R[Scene relationship graph]
    A --> U[Belief revision]
    G --> Q[Route and frontier queries]
    T --> Q
    R --> Q
    Q --> M[Map and query outputs]
```

I chose a graph-based world model with deterministic Python association and a Hungarian global assignment. The supplied detector is the perception input. NetworkX stores room and relationship graphs, NumPy builds the association matrix, and SciPy supplies the assignment solver. Codex CLI 0.180.0 was used for coding assistance and experiment support. No learned model or GPU is required for the baseline.

The first ten observations show the initially discovered rooms and object positions.

![Map after the first ten observations](round1/track3_spatial/outputs/visual/map_first_10.png)

The final picture includes later room visits, object sightings and inferred positions.

![Final spatial map](round1/track3_spatial/outputs/visual/map_final.png)

I used the supplied 23 observations in order. The model receives room IDs, pose, visible exits, action outcomes and detections. It never consults a floor plan. The [first map](round1/track3_spatial/outputs/visual/map_first_10.png) contains five visited rooms and 11 object tracks. The [final map](round1/track3_spatial/outputs/visual/map_final.png) contains six rooms and 14 tracks.

A room graph preserves physical connections established by successful moves. Each doorway is keyed by room and compass direction. A separate directed graph admits only verified open crossings for routing. A failed eastward crossing from R5 at step 17 contradicts the earlier open belief. The model records the lock, preserves the physical connection and suspends reliance on the reverse direction. Breadth-first search finds a shortest route in verified crossings. Untried exits remain candidates for exploration. The frontier score rewards new information and discounts travel and repeated glimpses.

For objects, the robot rotates the observed bearing by its heading, then adds the measured displacement to its pose. Each detection is a row in a cost matrix. The columns represent prior identities and private new-object alternatives. The default matcher requires equal labels and rejects conflicting reliable colors. A local candidate within 0.75 m costs distance divided by 0.75. Starting a track costs 1. Hungarian assignment minimizes the frame's total cost while preventing two detections from claiming the same identity. A close competing global assignment produces an ambiguity warning.

A cross-room match costs 0.90 and requires stronger evidence, including shared appearance, at least two prior sightings, a missed revisit and no competing plausible assignment. The red cup was seen in R4 at steps 6 and 7, missed there at 15 and linked to a detection in R3 at 19. The new location was observed. Physical continuity is inferred. Relationship targets are translated from frame-local detection IDs into persistent IDs. Reciprocal reports in one frame count as one observed frame.

## Measurement and ablation

The replay reference comes from recorded actions and outcomes. At the final frame, the model recovered all six visited rooms, six physical connections, nine directions ever crossed, seven currently verified open directions and one lock transition without extra predictions. Across all snapshots, **567 of 567** ordered room-pair queries agreed on reachability and shortest length. These checks cannot measure unobserved rooms or physical identity in the supplied log.

Custom scenarios carry hidden identity keys for scoring. A detection is correct if its track links to the same physical object's previous sighting, or starts a fresh track on first sight. A scenario passes only when every identity agrees. The baseline passed 11 of 16 development scenarios and 6 of 10 held-out scenarios.

| Dataset | Full matcher | Color removed |
|---|---:|---:|
| Supplied, 51 detections | 14 tracks, 1 relocation | 15 tracks, 0 relocations |
| Development | 39/45 correct | 38/45 correct |
| Held-out | 29/34 correct | 27/34 correct |
| Held-out identity switches | 3 | 6 |

Removing color costs two correct held-out links and doubles switches. It also removes the only configured attribute that can positively support a cross-room match. This explains the missing relocation in the supplied replay. The ablation measures both effects together. [Scoring instructions](round1/track3_spatial/tests/README.md) and [recorded results](round1/track3_spatial/evaluation/fixed_ablation.csv) give the full comparison.

## Three failures and what changed

1. **Phantom bowl.** During manual exploration, the noisy detector reported a bowl at confidence 0.21 in L7. The model registered it immediately. A failed inspection and subsequent missing detections left its location unknown. One observation should be weak evidence of existence. The track now remains tentative, but downstream familiarity can still include it. Partial fix.
2. **Cup or mug.** In L5, six observations of a green object on the same shelf produced four ID switches. The default label gate excluded the earlier track on both mug readings. The opt-in semantic matcher retained one ID on this replay. The default remains unchanged because real replacements can also share color and position.
3. **A nearby replacement.** In the labelled replacement fixture, a different red cup appeared 0.69 m from the previous one. Matching cost 0.92 beat the new-track cost of 1, so the old ID was reused. The correct outcome was a new identity. This remains unresolved. Without another distinguishing cue, even a confident match can be wrong.

[Failure traces and reproduction commands](round1/track3_spatial/tests/FAILURES.md) include the observations and remaining limitations.

## Next experiment

I would test whether another viewpoint or inspection can separate replacement from label noise before committing to an identity. The offline appearance model reduced false births but increased wrong existing-track predictions under a fixed candidate gate. I retained the original global matcher and would evaluate both error types together before changing it.
