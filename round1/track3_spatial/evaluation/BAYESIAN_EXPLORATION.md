# Bayesian frontier evaluation

**Recommendation.** Keep the production heuristic. A context-specific probability of success is a promising experiment when predicting traversability matters. The extra entropy bonus did little for this one-step discovery objective. No deployed query, dependency, demonstration output or threshold was changed.

## Reproduce

Run in PowerShell from round1. The evaluator and figure script regenerate experimental files in this directory. Existing scripts and model data are read only.

```powershell
$py = "$env:USERPROFILE\soil_env\Scripts\python.exe"
& $py -B -E -m unittest discover -s track3_spatial/evaluation -p test_bayesian_frontiers.py
& $py -B -E track3_spatial/evaluation/evaluate_bayesian.py --per-family 1000
& $py -B -E track3_spatial/evaluation/plot_bayesian.py
& $py -B -E -m unittest discover -s track3_spatial/starter
& $py -B -E track3_spatial/evaluation/verify_stage5.py
```

[Model](bayesian_frontiers.py) · [Scenario generator](bayesian_scenarios.py) · [Runner](evaluate_bayesian.py) · [Tests](test_bayesian_frontiers.py) · [Summary and seeds](bayesian_results.json)

## Model and evidence

Each observed crossing links a pair of opposite (room, heading) endpoints. The primary estimator retains only the latest direct success or locked outcome per physical pair. Repeated tests replace that contribution. Unknown failed openings remain separate until a crossing links the endpoints. Two different doors between the same rooms remain distinct. Pairing assumes the same opposite-heading convention as Stage 1. The ledger rejects inconsistent pairing. Only movement successes and locked failures count. A no-doorway failure is about existence.

With s open and b blocked contributions and a Beta(a,b0) prior, the predictive probability is p = (a+s)/(a+b0+s+b). The default prior is Beta(1,1). Replacing an outcome yields a snapshot prevalence estimate. It cannot reconstruct unseen changes or model transition rates. A global estimate for reverse directions is an exchangeability assumption, particularly weak when the other side already contributed a measurement.

The comparisons use first outcome per physical door, most recent per direction, every attempt, and a context-specific estimate. Context counts each direction once, in the group established before its first test (opposite end already paired versus unknown). That group's latest directional result is used. Opposite directions can be dependent. There is no pooling or learned semantic predictor. Label and topology bonuses enter discovery value only.

For each eligible origin, the existing BFS supplies D in verified crossings. Production computes G = 1 + topology + novelty - repeat penalty. The experimental score is eta H(p) + pG - lambda D, with binary entropy in bits, default eta = 1 and lambda = 0.5. These coefficients encode preferences. G is a proxy, not a calibrated prediction. Goal ties use higher G, lower D, then input order. Scores are rounded to 11 decimal places for tie consistency. Replay input order is origin then N, E, S, W.

When p is shared, subtracting eta H(p) and dividing by positive p leaves G - (lambda/p)D. Global entropy, global expected discovery and this adaptive travel control had identical full rankings on all 16,000 generated decisions, 24 diagnostic pairs and 23 replay steps. This equivalence concerns ranking, not an absolute threshold for taking action.

Parameter information uses I(theta;X) = H(p) - E[H(theta)]. For posterior shapes A,B, the subtracted expectation in bits is (digamma(A+B+1) - p digamma(A+1) - (1-p) digamma(B+1))/ln(2). This distinguishes a small uncertain sample from a concentrated posterior with the same mean. The experiment evaluates one action, so it cannot capture downstream benefits from learning the parameter.

[Posterior evolution](../outputs/visual/posterior_evolution.svg) · [Entropy and parameter information](../outputs/visual/entropy_comparison.svg) · [Diagnostic choices](bayesian_diagnostics.csv)

## Real observation prefix replay

Each prediction in [prequential results](bayesian_prequential.csv) is made before the tested crossing. Each [frontier decision](bayesian_replay.csv) uses the world model after that observation. All six first physical outcomes succeeded. The only lock occurred on a previously crossed doorway. At step 17 the primary estimate fell from 0.875 to 0.75. Final counts were five open, one blocked, Beta(6,2), with 0.811 bits. First-only predicted 0.875, counting all 16 attempts predicted 0.889, and latest directional predicted 0.818. The contextual reverse group predicted 0.600 (two open, one blocked). These are model estimates, not measured odds for a particular untested door.

Neither global nor contextual entropy changed any top production choice. At step 22 the sole eligible opening was R4 south, inferred to return to R2. Both used G = 2 and D = 0. Global utility was 2.311 and contextual utility was 2.171. The fixed trajectory offers no counterfactual outcomes for other choices. Six physical openings are too few to assess contextual calibration reliably.

## Evaluation design

Independent development and held-out seeds are 8101 and 19217. Each split has 1,000 independent environments per family with four candidates each. The [diagnostic pairs](bayesian_diagnostics.csv) cross three prior observation histories with eight evidence and travel conflicts. Their columns identify selected candidate 1 or 2. The 0.5 versus 0.9 uncertainty case changes the selected candidate from 2 to 1 when entropy is added.

Synthetic histories include 4, 10 or 24 tested openings plus verified approach edges and inbound evidence for inferred returns. The directed approach corridor feeds production BFS. Each decision has two inferred returns and two unknown destinations. The generator calls production information scoring with new label tokens, a familiar sofa, and repeated clues. These are abstract eligible movement decisions. Synthetic histories are not continuous agent trajectories. Eligibility itself is tested by the production suite. Unsuccessful choices consume one action and produce zero counted discoveries. The generator uses independent success draws conditional on family and cues.

Families vary openness, possibility of reverse passage, misleading clues and state changes. The shared_lock family approximates persistence through a high conditional reverse success rate given a successful forward crossing. It does not simulate an interactive lock mechanism. The drift family changes the success regime after the historical sample. Every family supplies hidden outcomes for every choice. No ranking uses those outcomes. Random selection uses the exact uniform expectation per environment.

The primary outcome is (new room + distinct new labels + verified direction + previously unknown destination resolved) / (approach crossings + one attempted crossing). The measures can overlap. This objective favours proximity, gives no credit for discovering a lock, and does not directly reward entropy reduction. Regret is the difference from the largest realized rate among the four alternatives. Uniform random has an expected rate, while other policies have realized rates. Timing is median batched score-and-sort time for 20 trials after one warm-up, excluding feature extraction, ledger construction and BFS.

[All policies and families](bayesian_summary.csv) · [Plot](../outputs/visual/policy_comparison.svg) · [Paired differences](bayesian_paired.csv) · [Scoring time](bayesian_timing.csv)

## Held-out results

| Policy | Success | New room | Travel | New labels | Facts/action |
|---|---:|---:|---:|---:|---:|
| Uniform random | 56.07% | 17.29% | 2.493 | 0.710 | 0.700 |
| Nearest | 56.00% | 17.21% | 0.399 | 0.709 | 1.402 |
| Information only | 51.79% | 24.85% | 2.361 | 0.934 | 0.902 |
| Production | 52.39% | 23.70% | 1.442 | 0.892 | 1.146 |
| Global entropy / expected / adaptive | 53.83% | 22.78% | 0.971 | 0.857 | 1.268 |
| Context, no entropy | 57.45% | 26.07% | 1.218 | 0.907 | 1.272 |
| Context + entropy | 57.11% | 25.67% | 1.183 | 0.904 | 1.277 |
| Parameter information | 57.70% | 25.60% | 1.205 | 0.915 | 1.276 |
| Development-selected context | 57.85% | 20.14% | 0.490 | 0.770 | 1.433 |
| Development-selected deterministic | 55.18% | 19.48% | 0.524 | 0.767 | 1.391 |

A stratified paired bootstrap with 1,000 resamples uses one independent environment as the resampling unit. Intervals are exploratory 95% percentiles, unadjusted for multiple comparisons. They describe variation within the synthetic generator only.

* Global probability weighting improved the rate over production by 0.1212 [0.1067, 0.1357]. The entropy contribution was exactly zero. Global weighting reduced the new-room rate.
* Contextual entropy improved the rate over production by 0.1310 [0.1155, 0.1476]. Relative to global entropy, its gain was 0.0098 [-0.0025, 0.0221].
* Adding entropy to contextual expected discovery changed 3.25% of choices and added 0.0059 [0.0003, 0.0114] facts/action. It slightly reduced traversal and room discovery rates. In the reverse-hard and blocked families it reduced the rate. Parameter information differed from contextual entropy by -0.0016 [-0.0077, 0.0046].
* Removing travel lowered the rate to 0.927, removing topology to 1.254, and removing probability weighting to 1.144. Removing novelty increased it to 1.393 while reducing new labels to 0.734. Removing the baseline yielded 1.275 and removing the repeat penalty 1.284. Counting every attempt yielded 1.226 versus 1.268 with distinct physical doors. First-only and directional estimates both yielded about 1.247.

## Probability checks and sensitivity

[Calibration scores](bayesian_calibration.csv) · [Bin counts](bayesian_bins.csv) · [Reliability plot](../outputs/visual/calibration.svg) · [Development grid](bayesian_sensitivity.csv) · [Heatmap](../outputs/visual/sensitivity_heatmap.svg) · [Travel control](bayesian_travel_control.csv)

On 32,000 held-out candidate outcomes, Brier / negative log-likelihood (nats) were 0.215 / 0.620 for context, 0.228 / 0.644 for latest physical, 0.237 / 0.667 for directional, 0.279 / 0.789 for every attempt and 0.283 / 0.818 for first-only. Frequent successful revisits can inflate the every-attempt predictor. The contextual model benefits from synthetic families explicitly designed around reverse-direction differences.

For each of five estimators, six priors, five entropy weights and seven travel weights give 210 combinations, 1,050 total. The runner selects only on development facts/action, breaking exact ties by proximity to defaults. Global scores varied from 0.890 to 1.364 and contextual scores from 0.907 to 1.387. With Beta(1,1) and travel weight 0.5, varying contextual entropy weight changed the development rate only from 1.248 to 1.250.

The selected contextual candidate used Beta(0.5,0.5), eta = 0 and lambda = 2. All estimator families selected the upper travel boundary. The secondary deterministic travel control also chose 2. This control was added after inspecting the first comparison, using development scores exclusively. It is exploratory. On held-out cases the selected contextual candidate beat it by 0.0421 [0.0332, 0.0515] and nearest by 0.0311 [0.0222, 0.0407]. It found fewer new rooms and labels than production. The boundary solution and metric dependence are reasons to defer deployment. Future evaluation should include fresh interactive trajectories, independent real blocked-door evidence, and an objective that explicitly values information gained from failed attempts.
