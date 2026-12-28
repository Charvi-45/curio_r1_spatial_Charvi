# B1 visibility-conditioned confidence experiment

**Recommendation to retain the production matcher.** The combined features separated all clutter in this synthetic holdout. Visibility errors substantially weakened that result. This experiment changes no track, lifecycle, assignment, frontier or keyboard decision.

## Protocol

Run from round1 with Python 3.10+ and the project dependencies.

```powershell
& "$env:USERPROFILE/soil_env/Scripts/python.exe" -B -E track3_spatial/evaluation/evaluate_visibility.py
& "$env:USERPROFILE/soil_env/Scripts/python.exe" -B -E -m unittest discover -s track3_spatial/evaluation -p test_visibility.py
```

Use the P4 synthetic generator with two nearby cups and a bottle, randomized order, omissions and positions, and the kit's FakeVision noise. Each sequence has 12 frames. Fit on seeds 100–139 (1,235 genuine and 99 clutter detections). Seeds 200–279 reproduce P4. Seeds 500–699 are the independent holdout. They use the same generator, so this measures generalization across random draws under one sensor model. Frames from a single seed are correlated.

The scorer receives observed confidence $q$ and the robot's partial visibility flag $v$. The local comparison also reuses the robot's candidate distances and eligibility. Physical IDs, seed, array order, image boxes, layout, noise flags and truth do not enter the score. Synthetic truth identifies examples during fitting and evaluation only. The baseline tracker sees the original frames, including clutter. All retention counts simulate a threshold of 0.5 without actually rejecting observations.

## Model

The real visible confidence is a rounded and clipped sum of $U(0.80,0.97)$ and Gaussian jitter with standard deviation 0.08. For partial detections the base uniform is $U(0.35,0.55)$. Injected clutter has rounded confidence $U(0.20,0.45)$ and a false partial-visibility flag. The simulator injects at most one such detection with probability 0.20 per frame. This is distinct from the per-detection clutter prevalence.

Group confidence into ten fixed equal-width intervals, including 1 in the last bin. Let $b=(\min(9,\lfloor10q\rfloor),v)$ and let $F_b,G_b$ count clutter and genuine training samples. The empirical conditional probability estimates the Bayes ratio $P(b\mid F)P(F)/P(b)$ with a half-count for each outcome.

$$
p_b=P(F\mid b)\approx\frac{F_b+0.5}{F_b+G_b+1}.
$$

Pool counts before smoothing when either feature is unavailable. Use the smoothed global rate when both are absent or the selected cell is empty. Five held-out detections queried an empty cell and used the fallback. Raw uses $p=1-q$. Base rate uses no confidence or visibility. The two single-feature ablations use the same counts and smoothing as B1.

For the local P1 comparison let $L_i$ denote the unchanged spatial likelihood ratios of eligible tracks. With $K>0$ candidates use $A=(1+\sum_i L_i/K)/2$, from P1's equal split of real mass between new and existing. Use $A=1$ for no candidates. The local estimate is

$$
p_{\mathrm{local}}=\frac{p_b}{p_b+(1-p_b)A}.
$$

This keeps the P1 spatial assumptions fixed. It assumes the spatial evidence adds independent information given the source. The sensor-only comparison below removes that assumption. The table estimates detection reliability for the training class mix, not long-term track existence.

## Fresh confidence distributions

Bins start at 0 and end at 1. Each cell gives a detection count.

| Group | N | Mean | SD | 0–.1 | .1–.2 | .2–.3 | .3–.4 | .4–.5 | .5–.6 | .6–.7 | .7–.8 | .8–.9 | .9–1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| visible | 4888 | 0.8787 | 0.0839 | 0 | 0 | 0 | 0 | 0 | 5 | 100 | 726 | 1779 | 2278 |
| partial | 1266 | 0.4513 | 0.1010 | 0 | 2 | 71 | 302 | 484 | 303 | 96 | 8 | 0 | 0 |
| clutter | 481 | 0.3314 | 0.0739 | 0 | 0 | 167 | 186 | 128 | 0 | 0 | 0 | 0 | 0 |

## Metrics

Positive means clutter. Precision is $TP/(TP+FP)$, recall is $TP/(TP+FN)$ and sighting retention is $1-FP/N_{\rm genuine}$. An observed object is retained if at least one genuine sighting of that physical object survives. This coarse measure does not test ID continuity. With binary truth $y$, Brier is $\sum_j(p_j-y_j)^2/N$. Expected calibration error (ECE) uses ten equal-width bins of predicted clutter probability, $\sum_b n_b|\bar p_b-\bar y_b|/N$. Lower is better for both. ECE alone can look good even for a constant predictor that finds no clutter.

### Fresh holdout with P1 spatial evidence

| Input | TP | FP | FN | Precision | Recall | Genuine sightings kept | Objects kept | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw | 479 | 511 | 2 | 48.38% | 99.58% | 91.70% | 600/600 | 0.063590 | 14.38% |
| base_rate | 0 | 0 | 481 | undefined | 0.00% | 100.00% | 600/600 | 0.065119 | 1.48% |
| confidence | 172 | 74 | 309 | 69.92% | 35.76% | 98.80% | 600/600 | 0.035954 | 4.15% |
| visibility | 0 | 0 | 481 | undefined | 0.00% | 100.00% | 600/600 | 0.063375 | 1.29% |
| both | 481 | 0 | 0 | 100.00% | 100.00% | 100.00% | 600/600 | 0.000086 | 0.37% |

### Fresh holdout without spatial evidence

| Input | TP | FP | FN | Precision | Recall | Genuine sightings kept | Objects kept | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw | 481 | 892 | 0 | 35.03% | 100.00% | 85.51% | 600/600 | 0.083768 | 17.00% |
| base_rate | 0 | 0 | 481 | undefined | 0.00% | 100.00% | 600/600 | 0.067243 | 0.20% |
| confidence | 167 | 71 | 314 | 70.17% | 34.72% | 98.85% | 600/600 | 0.040482 | 0.98% |
| visibility | 0 | 0 | 481 | undefined | 0.00% | 100.00% | 600/600 | 0.066015 | 0.37% |
| both | 481 | 0 | 0 | 100.00% | 100.00% | 100.00% | 600/600 | 0.000141 | 0.47% |

### Fresh visibility stress tests with P1 spatial evidence

The same independent random mask selects each detection with probability 0.10. Only the diagnostic visibility input changes. Missing flags pool both visibility groups. Flipped flags use the opposite group.

| Input | TP | FP | FN | Precision | Recall | Genuine sightings kept | Objects kept | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| missing_10pct | 438 | 8 | 43 | 98.21% | 91.06% | 99.87% | 600/600 | 0.004532 | 0.82% |
| flipped_10pct | 421 | 79 | 60 | 84.20% | 87.53% | 98.72% | 600/600 | 0.020948 | 1.65% |

### Reliability on fresh local scores

| Model | Probability bin | N | Mean prediction | Observed clutter |
|---|---|---:|---:|---:|
| raw | 0.0–0.1 | 2859 | 4.64% | 0.00% |
| raw | 0.1–0.2 | 1648 | 14.20% | 0.00% |
| raw | 0.2–0.3 | 424 | 24.08% | 0.00% |
| raw | 0.3–0.4 | 282 | 35.28% | 0.00% |
| raw | 0.4–0.5 | 432 | 45.41% | 0.46% |
| raw | 0.5–0.6 | 455 | 55.08% | 22.86% |
| raw | 0.6–0.7 | 320 | 64.12% | 58.44% |
| raw | 0.7–0.8 | 206 | 74.60% | 86.89% |
| raw | 0.8–0.9 | 9 | 80.37% | 100.00% |
| both | 0.0–0.1 | 6144 | 0.26% | 0.00% |
| both | 0.1–0.2 | 7 | 15.27% | 0.00% |
| both | 0.2–0.3 | 3 | 21.46% | 0.00% |
| both | 0.9–1.0 | 481 | 98.45% | 100.00% |

### Previous P4 holdout with P1 spatial evidence

| Input | TP | FP | FN | Precision | Recall | Genuine sightings kept | Objects kept | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw | 191 | 174 | 0 | 52.33% | 100.00% | 92.88% | 240/240 | 0.060285 | 14.14% |
| base_rate | 0 | 0 | 191 | undefined | 0.00% | 100.00% | 240/240 | 0.065120 | 1.50% |
| confidence | 72 | 22 | 119 | 76.60% | 37.70% | 99.10% | 240/240 | 0.033956 | 4.08% |
| visibility | 0 | 0 | 191 | undefined | 0.00% | 100.00% | 240/240 | 0.063447 | 1.23% |
| both | 191 | 0 | 0 | 100.00% | 100.00% | 100.00% | 240/240 | 0.000102 | 0.37% |

## Interpretation

The combination matters. Visibility alone leaves all full-view clutter mixed with many genuine observations. Low confidence alone confuses partial objects with clutter. With intact flags the simulated generator gives the two real subgroups and clutter almost disjoint joint support. An error-free threshold result on these seeds cannot establish calibration under new sensor mechanisms, different object density or different clutter prevalence. Validate those shifts independently before any production use.
