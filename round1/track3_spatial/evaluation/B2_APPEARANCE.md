# B2 semantic and color likelihoods

Keep S1 assignments. B2 improved local probability scores, but the best local classifier still made more wrong links than the global matcher.

## Experiment

Run from round1.

```powershell
& "$env:USERPROFILE/soil_env/Scripts/python.exe" -B -E track3_spatial/evaluation/evaluate_appearance.py
& "$env:USERPROFILE/soil_env/Scripts/python.exe" -B -E -m unittest discover -s track3_spatial/evaluation -p test_appearance.py
```

Train on 100 synthetic sequences (1000–1099) with genuine cups, mugs and bottles. The first cup is replaced by a mug at the same center halfway through each sequence. In half of sequences its color changes. Four objects have random omissions, partial visibility, position noise and shuffled detection order. FakeVision introduces additional clutter, jitter and classification noise. Evaluate independently on 200 mixed sequences (2000–2199) and 200 P4-style sequences (3000–3199) with two green cups and a bottle, no genuine mugs or replacements. Frames within one sequence are correlated.

No truth, object index, seed, order or layout enters prediction. B1 is fit separately on its original development set and fixed across variants. S1 uses the previously selected 0.15 penalty. Before updating S1, the offline scorer reads only the current robot observation and previous S1 records. Only S1 advances the registry. Clutter affects history, but B2 scores genuine observations only. No alternate assignments are executed.

## Model

For label and color separately, estimate the class prior $\pi_c$ from training frequency among observed attributes and the reading distribution $D_{cx}$ from counts $n$ with half-count smoothing across $K$ observed categories.

$$D_{cx}=(n_{cx}+0.5)/(\sum_z n_{cz}+0.5K)$$

The ratio of a shared latent value to independent draws for previous and current readings $x,y$ is

$$R(x,y)=\frac{\sum_c \pi_c D_{cx}D_{cy}}{(\sum_c\pi_c D_{cx})(\sum_c\pi_c D_{cy})}.$$

This assumes independent readings given the physical value, equal class priors across comparisons and conditionally independent label and color channels. The previous readings are the original track label and latest known color. Missing and out-of-vocabulary inputs contribute a factor of one. Neutrality for unseen labels can admit unrelated objects.

For $k>0$ eligible local candidates, new-object weight is $1/2$ and track weight is $L_i R_l R_c/(2k)$, with P1's spatial ratio $L_i=2\exp(-2(d_i/r)^2)/(1-\exp(-2))$ and radius $r=0.75$ m. Unused channels have ratio one. Normalize among genuine hypotheses, then multiply by the B1 genuine probability. The remaining mass goes to clutter. When no candidate qualifies, all genuine mass goes to new. This factorization holds B1 fixed and does not recalibrate clutter using appearance.

The training cup row contained 1,314 cup and 218 mug readings. All 1,502 true mug and 1,022 true bottle readings were unchanged. Color was available for 3,243 genuine readings, all correct. Color error outside this simulator remains unmeasured. Learned factors include 0.337 for cup/mug, 3.133 for green/green and 0.00285 for blue/green.

## Methods and outcomes

- s1_gate uses P1 spatial weights after S1 candidate filtering. s1_both adds learned label and color ratios to precisely that candidate set. The gate already uses appearance, so residual dependence is possible.
- spatial, label, color and both use a common radius-only candidate set. The last three add the indicated evidence to spatial weights.
- s1_hungarian reports actual global S1 choices as a reference. All other rows score local top choices which may conflict across detections. They are one-step predictions and do not measure long-run switches.
- A correct returning ID must link to the immediately preceding physical sighting. An overwritten or gated-out predecessor receives zero probability. A new physical identity should choose new. Brier is the sum of squared multiclass errors averaged over genuine detections. ECE uses ten equal-width top-confidence bins. Both are lower-is-better. These differ from B1's binary clutter metrics.

### Mixed holdout, 8,135 genuine detections

| Method | Accuracy | Wrong existing ID | False new | Brier | ECE | Correct replacement births |
|---|---:|---:|---:|---:|---:|---:|
| s1_gate | 81.12% | 548 | 988 | 0.3852 | 21.74% | 73/200 |
| s1_both | 88.04% | 904 | 69 | 0.2125 | 6.21% | 51/200 |
| spatial | 24.79% | 131 | 5987 | 0.6859 | 21.10% | 156/200 |
| label | 75.92% | 675 | 1284 | 0.4208 | 17.28% | 68/200 |
| color | 75.02% | 715 | 1317 | 0.4374 | 19.64% | 87/200 |
| both | 83.82% | 698 | 618 | 0.2649 | 10.65% | 97/200 |
| s1_hungarian | 90.62% | 609 | 154 | — | — | 77/200 |

### Transfer holdout, 6,116 genuine detections

| Method | Accuracy | Wrong existing ID | False new | Brier | ECE | Correct replacement births |
|---|---:|---:|---:|---:|---:|---:|
| s1_gate | 83.09% | 230 | 804 | 0.3902 | 25.80% | — |
| s1_both | 88.44% | 580 | 127 | 0.2343 | 9.30% | — |
| spatial | 53.06% | 393 | 2478 | 0.5579 | 5.92% | — |
| label | 83.36% | 400 | 618 | 0.3320 | 14.41% | — |
| color | 79.40% | 795 | 465 | 0.4122 | 25.01% | — |
| both | 86.69% | 534 | 280 | 0.2405 | 11.00% | — |
| s1_hungarian | 92.97% | 301 | 129 | — | — | — |

## Failure checks

S1 gating with both channels reduced false births from 988 to 69 relative to S1 gating with spatial scores alone, while wrong-track predictions rose from 548 to 904. Replacement births dropped from 73 to 51. The broad gate admitted more true predecessors but diluted the equal existing-track mass among more candidates. On partial observations the gated B2 variant selected 1,331 correct predecessors out of 1,590, compared with 1,357 for Hungarian.

On the recorded noisy L5 example, step 16, the broad variant assigned 33.46% to the shelf because its unseen label contributed neutral evidence. At step 18 it ranked new above the prior cup. With the S1 gate the original cup received 70.82% and 70.85% on those two steps. These are diagnostic probabilities, not ground truth. Revisit unseen-category handling, replacement priors and duplicate use of color before any deployment.
