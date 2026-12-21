# Independent replay of radio-to-pose relinking

**Verdict.** The frozen rule passes for matching familiar tags to the complete set of anonymous poses at one call center in the original enclosure. It fails for neural superiority. The most useful distinction is between reacquiring a lost order and maintaining an order that is already mostly known. Previous observations give much stronger competition in the latter setting.

## Frozen tests

Full matches require every tag to be correct. The control is the strongest of the seven registered alternatives without synchronized radio. Intervals below are paired 95% recording resampling intervals for differences in percentage points. The best comparator is selected again in each of 20,000 draws. All values use scene weighting here.

| Panel | Files | Full matches | Rate | Per tag | Control | Gain vs control [interval] | Gain vs all [interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| BP01 pilot | 433 | 10,876/11,883 | 91.53% | 95.46% | 48.93% | 42.60 [38.06, 47.59] | 0.59 [−0.54, 2.10] |
| BP01 adverse date | 13 | 518/559 | 92.67% | 96.11% | 40.97% | 51.70 [37.82, 57.46] | −0.36 [−4.66, 3.99] |
| BP02 confirmation | 111 | 7,010/7,122 | 98.43% | 98.95% | 76.38% | 22.04 [18.77, 25.77] | −0.17 [−0.42, 0.02] |
| BP05 confirmation | 136 | 3,452/3,800 | 90.84% | 95.13% | 65.74% | 25.11 [20.30, 30.44] | −0.95 [−2.04, 0.16] |

The boosted visual skeleton model wins among the seven. A boosted radio/vision tree wins among all alternatives on each panel. BP01 source and local trees coincide. The adverse day misses the size requirement on both counts. Including it gives BP01 11,394/12,442 (91.58%). The registered 20-point requirement concerns the point estimate. The lower limit in BP02 is below 20. Both positive-lower-limit tests pass. Equal-recording gains vs the seven are 43.21, 46.02, 23.83 and 28.21 points in table order. Removing any one file leaves the minimum scene-weighted gain in the main three panels at 41.84, 21.27 and 23.80 points respectively.

The camera order after sorting was exactly recoverable for all test rows. A direct rank correlation between mean visual step and radio step, computed with sine chords of phase differences, yields the recorded maps 0123, 012 and 0132 on all test dates. This corroborates the correspondence with the released tracks. It does not independently establish biological identity or exclude dependence in upstream tracking. No caller, color, name, sex, sound, image or behavior label entered the review. The anonymous input archive also stores fields the primary method does not need, including other radio channels, the full skeleton and recording identifiers. The replay recovers joint predictions from only the specified pose features, phase differences and powers plus the labeled first-day bank. Sorting after random input permutations reproduces the supplied table. Relabeling both sides on sample batches preserves pair scores within floating-point tolerance.

## Exploratory temporal challenge

Order clips by the numeric suffix of their audio paths within each recording. Omit the first when a previous observation is needed. Substitute the previous radio vector while keeping current poses, or take the previous predicted assignment and minimize total Euclidean displacement to the current poses. The latter gets radio at the previous observation and does a single step without a refresh. It assumes no intervening observations. An oracle version is given the true previous visual identities. No trajectory is rolled forward recursively.

| Panel | Repeats | Current | Previous radio | Previous prediction carried | Perfect prior carried | Current minus prediction carried [interval], pp |
|---|---:|---:|---:|---:|---:|---:|
| BP01 pilot | 11,450 | 91.62% | 79.07% | 86.62% | 94.27% | 5.00 [4.20, 6.01] |
| BP01 adverse | 546 | 93.04% | 84.43% | 88.10% | 95.05% | 4.95 [3.17, 8.04] |
| BP02 | 7,011 | 98.43% | 91.57% | 95.28% | 96.36% | 3.15 [2.55, 3.88] |
| BP05 | 3,664 | 90.97% | 71.59% | 78.85% | 85.78% | 12.12 [10.31, 14.32] |

These exploratory paired intervals use 10,000 whole-file draws. The previous observation supplies substantial information. A 20-point benefit over a realistic tracker does not follow. Conversely, keeping just the first observation per file yields 385/433, 109/111 and 119/136 full matches against 195, 77 and 84 for the strongest registered control in the pilot, BP02 and BP05. This supports a role when recent identities are unavailable.

Adjacent pairs in those three panels share at least one identical raw frame in 1,898, 918 and 349 cases, matching all 3D keypoints plus two radio fields. There are at most three shared frames. Just one current center in BP02 appears anywhere inside its predecessor. No checked test frame occurs in a calibration clip by this fingerprint. No center xyz or transformed joint radio vector repeats exactly within a panel or matches its calibration bank. The filename gap often disagrees with offsets inferred from shared frames, so it is only an approximate order and spacing proxy. All pairs with shared frames gave a positive center lag. No absolute clock conversion was attempted.

* At suffix gaps under 10, excluding pairs sharing a frame, current vs carried prediction scores 90.87% vs 89.96% (986 observations), 98.97% vs 98.97% (1,069), and 89.55% vs 89.77% (440).
* With at least one matched tag moving 100 mm or more from the preceding observation, current vs carried scores 91.83% vs 66.88% (2,313), 96.75% vs 78.64% (1,231) and 90.08% vs 52.29% (1,199). This split requires the reference assignments. It is an explanation of the result, unsuitable for triggering reacquisition in deployment.

## Spatial and identity limits

In 9,310/11,883 pilot scenes, 6,550/7,122 BP02 scenes and 3,392/3,800 BP05 scenes every candidate lies within 25 mm of some calibration coordinate. Only 62, 3 and 5 scenes have at least two candidates at least 50 mm from all calibration coordinates. A single unusual position can be solved by elimination. The sample offers scant evidence of spatial extrapolation.

Under 50 mm minimum pair separation, exact success falls to 1,602/1,885, 21/23 and 295/376. Swapping the closest pair alone accounts for 431/1,007, 73/112 and 160/348 errors overall. On the lowest tenth by joint assignment gap in BP05 the boosted camera control gets 219/380 and joint gets 209/380. This post hoc observation supplies no validated abstention rule.

These are call-conditioned scenes on familiar dates, with a known correspondence and equal numbers of visible poses and live tags. No missing or extra candidate, tag replacement, sex-based confound, unseen bird, new room, independent frame clock or long-term tracking outcome is resolved. Recording resampling conditions on these dates, environments and individuals. The temporal and spatial subgroups are exploratory, without multiplicity adjustments.

## Offline replay

From FlockTrace with the radio archives, source files and ordinary V33DA Parquet shards in place, run

```sh
python -B reviewtrack/replay.py
```

The script also accepts the project root as a positional argument. It sets single-thread numerical limits internally. Tested components used Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, PyArrow 26.0.1, scikit-learn 1.10.0 and threadpoolctl. No Torch, network, GPU or study imports. The script rewrites aggregate JSON files in its own directory. Keep the existing inputs.json for the pin check. Minor floating-point variation is expected across libraries. The assertions require identical decisions.

1. `audit.py` checks source and archive bindings inside radio against the locks, reconstructs all 32,043 included records and daily reference keys from the raw metadata, and scores the released neural weights with NumPy. Exhaustive blockwise distances replace the search trees. Joint scores differ by at most 1.91e−6 and assignment gaps by at most 3.96e−6. No tested neighbor ties or joint assignment ties occurred. Half-day rolls always change file. Within-file rolls retain 134, 0, 4 and 8 singleton scenes in table order.
2. `trees.py` re-creates the recording-disjoint six-fold calibration designs, reproduces the nine individual model calibration hit counts and refits the camera and multimodal tree rivals. BP01 folds have 8 to 718 scenes. These folds isolate lookup neighbors, not fitted network weights. Calibration hits are in-sample training diagnostics.
3. `score.py` compares all fields of the four registered reports, including date and subset tables, position summaries, both weighting schemes and decisions. `overlap.py` checks shared frames. `networks.json` and `trees.json` together record zero discrepancies across 33 × 23,364 full assignments. `metrics.json` contains the independent summary and exploratory challenges.

This check used visible study definitions and outcomes. It is independent implementation of inference and grading, without a new training run for the neural weights or an audit of historical access, external source locks or upstream annotation.

Derived from [V33DA, Maris Basha and coauthors](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This directory adds original code and aggregate analyses. No raw records are included.
