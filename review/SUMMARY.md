# Independent BP01 falsification audit

**The pilot passes for call-weighted attribution with supplied boundaries, four familiar birds and one room.** The margin depends on the weighting. The evidence does not establish detection, generalization to new birds, recovery of every caller in a mixture, or the need for dynamic motion and interference cancellation.

## What reproduced

The audit used the original BP01 subset of [V33DA++ by Basha et al.](https://huggingface.co/datasets/songbirdini/v33da_pp/tree/bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7/overlap), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [reference loader](https://github.com/marisbasha/v33da/blob/119b59088cba9b4b873a081152d7bb8bacb21f65/v33da/data/dataset.py) is the source credited by FlockTrace for geometry and sampling conventions. The scripts use the pilot's frozen weights and calibration, independent NumPy/SciPy feature extraction and inference, and derived diagnostics. The original methods and scores were visible during review. All sensitivity tests are exploratory.

- The 1,584 / 170 / 330 rows split by date and 109 / 19 / 29 recording stems reproduced. Manifest hashes and pilot audio order matched. No common recording names, media paths, complete clips, exact pose frames or long exact microphone runs were found across the relevant splits. For microphone segments the check compares pilot with all other rows. It would catch any byte-identical five-channel segment of at least 127 samples at any integer lag. It cannot catch arbitrary filtering or retiming.
- Each of six neural components and four phase controls gave the same decisions as stored, with maximum neural logit discrepancy 3.46 × 10⁻⁶. The smallest top-two ensemble gap, 0.02045, exceeds twice the combined numerical discrepancy bound. This verifies 330 decisions from microphone and pose inputs. Training, calibration fitting, original tabular model fitting and the sequence of first label access were not independently replayed. File hashes alone cannot establish chronology.
- **289/330 versus 268/330** for matched tabular, a gain of **6.36 percentage points**. Both correct 261, ensemble alone 28, matched alone 7, both wrong 34. Of 41 ensemble errors, 25 selected an intersecting annotated rival. Matched made 44 such selections among 62 errors. The ablation does not establish a benefit from the extra interference-suppression features. Tile minus without is −1.52 points with paired interval [−4.74, +1.22].

## Simultaneity and labels

Every focal slot consistently maps to one name and color. The focal interval appears in the detailed list for every row. The compact caller set differs from the detailed color set in 64 train, 16 tuning and 10 pilot rows. Requiring agreement for each counted rival leaves 283 positives, compared with 285 using detailed timing. The union of detailed annotations throughout each recording does not add any covered duration. Rounding boundaries to milliseconds leaves the positive and 20 ms counts unchanged.

| Target condition | Rows | Ensemble | Matched |
|---|---:|---:|---:|
| Positive intersection with a distinct caller | 285 | 87.37% | 80.70% |
| At least one such intersection ≥20 ms | 250 | 88.00% | 81.60% |
| At least half the target covered by other calls | 201 | 88.56% | 80.10% |
| Entire target covered by other calls | 77 | 85.71% | 76.62% |

These rows are nested or overlapping subsets. Of the 45 other targets, 30 have a nearby caller and 15 lack a listed distinct caller. Only 15 pairs of separately scored focal calls overlap one another, covering 29 distinct rows. Both methods got both targets right on 12 of 15 pairs. On those 29 rows the model scored 24 and matched scored 25. Just four targets have a rival with both boundaries within 20 ms. Complete coverage can still leave informative timing differences.

All 21 pairs of scored crops with at least 1 ms shared time had identical overlapping microphone and accelerometer samples at a lag within one sample of the annotation. All pilot poses were finite. Recording-level grouping matters because within-recording repetition is real.

## Uncertainty and shortcuts

The locked 20,000 recording resamples with comparator reselection reproduce [3.33, 9.40] percentage points. An independent resampler gives [3.33, 9.44]. Removing any one recording leaves [5.47, 7.29] points. The ensemble beats, ties and loses to fixed matched on 13, 14 and 2 recordings. Row, crop-cluster and one-second bout resampling retain positive lower limits. **With equal weight per recording**, accuracy is 76.29% and the margin is only 1.60 points [−7.64, 7.96], using the same recording draws. Seven recordings have just one row and the largest has 58. August 7 and 8 supply 127 and 202 calls. Both favor the model. August 9 supplies only one call, which it misses. Equal weight across birds gives 82.37% and +5.51 points.

- Keeping microphone data fixed and replacing each pose sequence by its temporal median changes only 2 spectral decisions, from 291 to 289 correct. Deranging poses gives 106. Removing 5 ms of audio from both ends gives 286. Removing both 10 ms margins gives 267. These tests use the spectral subensemble and leave the original pose time grid intact. Timing perturbations therefore also change alignment. The locked full-model audio derangement and reversed-channel controls give 119 and 95 correct.
- A training-only ExtraTrees identity classifier using duration and pose-frame count scores 167/330. Adding simple per-microphone spectra raises this to **250/330** without pose coordinates. It predicts fixed identity slots and is a shortcut diagnostic. Familiar voices or habitual positions may carry substantial information.
- Whole-clip on-body band energy picks the target in 237/330. A 450–1200 Hz bandpass with a 3 ms guard, restricted to at least 20 ms of annotated solo time, gives 182/198, including 18/21 model errors. Dividing central band power by geometric mean power in the 2–9 ms flanks before and after the call gives 294/330, including 72/77 completely covered calls. Labels may themselves depend on the sensors. This is a consistency check with informative boundaries.
- No clear fixed-delay pickup signature emerged between apparently inactive sensors and microphones. Maximum absolute average phase-normalized correlation over ±64 samples was 0.01385 in 375–9200 Hz and 0.01802 in 6500–9200 Hz. Stem sign flips gave upper-tail fractions 0.327 and 0.882. Unlisted calls, active-sensor leakage and nonlinear pickup remain possible. No body channel enters the independent model computations.

## Offline replay

Run `python -B run.py ..` from this folder against the pinned checkout and local cache. Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0 and PyArrow 26.0.1 were used. Every Parquet row access filters experiment to juvExpBP01 before decoding the arrays. The scripts run serially and save inventory.json, contrast.json, signals.json, replay.json and delay.json. No raw records or model weights are redistributed here.
