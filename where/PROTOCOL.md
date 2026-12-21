# Can we locate a transmitter with the cameras covered?

A [BirdPark apparatus paper](https://doi.org/10.7717/peerj.20203) describes a multi-antenna receiver in a chamber comparable in size to the radio wavelength. The authors suggest using relative phase to estimate location. We test that proposal with a learned lookup from a single radio sample to an existing **backpack**, calibrated for one day in the original aviary. Each tag is known. There is no camera information, call label, sound, date, recent path or other bird's signal in the input to the estimator.

## Timing and provenance

The [ordinary V33DA record](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2) and the [overlap companion](https://huggingface.co/datasets/songbirdini/v33da_pp/tree/bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7/overlap) by Maris Basha and coauthors supply the measurements, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The release includes the derived eight-channel inputs, backpack coordinates, learned weights, point estimates, reader code and comparisons. The [movement study](../radio/RESULTS.md) fixes transmitter order against the visual tracks. The reference is the released triangulation of keypoint 2, in millimetres. Tracking and instrument errors can affect the apparent distance.

The [assignment study](../radio/ASSIGNMENT.md) already used the same ordinary scenes, their visual positions and simultaneous radio signals. It reported exploratory distance errors for a nearest-neighbor estimator calibrated on clip centers. Acoustic work already used the companion recordings. The new comparison is blind to **new model outcomes**, with separate forecast and scoring paths. These observations are familiar. No result here establishes performance in new rooms, on untagged birds, or over uninterrupted video.

In development we used August 2 of BP01 and examined a six-day, top-camera projection fit as well as a one-day 3D fit. The latter reached 5,324 of 8,404 locations within 50 mm and a median of 28.7 mm, but its 90th percentile exceeded 292 mm. No development date is used for testing.

## Fixed design

| Group | Calibration | Ordinary test | Scenes | Files | Overlap scenes |
|:--|:--|:--|--:|--:|--:|
| BP01 | July 31, 2021 | August 7–9 | 3,338 | 132 | 330 |
| BP02 | May 24, 2022 | May 25–26 | 7,122 | 111 | 1,013 |
| BP05 | July 10, 2023 | July 11–12 | 3,800 | 136 | 22 |

The dates include August 9 despite earlier concerns about the separate on-body audio. Use every frame on the calibration date within the supplied clips. At test time take the integer midpoint of each window, with the later center used for even lengths. Treat each recording file as the resampling unit and all tags in one scene as repeated observations. Separate flocks have separate fits. Overlap scenes are a stress check only, with possible shared recording files, dense repeated events, and very few BP05 examples.

Use the real and imaginary parts of the six pairwise unit phase differences and four received powers scaled by 6 dB, with a transmitter indicator. The [model](locate.py) is a four-block residual network with 128 hidden units. It estimates a distribution over 384 data-derived 3D centers. Choose the node with greatest nearby support using a Gaussian kernel of width 32 mm, then compute a weighted local center. Position targets use a 14 mm Gaussian. Average two seeds at the probability level. Fit separate power and phase ablations with the same architecture and optimization cost. Weights are fitted at single precision and archived at half precision before scoring.

Compare to ten conventional radio predictors, all fitted independently by tag on the same first date. Use the nearest match, median of five, three weighted local modes, a standardized mode, the mean, median and local mode of 96 randomized regression trees, and 150-step absolute-error boosting on each coordinate. Also measure a training median per tag, a half-list rotation within date, and a one-tag cyclic permutation of the inputs before inference. No optical or social cue is available to any method.

## Decision rule

Count Euclidean errors up to and including **50 mm**. This tolerance was selected to distinguish meaningful differences inside an enclosure. It has no biological interpretation. For each ordinary group separately require

* at least 60 recording files and at least 55% of locations within tolerance
* at least a three percentage point advantage over the best of ten conventional radio estimators
* positive lower limit of a 95% paired percentile interval from 20,000 file resamples, reselecting the best comparator each time
* a lead on each date against that group's best aggregate comparator
* at least ten percentage points over each of the three negative controls.

BP01 is the pilot. If it passes, both BP02 and BP05 must independently pass before claiming a cross-group advantage. If the pilot fails, score the two already frozen additional groups descriptively and keep the verdict negative. A percentage gain means a difference in hit rates. Paired intervals describe only the observed files. Few dates and familiar perches sharply limit extrapolation.

Report median, mean and upper-tail error, counts beyond 250 mm, individual device performance and equal-file weighting too. Stratify by distance to the nearest calibration point of that transmitter. For a selective diagnostic, retain the top 10%, 25%, 50%, 75% and 90% by model mass within 50 mm of its own forecast. Rank ties in table order. These comparisons cannot rescue the primary decision. The model mass is a ranking signal with no guarantee of calibrated uncertainty.
