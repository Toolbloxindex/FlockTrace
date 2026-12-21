# Can the radio put the names back?

Consider a frame containing all three or four tagged zebra finches. The camera has their poses, but the order is unknown. A four-antenna receiver reports a vector of measurements for each transmitter. Given one calibration day with identities, can we recover the assignment on other days? A success requires **every assignment in that frame** to be correct.

A frame here is the central index in a released call interval. There is no continuous tracking test, caller prediction, or recognition of a never-calibrated bird. These are familiar flocks and their original enclosures. Test recordings have previously been used for acoustic studies, timing and archive checks. Some have been used in camera, color and body studies. The radio-matching outcomes on the test dates have been withheld. Only the identity order in the released visual tracks, subject to the limitations below, will be used as reference.

## Development and calibration

The [BirdPark apparatus](https://doi.org/10.7717/peerj.20203) records FM signals from individual transmitters. The [data dictionary](https://huggingface.co/datasets/songbirdini/v33da/blob/d8c4d256864474d1d58810c25ac9c9c4b01d8db2/README.md) defines the measured rotated angles and powers. Camera order is based on backpack colors and review according to [Basha et al., Appendix B.4](https://arxiv.org/pdf/2610.38109#page=17). We treat these as instrument readouts and visual tracks. We make no claim of independent biological identification, ranging by antenna geometry, or operation through prolonged occlusion.

A [co-movement test](RESULTS.md) fixes the zero-based mapping from radio channel to camera track. Calibrate each group using only the first date, including its paired observations, in that order. Evaluate all later eligible clips without adjusting the mappings. Exclude no clips based on signal quality, pose confidence, coincidence with training perches or results. Report each group separately.

| BP | Calibration bank | Fixed order | Test dates | Role |
|---|---|---|---|---|
| 01 | July 31, 2021 | 0123 | August 2–8 | Pilot |
| 01 | Same | 0123 | August 9 | Separate adverse check |
| 02 | May 24, 2022 | 012 | May 25–26 | Confirmation |
| 05 | July 10, 2023 | 0132 | July 11–12 | Confirmation |

The August 9 adverse check is fixed here because earlier [on-body tests](../motion/RESULTS.md) detected extensive flat channels. Report it even if it fails. Include the pooled August 2–9 rate for context. Nothing on that date enters selection. The first-day banks do not contain caller labels. Auxiliary **visual identities on the calibration day are required**. The design assumes a tag remains on the same bird in the same radio environment.

July 31 BP01 supplies all neural training examples. August 1 in BP01 is development only. On 1,582 development observations, the final three-network joint method matched 1,439 scenes. A conventional boosted tree matched 1,431, the best single-signal network matched 1,347 and the strongest posture-only model matched 725. These results motivated retaining the tree and separating the utility and model comparisons.

## Fixed recipe

1. Read the central frame at index floor(length/2). Sort the anonymous visual candidates lexicographically by backpack x, y and z. An independent random reordering of the input tracks must leave each sorted test table identical. Use only position, the unit vectors toward head and tail base, each transmitter's four baseband powers divided by six and the real and imaginary parts of the six pairwise unit-phase differences. The full skeleton is available only to camera controls. No camera colors, caller, sound, frequency, names, time of day or recording identifier is a primary model input.
2. For each transmitter, find the 16 closest calibration entries to its new radio vector. For each candidate do the reverse lookup in pose space, concatenating xyz divided by 110 mm with the direction vectors divided by 0.8. [Compute](lookup.py) 16 nonnegative discrepancy and direction features per neighbor and direction. Keep absolute and relative distance, bearing change and horizontal and vertical discrepancies. A [shared network](neighborhoods.py) reduces each neighborhood by mean, maximum and first neighbor. It scores each potential match using both directions, the pair embedding and row and column means. There are 11,201 fitted parameters. The network has no learned track or transmitter indices.
3. During training, form six folds by recording on BP01 July 31. Each lookup excludes its entire fold. Minimize a mixture of full-permutation and per-row and per-column losses. [Three seeds](train.lock.json) per signal family have already been [fit on a T4](models/summary.json), 280 updates each. Use the same weights in all groups. Average the three joint models' raw scores. For each scene, maximize the sum over all bijections. Exact ties choose the final permutation in lexicographic order. The gap to second place is a ranking diagnostic.
4. Save the [forecasts](forecast.py) and seal their hashes before deriving the test permutation keys. For evaluation only, join each anonymous coordinate back to the original visual track coordinate and apply the fixed mapping. Recompute the [movement score](associate.py) for each date as a separate check, without changing its registered ordering.

## Controls

Each method makes one bijection per scene. There are 32 comparators, including two identical tree predictions on the pilot because the source and local banks coincide.

* **Without synchronized radio.** Two camera density scores use 24 nearest neighbors in position or pose. Two extra-trees classifiers use location or the full marker geometry, and a boosted tree uses the latter. With the full joint network, roll the complete set of radio readings by half a recording in metadata order, or sort by recording and roll by half a day. The within-recording control retains singletons. The half-day roll can also retain a source file when it dominates a day.
* **With synchronized radio.** Separate power-only and phase-only networks use the matched architecture and fitting budget. For each of power, phase and both, try nearest position and spatial and orientation-aware kernel sums with 4, 16 and 64 neighbors. Two stronger [gradient-boosted trees](rivals.py) learn the correspondence from summaries of the same bidirectional neighborhoods, including competition across candidates. One is trained on BP01, the other on the target calibration bank. The latter is allowed to adapt to its group.
* **Diagnostics.** Report the per-transmitter match rate, performance at nearest inter-bird distance below 100 mm, and the halves ordered by the assignment gap. Evaluate radio alone as a position predictor using the nearest calibration coordinate and the componentwise median of five neighbors, with the calibration median as a fixed control. There is no registered location claim here.

## Decision rule

Score every scene, with no abstention. For paired differences, resample entire recording files with replacement 20,000 times within a group, seeded by 5764481 plus group number. In each draw select the strongest overall comparator in the named family anew, weighting scenes equally, and repeat with equal recording weights. Report 2.5% and 97.5% percentiles. They measure recording sensitivity conditional on these days and birds. They do not measure variation across species, dates or rooms.

Each group needs 800 scenes and 14 recording sources. The **synchronized association** decision requires all of the following.

* At least 70% full assignments and 82% individual transmitter matches.
* At least a 20 percentage point advantage in full assignments over the strongest of the seven controls without synchronized radio, and positive lower paired limits under both weighting choices.
* More correct scenes than that strongest pooled control on a strict majority of dates.
* The original motion map must win on every test date.

A **separate neural superiority** claim requires all the above and at least four percentage points over the strongest of *all* 32 alternatives with both lower limits positive. This is deliberately demanding given the development tie. For either claim, both confirmation groups must pass independently after the pilot. Insufficient coverage or structural failure means inconclusive. A miss on a numerical criterion stops the corresponding claim. No method is selected on test data. Report full failures, including the adverse date regardless of its coverage.

The data, input tables and derived outcomes use [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2), Maris Basha and coauthors, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
