# Independent review of the sound-only forecasts

**The pilot passes its rule. The transfer fails.** I regraded the saved proposals from the released time metadata and selected raw pose records. I knew the pilot headline when I started. No study module was invoked. The scoring reproduction is separate from the exploratory checks below.

## Locked evaluation

Twelve ranked guesses are charged per window. A hit needs a timestamp inside the closed interval, no grace, and Euclidean distance at most 75 mm to the caller's coordinatewise median beak. Maximum-cardinality matching assigns a guess and a target at most once in a window. None of the selected target intervals intersect one another within any source. No strict proposal can serve two targets. Multiple guesses can serve one, so counting successful guesses would still be wrong.

| Measure | BP01 pilot | BP02 transfer |
|---|---:|---:|
| Calls, recordings, windows | 524, 26, 158 | 1,820, 113, 631 |
| Learned proposal hits | 305 (58.21%) | 439 (24.12%) |
| Best of 25 primary rivals | 266 | 433 |
| Lead in percentage points, paired 95% interval | +7.44 [0.96, 13.56] | +0.33 [−2.33, 2.72] |
| Equal-recording lead | +6.90 [−2.33, 15.76] | +0.99 [−3.38, 5.17] |
| Lead over best of all 35 | +0.76 [−2.37, 2.03] | −1.70 [−4.16, 0.40] |
| Time alone, model vs best principal | 429 vs 425 | 1,319 vs 1,301 |
| Strict hits with six guesses | 183 vs 167 | 275 vs 290 |
| Strict hits with three guesses | 97 vs 88 | 161 vs 172 |
| 150 mm without grace | 362 vs 331 | 800 vs 837 |
| 150 mm with ±20 ms | 362 vs 331 | 816 vs 853 |

`delayed_posterior` and `boost_posterior` tie in the pilot. The first is listed earlier in the grading order. On BP02, `boost_posterior` leads the primary controls. The model alone recovers 174 BP02 calls, the rival alone 168. The best hybrids are `boost_field` in the pilot (301) and `learn_posterior` on BP02 (470). The pilot offers little evidence for needing the learned timing component. The transfer misses the accuracy, margin, positive lower bound and shifted-time checks. The time shift costs only 14.73 points in BP02 against a required 20.

Intervals resample whole recordings 20,000 times with replacement, paired across all methods, seed 433109, and reselect the rival within each draw. Equal recording weight requires a positive point estimate. Each study has only three dates. Daily model vs primary counts are 106/90, 199/182, 0/0 and 184/200, 156/144, 99/92 respectively. The pilot's last date contributes only eight calls. Its largest recording contributes 104. Omitting any one pilot recording gives a lead from 5.53 to 8.37 points. The analogous BP02 range is −0.23 to +0.72. No bootstrap here estimates variation across new flocks.

### Cross-checks

* The exact-path and experiment filter found all 2,344 unique selected ordinary rows, with finite poses, consistent distinct names and colors per slot in each flock, and disjoint names across flocks. Every selected filename index, including the 789 anchors, equals `(floor(47a) + floor(47b)) // 2` for interval endpoints in seconds. Every target frame count equals `floor(47b) − floor(47a) + 3`. These are empirical association checks.
* The committed origins differ by at most one audio sample from the nominal available lead-in. I used the supplied origins and 256-sample steps at 24,414.0625 Hz. I did not reconstruct waveform alignment or inference. I checked the nearest anchor among selected windows, the gap, duration, coverage, candidate timing equality across locators, separation and grid bounds. I cannot verify omitted labels, excluded anchors or selection completeness from the restricted input.
* All 608 aggregate scores, 29,982 window counts, 20 reported intervals and decision checks agree. The reported labels agree to rounding. One BP02 winner uses a different valid proposal from my first admissible rank, with the same hit. The study's result key `broad` includes the 20 ms grace. In this directory `variants.broad` means 150 mm alone and `variants.grace` adds 20 ms.

## Exploratory stress tests

About 26% of the summed waveform duration is repeated. 167 pilot and 647 BP02 targets are fully visible in multiple selected windows. Each is scored only on its assigned window. Earliest-finish selection of nonoverlapping windows gives 227 vs 203 of 385 in the pilot (lead interval −0.83 to 14.51 points) and 305 vs 301 of 1,256 on BP02 (−3.06 to 3.29). Considering only targets visible once gives 213 vs 190 of 357 and 292 vs 286 of 1,173. The pilot point advantage persists with less precision. These enriched windows and sparse labels cannot establish false alarm rates, identification or continuous-stream performance.

Shifting all timestamps by one sample either way leaves the primary counts unchanged. A whole proposal step earlier gives 305 vs 266 and 426 vs 426. Removing the first and last frame from each median gives 306 vs 266 and 439 vs 433. Only 29 BP02 beaks are outside the grid box, all within 75 mm.

### Where transfer breaks

Time coverage falls from 81.9% to 72.5%. Among time-covered targets the fraction localized falls from 305/429 to 439/1,319. Median error of the highest-ranked in-call guess rises from 49.4 to 115.2 mm. These conditional error summaries exclude untimed calls.

* In the region x ≥ 800 and y ≥ −1,250 mm, the pilot has just 10 targets. BP02 has 554 across 61 recordings. The learned field recovers 41 of the 388 timed calls there, with median error 317 mm. Changing only the locator to `learn_window` yields 94 hits and 127 mm, though it loses overall (406 vs 439). In x < 800 and y < −1,250 mm the learned field gets 241 of 509 timed calls with median error 81 mm. These are exploratory cuts.
* Matching pilot and BP02 targets by **true position alone**, maximizing the number within 75 mm and then minimizing total distance, gives 509 disjoint pairs, median separation 31.4 mm. The pilot gets 297 hits vs 188 in BP02. Among 306 pairs with both calls timed, the counts remain 220 vs 151. Even a 25 mm pairing gives 160 vs 113 hits across 265 pairs. Matching changes the population and cannot adjust for acoustics, birds or date.

### Could a shared coordinate correction suffice?

With the 12 guesses and times fixed, BP02 needs 819 hits to reach 45%. Every in-call alternative is allowed. The following bounds even permit choosing corrections after seeing the answers.

| Correction | Common across BP02 | Separate by date | Separate by recording |
|---|---:|---:|---:|
| Translation, exact best | 510 | 524 | 710 |
| Rigid motion including reflections, upper bound | 602 | 623 | 869 |
| Any nonexpanding map, upper bound | 644 | 685 | 972 |
| Any 1.5-Lipschitz map, upper bound | 807 | 831 | 1,076 |

A common translation of (−7.854, 17.425, −14.769) mm attains 510. Each candidate allows a closed ball of radius 75 mm centered at truth minus prediction in translation space. `position.py` subdivides boxes covering all balls, counting distinct target IDs whose balls can touch a box. It uses integer micrometers after rounding the centers, expanding the radius by 1 µm for upper bounds and shrinking it by 1 µm for midpoint witnesses. Every rounded center moves less than 1 µm. Upper and attained counts coincide in every group. A simpler offset estimated by the first day's componentwise median error gives 253 vs 255 uncorrected hits on later BP02 dates.

For two proposals with separation p and reference separation d, simultaneous success requires |d − p| ≤ 150 mm for a rigid transform, or d ≤ Lp + 150 mm for an L-Lipschitz map. `rigid.py` groups proposals so each pair in a group either shares a target or violates the necessary inequality. Thus at most one hit per group is possible. Coloring is heuristic. Every conflicting pair within every group is verified with exact rational arithmetic on the stored coordinates. An upper bound above 819 is inconclusive. The bounds concern coordinate-only remapping of saved guesses. Different audio calibration, retraining or signal-dependent prediction remains untested.

## Replay

Run `python -B replay.py [FlockTrace_root]` with Python, NumPy, SciPy and PyArrow, tested on 3.12.14, 2.5.5, 1.18.1 and 26.0.1 respectively. The root is found automatically if this folder is copied to `FlockTrace/reviewfield` or kept at its original relative location. Keep original manifest and packet bytes. The local `stream` inputs and `cache/ordinary` shards named in `stream/main.json` must be available. The reviewer checks the forecast digests and ordinary shard sizes, using filtered columns for selected rows. It does not rehash entire ordinary shards or validate Git history. It replaces only the six JSON summaries here. Use `agreement.json` for score comparisons, `inventory.json` for coverage, `scores.json` for controls and intervals, `sensitivity.json` for subsets and contrasts, and `position.json` and `space.json` for geometry.

This directory contains original analysis and aggregates derived from [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2) and [V33DA++](https://huggingface.co/datasets/songbirdini/v33da_pp/tree/bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7), Maris Basha and coauthors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No raw tracks or audio included.
