# Independent review of the frozen calibration

**BP01 and BP02 pass. BP05 stops the three-group claim.** The strongest operational evidence is that adapting the delay model improves attribution over the nominal array on BP01 and BP02. Only BP02 meets the additional registered rule for changing coordinates beyond the tested clock corrections. The experiment does not establish a need to refit coordinates each time the same array is used.

## Reproduction

The audit reconstructed all 48,422 primary candidate scores on 13,063 test calls using frozen parameters. It formed normalized lag curves from the two compact integer tables, applied an independent Gaussian kernel, computed all ten path-delay differences and interpolated them using cubic Hermite basis weights. The largest absolute discrepancy was below 3.1 × 10⁻⁹. The smallest winning margin exceeded 1.4 × 10⁻⁶.

All 479,501 stored caller choices checked out. These checks include newly computed physical, clock, fixed-geometry, reversed, shuffled, foreign and uniform alternatives. For the ten precomputed full-precision controls the audit used the compact input columns. It computed the neural choices from the stored neural scores. It did not independently train the neural network, fit the frozen configurations, or recover raw microphones and tracks. No study module was invoked.

The compact test and calibration panels are disjoint by recording, with 512 earlier-date calibration calls each. Row counts, missing-path counts and forecast hashes agree. The audit cannot establish the history of the seals, earlier exclusion lists, or whether the supplied caller slots are correct. All labels were used unchanged.

| Group | Frozen rule | Best nominal | Lead, points [95%] | Best clock | Lead, points [95%] |
|---|---:|---:|---:|---:|---:|
| BP01 | 6,237/8,307 | 4,720 | +18.26 [15.40, 20.77] | 6,197 | +0.48 [−0.39, 1.18] |
| BP02 | 3,349/3,830 | 2,858 | +12.82 [10.02, 15.90] | 3,188 | +4.20 [2.17, 6.10] |
| BP05 | 745/926 | 857 | −12.10 [−19.14, −3.63] | 725 | +2.16 [−1.50, 3.30] |

Nominal winners were `fixed_peak2`, `central10` and `slot_2`. Clock winners were `offset_smooth3`, `offset_peak3` and `offset_peak5`. The table weights each call equally. Each interval resamples whole recordings 20,000 times using seed 952731 plus group number and reselects the rival on every draw. Equal-recording nominal leads are +18.31, +15.37 and −11.13 points. All six registered family comparisons agree under both weightings, as do the accuracy intervals, confidence cuts, per-day, per-slot and availability counts and every decision check.

## Dependence and imbalance

| Weighting, accuracy in percent | BP01 | BP02 | BP05 |
|---|---:|---:|---:|
| Calls | 75.08 | 87.44 | 80.45 |
| Recordings | 76.17 | 86.97 | 75.25 |
| Dates | 71.61 | 87.65 | 80.60 |
| Observed slots | 75.47 | 87.97 | 68.02 |
| Dates, then observed slots within each date | 71.05 | 88.08 | 76.60 |

Equal group weighting gives 80.99% accuracy. A pooled mean cannot repair a failed stratum. The following sensitivity analyses are exploratory.

* **BP01** wins eight of nine dates. On August 9 all 519 supplied labels across 12 recordings are slot 0. Predictions by slot were 31, 18, 93 and 377. The median score gap that day was 0.071, within the 0.050–0.073 range of the other dates. Confidence alone would not flag this breakdown. Omitting that day gives 79.69% accuracy. Resampling whole dates with equal date weights gives a broad 54.71–80.97% range. The primary file-resampled accuracy interval is 70.14–79.29%. The anomalous day merits provenance review. These predictions cannot determine the correct labels.
* **BP02** wins both dates. Omitting any one file leaves the lead over the best nominal rule between 12.25 and 13.25 points. Two dates give little evidence about future day-to-day variation.
* **BP05** loses both dates to a constant slot. Slot counts are 66, 0, 857 and 3. Removing one recording at a time gives macro recalls from 56.11% to 74.12%. The three calls of slot 3 come from three files on one date, with one correct. The nominal deficit survives every file deletion. Against only nonconstant nominal rules the primary leads by 13.93 points, but removing the constant after seeing the results is inadmissible.

The slot-2 win is achievable without test labels. As a post-hoc check, take the most frequent prediction on each group's *unlabeled calibration calls* as a constant for all future calls. BP05 has first-day predicted counts 153, 19, 282 and 58. Slot 2 then scores 857/926. This assumes consistent ordering and sacrifices all minority recall. It performs poorly in the other two groups.

## Simpler alternatives

| Correct calls | BP01 | BP02 | BP05 |
|---|---:|---:|---:|
| Frozen primary | 6,237 | 3,349 | 745 |
| Uniform fitting objective | 6,236 | 3,351 | 738 |
| Mean of two foreign score arrays | 6,180 | 3,288 | 656 |
| Strongest of six position-only rules | 2,587 | 1,747 | 360 |
| Ten first-day peak offsets, no optimizer | 6,168 | 3,273 | 724 |
| Same peaks projected onto four clocks | 6,194 | 3,220 | 724 |
| Earlier BP01 fit alone | — | 3,316 | 677 |
| Reuse BP01, update only four clocks | — | 3,319 | 741 |
| Reuse BP01, update ten pair offsets | — | 3,326 | 740 |

The first two alternatives were registered descriptive controls. Uniform fitting changes only 73, 9 and 17 decisions. The evidence for needing the smooth maximum is weak. The remaining comparisons were added for this review. The six geometric choices use height, distance from microphones or separation from peers.

The single-pass rule pools lag evidence for every first-day candidate at integer offsets −22 through 22 and keeps each pair's peak. A consistent four-clock estimate follows by averaging the rows of the antisymmetric peak matrix and subtracting the first clock. Both rules retain the same three-sample smoothing at scoring. The ten peaks need not be physically consistent clocks. On BP02 the primary leads that shortcut by 1.984 points [0.26, 3.74].

Reusing the earlier BP01 fit and applying only the four-clock update gives a BP02 gap of +0.78 points [0.17, 1.40] and BP05 +0.43 [−1.20, 1.60]. The ten-pair update reduces the BP02 gap to +0.60 [−0.11, 1.31]. Reuse presumes an existing same-array fit. These comparisons motivate a prospective low-cost control, without establishing equivalence.

## Replay

Run `python -B audit.py [FlockTrace_root]` with Python, NumPy and SciPy. The default root works from this folder or a direct child of FlockTrace. Keep `inputs.json` for integrity checks. The reviewer reads the compact inputs, protocol, frozen configurations and forecasts, references, results and filename crosswalk. It writes the input hash inventory and `replay.json` next to the script. Text digests normalize CRLF to LF. Platform differences may affect last-place floating-point values.

Derived analysis of [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2) and [V33DA++](https://huggingface.co/datasets/songbirdini/v33da_pp/tree/bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7/padded), Maris Basha and coauthors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The reviewer includes original code and derived summaries only.
