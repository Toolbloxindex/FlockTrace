# Independent group-transfer check

**BP02 passes for attributing a supplied call in this group and room. BP05 remains inconclusive.** One consistent transfer group does not establish reliability on arbitrary new flocks. These files contain no continuous detection test. Timing matters materially.

I saw the protocol, program and reported results before completing the audit. I independently implemented the six neural scorers, four phase controls, tree control and statistics without importing study code. The BP01 weights and calibration are shared inputs. I refitted the strongest tree using only the original 1,584 BP01 training records. All 1,700 frozen ensemble choices and all tree probabilities reproduced. Other comparisons use the archived predictions. This audit cannot independently establish the historical order of first label access or reconstruct the original annotation process.

## BP02

Among 1,667 records, the model and best registered control both hit 1,171, only the model hit 241, only the tree hit 40, and both missed 215. The file bootstrap draws 118 whole recordings with replacement 20,000 times and reselects the strongest control. A second sampler independently reproduced the interval to about 0.02 percentage points. The all-call advantage survives dropping any one file, with a minimum 11.67 points. It was positive on all three dates.

| Attribution target | Ensemble | Best control | Lead and 95% recording bootstrap interval, points |
|---|---:|---:|---:|
| All calls | 1,412/1,667 | 1,211 tree | 12.06 [9.60, 14.06] |
| Equal recording weights | 80.77% | 72.02% tree | 8.75 [4.59, 12.28] |
| Distinct caller intersects | 1,257/1,494 | 1,066 tree | 12.78 [10.01, 14.96] |
| At least 20 ms of intersection | 1,115/1,338 | 934 tree | 13.53 [10.31, 15.76] |
| Another call covers the target | 441/529 | 377 tree | 12.10 [7.35, 15.95] |
| Both separately supplied targets correct | 57/78 | 38 matched tree | 24.36 [12.00, 36.99] |

The first two intervals use registered draws. Subset intervals are exploratory. The 78 pairs share 146 rows in 39 recordings. Only 17 rows have a competing call with both boundaries less than 20 ms from the target. Interference may therefore be distinguishable from the annotated timing. An incorrect selection of an annotated active rival occurred 166 times for the ensemble and 318 times for the tree. Deranged microphones gave 540 correct, reversed channels 510.

The name, focal color, exact named interval and detailed color agree for every row. Slot 0 is b14k7_m/red (422/460 correct), 1 is JU3c/peach (225/292), and 2 is JU3a/blue (765/915), giving 84.13% macro recall. The compact and timed lists differ on 47 rows, but requiring a competing caller in both leaves 1,490 positive rows. The model still gets 1,253 correct against the tree's 1,064.

## Timing and numerical checks

I shortened the audio alone and left the pose samples and all fitted quantities fixed. The same 1,667 targets and the same refitted tree were used throughout. The three middle cases have identical sample counts. The margins are nominal times rounded to whole samples.

| Audio retained before / after each call | Ensemble correct | Tree correct | Lead, points |
|---|---:|---:|---:|
| 10 / 10 ms as supplied | 1,412 | 1,211 | 12.06 |
| 5 / 5 ms | 1,295 | 1,159 | 8.16 |
| 10 / 0 ms | 1,289 | 1,155 | 8.04 |
| 0 / 10 ms | 1,321 | 1,169 | 9.12 |
| 0 / 0 ms | 1,175 | 1,091 | 5.04 |

With both margins removed, 280 previously correct decisions fail and 43 errors become correct. Accuracy falls to 70.49%, below the original absolute target. This changes context, the effective time scale of the feature grid and alignment with poses together. It does not isolate a particular mechanism or mimic a validated detector's boundary errors. The same-length tests and all subsets are exploratory. Only the original crop is the primary test.

All 108 BP02 clip pairs with at least 1 ms of shared audio matched sample for sample at an offset within two samples of the annotation-derived lag. The 78 overlapping pairs of different focal callers all list each other. No exact shared pose frame was detected across groups. Comparing every 64th complete block of 64 five-channel samples in the earlier group with all offsets in the later group found no matches. This would recover any byte-identical segment of at least 127 samples. It cannot exclude resampling, gain changes or other processing.

The largest logit discrepancy in the initial independent replay occurred in the spectral branch on zero-based BP02 row 96. Two candidate powers separated by 1.19 × 10⁻⁷ led to a different rival in one time-frequency bin and a 0.000648 difference in one component's logits. Equivalent matrix accumulation reduced the discrepancy on this row to below 8 × 10⁻⁷. The hard rival choice can amplify numerical ties. The class decisions were unchanged.

## Independent physical checks

The BP01 diagnostic filters each body channel at 450–1200 Hz with fourth-order Butterworth forward and reverse passes. Divide mean square from 3 ms after onset to 3 ms before offset by the geometric mean of powers 2–9 ms outside both boundaries. This picks the listed slot on 1,395/1,667 BP02 rows, including 434/529 fully covered. Whole-crop band energy alone gives 869/1,667. On rows with at least 20 ms of nominal solo time after 3 ms guards, raw filtered power there gives 757/800. Among the 700 rows where both diagnostics support the label, model 628 versus strongest control 567. These are consistency checks. Body sensors may have informed the labels.

The calibrated geometry-only phase estimate on at least two 512-sample frames isolated from other timed callers picks 654/777 BP02 slots. Neither this evidence nor sensor agreement proves every label. At least 59 deliberately adverse target substitutions would be needed to erase the five-point full-panel margin over the tree, holding forecasts fixed. One substitution can move the 201-call difference by at most two.

## BP05 ordering hazard

All four position tracks are nonempty. Only indices 0, 2 and 3 occur as focal labels. The focal name and times agree on all 33 rows with the corresponding detailed interval. All 20 b16k1_m rows agree on purple. All 12 juv2 rows say yellow in the focal field and brown in the detailed list. The one juv1 is brown in the focal field and yellow in the list. Counting competing callers by name gives 26 intersections, whereas comparing the focal color against timed colors incorrectly gives 30.

| BP05 diagnostic | Supplied slot | Exchange 2 and 3 |
|---|---:|---:|
| Body edge ratio | 22/33 | 31/33 |
| Body power during solo time | 10/18 | 18/18 |
| Calibrated microphone phase | 26/33 | 18/33 |
| Matched tree | 26/33 | 17/33 |
| Ensemble | 22/33 | 17/33 |

Of the 13 affected rows, the calibrated phase localizer follows the focal order 10 times, the alternative twice and neither once. The edge diagnostic follows the focal order twice and the alternative 11 times. The geometry-only test limited to isolated frames follows the focal order in 16 of 18 eligible rows overall. No global remap is justified. Even if the supplied indices were accepted, the ensemble would lose to two registered controls.

The original protocol incorrectly assumed three BP05 tracks. The documented pre-outcome amendment kept all four. The revised joint run stopped on the subsequent label check. The separate BP02 calculation passes under the protocol clause keeping BP05 descriptive. The combined run itself did not pass. Slot 1 having no focal label in the 33 rows does not show that the bird was silent.

## Offline use

Source data and original annotations are from [Basha et al., V33DA++](https://huggingface.co/datasets/songbirdini/v33da_pp/tree/bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7/overlap), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [reference loader](https://github.com/marisbasha/v33da/blob/119b59088cba9b4b873a081152d7bb8bacb21f65/v33da/data/dataset.py) is credited by the pilot for sampling and cage conventions. No signals, original records or model weights are included. Results here refer to these five pinned overlap shards only. Revalidate slot mappings and hashes on any other revision.

Run `python -B review02/run.py .` from the repository root against the pinned checkout and local cache. Scripts run serially and write aggregate JSON beside them. Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0 and PyArrow 26.0.1 were used. Preserve assertions. Use the original supplemental transfer reporter for its separately stored primary and challenge records. The locked joint command intentionally cannot finish on the inconsistent BP05 data.
