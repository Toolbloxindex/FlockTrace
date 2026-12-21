# Change of flock

**Go for attributing a supplied interval in BP02. Inconclusive in BP05.** The joint run stopped on an annotation check in BP05. The protocol treats focal-label inconsistency as inconclusive and explicitly states “BP05 does not change the BP02 decision.” No claim follows about transfer to every flock, new rooms, finding the intervals, or inferring a conversation.

The [original design](PROTOCOL.md) used the scorer trained in BP01. The [first run](plan.lock.json) encountered four tracked positions in BP05 where it expected three and stopped before looking at labels. [The amendment](SHAPES.md) included all four and was frozen at commit `6741372a70af68c3f289976695e09a9b02390d2e`. Predictions for all 1,700 rows were saved in `76d6b9c1450f52a0b6838901050a42e14bacd827` before reading the outcomes. There was no target-side fit. All positions compete, including a slot with no focal label in the 33 BP05 rows. The additional Colab training replica plays no part here.

## BP02

The [unchanged primary calculation](revised.py) passed all eight checks. The [full score record](primary.json) covers all 1,667 intervals in 118 recordings. The strongest comparator among the registered alternatives was a boosted tree. Figures below count each supplied target once. The confidence interval for the lead resamples whole recordings and reselects the strongest rival on each of 20,000 draws.

| View | FlockTrace | Comparison |
|---|---:|---:|
| All calls | 1,412 / 1,667 · 84.70% | 1,211 / 1,667 · 72.65% tree |
| File-weighted | 80.77% | 72.02% tree |
| Fully covered by another call | 441 / 529 | 377 / 529 tree |
| Other caller in both lists with positive overlap | 1,253 / 1,490 | 1,064 / 1,490 tree |
| Both targets correct in paired records | 57 / 78 | 32 / 78 tree, 38 / 78 matched tree |

The call-weighted advantage was **12.06 percentage points** [9.60, 14.06]. With each recording weighted equally it was 8.75 [4.59, 12.28]. The model won on 62 files, tied 51 and lost five. Removing any one file left 11.67–12.58 points of call-weighted advantage. Recall averaged over the three birds was 84.13%. On 24, 25 and 26 May 2022 it scored 86.85%, 81.49% and 86.49%. The strongest rival that day scored 74.16%, 70.61% and 74.59% respectively.

Of the intervals labelled as overlapping, 1,494 had a strict positive temporal intersection with a different caller. Accuracy there was 84.14% with a 12.78 point advantage. On 1,338 with at least 20 ms of intersection the lead was 13.53 points. In 47 rows the short and timed lists of callers differed. There was no disagreement over the exact focal caller in BP02. The 78 pairs share some rows, covering 146 distinct calls. Exact joint success means two correct decisions when both boundaries are given separately.

An unrelated microphone recording dropped accuracy to 32.39%, reversing the channels to 30.59%. A pose-only forest reached 37.73%. One spectral model gained 0.84 points over the version trained without its competing-source channels. Its interval [−1.29, 2.78] includes zero. We cannot credit that particular feature, or claim that all six components are necessary. The spectral branch alone recovered both callers in 59 pairs.

## BP05

The original `revised.py --record` checks both groups before it writes a combined file. It stops at the assertion in `verdict.event_times` that the exact focal caller's color, start and end appear in the detailed list. The [supplemental reporter](report.py) calls the unchanged BP02 routine, checks its stored digest and separately inventories every BP05 conflict. There is deliberately no combined `scores.json`. Both raw prediction sets stay fixed.

All 33 intervals in 23 files have the same focal name at identical start and end times in the detailed list. For 20 the colors are both purple. For 12 the focal field says yellow (juv2) and the detailed color is brown. The lone juv1 is brown in the focal field and yellow in the detailed list. A rough check of body-sensor band power relative to the margins agrees with 22 supplied indices. Sensor order and pose order can differ. The discrepancy does not justify changing any target.

Even if we rely only on the supplied index, FlockTrace has 22 matches out of 33 while both the fitted phase and matched tree controls have 26. The directional success criterion would therefore fail. The [row record](challenge.json) keeps all choices and both color fields. We never choose a mapping based on the predictions.

## Replay

From the repository root, download the five public overlap files with `python -B source.py --fetch`. Run `python -B transfer/report.py --audit` for the stored predictions, or `python -B transfer/report.py --check` to rebuild from audio, reconstruct training controls, verify every forecast, and check both reports. The latter is the last command to use in place of the originally registered combined check. Raw data and cached features stay local.

Source and annotations © Maris Basha and coauthors, [V33DA++](https://huggingface.co/datasets/songbirdini/v33da_pp/tree/bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7/overlap), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The counts, scores and consistency checks are derived here. No endorsement is implied.
