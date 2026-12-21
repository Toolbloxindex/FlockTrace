# Which caller is most consistent with the microphones?

**Stop the three-group claim.** In two groups, first-day calibration with no caller labels improved agreement with the release over nominal geometry. In the third group, always returning track 2 beat the primary method by twelve percentage points.

A recording provides one known call interval and the possible callers' positions. Given five microphones, each pair constrains the travel time of a sound from a candidate position. Use 512 events from the first day of each group to find a plausible combination of relative delays and effective microphone coordinates. The fit has access to all candidates at once, with the caller hidden. [Protocol and prior information](PROTOCOL.md) · [Calibration parameters](forecasts/configuration.json) · [Earlier development](DEVELOPMENT.md).

## Locked experiment

The [program](manifest.json) was frozen at [3ebf566](https://github.com/Toolbloxindex/FlockTrace/commit/3ebf566726b9b81c8347fcf8f196d79184efc6b8) and the [forecasts](predictions.json) at [1db2669](https://github.com/Toolbloxindex/FlockTrace/commit/1db266958e9cef4afc12b8feb14b092360eecf87) before joining these intervals to the supplied callers. Other calls from the same recordings informed earlier studies. The predeclared test uses 20,000 paired whole-recording resamples, reselecting the best control on every draw.

| Group | Correct / calls | Mean recall across observed tracks | Best nominal control | Gain, percentage points and 95% interval | Files |
|:--|--:|--:|:--|--:|--:|
| [BP01](bp01.result.json) | 6,237 / 8,307 | 75.47% | 4,720 with a ±2-sample peak | +18.26 [15.40, 20.77] | 395 |
| [BP02](bp02.result.json) | 3,349 / 3,830 | 87.97% | 2,858 with a ±10-sample peak | +12.82 [10.02, 15.90] | 101 |
| [BP05](bp05.result.json) | 745 / 926 | 68.02% | 857 with constant track 2 | −12.10 [−19.14, −3.63] | 15 |

Equal file weighting changes these leads to +18.31, +15.37 and −11.13 points. Only three of the 926 BP05 test calls are assigned to track 3. Track 1 never occurs as a reference. On 9 August 2021 all 519 BP01 references are assigned track 0. Only 31 predictions agree. The [body-sensor follow-up](../motion/RESULTS.md) cannot resolve the disagreement. The interval stays in every registered score. A recording bootstrap need not reflect how much performance can change across days. In particular, ranking by score margin does not protect against a failure day.

## What made a difference

| Method or perturbation | BP01 | BP02 | BP05 |
|:--|--:|--:|--:|
| Joint fit, primary | 6,237 | 3,349 | 745 |
| Strongest of eight offset-only rules | 6,197 | 3,188 | 725 |
| Uniform fitting objective | 6,236 | 3,351 | 738 |
| Mean score with two other groups' fits | 6,180 | 3,288 | 656 |
| Neural contrastive scorer | 5,716 | 3,323 | 721 |
| Reversed microphone order | 1,663 | 1,520 | 216 |
| Audio from another recording | 2,476 | 1,451 | 279 |

Only BP02 clears the additional rule for joint fitting over relative delays alone, by 4.20 points [2.17, 6.10]. The simpler uniform objective gets two more calls right there. Reusing the geometry from BP01 with fresh relative delays approaches the result in both other groups in the [independent review](../reviewalign/SUMMARY.md). These are effective parameters. Competing estimates of room geometry, channel delay, microphone response and pose bias may compensate for one another. We cannot identify a hardware cause or establish that a neural model is necessary.

The review reconstructed 48,422 primary scores and checked 479,501 stored choices. The first-day events have no caller labels in the fit. Development on other events used caller information. [Exploratory version sensitivity](../history/README.md) is separate. All claims are conditional on this apparatus, this interval selection and these reference labels.

## Offline replay

From the repository root, use the compact delay tables and stored parameters. No video, GPU or network is required.

~~~sh
python -B calibrate/forecast.py check
python -B calibrate/evaluate.py check pilot
python -B calibrate/evaluate.py check confirm
python -B reviewalign/audit.py
~~~

Append `--verify-source` to evaluation after downloading the original metadata to verify every reference against the pinned Parquet source. See [the full archive procedure](../bench/PROTOCOL.md) to regenerate the inputs. The compact tables are transformations of [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2) and its [padded companion](https://huggingface.co/datasets/songbirdini/v33da_pp/tree/bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7/padded), by Maris Basha and colleagues, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
