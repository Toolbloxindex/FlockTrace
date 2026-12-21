# One frame, all the tags

A group of zebra finches is already wearing radio transmitters. If the camera finds the birds, can the receiver tell which track is which?

**Yes, in all three calibrated groups.** With a first day of paired examples, the system recovered every correspondence in 90.84% to 98.43% of later scenes. The decisive ingredient was simultaneous radio information. On the two confirmation flocks, ordinary boosted trees using that information were slightly more accurate than the neural network.

This task begins with the birds' poses and a set of radio channels. For each transmitter, the system chooses a different camera track. Its reference is the released visual ordering with a [fixed sensor map](RESULTS.md). No caller labels enter the experiment. This is a test of matching in the same aviary with known transmitters, on frames from released vocalization clips. It excludes detection failures and prolonged gaps in visibility by construction.

## Results

A scene counts only if every transmitter is matched. The strongest comparison without synchronized radio uses boosted trees on full visual geometry. The differences in the last column are percentage points with recording-level 95% resampling intervals. Each resample reselects the strongest of the seven controls.

| Test | Source files | All correct | Joint network | Visual control | Gain [95%] |
|---|---:|---:|---:|---:|---:|
| [BP01 pilot, 4 tracks](reference/pilot-1.json) | 433 | 10,876 / 11,883 | 91.53% | 48.93% | +42.60 [38.06, 47.59] |
| [BP02 confirmation, 3 tracks](reference/confirm-2.json) | 111 | 7,010 / 7,122 | 98.43% | 76.38% | +22.04 [18.77, 25.77] |
| [BP05 confirmation, 4 tracks](reference/confirm-5.json) | 136 | 3,452 / 3,800 | 90.84% | 65.74% | +25.11 [20.30, 30.44] |

Each day favored simultaneous radio. Giving each recording equal weight yielded gains of +43.21, +23.83 and +28.21 points respectively, with lower limits of +39.20, +19.93 and +23.56. The individual transmitter rates were 95.46%, 98.95% and 95.13%. All 11 main dates reproduced the expected radio-to-camera ordering using motion. The dates and files reuse the same small set of birds. The uncertainty intervals concern the recordings here.

The [August 9 adverse test](reference/stress-1.json) in BP01 had **518 / 559** correct versus 229 / 559 for the visual control. It had only 13 recordings and falls below the primary sample-size requirements. Including that day makes the BP01 total 11,394 / 12,442 (91.58%). The poor [body-channel checks](../motion/RESULTS.md) for that date concern a different signal and task.

## What earned the improvement?

| Whole scene accuracy, % | BP01 | BP02 | BP05 |
|---|---:|---:|---:|
| Full joint network | 91.53 | 98.43 | 90.84 |
| Boosted tree trained on BP01 | 90.94 | **98.60** | 89.74 |
| Boosted tree trained on this flock | 90.94 | 98.53 | **91.79** |
| 16 nearest radio examples with orientation | 85.02 | 97.95 | 87.34 |
| Single closest radio example | 66.53 | 91.59 | 71.11 |
| Phase alone, matched network | 84.23 | 97.04 | 85.08 |
| Power alone, matched network | 85.18 | 96.14 | 82.68 |
| Radio shifted within recording | 16.26 | 29.91 | 9.74 |
| Radio shifted across half the date | 4.96 | 14.55 | 3.82 |

**The claim of a special neural advantage failed.** Against the strongest comparator of any type, the joint model gained +0.59 points [−0.54, +2.10] on the pilot, then −0.17 [−0.42, +0.02] and −0.95 [−2.04, +0.16]. Each falls short of a four-point benefit. The joint network beat the better of its two single-signal variants by 6.35, 1.39 and 5.76 points. This suggests information in both measurements. It does not imply the network is necessary.

### When the task is harder

At least two backpacks were within 100 mm in 4,438 BP01 scenes. All four were matched correctly in 3,903 (87.95%). The same close-spacing check gave 477 / 498 in BP02 and 1,021 / 1,209 in BP05. In the half with the widest gap to the second-best assignment, the network still made 7, 2 and 6 whole-scene errors. The gap is a ranking, without any guarantee of calibration.

**Without any camera candidates** the simple closest-radio lookup gave median 3D errors of 46.3, 37.4 and 47.6 mm. Only 65.4%, 71.7% and 66.2% of those estimates were within 100 mm. Their 90th percentiles were 327, 285 and 397 mm. These exploratory distances show why assigning one of a few visible candidates is a different task from locating an unseen animal.

## What if we already knew the identities?

An [independent replay](../reviewtrack/SUMMARY.md) reproduces all 33 × 23,364 assignments and supplies a stronger test. Start with the previous model assignments in the same file and minimize total movement to the next set of poses. This control uses earlier radio and no fresh signal. On repeat observations, the gain from the current signal drops to **5.00, 3.15 and 12.12 points**. Give the control perfect previous identities and it even wins on the pilot. At small gaps, copying forward can work about as well as fresh radio.

In the subset where at least one matched transmitter moved 100 mm or more, fresh radio beat carrying the previous guesses by 24.95, 18.11 and 37.79 points. This retrospective subset uses the reference to measure movement. It cannot tell a tracker when to ask for a new identity. File suffixes are only approximate indicators of time.

Most positions are familiar. In 6,550 of 7,122 BP02 scenes and 3,392 of 3,800 BP05 scenes, every tag was within 25 mm of a calibration position. A claim about spatial extrapolation would require a different test. No test frame examined by the reviewer matched a calibration frame exactly.

## Reproduce

The [protocol](TRACKING.md), [training inputs and seeds](train.lock.json), [pilot plan](track.lock.json) and [confirmation plan](transfer.lock.json) specify the comparisons. The hashes covering [pilot](forecasts/pilot.json), [adverse](forecasts/stress.json) and [confirmation](forecasts/confirm.json) predictions were committed before generating their corresponding evaluation keys. The first-day tables are paired. On test dates all candidates are sorted lexicographically by position and the same table is required under a random independent scrambling of all visual candidates in each scene.

From the repository root, the scoring commands use the included forecasts and separate visual keys. The replay commands regenerate every assignment using the frozen weights on CPU and refit the conventional alternatives. Use the pinned numerical stack for exact replication.

```sh
python -B radio/judge.py score pilot
python -B radio/judge.py score stress
python -B radio/judge.py score confirm
python -B radio/forecast.py replay pilot
python -B radio/forecast.py replay stress
python -B radio/forecast.py replay confirm
```

With the [original metadata](../stream/main.json) available, replace `score` and `replay` by `check` to validate the input extraction and reference keys. Run `python -B radio/verify.py` to check frozen weights and the calibration counts. To train fresh models, use `python -B radio/fit.py --fetch --device cuda --out cache/radio-refit`. The [stored T4 run](models/summary.json) took 54.14 s including the metadata fetch. The models use 11,201 parameters each. All nine calibration-set summary counts were reproduced exactly on CPU. Fit reproducibility need not mean identical floating-point weights across devices.

Derived from [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2), Maris Basha and coauthors, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The camera and radio features, assignments, network weights and statistical analyses are described in the linked protocol.
