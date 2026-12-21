# Where radio can locate a bird

**The network won all three comparisons. It failed almost everywhere beyond a tag's familiar locations.** The narrow application is to cross-check a known backpack in the same instrumented room. The result gives no basis to replace the cameras for general tracking.

The [apparatus team](https://doi.org/10.7717/peerj.20203) proposed using logged phase differences to localize transmitters. Our [test](PROTOCOL.md) gives the estimator four signal powers, four measured angles and a device identifier. After one paired day it predicts the 3D location of that tag from **one receiver sample** on later dates. The camera supplies a label for scoring. If camera poses are already available, [reconnecting anonymous tracks](../radio/ASSIGNMENT.md) is a separate, easier task.

## Recorded outcomes

A hit means a 3D error of at most 50 mm against a released visual coordinate. The extremely randomized trees with local-mode decoding won among ten conventional alternatives in all groups. The intervals in the last column are 95% paired recording-level bootstrap intervals with comparator reselection. Gains are percentage points.

| Test | Scenes | Recording files | Hits / locations | Model | Best alternative | Gain [95%] |
|:--|--:|--:|--:|--:|--:|--:|
| [BP01 pilot](ordinary-1.json) | 3,338 | 132 | 8,448 / 13,352 | 63.27% | 56.48% | +6.79 [5.61, 8.11] |
| [BP02 confirmation](ordinary-2.json) | 7,122 | 111 | 14,217 / 21,366 | 66.54% | 61.11% | +5.43 [4.14, 6.72] |
| [BP05 confirmation](ordinary-5.json) | 3,800 | 136 | 8,977 / 15,200 | 59.06% | 54.55% | +4.51 [3.20, 5.79] |

All seven dates favored the joint estimate over the best aggregate baseline in their respective groups. Equal weighting by recording gave gains of 5.53, 5.42 and 3.42 points. The headline sample contains **49,918 tag locations from 14,260 scenes** in 379 recording files. The same small set of birds, tags, dates and locations recur. The intervals only address sampling across these files.

### A large error can look convincing

| Flock | Median error | Mean | 90th percentile | Errors over 25 cm | Hits beyond calibration¹ |
|:--|--:|--:|--:|--:|--:|
| BP01 | 2.74 cm | 10.04 cm | 30.65 cm | 1,885 | 3 / 1,242 |
| BP02 | 2.52 cm | 7.51 cm | 21.35 cm | 1,771 | 0 / 354 |
| BP05 | 3.48 cm | 10.83 cm | 33.28 cm | 2,577 | 0 / 358 |

¹ The nearest training location for the **same transmitter** was more than 50 mm from the visual reference. This diagnostic can only be computed after the true location is available. The catalog of possible positions comes from calibration, so extrapolation is inherently limited.

Of the 49,918 reference points, 41,638 were within 20 mm of a first-day location for that tag. There were 30,270 hits in that subset, versus 1,372 in the other 8,280. Only **3 of 1,954** farther than 50 mm were recovered. This is strong evidence for a familiar-location lookup effect. It does not show that the animals were stationary or identify the cause of an individual miss.

The model can rank estimates by the probability mass assigned to locations within 50 mm of its own forecast. The following selection uses only this ranking within each test group. The resulting coverage fractions are retrospective. They do not set a validated acceptance threshold.

| Fraction retained | BP01 hits | BP02 hits | BP05 hits | Combined errors over 25 cm |
|:--|--:|--:|--:|--:|
| 10% | 99.18% | 97.61% | 93.88% | 58 / 4,991 |
| 25% | 94.76% | 94.61% | 90.26% | 271 / 12,479 |
| 50% | 86.37% | 87.69% | 82.25% | 928 / 24,959 |
| 75% | 75.50% | 78.21% | 71.28% | 2,491 / 37,438 |
| 90% | 68.28% | 71.49% | 64.18% | 4,262 / 44,925 |

Of 12,479 locations in the top quarter, 11,646 were hits and **271 missed by over 25 cm**. A sharply peaked output is not a calibrated probability of correctness.

## Signal and baseline checks

Hit percentages for every stored variant are below. Individual seeds share the same training samples. The main estimate averages their predicted distributions before choosing a location.

| Estimator | BP01 | BP02 | BP05 |
|:--|--:|--:|--:|
| Joint neural estimate | 63.27 | 66.54 | 59.06 |
| Randomized trees, local mode | 56.48 | 61.11 | 54.55 |
| Single nearest signal | 55.18 | 59.01 | 52.63 |
| Median of nearest five | 54.98 | 58.43 | 52.28 |
| Weighted mode, 8 neighbors | 55.55 | 58.65 | 52.81 |
| Weighted mode, 32 neighbors | 55.33 | 58.40 | 53.40 |
| Weighted mode, 64 neighbors | 53.70 | 56.40 | 52.68 |
| Standardized mode, 16 neighbors | 54.46 | 57.73 | 51.59 |
| Randomized trees, mean | 38.32 | 39.77 | 31.14 |
| Randomized trees, median | 50.98 | 55.92 | 46.75 |
| Boosted absolute-error trees | 33.46 | 33.14 | 28.16 |
| Joint seed 18347 | 62.43 | 65.88 | 58.49 |
| Joint seed 520779 | 63.28 | 66.34 | 57.78 |
| Phase only | 44.85 | 47.70 | 39.12 |
| Power only | 46.53 | 46.16 | 41.36 |
| Wrong transmitter | 5.16 | 2.14 | 4.11 |
| Half-date shift | 4.94 | 4.40 | 4.13 |
| Device median | 2.85 | 1.15 | 0.34 |

The stress check uses the [companion release](https://huggingface.co/datasets/songbirdini/v33da_pp/tree/bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7/overlap), covering overlapping calls on the same dates. [BP01](overlap-1.json) reached 849/1,320 versus 751, [BP02](overlap-2.json) reached 2,027/3,039 versus 1,865, and [BP05](overlap-5.json) reached 59/88 versus 56. The BP05 interval includes zero and there are only 15 source files. This is a separate descriptive check.

## Verification and replay

1. [Calibration manifest](inputs.json) and [matched training plan](fit.lock.json) at [ee0b655](https://github.com/Toolbloxindex/FlockTrace/commit/ee0b655c0892d71b122de9d579c288e883761160). The T4 took 371.54 s including retrieval of 212,810,297 metadata bytes. Each of the 18 networks uses 317,184 parameters and 3,200 updates. The exported weights reproduced all 18 calibration subsample counts on CPU.
2. [Comparison](comparison.json) and [pilot rule](pilot.lock.json) at [d8808e7](https://github.com/Toolbloxindex/FlockTrace/commit/d8808e704937957e1ac44ca08f5435d93b8b49ff). All ordinary and companion [forecasts](predictions/sealed.json) were frozen at [7f3ad58](https://github.com/Toolbloxindex/FlockTrace/commit/7f3ad582464e3a4fb3a92ad9f6e3566039de8e69) before pilot scoring. The [confirmation rule](confirm.lock.json) was frozen at [2bf3a4b](https://github.com/Toolbloxindex/FlockTrace/commit/2bf3a4bc0779950232cb411c455a6aef0fc6b589) before opening BP02 or BP05 scores.
3. [Independent implementation](../reviewwhere/independent.py) in NumPy using direct phase differences and double precision. It rechecks all stored count summaries and runs all neural families from the original fitted weights. Across the 54,365 main and stress locations the largest joint difference was 0.000525 mm. Every joint hit decision and every power-only hit agreed. One phase-only decision on BP05 crossed the 50 mm boundary. The original PyTorch outcomes are retained unchanged in the [comparison](../reviewwhere/audit.json).

Offline scoring and inference from the included inputs, run from the project root

~~~sh
python -B where/score.py score pilot
python -B where/score.py score confirm
python -B reviewwhere/independent.py
python -B where/infer.py replay
~~~

For an optional raw-data check fetch the original metadata and companion overlap partitions, then compare the records. The training command writes separate weights. Other platforms may differ at floating-point ties.

~~~sh
python -B stream/ordinary.py
python -B source.py --fetch
python -B where/samples.py check
python -B where/train.py verify
python -B where/score.py check pilot
python -B where/score.py check confirm
python -B where/train.py train --device cuda --out cache/refit
~~~

Credit to Maris Basha and coauthors for [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2) and V33DA++, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The paired radio tables, derived locations and model comparisons are documented in the [protocol](PROTOCOL.md).
