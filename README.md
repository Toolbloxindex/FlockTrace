# FlockTrace

[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Live Interactive Replay](https://img.shields.io/badge/Live%20Replay-GitHub%20Pages-blue)](https://toolbloxindex.github.io/FlockTrace/)
[![Research Note PDF](https://img.shields.io/badge/Research%20Note-PDF%20(5%20pp.)-1f4e79)](note/FlockTrace.pdf)

After one day of paired radio and camera calibration per zebra finch flock, a neural estimator using a single instant of radio telemetry (four antenna powers, four relative phases, and tag identity) placed **31,642 of 49,918 tag readings (63.39%)** within 5 cm of the 3D camera reference on later dates, versus **57.87%** for the strongest of ten conventional estimators. This gain is strictly local: when the true position lay more than 5 cm from every calibration point for that transmitter, the estimator succeeded in only **3 of 1,954 attempts (0.15%)**, making single-sample radio a cross-check at familiar positions rather than a replacement for cameras.

[**Open live interactive replay**](https://toolbloxindex.github.io/FlockTrace/) · [Download offline HTML](https://github.com/Toolbloxindex/FlockTrace/raw/refs/heads/main/FlockTrace.html) · [Read the research note (PDF)](note/FlockTrace.pdf) · [Reproduce offline](REPRODUCE.md) · [Restore missing WAVs](bench/RESTORE.md)

![Two real frames from flock BP05 on consecutive days. On day 1 all four radio estimates fall within 5 cm of the visual reference; on day 2 tag C misses by 70.6 cm.](desk/comparison.png)

*Flock BP05 on consecutive days (11 and 12 July 2023). Diamonds mark radio estimates, rings mark camera references, and shaded circles show model support for the selected tag. Even concentrated model support in the lower panel can miss badly. All reported errors are three-dimensional and include height.*

## Headline Findings

The [BirdPark apparatus team](https://doi.org/10.7717/peerj.20203) suggested using multi-antenna phase measurements to localize body-worn transmitters. Using the public V33DA and V33DA++ zebra finch releases, we paired radio telemetry with released 3D visual tracks on one calibration date per flock and scored one midpoint frame per call clip on later dates ([protocol](where/PROTOCOL.md)). At inference, the estimator receives only four signal powers, four measured angles, and the tag identifier, with no camera images, audio, timestamps, previous positions, or other birds' signals.

| Flock | Calibration to test | Within 5 cm | Joint neural | Best conventional | Phase only | Gain, pp [95% interval] |
|:--|:--|--:|--:|--:|--:|--:|
| [BP01 (pilot)](where/ordinary-1.json) | 31 Jul to 7–9 Aug 2021 | 8,448 / 13,352 | 63.27% | 56.48% | 44.85% | +6.79 [5.61, 8.11] |
| [BP02 (confirmation)](where/ordinary-2.json) | 24 to 25–26 May 2022 | 14,217 / 21,366 | 66.54% | 61.11% | 47.70% | +5.43 [4.14, 6.72] |
| [BP05 (confirmation)](where/ordinary-5.json) | 10 to 11–12 Jul 2023 | 8,977 / 15,200 | 59.06% | 54.55% | 39.12% | +4.51 [3.20, 5.79] |
| **Pooled (14,260 scenes / 379 files)** | | **31,642 / 49,918** | **63.39%** | **57.87%** | **44.33%** | |

The strongest of ten conventional comparators in every flock was the local mode of 96 extremely randomized trees. All seven test dates favored the joint neural estimate. Paired bootstrap intervals (20,000 resamples per flock) resample whole recording files and reselect the strongest rival on each draw ([full results](where/RESULTS.md)). Weighting each recording equally gave gains of 5.53, 5.42, and 3.42 percentage points.

### Failure Boundary: Collapse Beyond Calibration

Because the estimator predicts over 384 candidate locations derived from the calibration day, high average accuracy reflects birds revisiting familiar perches. Stratifying all 49,918 scored locations by distance from the camera reference to the nearest first-day calibration point of the same transmitter exposes the boundary:

| Distance to nearest same-tag calibration point | Hits / locations | Hit rate (within 5 cm) | Interpretation |
|:--|--:|--:|:--|
| Within 2 cm | 30,270 / 41,638 | 72.70% | Familiar-location regime |
| Over 2 to 5 cm | 1,369 / 6,326 | 21.64% | Sharp degradation near boundary |
| **Over 5 cm** | **3 / 1,954** | **0.15%** | **Extrapolation failure** (BP01: 3/1,242; BP02: 0/354; BP05: 0/358) |

Across all locations, median errors of **2.52 to 3.48 cm** by flock coexist with 90th percentiles of **21.35 to 33.28 cm** (6,233 errors above 25 cm). Even when retrospectively retaining only the top 25% of predictions ranked by probability mass within 5 cm of the forecast (11,646 / 12,479 hits, 93.32%), **271 estimates missed by more than 25 cm**. Model support is not a calibrated probability of correctness, and performance on uninterrupted flight, unfamiliar birds, or new enclosures remains unknown.

## Additional Results

- **Reconnecting anonymous camera tracks.** Given all visible 3D poses and simultaneous radio readings, [assigning transmitters to poses](radio/ASSIGNMENT.md) recovered the entire group in **91.53%** (10,876 / 11,883), **98.43%** (7,010 / 7,122), and **90.84%** (3,452 / 3,800) of scenes across BP01, BP02, and BP05 (+42.60, +22.04, and +25.11 points over visual-only boosted trees). Simultaneous radio mattered far more than architecture: boosted trees with radio slightly beat the neural model on both confirmation flocks (98.60% and 91.79%), so the neural model missed its prespecified four-point superiority target. [Carrying the previous prediction forward](reviewtrack/SUMMARY.md) reduced fresh radio gain to 5.00, 3.15, and 12.12 points. In BP05, motion alignment identified a channel swap between transmitters 2 and 3 before scoring.
- **Restoring missing source WAVs.** At the pinned V33DA revision, **7,819 of 33,625** individual five-channel WAV paths were absent. The [restoration tool](bench/RESTORE.md) crops the padded companion release on the original sample clock and matched **603 of 603** confirmation references (versus 431 with simple rounding) and all **18** missing examples found in the [authors' demonstration data](sample/RESULTS.md). The other 7,801 absent paths lack direct checks.
- **Camera agreement check.** On 210 reserved BP01 images, a [visual agreement rule](continuous/README.md) accepted 167 (with all four proposals within 28 native pixels of released annotations) and abstained on 43.

## Interactive Replay

Open the [**live browser replay**](https://toolbloxindex.github.io/FlockTrace/) or save [`FlockTrace.html`](FlockTrace.html) locally and open it offline with JavaScript enabled. The standalone file bundles the fitted models, two camera views, and five microphone channels; inference runs locally on your device.

1. Select **Four close estimates**, hide the camera, step through frames, toggle **Plan** vs. **Height**, and reveal the camera to compare.
2. Select **A long miss** and focus on **C**: at the scored frame, the 3D error reaches 70.6 cm.
3. Select **Right dots, wrong names**: all three locations lie within 5 cm, yet the track-matching rule swaps two identities.

The [nine examples](desk/README.md) were chosen post-scoring to illustrate both successes and failures.

## Quickstart & Offline Verification

All frozen inputs, fitted weights, plan snapshots, and reported counts verify offline from the repository root with assertions enabled (no account or GPU required):

```sh
# 1. File integrity (EVIDENCE.sha256), 28 frozen plan snapshots, and all reported counts (Python 3.12 stdlib)
python -B reproduce.py

# 2. Above, plus double-precision NumPy reimplementation of neural inference and audio digest checks
python -B reproduce.py --measure

# 3. Above, plus full CPU replay of baselines, bootstrap comparisons, and offline viewer checks (requires Node 22)
python -B reproduce.py --full
```

An [independent double-precision NumPy implementation](reviewwhere/independent.py) agreed with the original PyTorch outputs on all **54,365** joint hit decisions (49,918 ordinary + 4,447 overlapping-call locations; maximum difference 0.000525 mm) and all power-only hits, with one phase-only flip in BP05 at the 50 mm boundary. See [REPRODUCE.md](REPRODUCE.md) for environment versions and optional raw-archive checks.

## Attribution, Disclosure & License

- **Data sources:** Recordings and measurements are from V33DA and V33DA++ by **Maris Basha and coauthors** ([V33DA](https://huggingface.co/datasets/songbirdini/v33da), [V33DA++](https://huggingface.co/datasets/songbirdini/v33da_pp), [arXiv:2610.38109](https://arxiv.org/abs/2610.38109)), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The BirdPark apparatus is described by Rüttimann et al. ([PeerJ 13:e20203](https://doi.org/10.7717/peerj.20203)). No endorsement by the source authors is implied. See [ATTRIBUTION.md](ATTRIBUTION.md) for exact revisions and transformations.
- **Authorship & AI-assistance note:** Prepared by Tomás Correia (Delft University of Technology). AI tools assisted with analysis scripting, independent adversarial auditing, exposition, and verification scripting; every reported count, frozen plan snapshot, and file digest is checked offline by `python -B reproduce.py`.
- **License:** Original code and documentation are released under the [MIT License](LICENSE). Third-party datasets retain their original licenses.
