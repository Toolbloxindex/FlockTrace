# Which radio channels move with which camera tracks?

**All three released mappings survive this audit on their scored dates.** In zero-based radio order, a digit denotes the corresponding camera track. On July 10 in BP05, stream 2 aligns better to track 3 and stream 3 to track 2. Treat this as an empirical association on that date. It does not establish a transmitter's identity or authorize changing labels.

| Date | Map | Original mean | Original roll loss | Within-clip mean | Lead over runner-up [95%] |
|---|---|---:|---:|---:|---:|
| 2021-08-01 | 0123 | .631 | .541 | .220 | .066 [.008, .107] |
| 2022-05-24 | 012 | .612 | .548 | .251 | .155 [.130, .171] |
| 2023-07-10 | 0132 | .608 | .562 | .194 | .084 [.059, .091] |

## Locked comparison

The independent reconstruction uses the chord identity for differences of unit phasors and reads only the permitted fields of date-filtered Parquet rows. It reproduces all four feature arrays to within 6 × 10⁻¹⁵ over 1,582, 4,455 and 2,029 clips. The path order matches the raw metadata order. The joint, phase-only and power-only matrices, balanced recording halves, timing rolls and all numerical gates agree with the stored results. No caller, identity, acoustic or body-device columns were read. The field named `body` in the archived summary is displacement of camera marker 2.

## Independent challenges

I knew the original mappings. The following diagnostics change the estimator and use no new dates. Their scores are on a different scale from the registered across-clip correlations.

* Within each clip take every frame pair two steps apart. Compute camera displacement and the standard deviation across four antenna power changes for each radio stream. This removes changes shared equally across these antennas. Rank the fluctuations separately **inside** the clip and correlate them across the same starting times. Constant series contribute zero. Require four or more pairs. This leaves 1,555, 3,981 and 1,884 clips from 69, 83 and 82 recordings, respectively.
* Weight clips equally within recordings and recordings equally within date. The intervals above resample whole recordings 10,000 times and compare the reported map to the strongest other map in each draw. These measure sensitivity to the available files. The expected map wins in both chronological halves, after removing any single recording, after deleting each antenna in turn and after spacing retained clips at least 47 frame indices apart.
* In BP05, 74/82 recordings favor 0132 over 0123. Their equal-recording mean difference is .098 [.076, .120]. The mean within-clip matrix for radio rows 2 and 3 against camera columns 2 and 3 is [−.013, .177] and [.222, −.010]. Removing mean movement shared across streams and tracks leaves 0132 best. Reversing the radio change series reduces its score from .194 to −.098.
* **Adverse evidence.** Only 27/69, 68/83 and 50/82 recordings individually select the respective map as the unique optimum. BP01's alternative score has a narrow lower margin. These checks do not support universal per-file assignments.

## Position and timing

I paired clips separately for each track within each recording, taking nearest median positions first, at most 60 mm apart. A clip participates once per track. Clip indices must be at least 47 frames apart. For lengths differing by at most two frames, correlations of movement ordering measured as concordance minus discordance favor the same maps with mean scores .444, .440 and .424. Equal recording weights within each track give the same winners.

A stricter exploratory control requires identical clip lengths. Swap the radio profiles within each pair, in both directions. The matched rank scores fall from .255 to .009, .255 to .005 and .200 to −.003. In BP05 this uses 416–522 pairs per track, with median position separations 8.2–12.3 mm. Shared recording, approximate location and generic event-time profiles appear insufficient to explain the signal. Pairings vary by track and reuse clips across tracks, so pair counts should not be treated as independent sample sizes.

**Exact timing is unresolved.** Restrict to clips of at least ten frames, comparing identical interior camera pairs at radio shifts of −2 through +2 frames. Positive means the radio is sampled later. The highest means occur at −1, 0 and +1 respectively. On BP05, +1 yields .249 vs .216 at zero over 393 clips from 57 recordings. The change is .033 [−.007, .075]. BP01's −1 advantage also spans zero and changes sign under clip weighting. These exploratory peaks do not justify clock corrections.

## Replay

Run `python -B audit.py [FlockTrace_root]`. The root is found automatically if this directory is placed at `FlockTrace/reviewradio`. Tested with Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1 and PyArrow 26.0.1. The script checks `inputs.json`, reads the three specified radio summaries and corresponding raw columns under `cache/ordinary`, then regenerates the JSON evidence here. No network or study imports are required.

Derived analysis of [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2), Maris Basha and coauthors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The reviewer contains code and derived summaries only.
