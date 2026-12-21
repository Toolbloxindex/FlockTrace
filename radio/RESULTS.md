# Matching motion across sensors

The radio order is clear on three dates. The last two streams in BP05 move with the opposite visual tracks from what equal indices would imply. Here, 0132 means radio streams 0 through 3 in that order move with camera tracks 0, 1, 3 and 2. This association concerns measured tracks. Biological identity and the ordering of other modalities remain separate questions.

| Flock and date | Clips | Recordings | Map | Mean rank correlation | Time control | Power only | Phase only |
|---|---:|---:|---|---:|---:|---:|---:|
| BP01, 1 Aug 2021 | 1,582 | 69 | 0123 | .631 | .090 | .666 | .598 |
| BP02, 24 May 2022 | 4,455 | 83 | 012 | .612 | .064 | .642 | .570 |
| BP05, 10 Jul 2023 | 2,029 | 85 | 0132 | .608 | .046 | .637 | .575 |

The [registered test](PROTOCOL.md) passes on the pilot and both confirmation dates. Power alone has the highest correlation on all three. Every half of the source files and both signal subsets recover the same ordering. The gap to the second-best map exceeds .23 on every date.

An [independent calculation](../reviewradio/SUMMARY.md) reproduces the outcomes. It also recovers the same maps using a different estimator confined to fluctuations within clips. In BP05, 74 of 82 eligible recordings favor 0132 over 0123. With all permutations allowed, only 50 of 82 individually favor 0132 as the unique winner. An exchange of clips matched on location, recording and duration largely removes the signal. Exact clock lag remains unresolved.

## Reproduce

From the repository root, `python -B radio/associate.py score pilot` and `python -B radio/associate.py score confirm` repeat the calculations from the small included tables. With the [original metadata](../stream/main.json) cached, replace `score` with `check` to validate the input extraction and run `python -B reviewradio/audit.py` for the independent review.

## Exploratory spatial matching

For each transmitter, store its camera coordinate, two orientation vectors and radio readings on July 31 in BP01. On August 1 present the four visual candidates sorted by location. Given no identities, choose a permutation by summing scores for the four radio-to-candidate assignments. A hand-coded score combining the 16 nearest radio neighbors with orientation and position agreement gets about 83.9% of full assignments right. A neural scorer trained using six recording folds inside July 31 reached 91.34% at 650 updates in a development run with seed 560107. At the same endpoint, power alone reached 83.75% and phase alone 83.12%. The training run including preparation and development scoring took 39.33 seconds on a local RTX 3070.

These development results informed the next experiment. They are unsuitable as evidence of generalization. The [training recipe](fit.py) fixes three new seeds, 280 updates per signal type and a [source and input lock](train.lock.json). No colors, acoustic data or caller annotations enter the matching code.

Derived from [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2) by Maris Basha and coauthors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
