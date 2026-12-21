# Version sensitivity of slot agreement

**Pin the data revision with every score.** On BP05, the same central-frame steering rule agrees with 2,092 of 5,829 slots in an earlier release and 3,875 in the current one. The samples and algorithm used in this comparison are identical. These are exploratory checks of how the chosen reference changes agreement.

## Two releases and an example

The [April 17 correction](https://huggingface.co/datasets/songbirdini/v33da/commit/8a49224c95e87c3031cf97bae5a5c72ca70632ab) addressed the brown and yellow codes. Compare the [prior release](https://huggingface.co/datasets/songbirdini/v33da/tree/ece7b1ba74437972cce1578f32d0d1efd3518c46) to [the pinned current release](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2). The first 18 shards have identical object hashes. We downloaded the five other original shards by immutable revision and compared **all fields of all 33,625 rows** by audio path. The public calibration, media and other files are outside this table comparison.

| BP05 name | Earlier color and slot | Current color and slot | Rows |
|:--|:--|:--|--:|
| juv2 | brown, 3 | yellow, 2 | 3,633 |
| juv1 | yellow, 2 | brown, 3 | 56 |

Only `bird_color` and `vocalizer_idx` differ, both on these 3,689 observations. The stored 2D and 3D arrays, names, radio records, paths and other row fields match. [Revision comparison](comparison.json) · [Manifest](previous.json).

The [official GitHub example](https://github.com/marisbasha/v33da/tree/119b59088cba9b4b873a081152d7bb8bacb21f65/data/v33da_sample) matches every supplied current field across all 100 rows. Sixteen of those rows have a different index and color under the older revision. [Sample check](sample.json).

## Descriptive full-table replay

This table includes the development, fit and test intervals. It uses the [recovered waveforms](../bench/RESTORE.md) for all 33,625 rows. The primary three-group decision remains [stopped](../calibrate/RESULTS.md).

| Data | Calls | Nominal ±20, prior | Nominal ±20, current | Foreign fits, current | Joint fit, current |
|:--|--:|--:|--:|--:|--:|
| BP01 | 16,219 | 52.35% | 52.35% | 74.99% | 75.45% |
| BP02 | 11,577 | 62.19% | 62.19% | 83.96% | 85.76% |
| BP05 | 5,829 | 35.89% | 66.48% | 71.92% | 79.89% |

* Nominal ±20 implements a reading of equations 4–6 of the [V33DA paper](https://arxiv.org/pdf/2610.38109#page=25) with the middle frame's beak positions. Normalize each channel, use a full-length Fourier transform and take each pair's peak within 20 integer samples of the rounded physical delay. All ten peaks contribute equally. See [measure.py](../bench/measure.py) and the [pinned loader](https://github.com/marisbasha/v33da/blob/119b59088cba9b4b873a081152d7bb8bacb21f65/v33da/data/dataset.py). Our nominal choices were saved before the label comparison.
* Foreign fits average candidate scores under two sets of array parameters estimated on **other** groups. Joint fits use the first 512 selected events of the same group without their labels. The analysis used familiar data. Fitting and evaluation can include different events from the same recordings. The [full table](historical.json) also includes results after removing the 512 events, as well as availability and day breakdowns.
* For context, [Table 18](https://arxiv.org/pdf/2610.38109#page=34) lists 52.4%, 62.2% and 35.8% for nominal SRP in the held-experiment tests. Numerical proximity to one of these reconstructions cannot establish which inputs, software or preprocessing produced the paper. At the pinned code revision, [the driver](https://github.com/marisbasha/v33da/blob/119b59088cba9b4b873a081152d7bb8bacb21f65/scripts/train.py) passes a half-window argument and a sample object. [The class](https://github.com/marisbasha/v33da/blob/119b59088cba9b4b873a081152d7bb8bacb21f65/v33da/baselines/srp_phat.py) exposes a grid search with different signatures. We cannot claim exact software parity or a change to any published ranking.

## Why this matters

In the [locked BP05 subset](../calibrate/bp05.result.json), 860 of 926 indices differ between releases. With the saved joint predictions, 161 match the prior and 745 the current indices. A single constant index scores 857 against the current references. In the 51 BP05 [on-body checks](../motion/PROTOCOL.md), a fixed signal contrast matches 38 earlier and 25 current indices. Acoustic geometry, stored channel order and color names can supply different evidence. Neither revision comparison establishes physical identity. No score was corrected by hand.

## Run

~~~sh
python -B history/full.py score
~~~

This checks the two reference arrays against the comparison digest and computes every historical breakdown from the stored choices. To repeat the source comparisons, download the original metadata, the five historical shards and the pinned example.

~~~sh
python -B stream/ordinary.py
python -B history/prior.py fetch
python -B history/compare.py
python -B sample/verify.py fetch
python -B history/example.py
~~~

After the [full archive procedure](../bench/PROTOCOL.md), `python -B history/full.py check` reconstructs the choices and checks the sealed subset. These tables adapt [V33DA](https://huggingface.co/datasets/songbirdini/v33da) and [V33DA++](https://huggingface.co/datasets/songbirdini/v33da_pp) by Maris Basha and colleagues, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
