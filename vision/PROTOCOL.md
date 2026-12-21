# Which camera coordinates refer to the birds?

The public [sample loader](https://github.com/marisbasha/v33da/blob/119b59088cba9b4b873a081152d7bb8bacb21f65/v33da/data/dataset.py) creates visual crops from two regions in a composite frame. It first subtracts the region's origin from the supplied image coordinates. The [split preparation script](https://github.com/marisbasha/v33da/blob/119b59088cba9b4b873a081152d7bb8bacb21f65/scripts/prepare_v33da_splits.py) filters the pooled rows and preserves the keypoint columns. If the stored points already use coordinates within each view, subtracting its origin would misplace or discard many crops. Does interpreting those coordinates as local to each view align them better to independent frame content?

## Prior information and sample

Three development clips, one per group, suggested local coordinates. Their entire source recordings are excluded. This experiment assesses the pinned public loader applied to the [pinned public data](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2). Any relationship to the models or private training pipeline in [the paper](https://arxiv.org/abs/2610.38109) is unknown. The named release by Maris Basha and colleagues is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project adds selected indices, measurements and proposed coordinate handling.

Choose 12 files per date, one short clip per recording using a hash, preferring those with a paired [body channel check](../motion/PROTOCOL.md) to support later diagnostics. Require 4 to 17 frames according to the pooled metadata. The [sample](videos.json) has 108 clips. Their bytes may be downloaded and checked against public object hashes before decoding. The rules, code, manifest and test split must be sealed before decoding them. No array scores, caller identities, sensor amplitudes, fitted body parameters or per-bird tag colors enter the test.

* BP01 pilot on 4, 8 and 9 August 2021.
* Separate confirmations on 24–26 May 2022 and 10–12 July 2023 in BP02 and BP05. All settings are fixed before the pilot. Each cohort and view must pass independently.

## Tests

Use the middle selected frame of the at most eight evenly spaced frames, resolving a tie toward the first. Verify 2,976 × 2,016 image dimensions. Use the same published regions for both methods. Top starts at (994, 724), back at (994, 0). At a given time the five landmarks in a track specify an enclosing square with 28 px padding. Apply per-view bounds and the nearest valid selected time, using the whole region if none are valid. Compare the subtraction convention with using the stored points directly inside the region.

**Paired foreground test.** On an eight-pixel grid, average RGB intensity, subtract that day's median at the corresponding pixel, take absolute value, cap at 75 and smooth spatially at 1.3 grid cells. For each fixed track box, measure the mean over its central half-width and half-height on all twelve frames of that date. Report the fraction of the eleven other frames beaten by the correct one, half credit for ties. Average equally over tracks, clips and dates. A crop on one instant of a moving bird should see more foreground change in its own frame than in pictures from different recordings. Stationary animals, occlusions and systematic lighting changes weaken this proxy. This measures registration. It is not a recognition or attribution score.

**Direct offset estimate.** As a separate diagnostic, place one impulse at each middle-frame backpack location. Correlate with the **entire** downsampled composite image after subtracting the mean activity map of the day. Sum across twelve observations by padded Fourier transforms. Maximize over all integer-grid translations. No region restriction or prior on the translation. A peak near a declared top or back origin supports a local coordinate system. The test only checks approximate alignment.

## Fixed decision

For **each** view, require at least 0.80 mean paired win fraction with local coordinates, at least 0.18 absolute gain, a positive gain on all three dates and median Euclidean origin error at most 32 px across dates. Require one-sided conditional randomization p ≤ 0.01 for the gain. Permute the mapping of all twelve frames to fixed boxes separately within each date, keeping views paired. Use 19,999 draws with seed 297135 plus experiment number. Count permutations at least as favorable plus one, divide by 20,000. Randomization describes this matching test conditional on the fixed crops. The three dates alone cannot support inference to new enclosures.

Any numerical miss stops that group's claim. Structure or integrity failure is inconclusive. The primary metric tests the spatial association of **crop boxes** using a foreground proxy, without resizing or training a recognition model. It makes no claim about optimization, headline scores, or the causal source of acoustic disagreements. 175 MB acquisition limit for selected public MP4 files, 32 MB for listing metadata, CPU only.
