# Which radio stream moves with which track?

The [BirdPark paper](https://doi.org/10.7717/peerj.20203) describes an antenna array that receives FM transmitters worn by individual birds. Relative carrier information might be useful for locating those transmitters. Can we associate the four-antenna signal with tracks in the images using motion alone?

The [data documentation](https://huggingface.co/datasets/songbirdini/v33da/blob/d8c4d256864474d1d58810c25ac9c9c4b01d8db2/README.md) lists per-antenna rotated phase angles in degrees and baseband powers. We use these as measured features. We make no angle-of-arrival or range assumption. The [video labels](https://arxiv.org/pdf/2610.38109#page=17) are derived from camera detections and per-window assignment by color, with subsequent review. An association is evidence about co-movement. It cannot certify biological identity, calibrate coordinates in another room or connect these streams to the body WAV channels.

## Protocol

Prior work includes all original timing records, the visual [color check](../colors/RESULTS.md), an [on-body check](../motion/RESULTS.md) and a version comparison of the source tables. These observations raised doubts about whether the same array index can be used across modalities. The date **2021-07-31** was used for development, including a within-date spatial model. The new comparison uses only radio and three-dimensional backpack point sequences. No individual names, caller labels or acoustic information enter the measurement.

For each antenna pair subtract the two rotated phases. Use real and imaginary parts of the complex unit phasor, then concatenate the four antenna powers divided by six. For each clip and each channel average the Euclidean norms of successive changes in this 16-dimensional representation. Never include a cross-clip step. Compute the same average displacement for each candidate backpack using the 3D coordinates. Test each pairing using Spearman's rank correlation over the clips of one date.

Consider every radio-to-track permutation and maximize the average matched correlation. The decision is about the support for a **unique, stable mapping**, whatever permutation it is. Report matches on phase or power alone as diagnostics. Divide the source files into two disjoint halves by greedy balancing on sample size. Largest first, hash tie-break. Repeat independently. In a timing control, roll each recording's clip features by half its length in metadata order, leaving singleton files untouched. Measure the loss for the original permutation.

* Pilot BP01 on August 1, 2021.
* Confirm on BP02 May 24, 2022 and BP05 July 10, 2023. Both dates must pass separately. Their later dates stay out of this check, for separate position tests.

Each date needs at least 1,000 observations from 20 recordings and 400 observations per half. Require the exact same best map on both halves as on the whole. The mean paired correlation must reach .42, every matched entry at least .27. Require .075 above the second-best permutation on average and at least .12 in every row over its next track. The timing control must lose at least .25. All decisions use unrounded scores. Any numerical miss stops that group's claim. Structural errors are inconclusive. CPU only, one thread, limit 15 minutes. No significance inference from the number of clips.

The derived features and decisions use [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2), Maris Basha and colleagues, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
