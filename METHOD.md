# Which bird made the target call?

This test uses the [V33DA++ overlap bucket](https://huggingface.co/datasets/songbirdini/v33da_pp/tree/bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7/overlap) of Basha et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [paper](https://arxiv.org/abs/2610.38109) evaluates single-caller events. We take the published cage geometry, sampling convention and keypoint order from [the reference loader](https://github.com/marisbasha/v33da/blob/119b59088cba9b4b873a081152d7bb8bacb21f65/v33da/data/dataset.py). All original inputs and annotations retain the authors' attribution. Microphone and motion features, forecasts and analyses here are derived. This is a separate task.

## What the model knows

For each supplied vocal interval it receives five cage microphone channels with ten milliseconds of context on each side and a sequence of five 3D keypoints for each candidate bird. The decision is the bird whose call defines that window. The time stamp of the call boundary is useful information. This is no test of detection from continuous sound. Other calls may or may not be truly simultaneous. We report all released overlap rows and a timing breakdown using actual interval intersections. Some training records have no second distinct caller in the lists. No exclusions depend on this diagnostic.

Caller colors, names, absolute times, candidate slots, radio, accelerometers and appearance are withheld from the model. Positions and amplitudes can indirectly identify familiar birds. The most frequent training slot serves only as a control. The model scores each candidate by the same function and pools across competitors symmetrically. A permutation check covers the first 16 test rows from raw input to logits. No test annotation is used for model selection.

## Development

The [locked pilot plan](plan.lock.json) assigns group BP01 by date. The first six dates yield 1,584 training rows. August 6 supplies 170 tuning rows. The last three dates yield 330 pilot rows across 29 source files. August 9 has a single row. All recordings are disjoint by file. BP02 and BP05 are held apart. The parquet objects bundle several groups, so file transfer and analytic access are separate. Only dates, experiment and recording names were counted across groups. The reader selects columns and rows by group before decoding individual arrays.

Training cross-correlation peaks differ from the nominal propagation model by about ten samples for several microphone pairs. We fit five relative offsets by least squares over the complete pair graph. The second calibration optimizes effective microphone positions and delays jointly from training calls. Geometry and electronic delay are confounded. This does not identify a hardware error.

## One frozen scorer

1. **Delay evidence.** Sample broadband and low-band phase correlations for 10 microphone pairs across 24 times and 15 nearby delays. A shared convolutional network combines these with relative sound levels, predicted travel times and motion. The first and replica fits include additional position and pose summaries. The direct fit omits those summaries.
2. **Frequency evidence.** Steer a unit vector to the estimated beak in each time-frequency bin. Project away the strongest other candidate with a regularized one-source null. Compare that residual to the direct response and to the relative sound level. A convolutional network sees 24 time steps and 32 bands. The matched diagnostic with the same seed removes the three features that directly use the null or steering correlation. It retains relative direct power.
3. **Combination.** Use the mean logits of first, direct and replica with weight one third and the mean of tile, west and east with weight two thirds. Each checkpoint minimized tuning cross-entropy over 50-update intervals. This choice follows tuning and is fixed before scoring the pilot. Individual fits and the matched ablation are diagnostics, excluded from the control set. All candidate decisions use the maximum logit.

## Falsification rules

The controls are most frequent caller, raw and softened candidate phase agreement, offset-only and geometry-adjusted agreement, pose-only extra trees, boosted trees on delay summaries and boosted trees with the frequency evidence added. These implementations do not claim parity with the original single-caller benchmark.

The primary top-one accuracy must reach 60%, lead every control by five percentage points and win at least two of the three dates against the best control on that date. Resample whole source files with replacement 20,000 times and reselect the best control in each resample. The 2.5% quantile of the paired margin must exceed zero. Require a loss of at least eight points when microphone recordings are deranged across the test set. Also reverse channel order and retain the original coordinate convention. Read held labels only after forecasting. A separate 450–1200 Hz on-body band energy comparison checks consistency. It has no role in the decision.

The dates share four individuals and the same room. The clustered interval captures variation across recorded files under this mixture. It cannot certify transfer to other groups, a different recording site or a different species. An interaction timing diagram would describe when calls happened. It could not establish intent or a causal response.
