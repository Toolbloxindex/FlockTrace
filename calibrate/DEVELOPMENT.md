# Development record

The original [single-call comparison](../single/RESULTS.md) had already been evaluated. These experiments reuse those 1,363 BP02 and 4,248 BP05 intervals. They informed the method and its parameters. They supply **no independent confirmation**.

Start with the individual short WAVs from that comparison and the original Parquet metadata, as documented there. The last two commands explore alternatives.

~~~sh
python -B calibrate/studio.py
python -B calibrate/try_pose.py
python -B calibrate/diagnose.py
python -B calibrate/develop.py --device cuda --steps 800
~~~

Each fit took only a group's first-day waveforms and synchronized lists of possible positions. The development scripts looked at previously known answers on later days to compare scorers. The number of positions per call was three in BP02 and four in BP05.

| Group | Fit | Later | Nominal geometry, best variant | Offsets alone, best variant | Joint fit, smooth 3 |
|:--|--:|--:|--:|--:|--:|
| BP02 | 618 | 745 | 69.5% | 82.6% | 87.65% |
| BP05 | 1,477 | 2,771 | 54.6% | 77.7% | 79.75% |

For each call we compute ten pairwise delay curves at 24,414.0625 Hz, each combining a full-clip phase correlation and the mean of short-window phase correlations in a limited band. The nominal and offsets columns above compare eight reductions of these curves. They exclude the other paper-style full-precision baselines. The final column is the mean of the ten responses smoothed in the lag dimension with Gaussian standard deviation three samples and evaluated at the predicted delays.

The joint fit maximizes agreement for **one of** the candidate positions per interval. It uses a smooth maximum, so a clear case contributes chiefly through its most compatible position. Fitted coordinates and channel shifts trade off. They are effective propagation parameters. In both fits one vertical component reached its upper bound. Widening parameter bounds and relaxing the coordinate penalty led to later-day scores of 87.65% and 79.83%. Integrating over small position displacements and varying the beak weight, phase band and aggregation had little consistent advantage.

## Neural challenger

[The contrastive network](mil.py) receives the same physical lag estimates and no caller identities. For each training clip, it distinguishes the recorded set of positions from five wrong sets from other recordings that day. It sums evidence over the possible birds via log-sum-exp. The shared network encodes the two local phase curves around a predicted lag. One variant also receives amplitude differences adjusted for distance. The scorer averages and max-pools pair features before ranking individual positions.

Four fits of 800 steps each on an RTX 3070 took 38.72 seconds including preparing the development examples and evaluating snapshots. The best within-group 200-step no-amplitude results were 86.17% in BP02 and 78.64% in BP05. After 800 updates they were 82.95% and 76.43%. Cross-group training and adding level information produced no consistent advantage over the smoothed physical score. Keep the 200-step no-amplitude model as a comparator. Do not select neural weights using the next evaluation.
