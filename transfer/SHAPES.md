# Four candidate slots in BP05

**The first transfer attempt is inconclusive.** The protocol assumed that the number of named callers in the dataset table was the number of pose slots. All 33 BP05 arrays have four nonempty candidate tracks. There are five microphone channels. [The study](https://arxiv.org/abs/2610.38109) lists three BP05 vocalizers with indices 0, 2 and 3 in its individual breakdown. A caller count and the shape of the model input answer different questions.

The first run computed predictions for BP02 in memory and then stopped at the BP05 input shape assertion. No result file was written. It never reached the step that requests either group's focal labels or body signals. We inspected only the dimensions and number of occupied pose slots in BP05. Reproduce the diagnosis with `python -B transfer/shapes.py`.

## Revised input check before outcomes

Keep all of [the original protocol](PROTOCOL.md) except the BP05 slot count. The [original program](test.py) and [original lock](plan.lock.json) are preserved. In the revised run BP02 still has three candidate slots. BP05 has four. Preserve every supplied track and its order, including any without a recorded vocalization. The four constant choices participate in the descriptive BP05 comparison. No removal or reindexing of an inactive track. The model, calibration, temporal partition, primary group, sample sizes, training files, control features, uncertainty, numerical thresholds, shuffle seeds and decision rules do not change. Both prediction sets must be stored before either group is scored.

The amended program binds the original code and the additional shape reader to a new manifest. File transfers are unchanged. No further fetching, training or adaptation is needed.
