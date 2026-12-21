# Follow-up on a single date with extreme disagreement

**Trigger.** The [frozen calibration test](../calibrate/PROTOCOL.md) scored 31/519 on 9 August 2021. All 519 supplied indices were 0. The array selected track 3 on 377. Earlier dates had a mix of all four. This audit was designed **after** that finding. The earlier forecasts and supplied slots remain unchanged. No regrading by an inferred permutation.

**Question.** Does a separate, fixed readout of the body-worn waveforms agree with the supplied index or the room-array estimate? Labels may rely on these signals. This comparison checks consistency of measurements and index conventions. It cannot certify the bird's identity or diagnose a fault. A new sensor record is evidence about the pipeline, with shared dependencies on the original labels.

## Sampling before any body decoding

Use the [original pinned release](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2). Include all 327 available individual body WAVs among the 519 final-date events. These cover 12 source recordings, including two with 196 observations combined. In this subset the array chose index 0 on 22 occasions and 3 on 238. Match by the exact published path and check sizes and SHA-256. There are 192 without a paired individual file. On each earlier evaluation date in BP01 sample up to 12 available rows per observed slot by a deterministic hash. This gives 384 balanced checks. Apply the same rule for 72 BP02 and 51 BP05 observations as descriptive references. Store [the cases](cases.json) before any sample decoding. The downloader may verify bytes in a separate process.

## Frozen readout

Replicate the temporal contrast from [the earlier overlapping-call review](../review/SUMMARY.md). Apply a fourth-order 450–1200 Hz bandpass with zero-phase forward and backward filtering at 24,414.0625 Hz. Use mean square power inside the supplied event, excluding 3 ms on each end. Divide by the geometric mean of the power in the 2–9 ms flanks before and after the event. Use a power floor of 1e-10 on the flanks. Pick the strongest ratio. Report whole-interval Hann-windowed band power as a contrast. Record exactly tied waveforms, channels with negligible variance, confusion, event and recording counts. Flag a strong decision if the top ratio exceeds three and exceeds three times the runner-up. The array is the already frozen primary, with no fitting here.

## Interpretation

Require at least 75% agreement with supplied earlier slots overall and 70% on at least six of eight earlier dates. The target must have fewer than 10% of clips with a flat or identical channel. Use the following rules only when both checks pass.

* Count a **conflict** if the on-body choice matches at least 70% of the supplied targets, matches at most 30% of the array choices and a single nonzero array index accounts for at least 60% of decisions.
* Count **body and array alignment** if the on-body choice matches at most 30% of supplied targets and at least 65% of array decisions.
* Otherwise leave unresolved. Report the per-file breakdown and the expected agreement from the two fixed marginals under independent shuffling. These thresholds describe a single selected day, so no population significance test is claimed.

The data are by Maris Basha and colleagues, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [paper](https://arxiv.org/abs/2610.38109) and [repository](https://github.com/marisbasha/v33da) describe the on-body source. This work adds derived measurements. Download at most 98 MB, one request at a time. CPU only.
