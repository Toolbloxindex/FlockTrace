# Which recordings can be recovered?

The [original V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2) lists 33,625 files in the call table. The indexed microphone directory includes 25,806 of those names. All 33,625 embedded audio cells are null. In the fixed source version, BP01 lacks 6,232 names and BP02 lacks 1,587. The BP05 directory includes all 5,829. Six spot checks of absent paths returned 404 and three checks of listed paths yielded RIFF headers. These are statements about public paths at this revision. The underlying data used by the authors for their own experiments are unknown.

The [long-context companion](https://huggingface.co/datasets/songbirdini/v33da_pp/tree/bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7/padded) provides times and long recordings. Both are published by Maris Basha and colleagues under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Use the same stems and recording name across releases. Do not rely on row order. Check identity before reading any scoring slots.

## Proposed reconstruction

Recover the event times on the original millisecond grid, then work in double precision seconds. A sample index is the integer part of the time multiplied by 24,414.0625. Subtract the index of the long window's start, the later of zero and onset minus two seconds, from the two boundaries of the short clip. Its requested start and end have ten milliseconds of padding. Clip the result to the end of the actual recording. Compare the five decoded float32 channel arrays byte for byte in channel-major little-endian order. The original WAV container includes metadata such as a write timestamp. The target is the sampled sound, without the container.

The rule came from exact waveform searches on 349 other single calls inside overlapping-event windows. All corresponding offsets could be predicted. The number of samples from this rule, plus a 112-byte header, predicts 25,803 of the 25,806 listed file sizes even without access to end-of-recording boundaries. File sizes and timestamps have been inspected across the corpus. They provide no test of exact signal values.

## First check

Select one untouched event per source, twelve recordings each from BP02 and BP05. This mirror of the long WAV files lacks a BP01 folder. Exclude all 5,611 isolated clips from the other test, all 349 timing checks and the audio spans already assigned to the off-centre proposal study. Among the remaining paired public WAVs take the first twelve distinct source recordings per group in the filename hash order in [the selector](selectors_finch.py). The primary key is the public name. Freeze the [sample](selection.json), all code and thresholds before downloading the selected audio. Use no pose, caller, cross-correlation with the reference or fitting to the answer.

Pass requires 24 exact matches out of 24. A direct, rounded relative sample-count crop must match at most 18. Circularly shifting one sample must produce zero exact matches. A complete numerical miss stops the proposed method. A missing file, digest mismatch or structural incompatibility is inconclusive. Require a second test on other recordings before endorsing the repair. Reconstructing an absent item can never establish that it equals an unavailable original. The recovered audio must be labelled as derived.

## Replay

From the repository root, `python -B recovery/pairs.py fetch` verifies the 48 pinned WAVs within 92 MB. Run `python -B recovery/pairs.py check` for the evaluation. The selector can separately regenerate the split after fetching the source tables, directory listings and long release metadata. No other clips are needed to verify the 24 pairs.
