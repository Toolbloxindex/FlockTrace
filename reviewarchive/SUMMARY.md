# Independent audit of the short-waveform archive

**The registered confirmation passes.** All 603 selected five-channel waveforms agree with the sealed SHA-256 predictions. The rounded control matches 431, below its ceiling of 512, and the circular shift matches zero. This demonstrates exact sample recovery on those recordings at these revisions. The 7,819 unlisted paths have no direct waveform reference and remain derived.

| Group | Confirmation clips | Exact | Rounded | Shifted |
|---|---:|---:|---:|---:|
| BP01 | 488 | 488 | 351 | 0 |
| BP02 | 104 | 104 | 72 | 0 |
| BP05 | 11 | 11 | 8 | 0 |

## Independent checks

I read the original objects by their pinned hashes, walked the RIFF chunks with Python's binary structure reader and transposed the interleaved four-byte words without rescaling them. Each reference has five IEEE float32 channels and 112 container bytes outside the sampled data. The 603 distinct source recordings supply 2,089,449 frames per channel. All 603 independently computed one-frame positive rolls match the archived control hashes. The earlier 24 originals give 24, 16 and zero matches in a separate comparison against this archive.

The recomputed sound-table digest is `703eb2cac877525b39b46837084d1712491e6a672d6ab597dcdeb979d575defa`. All 225 packet hashes and 23 shard receipts agree with the frozen metadata. The 33,625 row IDs are exhaustive and unique. Replacing the short filename suffix with the padded suffix reproduces every per-shard ordered path digest. The final numeric filename fields all equal `(floor(47a) + floor(47b)) // 2` for the supplied times. Only 43 rows have the same legacy and padded index. Joining by ordinal would be unsafe.

The local consistency check agrees on every cached name, recording, date, time pair and listed size, including the selected original object hashes. The compact legacy array is a permutation. I did not independently verify each legacy row number against original Parquet metadata. The timing check relies on the compact index, corroborated here by the local timing cache. I used no caller or pose fields.

## Where the rule matters

The additional checks below are exploratory. Each alternative changes only the proposed crop of the same hypothetical long signal. Identical bounds select identical samples. For changed bounds, a length change precludes equality. For every equal-length shift in the confirmation set, I verified that the original's overlapping subsequences differ, which also precludes equality. These are deductions conditional on the reconstructed interval and shared source, without decoding the long Parquet signals again.

| Alternative | Same bounds out of 603 | Wrong length | Same length, shifted |
|---|---:|---:|---:|
| Registered rounded control | 431 | 163 | 9 |
| Trim 48,584 frames from both ends | 572 | 31 | 0 |
| Trim, allowing shortened context at either edge | 583 | 20 | 0 |
| Use integer 24,414 Hz from WAV header | 366 | 192 | 45 |
| Use the raw float32 times promoted to double without restoring milliseconds | 462 | 134 | 7 |
| Use exact integer millisecond floors | 602 | 1 | 0 |

A near-perfect shortcut is important context for the gain over 431. At 24,414.0625 Hz, one millisecond is exactly 3,125/128 frames. The implemented binary64 operations occasionally land just below an integral frame. Across the complete archive, the integer alternative changes 86 intervals, including 19 unlisted cases. The discrepancies are confined to millisecond multiples of 128 and occur at 17 left boundaries, 49 right boundaries and 20 long-window origins.

**Two observed files suffice to expose the issue.** Zero-based padded rows 465 and 2303 both span 73 ms and have 99,438 long frames. Their original RIFF data have 2,271 and 2,270 frames respectively. For row 2303 the binary64 expression `(160.118 + .010) * 24414.0625` gives 3909374.9999999995. Taking its integer part yields the correct half-open crop [48584, 50854). Exact integer arithmetic gives one extra frame. Even an oracle restricted to duration and observed padded length can predict at most 579 of 585 nominally full-context confirmation lengths. Six input combinations have contradictory answers.

## Coverage and limits

* After clipping to the available long audio, all 25,806 listed sizes equal 112 plus 20 times the predicted frame count. Four rows needed end clipping. Three have listed sizes and one, row 15513, is unlisted. None of those four had a direct waveform comparison. Matching size alone cannot validate a one-frame shift.
* The confirmation has one call per recording. All 16 dates are represented, but 488 of 603 are BP01. Of 7,819 unlisted names, 7,294 share recordings with a confirmation clip. Another 104 occur in 80 recordings without a single listed name. Shared recording membership does not establish sample equality for another call.
* With zero failures in 603 hypothetical independent exchangeable draws, the one-sided 95% upper failure rate would be 0.496%, from `1 − 0.05^(1/603)`. With fully shared failures within each day and 16 independent dates it would be 17.1%. For BP05 alone the 11-recording figure is 23.8%. Selection by eligible recording, prior exclusions and uneven group weights preclude a general guarantee for unlisted paths. Without assumptions there is no nontrivial upper bound on the error rate of those paths.
* The review accepts the stated chronology. It does not verify Git publication order, reproduce all exclusions, hash the full long Parquet objects, recompute their audio-column hashes from bytes, or validate any subsequent model. Agreement concerns sampled sound. No claim is made about original container timestamps.

## Replay

Run `python -B verify.py [FlockTrace_root]` with Python and NumPy. The root is automatic from this directory or a direct child of FlockTrace. Keep the two protocols, selection, benchmark parts, recovered table and crosswalk at the pinned revisions. Supply `cache/benchmark/packet*.npz`, `note*.json` alongside them and the 603 short WAVs at `cache/pads/original/<sha256>`. The verifier writes `replay.json`. Add `--pilot` for the 24 earlier short WAVs and `pilot.json`. The optional `--local` additionally checks the three original directory inventories and cached layout name and timing tables, writing `local.json`. The latter cache is unnecessary for the main replay. Both modes reproduced the same main JSON byte for byte.

Derived checks use [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2) and [V33DA++](https://huggingface.co/datasets/songbirdini/v33da_pp/tree/bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7/padded), Maris Basha and coauthors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This directory contains analysis, derived counts and a two-row numerical example. No waveforms are redistributed.
