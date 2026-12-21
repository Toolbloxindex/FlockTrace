# Silent two-call matching, sampling plan

**Is there an event-linked visual signal beyond stable individual appearance?** In each pair of calls we reveal which two individuals are involved, then ask which one produced which call. The calls are in the same source recording, at least 0.5 seconds apart after subtracting their durations, with equal numbers of frames, distinct supplied caller indices and no shared clips. There are only two assignments. A rule using only the identities of the two individuals, their usual rates, a recording identifier or clip length should have no advantage. An important caveat is that posture, nearby animals and camera artifacts may still vary between the two times.

The [released tags and slots](../history/README.md), timing and all earlier studies are already known. The present study uses **new video from entire other recording files**. During case construction, the supplied labels are used to make the pairs. They need to be hidden from the developed visual systems on the test data. This is a new image test on a familiar benchmark. Do not equate 3,156 clips with 3,156 independent animals or prospective observations. Do not frame the task as finding call intervals or natural speaker frequency estimation.

## Before video access

The [selector](selection.py) excludes every recording represented in the prior camera, color, initial example or official GitHub sample. From [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2) it uses MP4s of 5–15 frames whose object size does not exceed 1.2 MB. Pair greedily between the largest two available caller groups in each recording and length stratum. Break ties with a hash of the video path. Take pairs round-robin across source recordings, then limit by date. This creates a deliberately conditioned population. Apply the following split before accessing any new video. All plans and files here relate to public data from Maris Basha and colleagues, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The derived pair assignments and crop files are new.

| Role | Group | Dates | Pairs | Recordings |
|:--|:--|:--|--:|--:|
| Develop | BP01 | July 31 – August 3, 2021 | 800 | 93 |
| Select | BP01 | August 4 | 76 | 10 |
| Pilot | BP01 | August 5–8 | 253 | 70 |
| Transfer | BP02 | May 24–26, 2022 | 320 | 79 |
| Separate challenge | BP05 | July 10–12, 2023 | 129 | 43 |

The August 9 BP01 cohort supplies no usable pairs in this population. BP05 has a [discrepancy in visible color](../colors/RESULTS.md). Retain the supplied slots. Test groups must not inform the models, feature pipeline, hyperparameters or stopping points. We may test alternative models on the development and selection partitions. Freeze the complete comparison in a separate protocol before evaluating the first test images. No access to these 702 reserved pairs in the first acquisition.

## Input design

For each candidate, extract the 112-pixel square around a fixed location in each view. Center it on the across-time median of 85% head and 15% beak, constrained to remain in its own camera view. Use [the verified local coordinates](../vision/RESULTS.md) and eight times evenly spaced between first and last, rounding to the nearest integer with ties to even. Average 2 × 2 pixels of decoded luma to obtain 56 × 56. This discards color but still shows stable plumage patterns, background and pose. Keep tracked positions separately for controls. The acquisition code verifies every compressed MP4 against its pinned SHA-256 before decoding it in memory. It never uses audio, radio or body data.

The total listed video input is 1,205,699,065 bytes across the five partitions. Bound requests at 1.85 GB including retries and use one at a time. Stop on any digest, schema or geometry issue. The two development partitions involve no paid compute to acquire. GPU training, any cloud session and the evaluation plan are decided separately.
