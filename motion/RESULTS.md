# Why we kept the failure day

On 9 August 2021 all 519 supplied BP01 test calls have index 0. The [frozen array method](../calibrate/RESULTS.md) selected that index 31 times. A separate [signal check](PROTOCOL.md) was designed to see whether a second sensor could resolve this unusually poor result.

**Verdict — inconclusive.** Every available paired clip that day has at least one constant body channel. The predeclared requirement was fewer than 10% with a flat or identical channel. The signal cannot adjudicate caller identity here. No reference was changed.

| Samples | Available checks | Files | Match to supplied caller | Constant channel | Exact duplicate channels |
|:--|--:|--:|--:|--:|--:|
| Eight earlier BP01 dates | 384 | 139 | 359 | 1 | 0 |
| BP01 August 9 | 327 | 12 | 152 | 327 | 297 |

The earlier comparison includes up to twelve available events per observed slot on each date. It is balanced by construction. In the 327 target clips the room array agrees with the label on 22 occasions and the body contrast agrees with the array on 27 (8.26%). Expected agreement under independent shuffling at fixed marginals is 8.45%. Two files account for 196 of those 327 checks. Another 192 target cases have no paired file in the pinned listing. The same contrast agrees with 67/72 BP02 and 25/51 BP05 supplied indices. See [measurements](measurements.json), [summary and breakdowns](outcomes.json) and [the historical label check](../history/README.md).

## What the boundary values show

The following check was added after the registered verdict. Count values whose absolute magnitude is **exactly 750,000** in the raw float32 arrays. This is a recurring value in BP01. Other groups can exceed it. No hardware specification is inferred.

| Body channel | Constant clips of 327 | Clips with ≥90% at that magnitude | Samples at that magnitude of 1,035,080 |
|--:|--:|--:|--:|
| 0 | 0 | 0 | 0 |
| 1 | 143 | 262 | 985,813 |
| 2 | 317 | 327 | 1,033,984 |
| 3 | 304 | 327 | 1,033,677 |

Every constant channel of a target clip sits at one of these two values. [Per-clip counts](extrema.json) are reproducible. Sustained boundary values can dominate simple power tests. File processing, transmission, sensors and real-world context cannot be disentangled by these observations. The channels may also be related to how the original labels were constructed.

## Check

~~~sh
python -B motion/audit.py score
~~~

To reconstruct directly, first fetch the original metadata and the selected individual sensor files.

~~~sh
python -B stream/ordinary.py
python -B motion/download.py fetch
python -B motion/audit.py check
python -B motion/extrema.py
~~~

Derived measurements from [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2), Maris Basha and colleagues, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
