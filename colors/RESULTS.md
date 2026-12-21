# Track 3 shows more yellow than track 2 in BP05

**All 72 images agree.** At the reported backpack landmark, a fixed measure of yellow contrast was stronger on track 3 than on track 2 in each of 72 recordings. The [metadata](https://huggingface.co/datasets/songbirdini/v33da/blob/d8c4d256864474d1d58810c25ac9c9c4b01d8db2/metadata.json) lists yellow at 2 and brown at 3. This discrepancy matters for an overlay or color-based lookup. Keep explicit track numbers and preserve the original fields.

The test compares the 64 most yellow pixels in an 18-pixel radius disc to a nearby background ring. The [protocol](PROTOCOL.md) specifies how we chose the measure, including the earlier images that prompted the question. The [first test](pilot.lock.json) and [second test](confirm.lock.json) were frozen before their respective 72 and 48 source videos were viewed. Each contributes a single top-view frame. No caller index, radio, audio or body signal entered the calculation.

| BP05 date | 3 above 2 at backpack | Median difference | Median at beak | Backpack difference above beak difference | Red control passed |
|:--|--:|--:|--:|--:|--:|
| [10 July 2023](pilot.json) | 24/24 | +64.26 | −1.38 | 24/24 | 24/24 |
| [11 July](confirm.json) | 24/24 | +59.30 | +0.15 | 24/24 | 24/24 |
| [12 July](confirm.json) | 24/24 | +60.78 | −0.98 | 24/24 | 24/24 |

All numbers are in decoded RGB intensity units. The BP05 red control compares tracks 1 and 3. In BP01 and BP02, the first track had stronger red than the last and the last stronger blue than the first in all 24 recordings per group. The raw-image replay reproduced both result files.

## Interpretation

The [earlier release](../history/README.md) had different color and index assignments. Neither that history nor a photograph establishes who called. A color code might be used as an identifier, and these images repeatedly show the same subjects. The result supports a **visible contrast at the reported positions on three dates**. Inferring an identity change or switching caller labels based only on hue could break a working geometry match. The [speaker scores](../calibrate/RESULTS.md) continue to use the current references.

## Reproduce

~~~sh
python -B colors/audit.py score pilot
python -B colors/audit.py score confirm
~~~

For a direct replay, use PyAV 19.1.0, NumPy, PyArrow and requests. The two download commands use about 213 MB of metadata and 47.2 MB of video, reusing verified objects when present.

~~~sh
python -B stream/ordinary.py
python -B colors/pick.py fetch
python -B colors/audit.py check pilot
python -B colors/audit.py check confirm
~~~

The measurements are derived from [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2) by Maris Basha and colleagues, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
