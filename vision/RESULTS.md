# Which pixels belong to the candidate?

**Use the coordinates within each camera view.** For these composites, add (994, 724) to top-view points or (994, 0) to back-view points to mark the original 2,976 × 2,016 image. Use the points directly on the extracted views. Applying an additional subtraction moved the candidate boxes away from the birds in every date and view tested.

The [pinned code](https://github.com/marisbasha/v33da/blob/119b59088cba9b4b873a081152d7bb8bacb21f65/v33da/data/dataset.py) subtracts each origin and falls back to another time or the entire view if necessary. This study evaluates the box rule on the pinned public data. It cannot establish how a model in the [original paper](https://arxiv.org/abs/2610.38109) was trained or how much the scores would change.

## Matched frames

One clip per recording, 12 per date, 36 per group. For each fixed track box, how often does its central area have more foreground activity on the matching frame than on another frame from the same date? A perfect rank is 1.0, ties count as one half and an unrelated mapping averages 0.5. We average across tracks, recordings and dates. The [protocol](PROTOCOL.md) was locked at [4e4c075](https://github.com/Toolbloxindex/FlockTrace/commit/4e4c075a34517a1adbc67d61bafc00515fbd4c65). The [two-group replication](transfer.lock.json) was locked at [52b3f95](https://github.com/Toolbloxindex/FlockTrace/commit/52b3f952d1f7f1660bbfb332b2d05dbd590c4e1d).

| Group | View | Subtract | Local | Gain | Median origin error | Whole view with subtraction |
|:--|:--|--:|--:|--:|--:|--:|
| [BP01](bp01.result.json) | Top | .474 | .967 | .492 | 7.2 px | 121 / 144 |
| BP01 | Back | .480 | .939 | .459 | 17.1 px | 76 / 144 |
| [BP02](bp02.result.json) | Top | .508 | .985 | .477 | 10.8 px | 74 / 108 |
| BP02 | Back | .480 | .973 | .493 | 8.2 px | 40 / 108 |
| [BP05](bp05.result.json) | Top | .512 | .973 | .461 | 7.2 px | 106 / 144 |
| BP05 | Back | .495 | .955 | .460 | 16.1 px | 75 / 144 |

All registered thresholds passed. For each group and view, no gain among 19,999 date-stratified randomizations reached the observed value, giving a one-sided value of 1/20,000 conditional on exchangeability. The origin estimate came from an unrestricted search on the entire composite. Local coordinates needed zero whole-view fallbacks. All 108 MP4s had the frame counts in their corresponding metadata.

## Checks beyond the registered decision

The [independent review](../reviewvision/SUMMARY.md) replayed the paired ranks and permutations and decoded the source videos separately. It tested raw luma edges near landmarks under 625 translations. The declared origin beat even the **best** tested displacement of at least 64 px on each of 18 date-view combinations. Restricting the first test to 298 direct matches where neither convention needed a fallback kept gains of .455 to .523. An adjacent pose frame sometimes did just as well. This evidence supports approximate spatial alignment. It cannot identify an exact offset, timing, track identity or caller.

An [arithmetic check](counts.py) repeated the public rule's float32 operations before converting to double. It matched every fallback case and 1,583 of 1,584 integer rectangles in the sampled test. One **local** BP05 back-view rectangle for track 0 in file `BP_2023-07-12_06-41-59_935957_0120000/4333.mp4` differed at the right edge by a pixel (2,028 versus 2,029). Both versions used the identical central grid, x cells 237 through 248 and y cells 32 through 43. The paired score is unchanged.

**How often can this arise?** We applied the square-box and fallback logic to all 33,625 metadata rows, with the declared frame counts, at most eight selected times and the same view sizes. The [metadata census](counts.json) estimates what those rules would request. The actual videos for these 33,625 rows were not all decoded. The LFS listing contained 33,619 referenced video paths.

| Camera | Candidate clips | Whole view under subtraction | Whole view with local points | Borrowed times under subtraction |
|:--|--:|--:|--:|--:|
| Top | 122,923 | 95,661 | 0 | 1,853 |
| Back | 122,923 | 61,031 | 0 | 1,728 |

Each view has 895,595 selected candidate times across all clips. All local boxes are geometrically valid by this rule. Validity only means the crop intersects the view with adequate dimensions. Occlusions and nearby animals remain possible.

## Reproduce

~~~sh
python -B vision/analyze.py score pilot
python -B vision/analyze.py score confirm
~~~

For a source replay add PyAV 19.1.0, NumPy, SciPy, requests and PyArrow. The two download commands request about 213 MB of metadata and 45 MB of MP4. No access token is required.

~~~sh
python -B stream/ordinary.py
python -B vision/choose.py fetch
python -B vision/analyze.py check pilot
python -B vision/analyze.py check confirm
python -B vision/counts.py
python -B reviewvision/audit.py
~~~

Use `python -B vision/listing.py` to enumerate the public video objects separately. Derived summaries, crops, rankings and tests use [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2), by Maris Basha and colleagues, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
