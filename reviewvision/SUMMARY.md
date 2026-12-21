# Independent camera-coordinate review

**Use each stored landmark in its own view.** For these clips, to locate a landmark on the composite image, add (994, 724) for the top view or (994, 0) for the back view. The evidence supports approximate spatial registration. The exact best pixel offset, track identity, synchronization and historical training pipeline remain unresolved.

## What reproduced

I regraded both frozen score tables, recomputed all daily ranks with half credit for ties and checked the reported origin errors from the supplied translation estimates. Both views passed every registered check in all three groups. With 19,999 seeded within-date frame permutations, preserving both views together, no draw reached the observed gain. The reported one-sided value is 1/20,000 throughout. I reproduced the null means to within 10⁻¹². I did not regenerate the study's foreground images, Fourier peaks or loader boxes.

| Group and view | Locked local | Locked subtract | Direct pairs only, gain | Edge local | Edge unshifted | Displaced rival |
|---|---:|---:|---:|---:|---:|---:|
| BP01 top | .967 | .474 | +.479 (22) | .968 | .489 | .812 |
| BP01 back | .939 | .480 | +.474 (67) | .946 | .468 | .855 |
| BP02 top | .985 | .508 | +.455 (34) | .843 | .487 | .639 |
| BP02 back | .973 | .480 | +.523 (68) | .981 | .458 | .892 |
| BP05 top | .973 | .512 | +.474 (38) | .892 | .475 | .631 |
| BP05 back | .955 | .495 | +.489 (69) | .958 | .468 | .805 |

A rank is the fraction of eleven same-day alternative frames beaten by the correct frame. The main averages weight tracks within clips, clips within dates and dates equally. The exploratory direct-pair column instead averages over the 298 tracks with direct boxes under **both** conventions, excluding borrowed or whole-view fallbacks. The remaining advantage weakens an explanation based solely on fallback behavior.

## Independent pixel challenge

The test in `SCOPE.md` used 108 distinct recordings, checking object sizes, SHA-256, frame counts, dimensions, the selected middle frame and the corresponding filename, source, date and track structure in the filtered Parquet records. It reads no caller, color or body-sensor column. The body-check preference in the manifest applies to 73 clips, so the sample need not represent all published clips.

For each raw luma frame I measured clipped absolute image gradients on a four-pixel lattice. Each landmark got a 13 × 13 patch of gradient samples, then the retained landmarks were averaged within each track. This proxy needs neither background subtraction nor RGB conversion. The unshifted comparator tests the stored numbers directly on the composite image. It deliberately omits loader crop fallback and clipping.

I evaluated 625 shifts from −96 to +96 pixels per axis in eight-pixel steps around each declared origin. Requiring every tested patch and the unshifted comparator to fit the image retained all 792 view-tracks and 3,821 of 3,960 landmarks. A displaced rival chooses its best translation at least 64 pixels away using the **other two dates**. The declared origin beats this rival on every one of the 18 date-view combinations. It even beats the best such displaced translation chosen on the date being scored. All same-date maxima are within 22.7 pixels of the declared origins. This is a finite grid challenge, without a claim of global optimality.

## Additional exploratory checks and limits

* Within a single frame, the mean edge strength near the declared landmarks beats their four cardinal translations by 64 pixels in 88.7–96.0% of comparisons across group-view cells, versus 52.9–58.6% on other frames. At eight pixels the same-frame rates are only 60.8–64.9%. Small biases remain plausible. Allowing any shift fitted on the other dates improves just one of six cell means, by .00063.
* As a time-of-day control I sorted recordings by timestamp in each date and paired consecutive recordings. Enumerating all 2¹⁸ assignments within those pairs gives one-sided gain probabilities at most 2/2¹⁸ for the locked tables and 1/2¹⁸ for all edge comparisons. Both randomization exercises require conditional exchangeability. Neither establishes transfer to other cameras or dates.
* Holding the image fixed and using preceding or following pose coordinates instead changes the group-view mean rank by at most .0051 and sometimes improves it. This comparison uses its own common valid support. The test has little power to resolve a one-frame lag. Averaging over tracks is invariant to permuting their identities. Registration cannot validate callers or resolve label disputes.
* The published tracks may derive from the same images. Agreement is a consistency check on coordinates. It cannot certify independent annotation, identify mistakes in a private pipeline, establish data leakage, or predict downstream recognition gains. No paper score was reproduced.

## Replay

Run `python -B audit.py [FlockTrace_root]` with PyAV, NumPy and PyArrow, tested with 19.1.0, 2.5.5 and 26.0.1. Root discovery works when this directory is placed at `FlockTrace/reviewvision`. Supply the pinned `vision` JSON files, the 108 objects at `cache/footage/<sha>.mp4` and ordinary metadata shards at `cache/ordinary/v33da-*.parquet`. The program checks `inputs.json` and regenerates `replay.json` on one CPU thread. MP4 hashes are verified. Only selected metadata columns and paths are read. There is no remote access.

Derived analysis of [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2), Maris Basha and coauthors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The reviewed [public loader](https://github.com/marisbasha/v33da/blob/119b59088cba9b4b873a081152d7bb8bacb21f65/v33da/data/dataset.py) is the comparison named in the protocol. This directory contains original code and aggregate statistics, without video, track or identity records.
