# A direct test on 18 otherwise absent names

**18 out of 18 exact.** The [GitHub example](https://github.com/marisbasha/v33da/tree/119b59088cba9b4b873a081152d7bb8bacb21f65/data/v33da_sample) contains original microphone WAVs that were absent at those paths in the [pinned public release](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2). Each was independently available to test a specific [reconstruction](../bench/RESTORE.md). We compared a digest of every float32 sample in channel order plus the exact length.

| Subset | Files | Distinct recordings in subset | Exact | Shift one sample | Reverse channels |
|:--|--:|--:|--:|--:|--:|
| Absent, 13 BP01 and five BP02 | 18 | 18 | 18 | 0 | 0 |
| Listed, all groups | 82 | 81 | 82 | 0 | 0 |
| All | 100 | 98 | 100 | 0 | 0 |

One recording contributes to both subsets. These are sample-payload checks on the visible example. The comparison cannot verify the other 7,801 absent files or their original headers. The [study decision](PROTOCOL.md) was committed at [cea7db6](https://github.com/Toolbloxindex/FlockTrace/commit/cea7db65b326052709943d32758acf5d25e55997) before opening any individual example. See [all per-file digests](matches.json).

~~~sh
python -B sample/verify.py score
python -B sample/verify.py fetch
python -B sample/verify.py check
~~~

The first command reads only the stored record. The second fetches the 100 WAVs and the metadata table from the authors' immutable Git tree, under 9 MB with no retries. The last checks the raw files. The [version comparison](../history/README.md) uses the extra table separately. Derived summaries of data by Maris Basha and colleagues under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
