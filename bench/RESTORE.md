# Recover a missing five-channel WAV

The original [V33DA release](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2) at the pinned revision has 33,625 distinct microphone paths. Its 23 Parquet tables contain positions and names, with null embedded audio fields. Our inventory found 25,806 of those names among the published individual files. The [padded companion](https://huggingface.co/datasets/songbirdini/v33da_pp/tree/bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7/padded) embeds the longer audio, including the observations needed for the remaining 7,819. This tool crops the longer recordings in their original sample clock and creates replacement audio under a separate output directory. It requires no GPU or account.

**Result.** In a test on 603 further recordings, every reconstructed sample matched the corresponding short file exactly on all five channels. The same test with independently rounded sample counts matched 431. Shifting our proposed sample sequence by one sample matched none. The 603 references came from distinct recording files. They were compared only after the [full reconstruction digest](recovered.json) was frozen in [eb9b352](https://github.com/Toolbloxindex/FlockTrace/commit/eb9b3523cf44a0095c195b31c22e2a83c88d3b36). See [requirements](PROTOCOL.md) and [per-clip results](result.json).

| Group | Rows | Short files listed | Missing | Confirmation exact | Simple rounding |
|:--|--:|--:|--:|--:|--:|
| BP01 | 16,219 | 9,987 | 6,232 | 488/488 | 351/488 |
| BP02 | 11,577 | 9,990 | 1,587 | 104/104 | 72/104 |
| BP05 | 5,829 | 5,829 | 0 | 11/11 | 8/11 |
| All | 33,625 | 25,806 | 7,819 | 603/603 | 431/603 |

## Try a single clip

From the repository or the compact restoration package root, on Python 3.12 with assertions enabled, run

~~~sh
python -m pip install numpy scipy requests zstandard
python -B bench/check_reader.py
python -B bench/restore.py --row 0
python -B bench/restore.py --row 0 --cap-gib 0.1 --fetch
python -B bench/restore.py --legacy 0
~~~

The first restore command is a local preview. The second downloads at most 0.1 GiB and writes to `cache/restored/audio/juvExpBP01/`. It verified the first 48 MiB range in testing. The last command checks the existing file. Padded row zero and original row zero happen to coincide. **Only 43 of 33,625 row numbers coincide.** For other calls, use the exact original path or an explicit index convention. Both numbers start at zero.

~~~sh
python -B bench/restore.py --path audio/juvExpBP01/BP_2021-08-05_08-40-49_416952_0460000_3571.wav
python -B bench/restore.py --legacy 0 1 4
python -B bench/restore.py --missing --shard 0 --fetch
python -B bench/restore.py --missing
~~~

The last line previews **all** missing paths. Add `--list` for their filenames, padded indices, original indices and expected sample hashes. Start from a clean output folder and keep these derived files separate from the originals. To restore all unlisted audio in a single pass with an explicit request cap, run

~~~sh
python -B bench/restore.py --missing --cap-gib 45 --fetch
~~~

A clean full pass over missing paths spans 38 compressed blocks with a combined upper bound of about 39.1 decimal GB before retries. With the tested SciPy writer, output is about 564 MB. A single block can be over 1 GB. Fetching one late item can still need that much transfer. Request several rows together to share the prefix. The default 4 GiB cap includes retries per invocation. Resume by rerunning the same command. Completed files are verified and skipped. A mismatch stops the tool without overwriting the file. The cap resets on each invocation. Supply `--output` to change the destination root.

## What the hashes cover

The [crosswalk](crosswalk.npz) joins unique names against full original metadata, independent of row order. The [sample table](waveforms.npz) stores per-row length and SHA-256 of channel-major little-endian float32 samples. Reconstruction rounds released event seconds to the millisecond grid, computes both padded and short bounds on the **source clock**, then subtracts the source origin. The [crop](../recovery/crop.py) respects the available end of the recording. The native frequency is 24,414.0625 Hz and the integer WAV header says 24,414. The generated container can have a different header and byte length from the original. Each written WAV is read back and checked.

The [extra diagnostics](additional.json) found agreement for **6,587 distinct short WAVs** including the 603 confirmations, 24 pilot, 5,611 isolated and 349 nearby calls. Only the 603 determine the locked decision. All 25,806 listed file sizes were consistent with the estimated sample count and observed 112-byte overhead. Four short intervals needed a truncated final margin, including one unlisted file. Every unlisted result had nonzero variation on every channel. There is no published short waveform in this listing to compare against those 7,819 reconstructions. Treat them as derived observations. In a separate [direct test](../sample/RESULTS.md), we later located 18 of those names among the authors’ [GitHub examples](https://github.com/marisbasha/v33da/tree/119b59088cba9b4b873a081152d7bb8bacb21f65/data/v33da_sample). Each of the 18 matched our prediction on every sample and channel. The remaining 7,801 still lack a direct comparison. The checks cannot establish whether a different revision or any particular model run had access to every file.

## How to verify

[The streaming reader](restore.py) is specific to these 23 files. The [frame inventory](frames.json) locates the Zstandard data frames in each pinned audio column. Its [generator](pages.py) checks the source footer, dictionary ordinals, null counts and dictionary index definitions. The reader also checks definition levels on plain pages. The reader decodes the required prefix according to the [Parquet encodings](https://parquet.apache.org/docs/file-format/data-pages/encodings/) and compares every proposed crop with the independent PyArrow pass. It never trusts a candidate solely because its length is right. Unsupported formats or digest differences are errors. A live test of rows 0, 1, 4, 1024, 1027, 26524, 26526, 33000, 33003 and 33008 across three shards and both page types requested 201,326,592 bytes, then verified all ten offline.

For the original experiment and deeper checks use the full repository. The [reconstruction protocol](PROTOCOL.md) has the independent full-column PyArrow path. After retrieving the [original metadata](../stream/ordinary.py), `python -B bench/indexed.py --refresh` regenerates the joins and checks them, and `python -B bench/pages.py` checks the pinned layout. `python -B bench/additional.py` requires all the earlier caches from the pilot, confirmation, [single-call](../single/RESULTS.md) and [nearby-call](../stream/RESULTS.md) studies.

## Credit and modifications

Maris Basha and colleagues released [V33DA](https://huggingface.co/datasets/songbirdini/v33da) and [V33DA++](https://huggingface.co/datasets/songbirdini/v33da_pp) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [Who Called?](https://arxiv.org/abs/2610.38109). This project adds a computed row map, timing conversions, manifests, summaries and cropped outputs. Preserve the source attribution, license link and modification notice with derived data. No endorsement is implied.
