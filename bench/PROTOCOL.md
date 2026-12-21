# A second test of waveform reconstruction

The [pilot](../recovery/pilot.json) recovered the exact five-channel samples of 24 paired files. That comparison used an individually published long WAV. The second test requires the same result from the **Parquet audio column** of the long release on distinct recordings across all three groups. The [selection](../recovery/selection.json) and cropping code were frozen before the pilot. No short sample array or caller slot is an input to reconstruction.

## Decision fixed in advance

* Process all 33,625 long single-call windows from the 23 source shards. Check that they map to unique short records in the original metadata. Produce a digest and size for each proposed short waveform and two controls. The controls are the rounded relative sample-count crop and a one-sample circular shift. Use the same numerical conventions as the [pilot](../recovery/PROTOCOL.md).
* Verify 603 published short WAVs from 603 source recordings, excluding the pilot recordings. These are 488 BP01, 104 BP02 and 11 BP05. All were selected by hash after excluding the other short-waveform studies and the long windows used by the acoustic search trial. Record identifiers, dates, onset times, coverage and file sizes have been examined. The selected original short samples have yet to be compared. They may be fetched and stored by a separate process with no decoding. The recovery process must receive no files from that store.
* Seal source, output packet hashes and the digest of the complete table before opening the original clips. Require **603/603** exact channel-major float32 sample digests, at most **512/603** exact for the simple crop and **zero** exact for the shifted control. A miss stops the exact recovery claim. File, association or integrity failures are inconclusive. Confirming this gives a tool for reproducing the observed samples at the fixed source versions. There is no direct reference for the 7,819 missing original paths. Each reconstruction remains identified as derived.
* The 24 earlier recordings, other previously used clips and file-length comparisons provide diagnostics only. None can rescue a failed decision.

## Boundaries and replay

The releases are by Maris Basha and colleagues, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [original](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2) and [companion](https://huggingface.co/datasets/songbirdini/v33da_pp/tree/bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7/padded) revisions are fixed. Read only the audio, filename, time spans and footer ranges of each long file. Require precise HTTP ranges and full digests of the small fields and footer. Record individual audio-column digests. The complete long Parquet object is never transferred, so its whole-file digest is not a check on this access path. Hash all original metadata files in full. Read only candidate positions and paths from those files. Collectively the long ranges total 44,983,330,396 bytes. The local verification WAVs have a separate 100 MB ceiling.

The same pass also computes two compact tables of microphone delay evidence for later studies. No caller identifiers or detection code enter the pass. One computation uses the full audio interval, another averages short-window phase correlations with the fast Fourier transform on GPU or CPU. A set of nominal signal-processing baselines is computed before quantization. The uncompressed audio digests are independent of that arithmetic. A CPU and a GPU may differ at rounding boundaries in the compact evidence. Score claims on those arrays require separate plans. The comparison here concerns audio integrity only.

~~~sh
python -B bench/fixture.py
python -B bench/recover.py fetch
python -B bench/capture.py --fetch --device cpu --output cache/benchmark
python -B bench/recover.py check
~~~

For an accelerator use `--device cuda`. Use a fresh cache for a new pass. Each file is handled separately and the uncompressed recordings are discarded. Keep at least 9 GB free. The first run must save the full digest with `seal` before using `record`. The table hash includes unrounded audio digests. Platform variation in speed measurements does not affect that hash. The check stage requires identical sound and column digests and reports feature packet agreement separately to allow cross-device evaluation. A short-file-only check can run with `python -B bench/recover.py audit` after the WAV fetch.
