# Sources and credit

## Zebra finch data

**Maris Basha and coauthors** released V33DA and V33DA++ under the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/). See [Who Called?](https://arxiv.org/abs/2610.38109) and the [reference implementation](https://github.com/marisbasha/v33da/tree/119b59088cba9b4b873a081152d7bb8bacb21f65).

| Source | Use in FlockTrace |
|:--|:--|
| [V33DA, revision d8c4d25](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2) | Original call windows, microphone and video samples, transmitter measurements, tracked coordinates and annotations |
| [V33DA++, revision bfbd233](https://huggingface.co/datasets/songbirdini/v33da_pp/tree/bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7) | Overlapping calls and longer padded recordings used to reconstruct short waveforms |
| [Earlier V33DA, revision ece7b1b](https://huggingface.co/datasets/songbirdini/v33da/tree/ece7b1ba74437972cce1578f32d0d1efd3518c46) | Comparison across the [published label correction](https://huggingface.co/datasets/songbirdini/v33da/commit/8a49224c95e87c3031cf97bae5a5c72ca70632ab) |
| [Example data, revision 119b590](https://github.com/marisbasha/v33da/tree/119b59088cba9b4b873a081152d7bb8bacb21f65/data/v33da_sample) | Direct comparison of reconstructed waveforms against 100 microphone files |

The [interactive replay](FlockTrace.html) and its [illustration](desk/comparison.png) show selected frames from V33DA. The replay crops two camera views, reduces each dimension by half, encodes the result as WebP and adds tracks and projections. It centers the five microphone channels individually, applies a common gain, quantizes to signed 16-bit samples and applies a short fade during playback. [The gallery manifest](desk/gallery.json) identifies the files and their hashes.

The studies select data by date, extract and transform signal features, join names and row indices, estimate sample boundaries, construct comparison tables, train models and add predictions and analysis. Restored audio is derived by cropping the padded source. Sample equality does not imply byte-for-byte equality of the WAV container. Color and identity comparisons keep the source records unchanged.

## Apparatus and a separate timing check

[Rüttimann and colleagues](https://doi.org/10.7717/peerj.20203) describe the BirdPark apparatus and its radio instrumentation. Their [group recording archive](https://doi.org/10.5281/zenodo.13144875) lists GPL-2.0-or-later. The [development check](continuous/README.md) compares a shared window against V33DA. The archive index, reader, file hashes and results document that comparison. The original HDF5 and MP4 members remain outside this repository.

## Reuse

Retain author credit, links to the original data and license, and a description of modifications when sharing the V33DA-derived material. No affiliation or endorsement by the source authors is implied. Original code and documentation in this repository are licensed under the [MIT License](LICENSE). Source licenses apply to their respective third-party material.
