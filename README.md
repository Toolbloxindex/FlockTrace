# FlockTrace

**Can one radio reading tell you where a zebra finch is?** In a familiar aviary, a neural network put 31,642 of 49,918 tag readings within 5 cm of a camera reference. At locations more than 5 cm from every calibration point for that transmitter, it succeeded just **3 times in 1,954 attempts**.

[**Open live interactive replay**](https://toolbloxindex.github.io/FlockTrace/) · [Download offline HTML](https://github.com/Toolbloxindex/FlockTrace/raw/refs/heads/main/FlockTrace.html) · [Read the five-page note](note/FlockTrace.pdf) · [Reproduce the results](REPRODUCE.md) · [Restore a missing WAV](bench/RESTORE.md)

![Two real frames from the same flock. On one day all four radio estimates are within five centimetres of the visual reference. On the next, one misses by 70.6 centimetres.](desk/comparison.png)

*BP05 on consecutive days. The diamonds mark estimates, the rings mark camera references and the green circles show model support for the selected tag. Even the concentrated patch in the lower panel can be wrong. Errors include height.*

## Try it in a minute

Save [FlockTrace.html](FlockTrace.html) and open it locally with JavaScript enabled. The file contains the models, two camera views and five microphone channels. Inference runs on your device. You can disconnect before opening it.

1. Choose **Four close estimates**. Cover the camera, step a frame and switch from **Plan** to **Height**. Reveal the camera to compare.
2. Choose **A long miss** and focus on **C**. At the scored frame the 3D error reaches 70.6 cm.
3. Choose **Right dots, wrong names**. All three locations are within 5 cm, yet a separate matching algorithm swaps two identities.

The [nine examples](desk/README.md) were selected after scoring to show both successes and failures. The full evaluation uses one midpoint per call clip.

## The location experiment

The [BirdPark team](https://doi.org/10.7717/peerj.20203) suggested using phase measurements to locate transmitters. We paired radio and camera measurements on one date for each flock, then tested on later dates. The [estimator](where/PROTOCOL.md) sees four signal powers, four measured angles and a tag identifier. It receives no camera input, audio, previous position or signal from another bird.

| Flock | Within 5 cm | Neural estimate | Best of 10 conventional methods | Gain in percentage points [95% interval] |
|:--|--:|--:|--:|--:|
| [BP01 pilot](where/ordinary-1.json) | 8,448 / 13,352 | 63.27% | 56.48% | +6.79 [5.61, 8.11] |
| [BP02 confirmation](where/ordinary-2.json) | 14,217 / 21,366 | 66.54% | 61.11% | +5.43 [4.14, 6.72] |
| [BP05 confirmation](where/ordinary-5.json) | 8,977 / 15,200 | 59.06% | 54.55% | +4.51 [3.20, 5.79] |

The best conventional method used extremely randomized trees with local-mode decoding. The model led on all seven test dates. The [paired bootstrap](where/RESULTS.md) resamples whole recordings and reselects the strongest rival on each draw. These 14,260 scenes come from 379 recording files with recurring birds, tags and perches. The intervals describe variation among these files.

**Use it as a cross-check at familiar positions.** Even among the quarter of estimates with the strongest model support, 271 missed by over 25 cm. The reference comes from released camera tracks. The same enclosure and earlier studies supplied these scenes. Performance on uninterrupted movement, unfamiliar birds and new rooms remains unknown.

## Two other useful results

* **Reconnecting tracks.** When every pose is already visible, [matching tags to anonymous poses](radio/ASSIGNMENT.md) recovered the entire group in 91.53%, 98.43% and 90.84% of scenes. Boosted trees using radio edged out the network on both confirmation flocks. [Carrying the previous prediction forward](reviewtrack/SUMMARY.md) also narrowed the benefit of fresh radio.
* **Recovering recordings.** The [audio tool](bench/RESTORE.md) can reconstruct 7,819 missing short-file paths from the longer public recordings. All five channels matched exactly on 603 confirmation files and [18 missing examples found separately](sample/RESULTS.md). The other 7,801 absent paths lack direct checks.

## Check the evidence

Run this in the repository root with Python 3.12. It checks study files, plan snapshots and reported counts using only the standard library.

~~~sh
python -B reproduce.py
~~~

[Independent inference](reviewwhere/independent.py) reproduced all 54,365 joint hit decisions across the main and overlapping-call samples. One phase-only decision changed at the threshold. [Reproduction instructions](REPRODUCE.md) cover the numerical replay, source data, and studies that failed or remained inconclusive.

Recordings and measurements come from **Maris Basha and coauthors**, [V33DA](https://huggingface.co/datasets/songbirdini/v33da) and [V33DA++](https://huggingface.co/datasets/songbirdini/v33da_pp), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [source revisions, credits and transformations](ATTRIBUTION.md).

## License

Original code and documentation in this repository are licensed under the [MIT License](LICENSE). Third-party zebra finch datasets (V33DA / V33DA++, CC BY 4.0) and external references retain their original licenses; see [ATTRIBUTION.md](ATTRIBUTION.md).
