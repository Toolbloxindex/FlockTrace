# Reproduce FlockTrace

Use the repository root as the working directory. Keep Python assertions enabled. The [viewer](FlockTrace.html), [note](note/FlockTrace.pdf) and the three checks below work offline once their dependencies are installed. They require no account or GPU.

## Pick the depth of the check

| Command | Requirements | What runs |
|:--|:--|:--|
| `python -B reproduce.py` | Python 3.12 standard library | Hashes, plan snapshots, count consistency and decisions |
| `python -B reproduce.py --measure` | Python and NumPy | Everything above, then a second implementation of neural inference and a check of the audio digest tables |
| `python -B reproduce.py --full` | [Python packages](requirements.txt) and Node 22 | Both prior checks, location predictions, conventional fits, paired comparisons, viewer logic and secondary score checks |

The quick path takes seconds. Allow several minutes for the full check. The runner reports each step, forces single-threaded numerical libraries in its subprocesses and hides CUDA devices. It prints the failed command and output if a check fails. The full command reuses the fitted neural weights.

The local reference environment used Python 3.12.14, NumPy 2.5.5, PyTorch 2.10.0+cu128 on CPU, and Node 22.17.1. From an activated virtual environment, install just NumPy for the independent check or the complete set for the full check.

~~~sh
python -m pip install numpy==2.5.5
python -B reproduce.py --measure
python -m pip install -r requirements.txt
node --version
python -B reproduce.py --full
~~~

The [evidence index](EVIDENCE.sha256) covers the study files, viewer and PDF. The separate packaged ZIP also has a `REVISION` and `RELEASE-SHA256SUMS` covering the delivered files, including the runner and documentation. These checks detect changed bytes. Compare the repository revision with the intended source independently. Preserve original line endings, including on Windows.

## What should agree?

* **Location.** The [frozen inputs](where/inputs.json) and [18 fitted networks](where/models/summary.json) cover three flocks, three signal configurations and two seeds. There are ten conventional methods. The main outcome is 31,642 hits in 49,918 locations versus 28,889 for the best conventional method. The [NumPy replay](reviewwhere/independent.py) uses direct angle differences and double precision. Across all 54,365 main and stress locations, every joint and power-only decision agreed. One phase-only decision in BP05 crossed the 50 mm boundary. The original PyTorch outcomes stand. See [the drift record](reviewwhere/audit.json).
* **Relinking.** The three primary counts are 10,876, 7,010 and 3,452 complete matches. The full runner regrades the stored forecasts and includes a separate adverse date. The [independent review](reviewtrack/SUMMARY.md) also reconstructed all 33 methods across 23,364 scenes using the original metadata.
* **Audio.** The [offline digest check](reviewarchive/published.py) reconstructs the frozen commitment from the proposed lengths and sample hashes, including two controls. It checks all 33,625 rows, 603 confirmation results and 100 examples from a second source. It cannot verify samples that lack an original file. The [reader tests](bench/check_reader.py) cover decoding, WAV output, resumption and digest rejection.
* **Viewer.** [The JavaScript test](desk/exercise.cjs) uses stand-ins for browser objects. It compares all 344 displayed predictions on 93 frames, exercises controls and checks audio buffer creation. Browser layout and audible playback require a separate manual check. The [gallery guide](desk/README.md) lists the controls and source transformations.

The full runner also regrades the movement, caller calibration, camera, silent video and historical label comparisons. A successful replay can reproduce a negative verdict. It does not imply every hypothesis passed.

### Optional offline checks

To reconstruct the assignment predictions from the included daily input tables, including the fitted tree alternatives, run these additional CPU commands. They can take several minutes.

~~~sh
python -B radio/forecast.py replay pilot
python -B radio/forecast.py replay stress
python -B radio/forecast.py replay confirm
~~~

To verify the hero figure and PDF, install the rendering dependencies and run these commands in order. The first rendering step writes temporary overlays under `cache/`. Byte comparisons can depend on the platform and font renderer.

~~~sh
python -m pip install -r requirements-figures.txt
node desk/exercise.cjs --figures
python -B desk/figure.py --check
python -B note/build.py --check
~~~

## Optional checks using the original recordings

The following steps use the network. The first command fetches [23 metadata partitions](stream/main.json) automatically, totaling 212,810,297 bytes. The second fetches [five overlap partitions](sources.json), totaling 347,522,715 bytes. The downloaders reserve disk space, so begin with at least 6 GB free. Files are pinned by revision and checked by hash.

~~~sh
python -B stream/ordinary.py
python -B source.py --fetch
python -B where/samples.py check
python -B where/train.py verify
python -B where/score.py check pilot
python -B where/score.py check confirm
~~~

To reproduce training separately, run `python -B where/train.py train --device cuda --out cache/refit` with the metadata in place and an unused output directory. The [original fit](where/models/summary.json) used a Tesla T4, Python 3.13.18, PyTorch 2.14.1+cu130 and NumPy 2.4.6. It took 371.54 seconds including metadata retrieval. Floating-point ties, accelerator libraries and seeds can affect a fresh fit. To check the released result, use the exported weights.

Further source-level procedures differ in download size. Work in a separate copy for programs that rewrite audit summaries.

| Question | Procedure |
|:--|:--|
| Do the nine examples match their video and audio? | [Gallery reconstruction](desk/README.md) |
| Do raw records reproduce the assignments? | [Reference checks](radio/ASSIGNMENT.md) and [independent replay](reviewtrack/SUMMARY.md) |
| Can one missing file be reconstructed? | [Preview and bounded download](bench/RESTORE.md) |
| Can the entire audio commitment be rebuilt? | [Full-column procedure](bench/PROTOCOL.md) uses about 45 GB of range requests. The [original reviewer](reviewarchive/verify.py) needs the original packets and WAV cache. |
| Can we verify the separate demo files? | [Sample comparison](sample/RESULTS.md) |
| Can a camera find candidate landmarks? | [Camera study](continuous/README.md) documents a GPU-to-CPU numerical mismatch with identical final decisions. |

## Read the decisions in order

The project began with caller attribution. It ended with a measurement study of radio location. The intermediate studies share data and motivate later questions. Earlier access to the scenes limits the independence of the evidence.

| Evidence | Decision |
|:--|:--|
| [Known overlapping interval](METHOD.md), [training replica](device/README.md), [transfer](transfer/REPORT.md), [pilot review](review/SUMMARY.md), [transfer review](review02/SUMMARY.md) | The BP01 model transferred to BP02. The BP05 check was inconclusive. |
| [Isolated calls](single/RESULTS.md), [nearby sound events](stream/RESULTS.md), [review](reviewfield/SUMMARY.md) | The general transfer requirements failed. |
| [Learned microphone calibration](calibrate/RESULTS.md), [independent check](reviewalign/SUMMARY.md), [body channels](motion/RESULTS.md) | Calibration failed the three-group rule. The extra sensor could not adjudicate the adverse day. |
| [Historical reference changes](history/README.md), [camera coordinates](vision/RESULTS.md), [geometry review](reviewvision/SUMMARY.md), [color order](colors/RESULTS.md) | Pin the revision, use local image coordinates and keep track indices explicit. |
| [Silent video](silent/RESULTS.md), [visual agreement](continuous/README.md) | The motion advantage failed. A separate agreement rule accepted 167 of 210 reserved images, with all four proposed locations within tolerance on every accepted image. |
| [Motion across sensors](radio/RESULTS.md), [review](reviewradio/SUMMARY.md), [assignment](radio/ASSIGNMENT.md) | Simultaneous radio helped reconnect known tags. A special neural advantage failed. |
| [Location rule](where/PROTOCOL.md), [forecasts](where/predictions/sealed.json), [results](where/RESULTS.md) | The network passed in all three groups. It failed almost everywhere beyond familiar positions. |

The [source and credit record](ATTRIBUTION.md) lists the data revisions and modifications.
