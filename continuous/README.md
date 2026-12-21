# From trimmed calls to longer recordings

The [relinking experiment](../radio/ASSIGNMENT.md) used the poses already supplied in individual call windows. The [temporal review](../reviewtrack/SUMMARY.md) shows that a simple tracker remains competitive when little has moved between observations. Two questions matter for a more realistic test. Can the camera measure a credible reference without consulting the radio? How much does that reference leave out? This study ends at the instrument check. Continuous tracking across gaps is untested.

## Two sources

* The [V33DA release](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2) by Maris Basha and coauthors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), supplies calibration clips and the first camera test. The pairing results and earlier studies already exposed the released positions and identities on these dates. The present reference check concerns new video inputs.
* [BirdPark group recordings](https://doi.org/10.5281/zenodo.13144875) by Rüttimann and colleagues contain longer, synchronized recordings in four groups. Read the [apparatus description](https://doi.org/10.7717/peerj.20203) and [file documentation](https://zenodo.org/records/13144875) for the sampling scheme. The repository provides a bounded [range reader](pull.py) and [ZIP member index](directory.json). The original HDF5 and MP4 files stay in a local cache. Respect the source terms for that archive, listed as GPL-2.0-or-later.

### Development recording

We selected the BP01 recording beginning **August 2, 2021 at 09:57:43**, precisely because one V33DA record overlaps. Of 16 HDF5 names in the public group archive, it is the only one with an exact stem match in the trimmed benchmark. The raw file contains 20,000 frames at 390625/8192 Hz. All **588 numbers** in the shared seven-frame window agree exactly across the 21 radio fields and four transmitters. The matching window begins at zero-based frame 3,889 and the trimmed filename suffix is 3,892. This one observation does not establish a general timestamp conversion. We use this recording for development only.

The two members, indices 14 and 15, used 776,454,339 compressed bytes. The local SHA-256 digests of the decompressed HDF5 and MP4 are `f6a0acb13365943b2130fdd0617221bf372b5b4f4dab36624b2a2c4f91620004` and `cb298486b388db84805a73cc5b982b859dc5b044bdbcfb7c75c5c04f19a3fb61`. Verify with `python -B continuous/pull.py --fetch 14 15` and, with original V33DA metadata cached, `python -B continuous/snapshots.py`.

## Camera reference

Select public MP4s by hash, round-robin within each date across recordings. Exclude all BirdPark source stems, previous visual examples and the reserved first-flock silent-video pilot recordings. Exclude individual clips used in the silent development study. Read the central frame only, downsample the composite fourfold to planar YUV, and retain the top-view subimage. Position errors are Euclidean distances in **original top-view pixels**. No acoustic input, identity metadata or radio reading is given to the detector at inference.

| Partition | Dates in 2021 | Clips | Files | Role |
|---|---|---:|---:|---|
| Learn | July 31, August 1 and 3 | 480 | 170 | Fit the camera readers |
| Tune | August 2 | 72 | 51 | Screen reliability |
| Held | August 4–8 | 210 | 176 | Check the frozen readers on previously unused footage |

A [two-scale convolutional network](landmark.py) produces heatmaps for five landmarks. For identity-aware versions, four more channels predict the respective backpack centers. Two color readers provide an averaged heatmap. A third network sees brightness, local detail and contrast only, using the same model size as a single color reader. A fourth predicts the four strongest distinct local backpack peaks from brightness, with no identity targets. All train on random crops of 96 by 96 reduced pixels with shared changes of orientation, small exposure jitter and a mixture of landmark-centered and background samples.

The [development plan](camera-pilot.lock.json) defines a clear frame independently of the radio. Each color channel must have a positive peak, at least 0.5 logit advantage over any location more than 48 native pixels from the peak, and agreement within 24 pixels between the two networks. The four locations must be at least 60 pixels apart. Evaluate all four identities within 28 native pixels each, both before and after the clear-frame filter. An automated color reader can fail, particularly during close contact or an occlusion. Its decisions cannot by themselves establish biological identity.


### What the camera comparison rejected

In [72 development frames](visual/tune.json) all 288 locations from the two color networks fell within the tolerance, with 3.21 pixels median error. All 67 clear frames passed. The brightness-only reader already succeeded for 66 frames, or 282 markers. The color advantage of 8.33 percentage points missed the required ten. The standalone reader failed its test.

### A second reading at anonymous detections

A [different test](agreement-pilot.lock.json) asks whether **selected** camera measurements can serve as an optical reference. A brightness-only detector proposes four anonymous locations. At each location a [patch classifier](patches.py) reads local color statistics from a 19 by 19 reduced-pixel square. It receives no image coordinates or wider context. Choose the most likely one-to-one assignment, and check that all four agree with the separate full-context color estimates. Abstain on a weak lead, low confidence, poor spatial agreement or any failure of the original clear-frame rule. Both methods have common training images, so agreement alone cannot guarantee correctness.

The 72 development frames yielded 62 admissions and 62 complete matches to the released visual coordinates. The [frozen source list](agreement.sources.json) and new test define the criteria for August 4–5 and a second check on August 6–8. The results can only support a selective measurement in a familiar camera. Comparison with longer recordings will need to report coverage again.

### Radio-only development work

A [neural map](gridnet.py) fits a location distribution in the coordinates of the top camera directly from an individual transmitter's relative phases and signal powers. Each device has a fixed identifier. Six days of paired camera and receiver measurements provide 93,888 frames from 369 recording files, excluding August 2. At inference, signal readings are the only observation. For a separate assignment score we provide four anonymous, unordered visual positions, without orientation.

On the centers of 2,101 **development** clips from August 2 the network reached 90.18% of transmitter locations within 120 image pixels. The nearest stored signal reached 82.04%. Median distance was 25.31 vs 41 pixels. Given the four visual centers, the model recovered 2,007 complete assignments vs 1,888 for the best of the [explored kernel lookups](spatial.py). The development fit on an RTX 3070 used 3,200 updates and 721,600 parameters, taking about 38 s with intermediate scoring. This experiment informed the subsequent design. Neither physical accuracy nor an advantage over stronger methods follows from this single development date.


## Held-image results

[All 210 proposed readings](visual/agreement.pred.npz) were frozen in [3d3eafc](https://github.com/Toolbloxindex/FlockTrace/commit/3d3eafc1c80b33fc129cabe3a9aa1e505625cea0) before scoring. The last three dates were evaluated after the [confirmation decision](agreement-confirm.lock.json). The conditional optical reading passed both stages.

| Split | Frames | Files | Admitted frames | Admitted files | Whole frames within 28 px | Without abstention | Median / p90 on admissions |
|:--|--:|--:|--:|--:|--:|--:|:--|
| [Aug 4–5](visual/agreement.pilot.json) | 84 | 78 | 69 | 64 | 69/69 | 75/84 | 5.11 / 9.02 px |
| [Aug 6–8](visual/agreement.confirm.json) | 126 | 98 | 98 | 81 | 98/98 | 114/126 | 5.19 / 10.60 px |

The method reads **167/210 frames** and abstains on 43. All 668 admitted marker locations pass. The 21 failures from applying the patch method without abstention fall among the rejected frames. Reassigning names cyclically or rotating forecasts by half the sample within date yields no complete matches in either subset. The brightness-only assignment applied at the same peaks gets 68/69 and 97/98. This narrow comparison reinforces why color superiority was rejected. With two earlier readers trained on the same scenes, agreement does not imply statistical independence.

Use Python with assertions and the repository dependencies. The first three commands need no video. The final commands require the pinned metadata and video decodes using PyAV 19.1.0.

~~~sh
python -B continuous/validate_camera.py score tune
python -B continuous/agreement.py score pilot
python -B continuous/agreement.py score confirm
python -B stream/ordinary.py --fetch
python -B continuous/camera.py learn tune held --fetch
python -B continuous/replay.py
~~~

The original strict CUDA comparison, `python -B continuous/agreement.py check confirm --device cuda`, passed on the RTX 3070 used for prediction, as did the pilot. On CPU the strict comparison of intermediate floats failed. Two frames changed the ordering by peak strength. After spatial sorting the anonymous locations were identical. A separate [CPU decision replay](replay.py) checks identities, admissions, every count and every proposed position without modifying that original test. [Measured differences](visual/cpu.json) include up to 5.49 pixels in an auxiliary full-color coordinate. All proposed locations, accepted frames, labels and success counts reproduced exactly. To refit the four camera readers into a fresh output directory use `python -B continuous/train_camera.py --device cuda`.
