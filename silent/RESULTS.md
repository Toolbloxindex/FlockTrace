# Did the video reveal the caller?

**Stop after development.** The time-varying image models together matched 54 of 76 pairs in the selection set. The same network looking at a still frame from each video matched 60. The moving clips could contain useful cues. This result gives us no reason to credit motion for these scores or to spend the remaining test set.

| Input | Best or combined correct of 76 |
|---|---:|
| Proposed average of clip and motion scores | 54 |
| Two-view clips, three seeds | 55 |
| Motion channels, three seeds | 46 |
| Still images, three seeds | **60** |
| Pose, movement and engineered image features, boosted trees | 57 |
| Engineered image features alone, forest or boosted trees | 53 |
| Pose alone, boosted trees | 50 |
| Mean variation across all pixels | 36 |

## Why a still image can compete

The [sampling plan](SAMPLING.md) pairs clips from the same recording with equal frame counts and different supplied callers. Both competing assignments use both individuals exactly once. Stable appearance alone adds the same total score to both permutations. But the images also show posture, place, the surroundings and potentially mouth position. A successful assignment does not identify which of those cues was used. Furthermore, the 76 pairs come from just ten recordings, and model checkpoint selection used these very pairs. The scores are optimistic development numbers.

## Method and decision

We decoded 1,752 videos (648,819,934 bytes) from BP01 with verified hashes. A full input records two views at eight times. The 44,432-parameter convolutional scorer is shared between views and candidates. The clip version sees a time-averaged image, spatial detail, signed deviations and absolute frame differences. The motion version sets the first two channels to zero. The still control sees only frame index four of the eight samples, with spatial gradient channels. All use paired ranking and within-event losses, random shared shifts and flips, AdamW and 600 steps per seed. The three seeds are 105687, 68219 and 932821.

At step one and every 50 steps, select by accuracy minus .18 times logistic loss on the selection set. Within each family, average the three selected score differences before deciding the winner. The primary method averages the clip and motion differences, giving half credit to exact ties. The registered screen required at least 60% and a gain of at least five percentage points over the strongest still or engineered control. The observed difference is **−7.89 points**. The local RTX 3070 run took 122.19 seconds including CPU controls and used no cloud resources. We left the 702 reserved pairs unscored and did not request their videos for this study.

## Reproduce

From the repository root, `python -B silent/check.py` verifies all 22 margin vectors, selected checkpoints, stored weights, the combined decision and the input seals. The [training logs](screen/results.json) record every selection step. Replaying a fit may vary by hardware.

To rebuild the development data with the original metadata cached, run `python -B silent/media.py train tune --fetch` with PyAV installed. This downloads only the original videos in the two development lists and checks the crop hashes. Then run `python -B silent/develop.py --device cuda --out cache/refit-silent`. An early exploratory run used smaller subsets of the training fold. It was excluded from this score.

Data derived from [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2), Maris Basha and coauthors, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The weights and recorded margins are from this analysis. Original videos and crops are excluded.
