# Which tracked backpack looks yellow?

**Question.** In BP05, which of tracks 2 and 3 has stronger yellow at the tracked backpack? Slots are zero-based. The current [source metadata](https://huggingface.co/datasets/songbirdini/v33da/blob/d8c4d256864474d1d58810c25ac9c9c4b01d8db2/metadata.json) lists purple, red, yellow, brown. The [data card](https://huggingface.co/datasets/songbirdini/v33da/blob/d8c4d256864474d1d58810c25ac9c9c4b01d8db2/README.md) describes fixed, experiment-local backpack codes. We test visible colors as measured by this camera. An index can be useful for attribution even if the visible color and the color code differ. Field records or the authors would be needed to identify which interpretation of the names was intended.

## Prior evidence

The [image registration test](../vision/PROTOCOL.md) used 108 clips. Looking at nine central frames after that test suggested that BP05 track 3 was the brighter yellow. A first check using all 108 found a positive 3-minus-2 difference on all 36 BP05 images. Both red and blue contrasts also worked on BP01 and BP02. The [historical correction](../history/README.md), tags and [on-body results](../motion/RESULTS.md) were already known before designing this check. Only the new recordings below count for the locked test. We have seen other data such as acoustics from these dates. The same small set of animals appears repeatedly.

## Fresh images

Use the [manifest](files.json) from [pick.py](pick.py). Skip all 108 source recordings from the registration test, all three camera development recordings and each source represented in the authors' GitHub sample. Require 5–13 frames and a published MP4 no larger than 1 MB. Select by hashed recording name and hashed video path within recording. Take a single middle frame at index floor(n / 2). The 120 MP4s may be fetched and verified against individual LFS digests before locking the plan. No pixel values may be read until then.

* First test uses 24 BP05 recordings on July 10, 2023 plus 24 BP01 and 24 BP02 controls, eight files on each of three dates within each control group.
* The unchanged repeat uses 24 further BP05 recordings per day on July 11 and 12. Both days must pass separately.
* No choice of recording, time or camera based on visible quality. No caller target, movement, radio, acoustic or body-sensor input. Top view only. Add (994, 724) to each local point on the composite.

## Measurements and thresholds

Use raw decoded 8-bit RGB. Round each coordinate to its nearest pixel, breaking ties to even. For each pixel calculate three values. Red equals R − max(G, B), blue equals B − max(R, G) and yellow equals min(R, G) − B − |R − G| / 2. At each landmark take the mean of the largest 64 values inside an 18-pixel radius disc minus the median over a 30–44 pixel annulus. Repeat at the beak as a negative location control. The beak itself can be reddish.

For every BP05 day require all of the following.

1. The yellow contrast at backpack 3 exceeds backpack 2 in at least 21 of 24 recordings. Require a median difference of at least 25 intensity units.
2. In at least 20 of 24, the backpack difference exceeds the same-frame beak difference. Require an absolute median beak difference of at most 12 units.
3. As a color control, the red contrast at backpack 1 exceeds backpack 3 in at least 20 of 24.

Within BP01 and BP02 separately require at least 20 of 24 positive differences for each color. Compare the red strength of the first track with the last, and the blue strength of the last with the first. Count ties as failures. No significance inference across animals. Any numerical miss stops the full claim. File or structural failure makes it inconclusive. The code and rules are locked before the first test, with a second decision record before the repeat. This study establishes camera color contrast only. It cannot say which individual called, what color every track wears across time, or why naming, pose and sensors might differ.

Adapted from [V33DA](https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2), Maris Basha and colleagues, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The new measurements are color contrasts and counts on selected frames. The transfer cap is 95 MB of selected video. CPU only.
