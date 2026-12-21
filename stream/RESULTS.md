# Searching for unmarked nearby calls

**Stop transfer of this sound-only model.** The system ranked twelve time and location guesses in each window of about four seconds. It never received the positions of tracked birds or the event boundaries at inference. The recordings were selected near a known overlapping call. The test only scores other annotated single calls. It cannot establish a false alarm rate, operate as a continuous census or reconstruct social interactions.

| Group | Annotated calls | Learned | Best of 25 conventional combinations | Lead in percentage points |
|:--|--:|--:|--:|--:|
| [BP01 pilot](pilot/result.json) | 524 in 26 recordings | 305 (58.21%) | 266 (50.76%) | +7.44 [+0.96, +13.56] |
| [BP02 transfer](bp02/result.json) | 1,820 in 113 recordings | 439 (24.12%) | 433 (23.79%) | +0.33 [−2.33, +2.72] |

A hit needed both the correct interval and a predicted position within 75 mm of the target's median beak. Intervals use 20,000 paired whole-recording resamples and reselect the rival inside each resample. Equal recording weighting weakens the pilot evidence. A hybrid that kept only learned timing reached 470 hits on BP02. The locked pass rule required at least 819. Neither a larger radius nor 20 ms of grace restored the lead. The same learned weights and scoring functions ran in both tests.

## Does a clock or frame mismatch explain the transfer loss?

* There are 1,319 BP02 targets with an in-call guess, but only 439 also match in space. Among time-covered targets the median error of the highest-ranked in-call guess rises from 49.4 to 115.2 mm.
* In the [independent review](../reviewfield/SUMMARY.md), the best common translation chosen even with the answers available can reach exactly 510 hits. A single rotation and translation, even allowing reflection, can reach at most 602. A single transformation that expands distances by at most 1.5 times can reach at most 807. These are bounds on moving **existing** proposals, with their times fixed. They do not bound retraining or changing the guesses.
* The reviewer recomputed all 608 aggregate scores and 29,982 window counts, checked repeated coverage and paired targets by position. The transfer loss persisted. Multiple windows can contain a target. Each target is scored only once.
* A [second source check](../crosscheck/) reloaded individually listed longer WAVs across both sets. The independent replays recovered all 1,620 learned proposals on the 135 available windows. There were 349 paired short WAVs with identical five-channel sample arrays. This subset check leaves four long WAVs and 77 short WAVs unavailable at the pinned individual-file paths.

## Verify

~~~sh
python -B stream/ordinary.py
python -B stream/judge.py check
python -B stream/judge.py check --tag bp02
python -B reviewfield/replay.py .
python -B crosscheck/inputs.py fetch
python -B crosscheck/replay.py pilot
python -B crosscheck/replay.py bp02
~~~

See the [pilot rules](PROTOCOL.md), [transfer rules](TRANSFER.md) and [independent analysis](../reviewfield/SUMMARY.md) for exclusions, exact definitions and sensitivity checks.
