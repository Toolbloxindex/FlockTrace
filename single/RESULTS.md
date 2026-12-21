# Which bird called when only one called?

**Stop the general transfer claim for single calls.** The same six networks trained on BP01 overlap clips were evaluated without adaptation on 5,611 isolated vocalizations. This question differs from identifying a known target in a mixture. The [plan](PROTOCOL.md) required a five-point lead over the best listed alternative in **both** groups.

| Group | Frozen neural score | Strongest rival | Difference, percentage points |
|:--|--:|--:|--:|
| BP02, 76 recordings | 1,204/1,363 (88.33%) | Fitted phase, 1,187 (87.09%) | +1.25 [−0.21, +2.66] |
| BP05, 198 recordings | 2,852/4,248 (67.14%) | Calibrated phase ±5, 3,233 (76.11%) | −8.97 [−10.88, −7.04] |

Intervals are the middle 95% of 20,000 paired resamples of recordings with rival reselection. Wrong-time audio reduced correct choices to 480 and 1,116. Reversing the microphone order gave 426 and 1,036. The BP05 data contain four candidate tracks but only three observed callers. The rarest has 45 events. BP02 has another 203 intervals in the selected recordings without a listed individual WAV. None were added after scoring. [Complete results](results.json) include date and per-caller breakdowns.

## Reproduce the choices

Run from the root with the documented dependencies. The final command re-extracts features and refits the two tabular comparators. Allow time for 5,611 separate file reads during acquisition. Cached files are checked.

~~~sh
python -B source.py --fetch
python -B stream/ordinary.py
python -B single/waves.py
python -B single/audit.py
~~~

The original `single/test.py check` enforces a tight probability tolerance. It **failed** for two entries in the secondary matched tree in BP05. The following are zero-based event and candidate indices.

| Index | Saved | Refit | Decision in both |
|:--|--:|--:|--:|
| 888, 2 | 0.8383183 | 0.8310503 | 2 |
| 1550, 2 | 0.4225535 | 0.4251676 | 0 |

The cause is unresolved. The [audit](audit.py) reports deviations, checks every decision against the sealed [forecasts](forecasts.json) and requires both full result objects to match. All choices, both reported results, the primary neural scores and the strongest rival's scores reproduced. The strict check and original predictions are preserved.
