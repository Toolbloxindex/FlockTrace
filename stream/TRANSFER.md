# Transfer to a second flock

[Register](transfer.lock.json) the audio-only inference check after the [pilot](pilot/result.json) passed its thresholds. The original source [manifest](manifest.json), fitted [weights](pilot/final.npz), baselines, scientific endpoint and thresholds in the [protocol](PROTOCOL.md) carry over unchanged. Require the exact SHA-256 digest `3ba557ed0f6ae3c5c46eb3a9a70b8b133ae8ae34efca1a060d03dc7eaeb63f58` for the network archive. No optimization on BP02.

Evaluate 1,820 adjacent single-caller events on 631 windows recorded across 113 source files on May 24–26, 2022. These are new birds and a different time period in the same apparatus. The overlapping calls in the middle have previously been evaluated in a separate experiment that provides candidate poses and short cropped intervals. The neighboring reference positions and identities are reserved until recording the sound-only forecasts. The separate single-caller interval experiment excludes every recording with an overlapping call.

The BP01 pilot recovered 305 of 524, against 266 for the strongest of 25 primary rivals. Its gain of 7.44 percentage points had a paired recording resampling interval from 0.96 to 13.56 points. The boosted timing hybrid using the same spatial network recovered 301, so we have little evidence for a separate advantage from its neural timing component. Keep the hybrids visible whatever the transfer outcome.

Use `python -B stream/judge.py check --tag bp02` for the scored replay. All three forecast files and the execution record must be saved before first joining reference labels.
