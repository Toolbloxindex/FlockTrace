"""Preserve the BP02 decision and document why the combined run could not complete."""

import argparse
import numpy as np
from scipy.signal import butter, sosfiltfilt
import revised as g
from split import RATE, decode

PRIMARY = g.HERE / "primary.json"
UNRESOLVED = g.HERE / "challenge.json"
FORECAST_SHA256 = "4c152564ab4d6f00098cdedb67037ab0567fbb2465f4209c967edfe9797502cc"
PRIMARY_SHA256 = "3bf921ba91ecae2f181babcec920e2b557fdfef6c14637257536678702a22791"


def body_slot(signal):
    # Descriptive only. Relative band power 3 ms into the annotated call,
    # against both flanks of the original 10 ms margin. No relabelling.
    h = butter(4, [450, 1200], fs=RATE, btype="bandpass", output="sos")
    p = sosfiltfilt(h, signal) ** 2
    a, b, c = np.rint(np.array([0.001, 0.008, 0.013]) * RATE).astype(int)

    def mean(x):
        return x.mean(1) + 1.0e-8

    gain = mean(p[:, c:-c]) / np.sqrt(mean(p[:, a:b]) * mean(p[:, -b:-a]))
    assert np.isfinite(gain).all() and gain.shape == (4,)
    return int(np.argmax(gain))


def audit(v):
    assert v["part"] == "bp05" and v["source"] == g.sha(g.LOCK)
    fields = [
        "event_onset_sec",
        "event_offset_sec",
        "overlap_caller_onset_sec",
        "overlap_caller_offset_sec",
        "overlap_caller_bird_colors",
        "overlap_caller_bird_names",
        "bird_color",
        "bird_name",
        "vocalizer_idx",
        "video_stem",
        "date",
        "accelerometer",
    ]
    t = list(g.select("bp05", fields))
    files = sorted(set(r["video_stem"] for r in t))
    assert len(t) == 33 and len(files) == 23
    winners = {k: np.argmax(a, axis=1) for k, a in v["scores"].items()}
    assert all(
        np.shape(a) == (33, 4) and np.isfinite(a).all() for a in v["scores"].values()
    )
    rows = []
    for i, r in enumerate(t):
        a, b = r["event_onset_sec"], r["event_offset_sec"]
        assert abs(v["lengths"][i] / RATE - (b - a + 0.020)) < 0.001
        same = [
            (c, n)
            for c, n, l, h in zip(
                r["overlap_caller_bird_colors"],
                r["overlap_caller_bird_names"],
                r["overlap_caller_onset_sec"],
                r["overlap_caller_offset_sec"],
                strict=True,
            )
            if (a, b) == (l, h)
        ]
        assert len(same) == 1 and same[0][1] == r["bird_name"]
        c, n = same[0]
        rows.append(
            dict(
                row=i,
                day=r["date"],
                file=files.index(r["video_stem"]),
                name=n,
                focal_color=r["bird_color"],
                timed_color=c,
                conflict=c != r["bird_color"],
                supplied_index=int(r["vocalizer_idx"]),
                body=body_slot(decode(r["accelerometer"])),
                choices={k: int(p[i]) for k, p in winners.items()},
            )
        )
    mismatch = sum(r["conflict"] for r in rows)
    assert mismatch == 13
    supplied = {
        k: sum(r["choices"][k] == r["supplied_index"] for r in rows) for k in winners
    }
    return dict(
        status="INCONCLUSIVE",
        conflicts=mismatch,
        n=len(rows),
        files=len(files),
        rows=rows,
        matches_if_using_supplied_index=supplied,
        body_matches_if_using_supplied_index=sum(
            r["body"] == r["supplied_index"] for r in rows
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for k in ["audit", "record", "check"]:
        mode.add_argument("--" + k, action="store_true")
    a = parser.parse_args()
    g.locked()
    g.fetch(False)
    assert not g.S.exists() and g.sha(g.F) == FORECAST_SHA256
    old = g.read(g.F)
    if a.check:
        fresh = g.predict(True)
        for part in g.GROUPS:
            g.pilot.test(old[part], fresh[part])
    primary = g.assess("bp02", old["bp02"])
    if a.record and not PRIMARY.exists():
        g.save(PRIMARY, primary)
    assert g.read(PRIMARY) == primary and g.sha(PRIMARY) == PRIMARY_SHA256
    challenge = audit(old["bp05"])
    if a.record:
        assert not UNRESOLVED.exists()
        g.save(UNRESOLVED, challenge)
    assert g.read(UNRESOLVED) == challenge
    g.verdict.show(primary)
    print(
        "BP05", challenge["status"], challenge["conflicts"], "conflicting focal colors"
    )
    print("Reports", g.sha(PRIMARY), g.sha(UNRESOLVED))


if __name__ == "__main__":
    main()
