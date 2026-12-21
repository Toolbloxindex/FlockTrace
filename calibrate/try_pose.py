"""Descriptive development analysis on the earlier, already evaluated intervals."""

from studio import load
from arrays import series, fit, reference, values
import numpy as np


def summary(b, cal, target):
    val = values(b["cc"][target], b["pos"][target], cal)
    y = b["y"][target]
    return " ".join(
        "%s=%.1f" % (k, 100 * np.mean(v.argmax(1) == y)) for k, v in val.items()
    )


def study(k):
    b = load(k)
    take = b["days"] == min(b["days"])
    print(k, take.sum(), (~take).sum(), flush=True)
    s = series(b["cc"][take])
    p = b["pos"][take]
    settings = [
        ("nominal", reference()),
        ("clock", fit(s, p, rigid=True)),
        ("pose", fit(s, p)),
    ]
    for name, cal in settings:
        print(k, name, np.round(cal["offsets"], 2), summary(b, cal, ~take), flush=True)
        if name == "pose":
            print(
                np.round(cal["mics"]).astype(int).tolist(), cal["pair_init"], flush=True
            )
            z = load(5 if k == 2 else 2)
            print("other", summary(z, cal, np.ones(len(z["pos"]), bool)), flush=True)


if __name__ == "__main__":
    for k in (2, 5):
        study(k)
