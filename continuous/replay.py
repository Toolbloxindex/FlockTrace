"""Cross-device verification, keeping the original raw-array comparison intact."""

from agreement import (
    DAYS,
    OUT,
    PRED,
    predict,
    references,
    select,
    score,
    read,
    sha,
    seal,
    FROZEN,
)
from reader import decouple
from camera import HERE, save
import numpy as np
import argparse


def verify(q):
    assert read(FROZEN) == seal()
    out = {}
    with np.load(PRED, allow_pickle=False) as h:
        assert set(q) == set(h)
        # Raw detector peaks are in strength order. Compare them also in image order.
        for key in ("order", "proposed", "admitted"):
            assert np.array_equal(q[key], h[key]), key
        assert np.array_equal(decouple(q)["gray"], decouple(h)["gray"])
        out["changed_raw_order"] = int((q["gray"] != h["gray"]).any((1, 2)).sum())
        out["max_abs"] = {
            k: float(np.max(np.abs(q[k].astype(float) - h[k]))) for k in q
        }
        for part in DAYS:
            idx, obs = select(part)
            report = read(OUT / ("agreement." + part + ".json"))
            assert report["forecast"] == sha(PRED.read_bytes())
            y = references(obs)
            dest = OUT / ("agreement." + part + ".truth.npz")
            assert report["reference"] == sha(dest.read_bytes())
            with np.load(dest, allow_pickle=False) as gt:
                assert np.array_equal(gt["ref"], y)
            fresh = score(part, obs, {k: t[idx] for k, t in q.items()}, y)
            assert all(
                fresh[k] == report[k]
                for k in ["n", "admitted", "gates", "valid", "daily", "missed_admitted"]
            )
            assert fresh["result"]["proposal"] == report["result"]["proposal"]
            for name in fresh["result"]:
                for subset in ("all", "admitted"):
                    for key in ("scenes", "tags", "hits"):
                        assert (
                            fresh["result"][name][subset][key]
                            == report["result"][name][subset][key]
                        ), (part, name, subset, key)
            out[part] = dict(
                scenes=len(idx), admitted=fresh["admitted"], all_counts_equal=True
            )
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    opt = a.parse_args()
    print(verify(predict(opt.device)))
