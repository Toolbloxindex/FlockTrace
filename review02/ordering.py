"""Diagnostic label and body-order checks. Never change the primary outcome."""

import sys
import numpy as np
from inputs import Path, batch, read, save, records, sensor, SIZES
from statistics_check import paired, boots


def check(root, part):
    q, identity, timed = records(root, part)
    fields = ["accelerometer"]
    b = [
        sensor(r["accelerometer"], x)
        for x, r in zip(q, batch(root, part, fields), strict=True)
    ]
    raw, edge, solo = np.array(b).T
    n = SIZES[part]
    keys = (
        ["model", "frequency"]
        + ["constant%d" % j for j in range(1, n)]
        + ["phat", "soft", "latency", "fitted", "pose", "tree", "matched"]
    )
    tab = read(root / "transfer/predictions.json")[part]["scores"]
    pred = np.stack([np.asarray(tab[k]).argmax(axis=1) for k in keys], axis=1)
    y = np.array([r["slot"] for r in q])
    files = np.array([r["video_stem"] for r in q])
    report = {}
    for tag, mask in [
        ("edge_agrees", edge == y),
        ("edge_differs", edge != y),
        ("solo_agrees", solo == y),
        ("solo_differs", (solo >= 0) & (solo != y)),
        ("both_agree", (solo == y) & (edge == y)),
        ("both_same_other", (solo == edge) & (edge != y)),
    ]:
        if not mask.any():
            continue
        z = (pred[mask] == y[mask, None]).astype(float)
        v = report[tag] = paired(z, keys)
        if len(z) > 100:
            v["ci"] = boots(z, files[mask], keys)["gap_ci"]
    # Unrestricted worst-case substitutions that turn a registered model-only
    # win into a win by the strongest full-set rival. Fixed groups, fixed scope.
    a = paired((pred == y[:, None]).astype(float), keys)
    w = pred[:, keys.index(a["best"])]
    help_model = (pred[:, 0] == y) & (w != y)
    threshold = (a["right"] - a["rival_right"] - 0.05 * len(y)) / 2
    report["fragility"] = dict(
        substitutions_below_5pp=max(0, int(np.floor(threshold)) + 1),
        model_only_edge_favors_best=int(sum(help_model & (w == edge))),
        model_only_both_favor_best=int(sum(help_model & (w == edge) & (w == solo))),
    )
    if part == "bp05":
        # The comparison is conditional on the observed focal and timed color
        # discrepancy. This is diagnostic, not an assignment learned for testing.
        flip = np.array([0, 1, 3, 2])[y]
        candidates = dict(
            edge=edge,
            solo=solo,
            **{
                k: pred[:, keys.index(k)]
                for k in ["model", "tree", "fitted", "matched"]
            },
        )
        for name, index in candidates.items():
            used = (index >= 0) & (y != flip)
            difference = (index[used] == y[used]).astype(int) - (
                index[used] == flip[used]
            )
            _, ix = np.unique(files[used], return_inverse=True)
            signs = np.bincount(ix, weights=difference)
            report[name] = dict(
                n=int(sum(used)),
                focal=int(sum(difference == 1)),
                swapped=int(sum(difference == -1)),
                other=int(sum(difference == 0)),
                file_wtl=[
                    int(sum(signs > 0)),
                    int(sum(signs == 0)),
                    int(sum(signs < 0)),
                ],
            )
    return report


if __name__ == "__main__":
    root = Path(sys.argv[1])
    v = {k: check(root, k) for k in ("bp02", "bp05")}
    print(v["bp02"]["fragility"], v["bp05"]["fitted"], v["bp05"]["edge"])
    save("ordering", v)
