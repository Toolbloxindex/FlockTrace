"""A local color classifier for independently found, anonymous luma peaks."""

from camera import images, points, HERE, PROJECT, STORE, read, sha, save, local_to_pix
from reader import forecast, separation, decouple
from validate_camera import clear
from sklearn.ensemble import ExtraTreesClassifier
import numpy as np
from itertools import permutations
import time, sys


def patch_data(pic, loc):
    # Position is deliberately absent. Observe only a small patch and its chromatic background.
    n = len(pic)
    x, y = np.rint(local_to_pix(loc)).astype(int).transpose(2, 0, 1)
    i = np.arange(-9, 10)
    r = i[:, None] ** 2 + i[None, :] ** 2
    image = pic.transpose(0, 2, 3, 1)
    h, w = image.shape[1:3]
    rows = np.clip(y[:, :, None, None] + i[:, None], 0, h - 1)
    col = np.clip(x[:, :, None, None] + i, 0, w - 1)
    crop = image[np.arange(n)[:, None, None, None], rows, col].astype("f")
    base = np.median(crop[:, :, r >= 7**2], axis=2, keepdims=True)
    stats = []
    for mask in ((r <= 3**2), (r <= 5**2), (r > 3**2) & (r <= 7**2)):
        z = crop[:, :, mask]
        shift = z - base
        a, b, c = np.moveaxis(shift, -1, 0)
        features = np.concatenate(
            [
                z,
                shift,
                np.stack(
                    [a - b, a - c, b + c, b - c, c - b * 0.5, np.sqrt(b**2 + c**2)], -1
                ),
            ],
            -1,
        )
        v = np.percentile(features, [4, 15, 50, 85, 96], axis=2)
        stats.extend(list(v))
        stats.extend([features.mean(2), features.std(2)])
    return np.concatenate(stats, axis=-1).astype("f")


def train():
    y = points("learn")[:, :, 2]
    pic = images("learn")
    # Two augmentations of each center, independent of confidence and label.
    rng = np.random.default_rng(814382)
    fields = [
        patch_data(pic, loc)
        for loc in [y, y + rng.normal(0, 5, y.shape), y + rng.normal(0, 7, y.shape)]
    ]
    x = np.concatenate(fields, axis=0)
    slots = np.tile(np.arange(4), len(x))
    return ExtraTreesClassifier(
        n_estimators=192,
        min_samples_leaf=3,
        max_features="sqrt",
        n_jobs=1,
        random_state=124567,
    ).fit(x.reshape(len(slots), -1), slots)


def solve(score):
    choices = np.array(list(permutations(range(4))))
    v = score[:, np.arange(4), choices].sum(-1)
    best = v.argmax(-1)
    margin = np.diff(np.sort(v, axis=1)[:, -2:], axis=1)[:, 0]
    return choices[best], margin


def read_patches(pixels, d, clf):
    anon = decouple(d)
    x = anon["gray"]
    feat = patch_data(pixels, x)
    probs = (
        clf.predict_proba(feat.reshape(-1, feat.shape[-1]))
        .reshape(len(x), 4, 4)
        .transpose(0, 2, 1)
    )
    order, margin = solve(np.log(1.0e-6 + probs))
    likelihood = np.take_along_axis(probs, order[:, :, None], axis=-1).squeeze(-1)
    proposal = np.take_along_axis(x, order[:, :, None], axis=1)
    err = np.linalg.norm(proposal - d["color"], axis=-1)
    return dict(
        order=order,
        proposed=proposal,
        patch=probs,
        confidence=likelihood,
        lead=margin,
        displacement=err,
    )


def qualify(d, p):
    return (
        clear(d)
        & (p["displacement"].max(1) <= 24.0)
        & (p["lead"] >= 1.5)
        & (p["confidence"].min(1) >= 0.28)
    )


def assess(p, d, ref, threshold=28.0):
    mask = qualify(d, p)
    n = len(ref)

    def report(pred):
        delta = np.linalg.norm(pred - ref, axis=-1)
        ok = delta <= threshold
        return dict(
            n=len(ref),
            correct=int(ok.all(1).sum()),
            per_tag=int(ok.sum()),
            admitted=int(mask.sum()),
            exact=int(ok[mask].all(1).sum()),
            correct_at_mask=int(ok[mask].sum()),
            median=None if not mask.any() else float(np.median(delta[mask])),
            p90=None if not mask.any() else float(np.quantile(delta[mask], 0.90)),
        )

    return {
        k: report(v)
        for k, v in {
            "new": p["proposed"],
            "color": d["color"],
            "luma": d["shade"],
            "shift": np.roll(p["proposed"], n // 2, axis=0),
        }.items()
    }


if __name__ == "__main__":
    clf = train()
    with np.load(HERE / "visual/tune.pred.npz", allow_pickle=False) as f:
        d = dict(f)
    q = read_patches(images("tune"), d, clf)
    truth = points("tune")[:, :, 2]
    print(assess(q, d, truth))
    for k in ("confidence", "lead", "displacement"):
        print(k, np.percentile(q[k], [0, 2, 5, 10, 25, 50, 75, 90, 100]).round(2))
