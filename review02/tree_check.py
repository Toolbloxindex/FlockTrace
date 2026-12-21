"""Independent BP01-only refit of the strongest locked BP02 control."""

import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from inputs import Path, read, save, batch, FS
from front import extract


def features(audio, pose, cal):
    geo, fields, level, direct = extract(audio, pose, cal, tree=True)
    b = len(level)
    gauss = np.exp(-0.5 * np.square(np.arange(-7, 8)[:, None] / [0.85, 2.4, 4.0]))
    width = fields @ (gauss / gauss.sum(axis=0))
    evidence = width.mean(axis=3)
    central = evidence - evidence.mean(axis=0, keepdims=True)
    values = [
        geo,
        direct,
        level.mean(axis=1),
        level.std(axis=1),
        abs(level).mean(axis=(1, 2)),
        abs(level).mean(axis=2).min(axis=1),
        width.mean(axis=1),
        width.std(axis=1)[..., 1],
        evidence.mean(axis=1),
        evidence.std(axis=1),
        evidence.max(axis=1),
        evidence.min(axis=1),
    ]
    for interval in [slice(3, -3), slice(0, 5), slice(-5, None), slice(6, -6)]:
        values.append(evidence[:, interval].mean(axis=1))
    values.extend(
        [
            fields.mean(axis=1).max(axis=-1),
            central.max(axis=1),
            fields[:, 3:-3].mean(axis=(1, 3)),
            evidence[:, :, 0, 1].std(axis=1),
        ]
    )
    q = np.concatenate([v.reshape(b, -1) for v in values], axis=1).astype(np.float32)
    return np.concatenate([q, q - q.mean(axis=0, keepdims=True)], axis=1)


def model_input(root, part, cal, crop=(0, 0)):
    X = []
    y = []
    a, b = [round(ms * FS / 1000) for ms in crop]
    for r in batch(
        root, part, ["audio", "keypoints_3d", "vocalizer_idx"], training=part == "bp01"
    ):
        audio = r["audio"]
        X.append(features(audio[:, a : audio.shape[1] - b], r["keypoints_3d"], cal))
        y.append(int(r["vocalizer_idx"]))
    return np.concatenate(X), np.array(y)


def run(root):
    cal = read(root / "frozen/calibration.json")
    x, y = model_input(root, "bp01", cal)
    tag = (np.arange(4)[None, :] == y[:, None]).reshape(-1)
    model = HistGradientBoostingClassifier(
        max_leaf_nodes=15,
        min_samples_leaf=24,
        learning_rate=0.07,
        max_iter=135,
        l2_regularization=1.5,
        random_state=8173,
        early_stopping=False,
    )
    model.fit(x, tag)
    print("Trained on BP01", len(y), flush=True)
    preds = read(root / "transfer/predictions.json")
    out = {}
    for part in ("bp05", "bp02"):
        x, y = model_input(root, part, cal)
        z = model.predict_proba(x)[:, 1].reshape(len(y), -1)
        ref = np.asarray(preds[part]["scores"]["tree"])
        out[part] = dict(
            n=len(y),
            max_delta=float(abs(ref - z).max()),
            agreement=int(sum(z.argmax(1) == ref.argmax(1))),
            frozen_correct=int(sum(ref.argmax(1) == y)),
            refit_correct=int(sum(z.argmax(1) == y)),
        )
        print(part, out[part], flush=True)
    for mode, crop in {
        "5": (5, 5),
        "10": (10, 10),
        "early": (0, 10),
        "late": (10, 0),
    }.items():
        x, y = model_input(root, "bp02", cal, crop)
        p = model.predict_proba(x)[:, 1].reshape(len(y), -1).argmax(axis=1)
        v = read(Path("replay_bp02.json"))[mode]
        out[mode] = dict(
            n=len(y),
            tree=int(sum(p == y)),
            model=v["right"],
            gap=(v["right"] - int(sum(p == y))) / len(y),
        )
        print(mode, out[mode], flush=True)
    save("refit", out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
