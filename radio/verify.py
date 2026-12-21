"""Verify the frozen radio scorer outputs on July 31 BP01 development data."""

from fit import *
from lookup import match


def frozen(root=HERE / "models"):
    lock = read(HERE / "train.lock.json")
    assert (
        lock["sources"] == sources()
        and lock["seeds"] == SEEDS
        and lock["steps"] == STEPS
    )
    info = read(root / "summary.json")
    assert info["source"] == sources() and info["calibration"] == lock["input"]
    assert set(info["models"]) == {key(k, s) for k in KINDS for s in SEEDS}
    models = {}
    for k in KINDS:
        row = []
        for seed in SEEDS:
            name = key(k, seed)
            p = root / name
            r = info["models"][name]
            assert sha(p.read_bytes()) == r["sha256"] and r["kind"] == k
            assert (
                r["samples"],
                r["steps"],
                r["seed"],
                r["parameters"],
                r["batch"],
            ) == (2195, 280, seed, 11201, 160)
            assert (
                np.isfinite([x["loss"] for x in r["progress"]]).all()
                and r["progress"][-1]["step"] == 280
            )
            with np.load(p, allow_pickle=False) as data:
                assert all(
                    x.dtype == np.float32 and np.isfinite(x).all()
                    for x in data.values()
                )
                model = load_model(data, "cpu")
            row.append(model)
        models[k] = row
    return models


def score(nets, v):
    y = torch.as_tensor(v, dtype=torch.float32, device="cpu")
    return np.mean([logits(model, y).numpy().astype(float) for model in nets], axis=0)


def replay(root):
    models = frozen(root)
    bank, size = start(False)
    assert digest(bank) == read(HERE / "train.lock.json")["input"]
    info = read(root / "summary.json")
    for k in KINDS:
        t = training(bank, k)
        for net, seed in zip(models[k], SEEDS):
            r = info["models"][key(k, seed)]
            scores = score([net], t)
            hit = int(((scores.argmax(-1)) == np.arange(4)).all(-1).sum())
            print(k, seed, hit, "of", len(t), "GPU summary", r["calibration_hit"])
            assert abs(hit - r["calibration_hit"]) <= 1
        z = t[:51]
        ref = score(models[k], z)
        for perm in [[1, 3, 2, 0], [3, 2, 1, 0]]:
            perm = np.array(perm)
            assert np.allclose(
                score(models[k], z[:, :, perm]), ref[:, :, perm], rtol=0, atol=0.00002
            )
            assert np.allclose(
                score(models[k], z[:, perm]), ref[:, perm], rtol=0, atol=0.00002
            )
            pred = match(ref)[0]
            assert np.array_equal(perm[match(score(models[k], z[:, :, perm]))[0]], pred)
        del t
    print("All nine scorers validated. Only calibration data read.")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root", type=Path, default=HERE / "models")
    replay(a.parse_args().root)
