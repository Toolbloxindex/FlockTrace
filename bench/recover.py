"""Verify the frozen recovery test. No bird identities or caller slots are used."""

from pathlib import Path
import argparse, json
from capture import sha, read, HERE, ROOT, signature, PARTS, inventory, unseal
from pairs import selected, fetch, read_wav, guard as pilot_guard
from crop import samples

LOCK = HERE / "manifest.json"
PLAN = HERE / "plan.lock.json"
FILE = HERE / "recovered.json"
DEFAULT = ROOT / "cache" / "benchmark"


def manifest():
    d = signature()
    for k in (
        "bench/recover.py",
        "bench/catalogue.py",
        "bench/rehearsal.py",
        "bench/fixture.py",
        "bench/PROTOCOL.md",
        "recovery/manifest.json",
        "recovery/pilot.json",
        "recovery/selection.json",
        "recovery/plan.lock.json",
    ):
        d[k] = sha((ROOT / k).read_bytes())
    return d


def guard():
    inventory()
    pilot_guard()
    assert (
        manifest() == read(LOCK)
        and sha(LOCK.read_bytes()) in read(PLAN)["snapshot"]["command"]
    )


def save(path, data):
    if path.exists():
        raise FileExistsError(path)
    path.write_bytes((json.dumps(data, sort_keys=True, indent=2) + "\n").encode())


def shards(folder):
    source = signature()
    for i, rec in enumerate(PARTS):
        meta = read(folder / f"note{i:02d}.json")
        assert (
            meta["shard"] == i
            and meta["program"] == source
            and meta["n"] == rec["rows"]
        )
        assert set(meta["columns"]) == set(rec["intervals"])
        for k, (_, __, digest) in rec["intervals"].items():
            if digest is not None:
                assert meta["columns"][k] == digest
        need = {
            f"packet{j // 150:03d}.npz"
            for j in range(rec["base"], rec["base"] + rec["rows"], 150)
        }
        assert set(meta["packets"]) == need
        for name, digest in sorted(meta["packets"].items()):
            b = (folder / name).read_bytes()
            assert sha(b) == digest
            j = int(name[6:9]) * 150
            yield unseal(b, j, min(j + 150, 33625))


def catalogue(folder):
    rows = []
    for d in shards(folder):
        for i, j in enumerate(d["ids"]):
            assert len(rows) == int(j)
            rows.append(
                [
                    d["digest"][i].tobytes().hex(),
                    d["controls"][i, :32].tobytes().hex(),
                    d["controls"][i, 32:].tobytes().hex(),
                    int(d["n"][i, 0]),
                    int(d["n"][i, 1]),
                ]
            )
    assert len(rows) == 33625
    return rows


def seal(folder):
    rows = catalogue(folder)
    return dict(
        sound=sha(json.dumps(rows, separators=(",", ":")).encode()),
        n=len(rows),
        columns={
            i["shard"]: read(folder / ("note%02d.json" % i["shard"]))["columns"][
                "audio"
            ]
            for i in PARTS
        },
        code=sha(LOCK.read_bytes()),
        packets=[
            h
            for i in PARTS
            for _, h in sorted(
                read(folder / ("note%02d.json" % i["shard"]))["packets"].items()
            )
        ],
    )


def score(folder, previous, allow_features=False):
    first = seal(folder)
    first = json.loads(json.dumps(first))
    if allow_features:
        print(
            "Exact packet digests",
            sum(
                x == y
                for x, y in zip(first["packets"], previous["packets"], strict=True)
            ),
            "of",
            len(first["packets"]),
        )
        assert len(first.pop("packets")) == len(previous.pop("packets")) == 225
    assert first == previous
    rows = catalogue(folder)
    original = selected("confirmation")
    report = []
    for d in original:
        x = read_wav(*d["short"])
        ref = samples(x)
        pred, ordinary, roll, n, length = rows[d["row"]]
        report.append(
            dict(
                row=d["row"],
                n=n,
                digest=ref,
                match=pred == ref,
                ordinary=ordinary == ref,
                rolled=roll == ref,
                group=d["group"],
                direct=pred,
            )
        )
    assert len(report) == 603

    def totals(v):
        return dict(
            n=len(v),
            **{k: sum(r[k] for r in v) for k in ("match", "ordinary", "rolled")},
        )

    t = totals(report)
    groups = {
        b: totals([x for x in report if x["group"] == b])
        for b in sorted(set(x["group"] for x in report))
    }
    checks = dict(
        full=len(rows) == 33625,
        exact=t["match"] == 603,
        rounding=t["ordinary"] <= 512,
        shift=t["rolled"] == 0,
    )
    return dict(
        overall=t,
        cohorts=groups,
        decision="GO" if all(checks.values()) else "STOP",
        checks=checks,
        clips=report,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["freeze", "fetch", "seal", "record", "check", "audit"]
    )
    p.add_argument("--folder", type=Path, default=DEFAULT)
    a = p.parse_args()
    if a.stage == "freeze":
        inventory()
        pilot_guard()
        save(LOCK, manifest())
        print(sha(LOCK.read_bytes()))
        return
    guard()
    if a.stage == "fetch":
        fetch("confirmation")
        return
    if a.stage == "seal":
        save(FILE, seal(a.folder))
        print(sha(FILE.read_bytes()))
        return
    if a.stage == "audit":
        original = selected("confirmation")
        x = read(HERE / "result.json")
        assert all(
            row["digest"] == samples(read_wav(*d["short"])) and d["row"] == row["row"]
            for row, d in zip(x["clips"], original, strict=True)
        )
        assert x["overall"]["match"] == sum(
            q["direct"] == q["digest"] for q in x["clips"]
        )
        print("Original audio and digest comparison", x["overall"])
        return
    d = score(a.folder, read(FILE), a.stage == "check")
    r = HERE / "result.json"
    if a.stage == "record":
        save(r, d)
    assert d == read(r)
    print(d["overall"], d["cohorts"], d["decision"])
    print(sha(r.read_bytes()))


if __name__ == "__main__":
    main()
