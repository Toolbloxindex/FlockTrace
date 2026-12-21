"""Audit the sample digests on a clean copy. This check never reads recordings."""

import argparse
import json
from pathlib import Path

import numpy as np
from verify import N, evidence, index, read, sha

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "reviewarchive" / "controls.npz"


def export():
    """Extract the two controls from the original authenticated packet cache."""
    batches = []
    offset = 0
    for j, digest in enumerate(read(ROOT / "bench/recovered.json")["packets"]):
        p = ROOT / "cache" / "benchmark" / f"packet{j:03}.npz"
        assert sha(p.read_bytes()) == digest
        with np.load(p, allow_pickle=False) as data:
            u = data["controls"]
            assert np.array_equal(data["ids"], np.arange(offset, offset + len(u)))
            assert u.dtype == np.uint8 and u.shape == (len(u), 64)
            offset += len(u)
            batches.append(u)
    assert offset == N
    with TABLE.open("xb") as f:
        np.savez_compressed(f, controls=np.concatenate(batches))


def run():
    x, selection = index(ROOT)
    with np.load(ROOT / "bench/waveforms.npz", allow_pickle=False) as data:
        digests = data["sha"]
        sizes = data["n"]
    with np.load(TABLE, allow_pickle=False) as data:
        controls = data["controls"]
    assert (
        digests.shape == (N, 32) and controls.shape == (N, 64) and sizes.shape == (N, 2)
    )
    assert digests.dtype == controls.dtype == np.uint8
    rows = [
        [
            h.tobytes().hex(),
            c[:32].tobytes().hex(),
            c[32:].tobytes().hex(),
            int(short),
            int(long),
        ]
        for h, c, (short, long) in zip(digests, controls, sizes)
    ]
    signature = sha(json.dumps(rows, separators=(",", ":")).encode())
    assert signature == read(ROOT / "bench/recovered.json")["sound"]
    original = read(ROOT / "reviewarchive/replay.json")
    assert original["seal"]["sound"] == signature
    assert (
        json.loads(
            json.dumps(evidence(x, selection, rows), default=lambda t: t.tolist())
        )
        == original["index"]
    )
    confirmation = read(ROOT / "bench/result.json")["clips"]
    assert len(confirmation) == 603 and {r["row"] for r in confirmation} == {
        r["row"] for r in selection["confirmation"]
    }
    for r in confirmation:
        main, rounded, rolled, n, _ = rows[r["row"]]
        assert r["digest"] == main and n == r["n"]
        assert r["match"] == (main == r["direct"])
        assert r["ordinary"] == (rounded == r["direct"])
        assert r["rolled"] == (rolled == r["direct"])
    t = tuple(sum(r[k] for r in confirmation) for k in ("match", "ordinary", "rolled"))
    assert t == (603, 431, 0)
    extra = read(ROOT / "sample/matches.json")["records"]
    assert len({r["row"] for r in extra}) == len(extra) == 100
    for r in extra:
        i = r["row"]
        assert r["path"] == x["path"][i] and r["listed"] == bool(x["size"][i])
        assert r["observed"] == r["prediction"] == rows[i][0]
        assert r["n"] == r["predicted_n"] == rows[i][3]
        assert r["exact"] and not r["rolled"] and not r["backward"]
    missing = sum(not r["listed"] for r in extra)
    assert missing == 18
    print(
        f"{N} crop records and controls match the prior commitment. Exact, rounded, shifted {t}."
    )
    print(
        f"External sample matches {len(extra)} of {len(extra)}, including {missing} absent paths."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--export",
        action="store_true",
        help="Rebuild controls from the original packet cache into an absent file",
    )
    if cli.parse_args().export:
        export()
    run()
