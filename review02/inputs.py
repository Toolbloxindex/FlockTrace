"""Read only the five pinned overlap shards. Write aggregate results."""

from pathlib import Path
import sys, io, json, hashlib
from collections import Counter
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import signal, fft

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
FS = 24414.0625
SIZES = {"bp01": 4, "bp02": 3, "bp05": 4}
COUNT = {"bp01": 2084, "bp02": 1667, "bp05": 33}
FIELDS = """experiment id date video_stem bird_color bird_name vocalizer_idx n_frames event_onset_sec
event_offset_sec context_pad_sec overlap_callers overlap_count overlap_caller_bird_names
overlap_caller_bird_colors overlap_caller_onset_sec overlap_caller_offset_sec overlap_voc_count""".split()


def read(p):
    return json.loads(p.read_bytes())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(name, v):
    Path(name + ".json").write_text(
        json.dumps(
            v, allow_nan=False, sort_keys=True, indent=2, default=lambda x: x.tolist()
        )
        + "\n",
        encoding="utf8",
    )


def batch(root, part, fields, training=False):
    n = 0
    filters = [("experiment", "=", "juvExp" + part.upper())]
    if training:
        assert part == "bp01"
        filters.append(("date", "<=", "2021-08-05"))
    for d in read(root / "sources.json")["files"]:
        p = root / "cache" / Path(d["name"]).name
        for b in pq.read_table(
            p, columns=fields, use_threads=False, pre_buffer=False, filters=filters
        ).to_batches(max_chunksize=16):
            for r in b.to_pylist():
                for k in ("audio", "keypoints_3d", "accelerometer"):
                    if k in r:
                        r[k] = np.load(io.BytesIO(r[k]), allow_pickle=False)
                        assert np.isfinite(r[k]).all()
                n += 1
                yield r
    assert n == (1584 if training else COUNT[part])


def records(root, part):
    q = list(batch(root, part, FIELDS))
    identity = {}
    timed = {}
    for r in q:
        s = r["slot"] = int(r["vocalizer_idx"])
        assert identity.setdefault(s, (r["bird_name"], r["bird_color"])) == (
            r["bird_name"],
            r["bird_color"],
        )
        assert r["id"].split("/")[-1] == r["bird_name"]
        assert r["experiment"] == "juvExp" + part.upper()
        assert r["context_pad_sec"] > 0.00999 and r["context_pad_sec"] < 0.01001
        assert r["date"] in r["video_stem"]
        r["a"], r["b"] = r["event_onset_sec"], r["event_offset_sec"]
        calls = r["calls"] = list(
            zip(
                *(
                    r["overlap_caller_" + k]
                    for k in ["bird_names", "bird_colors", "onset_sec", "offset_sec"]
                ),
                strict=True,
            )
        )
        assert len(calls) == r["overlap_voc_count"] and all(
            a < b for _, _, a, b in calls
        )
        assert len(set(r["overlap_callers"])) == r["overlap_count"]
        for k, c, _, _ in calls:
            assert timed.setdefault(k, c) == c
    ix = {x[0]: i for i, x in identity.items()}
    for r in q:
        name, c, a, b = r["bird_name"], r["bird_color"], r["a"], r["b"]
        assert (name, timed[name], a, b) in r["calls"]
        r["focal_color_found"] = (name, c, a, b) in r["calls"]
        r["short_found"] = c in r["overlap_callers"]
        r["short_diff"] = set(r["overlap_callers"]) != {
            color for _, color, _, _ in r["calls"]
        }
        r["others"] = [
            (ix.get(k, -1), col, x, y) for k, col, x, y in r["calls"] if k != name
        ]
        r["overlap"] = max(
            [min(b, y) - max(a, x) for _, _, x, y in r["others"]], default=-99.0
        )
        r["strict"] = any(
            col in r["overlap_callers"] and min(b, y) > max(a, x)
            for _, col, x, y in r["others"]
        )
        r["colors_only"] = any(
            col != c and min(b, y) > max(a, x) for _, col, x, y in r["calls"]
        )
        r["nested"] = any(x <= a and b <= y for _, _, x, y in r["others"])
    return q, identity, timed


def confusion(y, k, n):
    return np.bincount(y * n + k, minlength=n * n).reshape(n, n)


def sensor(x, r):
    n = x.shape[1]
    t = (np.arange(n) + 0.5) / FS - 0.01
    length = r["b"] - r["a"]
    f = fft.rfftfreq(n, 1 / FS)
    band = abs(fft.rfft(x * np.hanning(n)))[:, (f > 450) & (f < 1200)] ** 2
    raw = band.mean(axis=1).argmax()
    sos = signal.butter(4, [450, 1200], fs=FS, btype="bandpass", output="sos")
    power = signal.sosfiltfilt(sos, x.astype(float), axis=1) ** 2
    central = (t >= 0.003) & (t < length - 0.003)
    a = power[:, (t >= -0.009) & (t < -0.002)].mean(axis=1)
    b = power[:, (t >= length + 0.002) & (t < length + 0.009)].mean(axis=1)
    ratio = power[:, central].mean(axis=1) / np.sqrt((a + 1.0e-10) * (b + 1.0e-10))
    solo = central.copy()
    for _, _, s, e in r["others"]:
        solo &= (t < s - r["a"] - 0.003) | (t >= e - r["a"] + 0.003)
    isolated = power[:, solo].mean(axis=1).argmax() if solo.sum() >= FS * 0.020 else -1
    return raw, ratio.argmax(), isolated


def validate(root, part, pred, seen_files, seen_audio):
    q, identity, timed = records(root, part)
    n = SIZES[part]
    files = set(r["video_stem"] for r in q)
    assert not files.intersection(seen_files)
    seen_files.update(files)
    hashes = []
    sensors = []
    nonempty = np.zeros(n, int)
    drift = []
    fields = ["audio"] if part == "bp01" else ["audio", "keypoints_3d", "accelerometer"]
    for i, (r, z) in enumerate(zip(q, batch(root, part, fields), strict=True)):
        audio = z["audio"]
        hashes.append(sha(audio.tobytes()))
        if part == "bp01":
            continue
        p = z["keypoints_3d"]
        x = z["accelerometer"]
        m = audio.shape[1]
        assert (
            audio.shape == (5, m)
            and p.shape == (r["n_frames"], n, 5, 3)
            and x.shape == (n, m)
        )
        nonempty += np.any(p != 0, axis=(0, 2, 3))
        assert pred["lengths"][i] == m
        drift.append(abs(m - FS * (r["b"] - r["a"] + 0.02)))
        sensors.append(sensor(x, r))
    assert not seen_audio.intersection(hashes)
    seen_audio.update(hashes)
    y = np.array([r["slot"] for r in q])
    v = dict(
        rows=len(q),
        stems=len(files),
        unique_audio=len(set(hashes)),
        named={
            str(k): dict(name=a, color=c, n=int((y == k).sum()), timed_color=timed[a])
            for k, (a, c) in identity.items()
        },
        timed=timed,
        focal_color_missing=sum(not r["focal_color_found"] for r in q),
        short_missing=sum(not r["short_found"] for r in q),
        short_disagreement=sum(r["short_diff"] for r in q),
        intersection_name=sum(r["overlap"] > 0 for r in q),
        intersection_color=sum(r["colors_only"] for r in q),
    )
    if part == "bp01":
        return v
    assert sha("".join(hashes).encode()) == pred["audio_digest"]
    marks = {"nested": np.array([r["nested"] for r in q]), "all": np.ones(len(q), bool)}
    methods = {k: np.asarray(p).argmax(axis=1) for k, p in pred["scores"].items()}
    raw, edge, solo = np.array(sensors).T
    if part == "bp02":
        assert np.array_equal(
            raw, [x["body"] for x in read(root / "transfer/primary.json")["rows"]]
        )
    v.update(nonempty_pose=nonempty, max_pad_error_samples=max(drift), diagnostics={})
    for k, j in dict(
        whole_band=raw,
        edge=edge,
        solo=solo,
        **{
            k: methods[k]
            for k in [
                "model",
                "spectral",
                "latency",
                "fitted",
                "phat",
                "tree",
                "matched",
            ]
        },
    ).items():
        v["diagnostics"][k] = {}
        for subset, sel in marks.items():
            ok = sel & (j >= 0)
            out = dict(
                n=int(ok.sum()),
                right=int(sum(j[ok] == y[ok])),
                matrix=confusion(y[ok], j[ok], n),
            )
            if part == "bp05":
                out.update(swapped=int(sum(j[ok] == np.array([0, 1, 3, 2])[y[ok]])))
            v["diagnostics"][k][subset] = out
    fail = methods["model"] != y
    v["on_errors"] = dict(
        n=int(sum(fail)),
        edge_supports_target=int(sum((edge == y) & fail)),
        edge_supports_model=int(sum((edge == methods["model"]) & fail)),
    )
    return v


def main(root):
    for desc in read(root / "sources.json")["files"]:
        path = root / "cache" / Path(desc["name"]).name
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == desc["sha256"]
    tr = root / "transfer"
    for m in [root / "pilot/manifest.json", tr / "revised.json"]:
        for k, h in read(m).items():
            assert sha((root / k).read_bytes()) == h
    p = read(tr / "predictions.json")
    lock = sha((tr / "revised.json").read_bytes())
    assert all(v["source"] == lock for v in p.values())
    assert lock in read(tr / "revised.lock.json")["snapshot"]["command"]
    out = dict(ledger=lock, predictions=sha((tr / "predictions.json").read_bytes()))
    files = set()
    audio = set()
    for part in SIZES:
        v = out[part] = validate(root, part, p.get(part), files, audio)
        print(part, v["named"], v.get("diagnostics", {}).get("edge"), flush=True)
    save("inventory", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
