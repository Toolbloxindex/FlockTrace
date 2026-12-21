"""BP01-only reader, metadata consistency and independent split checks."""

from pathlib import Path
import io, json, hashlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
FS = 24414.0625
DAYS = ["2021-07-31"] + ["2021-08-%02d" % j for j in range(1, 10)]
PARTS = ["train", "tune", "pilot"]
FIELDS = """id experiment date video_stem bird_name bird_color vocalizer_idx n_frames audio_path
accelerometer_path video_path event_onset_sec event_offset_sec event_onset_frame event_offset_frame
context_pad_sec overlap_callers overlap_count overlap_caller_bird_names overlap_caller_bird_colors
overlap_caller_onset_sec overlap_caller_offset_sec overlap_voc_count""".split()


def read(p):
    return json.loads(p.read_bytes())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(name, v):
    Path(name).write_text(
        json.dumps(
            v, indent=2, sort_keys=True, allow_nan=False, default=lambda x: x.tolist()
        )
        + "\n",
        encoding="utf8",
    )


def stream(root, signals=False):
    for desc in read(root / "sources.json")["files"]:
        p = root / "cache" / Path(desc["name"]).name
        assert p.stat().st_size == desc["size"]
        columns = FIELDS + (
            ["audio", "keypoints_3d", "accelerometer"] if signals else []
        )
        t = pq.read_table(
            p,
            columns=columns,
            use_threads=False,
            pre_buffer=False,
            filters=[("experiment", "=", "juvExpBP01")],
        )
        assert all(e == "juvExpBP01" for e in t["experiment"].to_pylist())
        for batch in t.to_batches(max_chunksize=16):
            for r in batch.to_pylist():
                if signals:
                    for k in ["audio", "keypoints_3d", "accelerometer"]:
                        r[k] = np.load(io.BytesIO(r[k]), allow_pickle=False)
                day = DAYS.index(str(r["date"]))
                r.update(
                    part=(day >= 6) + (day >= 7),
                    day=day,
                    lo=r["event_onset_sec"],
                    hi=r["event_offset_sec"],
                    slot=int(r["vocalizer_idx"]),
                    stem=r["video_stem"],
                )
                yield r
        del t


def overlap(r, allcalls):
    a, b = r["lo"], r["hi"]
    segments = sorted((max(a, x), min(b, y)) for c, x, y in allcalls if c != r["slot"])
    covered = 0.0
    last = a
    for s, t in segments:
        covered += max(0, t - max(s, last))
        last = max(last, t)
    return covered, max([t - s for s, t in segments], default=-99.0)


def inspect(rows):
    assert [sum(r["part"] == p for r in rows) for p in range(3)] == [1584, 170, 330]
    birds = {}
    stems = {}
    allcalls = {}
    for i, r in enumerate(rows):
        assert abs(r["context_pad_sec"] - 0.01) < 1.0e-7 and r["hi"] > r["lo"]
        co = (r["bird_name"], r["bird_color"])
        assert birds.setdefault(r["slot"], co) == co
        assert stems.setdefault(r["stem"], r["day"]) == r["day"]
        assert DAYS[r["day"]] in r["stem"]
        assert all(
            r["stem"] in r[k]
            for k in ["audio_path", "video_path", "accelerometer_path", "id"]
        )
    assert sorted(birds) == list(range(4)) and len(set(birds.values())) == 4
    idx = {v: k for k, v in birds.items()}
    for r in rows:
        names = zip(
            r["overlap_caller_bird_names"], r["overlap_caller_bird_colors"], strict=True
        )
        tuples = list(
            zip(
                names,
                r["overlap_caller_onset_sec"],
                r["overlap_caller_offset_sec"],
                strict=True,
            )
        )
        assert len(tuples) == r["overlap_voc_count"]
        r["set_diff"] = {k[1] for k, _, _ in tuples} != set(r["overlap_callers"])
        assert r["bird_color"] in r["overlap_callers"]
        r["restricted"] = max(
            [
                min(r["hi"], b) - max(r["lo"], a)
                for k, a, b in tuples
                if k[1] != r["bird_color"] and k[1] in r["overlap_callers"]
            ],
            default=-99.0,
        )
        assert len(set(r["overlap_callers"])) == r["overlap_count"]
        calls = [(idx[k], a, b) for k, a, b in tuples]
        assert all(b > a for k, a, b in calls)
        r["calls"] = calls
        assert (r["slot"], r["lo"], r["hi"]) in calls
        allcalls.setdefault(r["stem"], set()).update(calls)
    out = {}
    for p, label in enumerate(PARTS):
        q = [r for r in rows if r["part"] == p]
        for r in q:
            g = allcalls[r["stem"]]
            r["allcalls"] = g
            r["union"], r["longest"] = overlap(r, r["calls"])
            r["fraction"] = r["union"] / (r["hi"] - r["lo"])
            r["global_union"] = overlap(r, g)[0]
        counts = dict(
            n=len(q),
            stems=len(set(r["stem"] for r in q)),
            by_slot=np.bincount([r["slot"] for r in q], minlength=4),
            no_distinct=sum(r["longest"] == -99 for r in q),
            listed_positive=sum(r["longest"] > 0 for r in q),
            differing_sets=sum(r["set_diff"] for r in q),
            restricted_positive=sum(r["restricted"] > 0 for r in q),
            global_positive=sum(r["global_union"] > 0 for r in q),
            missing_coverage=sum(r["global_union"] - r["union"] > 1.0e-6 for r in q),
            repeated_target=len(q)
            - len(set((r["stem"], r["slot"], r["lo"], r["hi"]) for r in q)),
            repeated_in_list=sum(len(set(r["calls"])) != len(r["calls"]) for r in q),
        )
        for key in ["id", "audio_path", "video_path", "accelerometer_path"]:
            counts["repeat_" + key] = len(q) - len(set(r[key] for r in q))
            other = set(r[key] for r in rows if r["part"] != p)
            assert not other.intersection(r[key] for r in q)
        out[label] = counts
    return out


def frozen(root):
    m = root / "pilot/manifest.json"
    for k, d in read(m).items():
        assert sha((root / k).read_bytes()) == d, k
    q = root / "pilot/predictions.json"
    assert read(q)["source"] == sha(m.read_bytes())
    return dict(
        manifest=sha(m.read_bytes()),
        forecasts=sha(q.read_bytes()),
        scores=sha((root / "pilot/scores.json").read_bytes()),
    )


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    v = dict(lock=frozen(root), metadata=inspect(list(stream(root))))
    print(v)
    save("inventory.json", v)
