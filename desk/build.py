"""Build the stand-alone scientific viewer, or verify its sections without raw media."""

from cases import (
    HERE,
    PROJECT,
    CACHE,
    CLIPS,
    META,
    SAMPLES,
    ORDER,
    arrays,
    measurements,
    assignment,
    read,
    sha,
    save,
    np,
    Path,
)
import json, base64, io, re, warnings, argparse

DEST = PROJECT / "FlockTrace.html"
MAN = HERE / "viewer.json"
WHERE = PROJECT / "where"
FRAMES = CACHE / "desk-media.json"


def encode(b):
    return base64.b64encode(b).decode("ascii")


def dumps(x):
    return json.dumps(
        x, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).replace("<", "\\u003c")


def images(v):
    import av

    f = CACHE / "footage" / (v["sha"] + ".mp4")
    assert sha(f.read_bytes()) == v["sha"]
    with av.open(str(f), mode="r", format="mp4") as video:
        s = video.streams.video[0]
        s.cctx.thread_count = 1
        assert (
            s.frames == v["n_frames"] and s.cctx.width == 2976 and s.cctx.height == 2016
        )
        out = []
        for frame in video.decode(video=0):
            # One WebP per measured frame with the two used camera planes.
            view = (
                frame.reformat(width=1488, height=1008, format="rgb24")
                .to_image()
                .crop((497, 0, 1488, 1008))
            )
            buf = io.BytesIO()
            view.save(buf, format="WEBP", method=4, quality=78)
            out.append(encode(buf.getvalue()))
        assert len(out) == v["n_frames"]
    return out


def audio(v):
    from scipy.io import wavfile

    f = CACHE / "ordinary" / "waves" / v["audio_sha"]
    assert sha(f.read_bytes()) == v["audio_sha"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        rate, t = wavfile.read(f)
    assert (
        rate == 24414
        and t.dtype == np.float32
        and t.shape[1] == 5
        and len(t) < 40000
        and np.isfinite(t).all()
    )
    # Joint gain preserves relative waveform amplitudes. Keep all five microphones.
    y = t.astype(float) - t.mean(0, dtype=float)
    scale = np.abs(y).max()
    assert scale > 0
    return dict(
        n=len(t),
        gain=scale,
        pcm=encode(np.rint(y * (30000.0 / scale)).astype("<i2").tobytes()),
    )


def shrunk(a, n=4):
    return np.round(a.astype("d"), n).tolist()


def media():
    selected = read(CLIPS)
    found = {}
    for k in ORDER:
        names = {r["video_path"] for r in selected if r["k"] == k}
        found.update(measurements(k, names))
    assert len(selected) == len(found) == 9
    result = []
    for r in selected:
        k = r["k"]
        i, j, x, xyz, top, back = found[r["video_path"]]
        assert r["position"] == i and r["assignment"] == j
        lab = arrays(SAMPLES / f"ordinary-{k}.pose.npz")["value"][i]
        assert np.array_equal(lab, xyz[len(x) // 2, :, 2])
        net = arrays(WHERE / "predictions" / f"g{k}-network.npz")
        baseline = arrays(WHERE / "predictions" / f"g{k}-classical.npz")
        estimates = {
            key: shrunk(t[i], 5)
            for key, t in {**net, **baseline}.items()
            if key
            in ("joint", "confidence", "phase", "power", "forest_peak", "nearest")
        }
        match = assignment(r["date"], j, xyz)
        row = dict(
            k=k,
            id=Path(r["audio_path"]).stem,
            day=r["date"],
            xyz=shrunk(xyz, 3),
            top=shrunk(top, 2),
            back=shrunk(back, 2),
            radio=x.astype(float).tolist(),
            focus=r["focus"],
            title=r["title"],
            center=estimates,
            match=match,
            media=images(r),
            wave=audio(r),
            digest=r["sha"],
            sound=r["audio_sha"],
        )
        print(row["title"], len(x), len(dumps(row)), row["wave"]["n"], flush=True)
        result.append(row)
    return result


def models():
    out = {}
    meta = read(WHERE / "models" / "summary.json")
    for k in ORDER:
        devices = arrays(SAMPLES / f"learn-{k}.npz")
        anchor = devices["nodes"]
        weights = []
        for seed in [18347, 520779]:
            name = f"g{k}-both-{seed}.npz"
            f = WHERE / "models" / name
            assert sha(f.read_bytes()) == meta["models"][name]["sha256"]
            w = arrays(f)
            assert all(
                v.dtype == np.float16 and np.isfinite(v).all() for v in w.values()
            )
            assert sum(v.size for v in w.values()) == 317184
            weights.append(
                {key[7:]: encode(v.astype("<f2").tobytes()) for key, v in w.items()}
            )
        out[str(k)] = dict(nodes=anchor.astype(float).tolist(), weights=weights)
    return out


def findings():
    out = []
    for k in ORDER:
        r = read(WHERE / f"ordinary-{k}.json")
        keep = ["joint", "forest_peak", "power", "phase", "nearest", "rolled"]
        diag = r["by_training_distance"]
        out.append(
            dict(
                k=k,
                scenes=r["n"],
                files=r["files"],
                stats={key: r["detail"][key] for key in keep},
                contrast=r["contrast"],
                coverage={pct: v["model"] for pct, v in r["coverage"].items()},
                near=diag["near"],
                far=diag["far"],
                unseen=diag["distant"],
            )
        )
    return out


def assemble(doc):
    base = (HERE / "template.html").read_text("utf-8")
    for word, path in [
        ("STYLE", "style.css"),
        ("ENGINE", "engine.js"),
        ("APP", "app.js"),
    ]:
        code = (HERE / path).read_text("utf-8").strip()
        assert base.count("@@" + word + "@@") == 1
        base = base.replace("@@" + word + "@@", code)
    assert base.count("@@PAYLOAD@@") == 1 and "</script" not in doc
    return base.replace("@@PAYLOAD@@", doc).encode("utf-8")


def sections(t):
    return {k: sha(dumps(v).encode()) for k, v in t.items()}


def inspection(t):
    assert set(t) == {"examples", "stats", "models"}
    assert t["models"] == models() and t["stats"] == findings()
    target = read(CLIPS)
    assert len(target) == len(t["examples"]) == 9
    for r, v in zip(target, t["examples"]):
        assert r["sha"] == v["digest"] and r["audio_sha"] == v["sound"]
        assert r["n_frames"] == len(v["media"]) == len(v["radio"]) == len(v["xyz"])
        assert (
            len(base64.b64decode(v["wave"]["pcm"], validate=True))
            == 10 * v["wave"]["n"]
        )
        for pic in v["media"]:
            x = base64.b64decode(pic, validate=True)
            assert (
                x[:4] == b"RIFF"
                and x[8:12] == b"WEBP"
                and len(x) == 8 + int.from_bytes(x[4:8], "little")
            )


def run(opt):
    f = opt.out or DEST
    if opt.cache or opt.raw or opt.build:
        if opt.cache or opt.raw or not FRAMES.exists():
            examples = media()
            if opt.cache:
                if FRAMES.exists():
                    assert read(FRAMES) == examples
                else:
                    FRAMES.write_text(dumps(examples), "utf-8")
                return
        else:
            examples = read(FRAMES)
        data = dict(examples=examples, models=models(), stats=findings())
        b = assemble(dumps(data))
    else:
        b = f.read_bytes()
        doc = (
            b.split(b'<script type="application/json" id="observations">', 1)[1]
            .split(b"</script>", 1)[0]
            .decode("ascii")
        )
        data = json.loads(doc)
        assert dumps(data) == doc
        assert assemble(doc) == b
    inspection(data)
    marks = dict(sections=sections(data), bytes=len(b), html=sha(b))
    if opt.build and not opt.raw:
        assert len(b) < 29_000_000
        f.write_bytes(b)
        if not opt.out:
            MAN.write_text(
                json.dumps(marks, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
    else:
        assert read(MAN) == marks
        assert f.read_bytes() == b
    print(marks)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    mode = a.add_mutually_exclusive_group()
    mode.add_argument(
        "--cache", action="store_true", help="create a local, derived media cache"
    )
    mode.add_argument(
        "--raw",
        action="store_true",
        help="check a full rebuild against the source video, audio and metadata",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="verify stored sections and compare the models and scores without media files",
    )
    mode.add_argument("--build", action="store_true", help="write HTML and its hashes")
    a.add_argument("--out", type=Path)
    run(a.parse_args())
