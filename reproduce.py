"""Reproduce the published FlockTrace checks without contacting any service."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEAL = "661ceea8668c54850859c37627b0ea2220a33261ba026cb897c4d0d6b2abd101"
ARCHIVE = "98058534383bd9a0542af13460e026530ad1d2265fdfe46fd2e88087bef6c871"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(name):
    return json.loads((ROOT / name).read_bytes())


def digest(path):
    with (ROOT / path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(table, base=""):
    for f, h in table.items():
        p = (ROOT / base / f).resolve()
        need(p.is_relative_to(ROOT) and p.is_file(), f"Missing or invalid file {f}")
        need(digest(p) == h, f"Changed file {p.relative_to(ROOT)}")


def check_index(name):
    lines = (ROOT / name).read_text("utf-8").splitlines()
    records = {}
    for line in lines:
        h, f = line.split("  ", 1)
        need(f not in records, f"Duplicate entry {f}")
        records[f] = h
    need(len(records) > 300 and "FlockTrace.html" in records, name)
    validate(records)
    print(f"{name} verified {len(records)} files")
    return records


def integrity():
    if (ROOT / "RELEASE-SHA256SUMS").is_file():
        check_index("RELEASE-SHA256SUMS")
    records = check_index("EVIDENCE.sha256")
    plans = []
    for path in records:
        if not path.endswith(".lock.json"):
            continue
        t = read(path)
        if "snapshot" in t:
            raw = (
                json.dumps(t["snapshot"], ensure_ascii=False, indent=2) + "\n"
            ).encode()
            need(hashlib.sha256(raw).hexdigest() == t["sha256"], path)
            plans.append(t["snapshot"]["run"])
    need(len(plans) == 28, "Missing decision record")
    print(f"{len(plans)} dated plan snapshots checked")
    for name in (
        "where/comparison.json",
        "where/predictions/sealed.json",
        "bench/manifest.json",
        "radio/tracking.lock.json",
    ):
        validate(read(name))
    validate(read("where/inputs.json")["sources"])
    for part in ("pilot", "stress", "confirm"):
        validate(read(f"radio/forecasts/{part}.json"), "radio/forecasts")
    need(digest("where/predictions/sealed.json") == SEAL, "Location forecasts")
    need(digest("bench/recovered.json") == ARCHIVE, "Waveform digest")
    v = read("desk/viewer.json")
    need(
        digest("FlockTrace.html") == v["html"]
        and (ROOT / "FlockTrace.html").stat().st_size == v["bytes"],
        "Replay file",
    )


def results():
    A = read("reviewwhere/audit.json")
    counts = []
    drift = []
    total = 0
    for g, part in ((1, "pilot"), (2, "confirm"), (5, "confirm")):
        for subset in ("ordinary", "overlap"):
            key = f"{subset}-{g}"
            s = read(f"where/{key}.json")
            need(
                s["reference"] == digest(f"where/records/{key}.pose.npz")
                and s["seal"] == SEAL,
                key,
            )
            a = A[str(g)][subset]
            need(
                {k: v["hits"] for k, v in s["detail"].items()} == a["recomputed_50mm"],
                key + " hits",
            )
            total += s["detail"]["joint"]["n"]
            drift.append(a["neural"])
            if subset == "overlap":
                continue
            j = s["detail"]["joint"]
            c = s["contrast"]
            b = s["detail"][c["best"]]
            need(
                s["pass_main"]
                and all(s["criteria"].values())
                and c["best"] == "forest_peak",
                key,
            )
            need(
                abs((j["hits"] - b["hits"]) / j["n"] - c["gain"]) < 1.0e-12,
                key + " gain",
            )
            counts.append(
                (
                    j["hits"],
                    b["hits"],
                    j["n"],
                    s["n"],
                    s["files"],
                    *[s["by_training_distance"]["distant"][k] for k in ("hits", "n")],
                )
            )
            print(
                f"BP{g:02}  {j['hits']:,}/{j['n']:,} within 5 cm   {c['gain'] * 100:+.2f} percentage points"
            )
        t = read(f"radio/reference/{part}-{g}.json")
        need(
            t["forecasts"] == digest(f"radio/forecasts/{part}.json")
            and t["accept"]
            and not t["superiority"],
            f"{part} match",
        )
        print(
            f"      {t['metrics']['joint']['correct']:,}/{t['n']:,} scenes fully matched using radio and poses"
        )
    need(
        tuple(map(sum, zip(*counts))) == (31642, 28889, 49918, 14260, 379, 3, 1954),
        "Pooled totals",
    )
    need(
        total == 54365
        and [
            sum(d[k]["hit_changes"] for d in drift) for k in ("joint", "power", "phase")
        ]
        == [0, 0, 1],
        "Independent implementation",
    )
    print(
        "Beyond 5 cm from calibration, 3/1,954 hits. All 54,365 joint decisions agree. One phase-only decision differs."
    )
    bench = read("bench/result.json")
    need(
        bench["overall"] == {"match": 603, "n": 603, "ordinary": 431, "rolled": 0},
        "Audio confirmation",
    )
    need(
        all(c["digest"] == c["direct"] for c in bench["clips"])
        and len(bench["clips"]) == 603,
        "Audio digests",
    )
    m = read("sample/matches.json")["records"]
    need(
        sum(not v["listed"] for v in m) == 18
        and len(m) == 100
        and all(v["prediction"] == v["observed"] for v in m),
        "External demo comparisons",
    )
    print(
        "Audio sample hashes agree on 603 confirmation files and 100 demo files, including 18 absent references."
    )


MEASURE = ("reviewwhere/independent.py", "reviewarchive/published.py")
FULL = (
    "where/score.py score pilot",
    "where/score.py score confirm",
    "desk/build.py --check",
    "node desk/exercise.cjs",
    "bench/check_reader.py",
    "radio/associate.py score pilot",
    "radio/associate.py score confirm",
    "radio/judge.py score pilot",
    "radio/judge.py score stress",
    "radio/judge.py score confirm",
    "calibrate/evaluate.py check pilot",
    "calibrate/evaluate.py check confirm",
    "continuous/validate_camera.py score tune",
    "continuous/agreement.py score pilot",
    "continuous/agreement.py score confirm",
    "silent/check.py",
    "history/full.py score",
    "where/infer.py replay",
)


def run(steps):
    env = os.environ.copy()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = "1"
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="-1")
    for n, step in enumerate(steps, 1):
        t = time.monotonic()
        print(f"[{n:02}/{len(steps)}] {step}", flush=True)
        words = step.split()
        args = (
            [shutil.which("node"), *words[1:]]
            if words[0] == "node"
            else [sys.executable, "-B", *words]
        )
        p = subprocess.run(
            args,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if p.returncode:
            print(p.stdout.decode("utf-8", "replace"))
            raise SystemExit(f"Failed at {step} (exit {p.returncode})")
        print(f"  passed in {time.monotonic() - t:.1f} s", flush=True)


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    options = cli.add_mutually_exclusive_group()
    options.add_argument(
        "--measure",
        action="store_true",
        help="also recompute neural predictions and sample digest comparisons with NumPy",
    )
    options.add_argument(
        "--full",
        action="store_true",
        help="also replay the main comparison, resampling, viewer and secondary checks on CPU",
    )
    opt = cli.parse_args()
    start = time.monotonic()
    integrity()
    results()
    if opt.full:
        need(shutil.which("node"), "Node is required for --full. See REPRODUCE.md")
        run(MEASURE + FULL)
    elif opt.measure:
        run(MEASURE)
    print(f"All requested checks passed in {time.monotonic() - start:.1f} s.")


if __name__ == "__main__":
    main()
