"""Generate the five-page research note from checked local study records."""

import argparse
import io
import json
from pathlib import Path

import matplotlib
from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def read(name):
    return json.loads((BASE / name).read_bytes())


GROUPS = (1, 2, 5)
LOC = [read(f"where/ordinary-{g}.json") for g in GROUPS]
STRESS = [read(f"where/overlap-{g}.json") for g in GROUPS]
ASSIGN = [
    read("radio/reference/" + p + ".json")
    for p in ("pilot-1", "confirm-2", "confirm-5")
]
AUDIT = read("reviewwhere/audit.json")
MAIN = [r["detail"]["joint"] for r in LOC]
NEAR = [r["by_training_distance"]["near"] for r in LOC]
FAR = [r["by_training_distance"]["far"] for r in LOC]
DISTANT = [r["by_training_distance"]["distant"] for r in LOC]


def total(rows, k):
    return sum(r[k] for r in rows)


def pair(rows):
    return (total(rows, "hits"), total(rows, "n"))


def check():
    assert all(
        r["pass_main"]
        and r["contrast"]["best"] == "forest_peak"
        and all(r["criteria"].values())
        for r in LOC
    )
    assert pair(MAIN) == (31642, 49918) and total(MAIN, "large") == 6233
    assert total(LOC, "n") == 14260 and total(LOC, "files") == 379
    assert sum(r["detail"]["forest_peak"]["hits"] for r in LOC) == 28889
    assert (
        pair(NEAR) == (30270, 41638)
        and pair(FAR) == (1372, 8280)
        and pair(DISTANT) == (3, 1954)
    )
    assert pair([r["coverage"]["25"]["model"] for r in LOC]) == (11646, 12479)
    assert total([r["coverage"]["25"]["model"] for r in LOC], "large") == 271
    assert sum(r["detail"]["joint"]["n"] for r in STRESS) == 4447
    assert all(
        j["neural"]["joint"]["hit_changes"] == 0
        for t in AUDIT.values()
        for j in t.values()
    )
    assert (
        sum(
            j["neural"]["phase"]["hit_changes"]
            for t in AUDIT.values()
            for j in t.values()
        )
        == 1
    )
    assert all(r["accept"] and not r["superiority"] for r in ASSIGN)
    assert read("radio/2023-07-10.json")["joint"]["order"] == [0, 1, 3, 2]
    assert read("bench/result.json")["overall"] == {
        "match": 603,
        "n": 603,
        "ordinary": 431,
        "rolled": 0,
    }
    assert read("sample/matches.json")["metrics"]["missing"]["exact"] == 18
    assert (
        total(list(read("bench/additional.json")["groups"].values()), "absent") == 7819
    )
    assert total(list(read("bench/additional.json")["groups"].values()), "n") == 33625
    assert (
        sum(
            read(f"continuous/visual/agreement.{k}.json")["admitted"]
            for k in ("pilot", "confirm")
        )
        == 167
    )


fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
for a, b in {
    "sans": "DejaVuSans",
    "mono": "DejaVuSansMono",
    "bold": "DejaVuSans-Bold",
    "book": "STIXGeneral",
    "title": "STIXGeneralBol",
    "italic": "STIXGeneralItalic",
}.items():
    fm.registerFont(TTFont(a, str(fonts / (b + ".ttf"))))
W, H = 612, 792
L, R = 46, 566
ink = "#112532"
light = "#476069"
brand = "#00675E"
gold = "#B34526"
blue = "#3B6688"
line = "#CEDCD7"
pale = "#E9F5EF"
sand = "#FCF2E9"
white = "#FFFFFF"
fog = "#F1F4F4"
graph = "#B9CAC4"
dest = io.BytesIO()
c = canvas.Canvas(dest, pagesize=(W, H), pageCompression=1, invariant=1, lang="en")
c.setAuthor("FlockTrace")
c.setTitle("FlockTrace | Finding finches by radio")
c.setSubject(
    "Where one radio sample can locate a familiar transmitter in a zebra finch aviary"
)
c.setCreator("FlockTrace / note/build.py")
ISSUES = set()


def rect(x, y, w, h, color, roundness=0):
    c.setFillColor(HexColor(color))
    c.roundRect(x, H - y - h, w, h, roundness, stroke=0, fill=1)


def dot(x, y, r, color):
    c.setFillColor(HexColor(color))
    c.circle(x, H - y, r, fill=1, stroke=0)


def rule(x, y, u, v, col=line, s=0.6, dash=None):
    c.setLineWidth(s)
    c.setStrokeColor(HexColor(col))
    if dash:
        c.setDash(dash)
    c.line(x, H - y, u, H - v)
    if dash:
        c.setDash()


def path(coords, col, s=1.6):
    it = iter(coords)
    x, y = next(it)
    p = c.beginPath()
    p.moveTo(x, H - y)
    for x, y in it:
        p.lineTo(x, H - y)
    c.setLineWidth(s)
    c.setStrokeColor(HexColor(col))
    c.drawPath(p, fill=0, stroke=1)


def width(t, f, size):
    return sum(
        fm.stringWidth(ch, "sans" if f == "book" and ch in "₂⁻¹" else f, size)
        for ch in str(t)
    )


def at(x, y, t, size=10, f="sans", col=ink, anchor="left", limit=None):
    t = str(t)
    w = width(t, f, size)
    px = x - w * (1 if anchor == "right" else 0.5 if anchor == "center" else 0)
    if px < 12 or px + w > W - 12 or (limit and w > limit + 0.1):
        raise ValueError((t, round(w, 1), x, y, limit))
    if f == "book" and any(ch in t for ch in "₂⁻¹"):
        import re

        for seg in re.split("([₂⁻¹]+)", t):
            if seg:
                px += at(px, y, seg, size, "sans" if seg[0] in "₂⁻¹" else "book", col)
        return w
    for ch in t:
        if ord(ch) > 127 and ord(ch) not in fm.getFont(f).face.charWidths:
            ISSUES.add((f, ch))
    c.setFillColor(HexColor(col))
    c.setFont(f, size)
    c.drawString(px, H - y, t)
    return w


def para(x, y, t, w, sz=13.0, step=16.3, f="book", col=ink, bottom=738):
    acc = ""
    for v in t.split():
        trial = acc + " " + v if acc else v
        if acc and width(trial, f, sz) > w:
            at(x, y, acc, sz, f, col, limit=w)
            acc = v
            y += step
        else:
            acc = trial
    if acc:
        at(x, y, acc, sz, f, col, limit=w)
    if y > bottom:
        raise ValueError(("text extent", t[:22], y, bottom))
    return y


def caption(x, y, t, w=520, bottom=739):
    return para(x, y, t, w, 8.7, 12.4, "sans", light, bottom)


def tag(x, y, t, col=brand):
    at(x, y, t.upper(), 8, "bold", col)


def title(y, t, sz=28):
    at(L, y, t, sz, "title", limit=520)


def link(x, y, label, url, size=9):
    w = at(x, y, label, size, "sans", brand, limit=R - x)
    rule(x, y + 2, x + w, y + 2, brand, 0.45)
    c.linkURL(url, (x, H - y - 3, x + w, H - y + size), relative=0, thickness=0)


def start(n, topic):
    c.bookmarkPage(str(n))
    c.addOutlineEntry(topic, str(n))
    rect(L, 26, 10, 10, brand, 1)
    rect(L + 6, 30, 10, 10, "#6BC3A0", 1)
    at(L + 23, 37, "FlockTrace", 11, "bold")
    at(R, 37, topic.upper(), 8.2, "mono", brand, "right")
    rule(L, 51, R, 51, ink, 1)
    rule(L, 750, R, 750)
    at(L, 766, "ANIMAL TRACKING    /    MEASUREMENT NOTE", 8, "mono", light)
    at(R, 766, f"{n:02d}   /   05", 8.5, "mono", ink, "right")


def finish():
    c.showPage()


def head(y, t):
    at(L, y, t, 16, "title", ink, limit=520)


def cover():
    start(1, "Field test   /   Zebra finches")
    title(97, "Finding finches by radio", 36)
    para(
        L,
        124,
        "Cover the cameras. Give the model one instant of radio measurements from a known backpack. How close can it get to the bird?",
        510,
        15.2,
        18.6,
        bottom=151,
    )
    para(
        L,
        167,
        "After one day of calibration, a neural network placed 63.39% of 49,918 tag readings within 5 cm of the camera reference. The best conventional method reached 57.87% in the same aviary.",
        520,
        12,
        14.4,
        bottom=186,
    )
    h = 520 * 1116 / 1440
    # ImageReader makes ReportLab identify the figure by its pixels, so moving
    # the checkout does not change the PDF's internal resource name.
    c.drawImage(
        ImageReader(io.BytesIO((BASE / "desk/comparison.png").read_bytes())),
        L,
        H - 199 - h,
        width=520,
        height=h,
        mask="auto",
    )
    caption(
        L,
        621,
        "Two selected frames from the same flock on consecutive days. The top view hides height, which still counts toward error. The green mass marks locations the model favors for one tag. It can concentrate in the wrong place.",
        520,
        651,
    )
    rect(L, 660, 520, 69, sand, 4)
    tag(L + 13, 678, "The limit  /  unfamiliar locations", gold)
    para(
        L + 13,
        698,
        "When the true position was over 5 cm from every calibration point for that transmitter, the model succeeded only 3 times in 1,954 attempts. Use it as a cross-check at familiar locations.",
        492,
        12.7,
        15.2,
        bottom=722,
    )
    finish()


def test():
    start(2, "Experiment   /   Single-sample location")
    title(94, "What did the network learn?")
    para(
        L,
        121,
        "Each backpack transmits a signal that reaches four antennas. FlockTrace uses four power readings, the relative phase between each pair of antennas and the tag identifier. It receives no images, other birds’ signals, sound, timestamps or previous positions at inference.",
        520,
        bottom=160,
    )
    tag(L, 192, "01    Calibrate")
    tag(227, 192, "02    Predict")
    tag(407, 192, "03    Score")
    for x, body in zip(
        (L, 227, 407),
        (
            "Use all available clip frames on one date per flock. Pair radio samples with the 3D backpack coordinates.",
            "Average two networks over 384 candidate locations. Smooth locally and choose the best-supported region.",
            "Take one frame per clip on later dates. A hit is a 3D error of 50 mm or less against the visual track.",
        ),
    ):
        para(x, 211, body, 155, 11.8, 14.1, bottom=275)
    rule(L, 284, R, 284)
    head(311, "Gain over the strongest conventional radio estimator")
    caption(
        L,
        329,
        "Percentage points of extra hits. Lines show 95% paired bootstrap intervals over recording files.",
    )
    x0 = 198
    u = 29.2
    for j in (0, 2, 4, 6, 8):
        x = x0 + j * u
        rule(x, 354, x, 467, graph if j == 0 else line, 1 if j == 0 else 0.6)
        at(x, 481, str(j), 8.4, "mono", light, "center")
    for i, r in enumerate(LOC):
        y = 369 + 41 * i
        tag(L, y + 1, f"BP{r['group']:02}   " + ("Pilot" if i == 0 else "Confirmation"))
        at(L, y + 14, f"{r['n']:,} scenes   /   {r['files']} files", 8.6, "sans", light)
        t = r["contrast"]
        lo, hi = [100 * v for v in t["interval"]]
        mid = 100 * t["gain"]
        rule(x0 + lo * u, y, x0 + hi * u, y, brand, 2.1)
        for v in (lo, hi):
            rule(x0 + v * u, y - 4, x0 + v * u, y + 4, brand, 1.3)
        dot(x0 + mid * u, y, 4.6, brand)
        at(R, y - 1, f"+{mid:.2f}", 12, "bold", brand, "right")
        at(R, y + 13, f"[{lo:.2f}, {hi:.2f}]", 8.3, "mono", light, "right")
    rule(L, 495, R, 495)
    for x, s in zip(
        (L, 206, 357, 459, 566),
        ("Calibration → test", "Hits / locations", "Joint", "Trees", "Phase only"),
    ):
        at(
            x,
            513,
            s,
            8.4,
            "bold",
            light,
            "left" if x == L else "right" if x != 206 else "left",
        )
    for i, (r, label) in enumerate(
        zip(
            LOC, ("31 Jul → 7–9 Aug 2021", "24 → 25–26 May 2022", "10 → 11–12 Jul 2023")
        )
    ):
        y = 536 + 22 * i
        d = r["detail"]
        t = d["joint"]
        at(L, y, label, 9.3, "sans")
        at(206, y, f"{t['hits']:,} / {t['n']:,}", 9.1, "mono")
        for x, k in zip((357, 459, 566), ("joint", "forest_peak", "phase")):
            at(
                x,
                y,
                f"{100 * d[k]['success']:.2f}%",
                9.7,
                "bold" if k == "joint" else "sans",
                brand if k == "joint" else ink,
                "right",
            )
    rule(L, 593, R, 593)
    para(
        L,
        619,
        "All seven test dates favored the joint estimate. For each of 20,000 paired resamples per flock we drew whole recordings with replacement and reselected the best of ten alternatives. In the observed data the winner used the local mode of 96 extremely randomized trees.",
        520,
        12.8,
        16,
        bottom=670,
    )
    caption(
        L,
        694,
        "The 14,260 scenes come from 379 recording files. The same small set of birds, tags, dates and locations recur. Intervals describe variation across these files. Each flock received its own fit. Combining counts gives more weight to groups with more observations.",
        520,
        729,
    )
    finish()


def failure():
    start(3, "Error analysis   /   Distance and coverage")
    title(94, "The danger of a familiar perch")
    para(
        L,
        121,
        "The network chooses among locations derived from the first day. A good score can therefore reflect how often a bird revisits the same area. We measured the distance from each visual reference to its nearest calibration point for the same tag.",
        520,
        bottom=161,
    )
    head(197, "Where the reference lies matters")
    caption(
        L,
        215,
        "Each location belongs to exactly one row. The reference is available only after scoring.",
    )
    middle = [{k: a[k] - b[k] for k in ("hits", "n")} for a, b in zip(FAR, DISTANT)]
    for i, (s, rows) in enumerate(
        zip(("Within 2 cm", "Over 2 to 5 cm", "Over 5 cm"), (NEAR, middle, DISTANT))
    ):
        y = 249 + 38 * i
        hits, n = pair(rows)
        ratio = hits / n
        col = brand if i == 0 else gold
        at(L, y, s, 10, "bold")
        rect(158, y - 9, 196, 10, fog)
        rect(158, y - 9, 196 * ratio, 10, col)
        at(424, y, f"{ratio * 100:.2f}%", 10, "bold", col, "right")
        at(R, y, f"{hits:,} / {n:,}", 10, "mono", ink, "right")
    rule(L, 348, R, 348)
    head(377, "What if we kept only the strongest forecasts?")
    para(
        L,
        401,
        "We ranked estimates within each flock by the model’s probability mass within 5 cm of its forecast. Selecting the top quarter retained 11,646 hits out of 12,479 locations. Even there, 271 estimates were off by over 25 cm.",
        520,
        12.9,
        16.3,
        bottom=445,
    )
    for x, t in zip(
        (L, 236, 343, 440, R),
        ("Retained", "Locations", "Within 5 cm", "Hit rate", "Over 25 cm"),
    ):
        at(x, 478, t, 8.6, "bold", light, "left" if x == L else "right")
    for i, p in enumerate((10, 25, 50, 75, 90, 100)):
        dat = MAIN if p == 100 else [r["coverage"][str(p)]["model"] for r in LOC]
        hits, n = pair(dat)
        y = 501 + i * 21
        if p == 25:
            rect(L - 6, y - 14, 532, 20, pale, 2)
        for x, t in zip(
            (L, 236, 343, 440, R),
            (
                f"{p}%",
                f"{n:,}",
                f"{hits:,}",
                f"{100 * hits / n:.2f}%",
                f"{total(dat, 'large'):,}",
            ),
        ):
            at(
                x,
                y,
                t,
                9.8,
                "mono",
                brand if p == 25 else ink,
                "left" if x == L else "right",
            )
    rule(L, 619, R, 619)
    para(
        L,
        645,
        "Across all locations, the median error ranged from 2.52 to 3.48 cm by flock. The 90th percentile ranged from 21.35 to 33.28 cm. An accurate-looking center can coexist with serious mistakes in the tail.",
        520,
        12.8,
        16,
        bottom=687,
    )
    caption(
        L,
        707,
        "These fractions were selected retrospectively. They provide no prospective confidence threshold. A camera check is still needed for a claimed excursion to an unfamiliar part of the enclosure.",
        520,
        730,
    )
    finish()


def assignment():
    start(4, "A separate task   /   Reconnecting tracks")
    title(94, "Which bird is which?")
    para(
        L,
        121,
        "Suppose a camera has already found every bird but lost their names. A second model sees the complete set of anonymous poses and the current radio signals. It assigns each transmitter to a different pose. A scene counts only if every assignment is right.",
        520,
        bottom=162,
    )
    head(196, "Whole scenes matched on later dates")
    caption(
        L,
        216,
        "Each comparison uses the strongest of seven controls without simultaneous radio. In each flock that control was a boosted tree using the geometry of the visible skeletons.",
        520,
        242,
    )
    for x, t in zip(
        (L, 250, 352, 460, R),
        ("Flock", "All correct", "Radio + pose", "Visual only", "Gain, points"),
    ):
        at(x, 268, t, 8.5, "bold", light, "left" if x == L else "right")
    for i, r in enumerate(ASSIGN):
        p = r["comparisons"]["pooled"]
        b = p["controls"]
        y = 294 + i * 28
        vals = (
            f"BP{r['group']:02}",
            f"{r['metrics']['joint']['correct']:,} / {r['n']:,}",
            f"{100 * p['rate']:.2f}%",
            f"{100 * b['score']:.2f}%",
            f"+{100 * b['delta']:.2f}",
        )
        for x, t in zip((L, 250, 352, 460, R), vals):
            at(
                x,
                y,
                t,
                10.4,
                "bold" if x in (L, 352) else "mono",
                brand if x == 352 else ink,
                "left" if x == L else "right",
            )
    rule(L, 365, R, 365)
    para(
        L,
        389,
        "The radio signal helped. The choice of algorithm mattered much less. Boosted trees with radio were slightly better on both confirmation flocks. The neural model missed its prespecified four-point superiority target in all three groups.",
        520,
        12.9,
        16.3,
        bottom=435,
    )
    rect(L, 451, 520, 99, pale, 4)
    tag(L + 13, 471, "A stronger challenge  /  carry the last identities forward")
    para(
        L + 13,
        493,
        "On clips with a previous observation, matching that previous prediction to the nearest new poses reduced the benefit of fresh radio to 5.00, 3.15 and 12.12 points. This one-step check suggests the main use is recovering a lost order. Continuous tracking remains untested.",
        492,
        12.5,
        15.4,
        bottom=539,
    )
    head(581, "First check the channel order")
    para(
        L,
        605,
        "The numbering in one flock needs care. In BP05, transmitter 2 moved most closely with visual track 3, and transmitter 3 with track 2. Motion recovered the same ordering on two recording splits and from power and phase separately. We fixed the map before evaluating the match.",
        520,
        12.8,
        16,
        bottom=663,
    )
    caption(
        L,
        684,
        "The reference is the released visual ordering. Neither task verifies the biological identity of an individual. Matching uses a different set of BP01 dates than location. The adverse day, August 9, had only 13 files and was scored separately for matching. All three groups used the same enclosure.",
        520,
        730,
    )
    finish()


def scope():
    start(5, "Evidence   /   Reproduction")
    title(94, "What can be independently checked?")
    head(133, "A second implementation")
    para(
        L,
        157,
        "All forecasts were frozen before opening the new location scores. The ordinary scenes were already familiar from the matching study. This comparison therefore tests a new prediction rule on later dates from known groups. It provides no external validation in another aviary.",
        520,
        12.9,
        16.3,
        bottom=208,
    )
    para(
        L,
        229,
        "A separate NumPy implementation recomputed the phase differences and neural predictions in double precision. Across 49,918 ordinary and 4,447 overlapping-call locations, all 54,365 joint hit decisions agreed. One phase-only decision changed at the 50 mm boundary. The original PyTorch outcomes are preserved.",
        520,
        12.9,
        16.3,
        bottom=283,
    )
    head(313, "Two practical checks on the underlying data")
    para(
        L,
        337,
        "Camera. On 210 reserved BP01 images, a visual agreement rule accepted 167. All four proposals in each accepted image fell within 28 native pixels of the released annotations. The rule abstained on 43 images. This checks selected frames in one group.",
        520,
        12.8,
        16,
        bottom=380,
    )
    para(
        L,
        407,
        "Audio. At the pinned revision, 7,819 of 33,625 individual WAV paths were absent. We used the longer padded release and cropped on the original sample clock. Reconstructed samples matched 603 of 603 available references and all 18 missing examples recovered separately from the authors’ demo. These tests covered a subset of the archive.",
        520,
        12.8,
        16,
        bottom=463,
    )
    rect(L, 486, 520, 97, fog, 4)
    tag(L + 13, 505, "From the project directory")
    at(L + 13, 527, "python -B reproduce.py", 10.4, "mono", ink)
    at(L + 13, 546, "python -B reproduce.py --measure", 10.4, "mono", ink)
    at(L + 13, 565, "python -B reproduce.py --full", 10.4, "mono", ink)
    for y, t in zip(
        (527, 546, 565),
        (
            "File integrity and reported counts",
            "Independent inference with NumPy",
            "Offline replay with Python and Node",
        ),
    ):
        at(R - 13, y, t, 9.1, "sans", light, "right")
    head(612, "Sources and materials")
    link(L, 634, "BirdPark apparatus", "https://doi.org/10.7717/peerj.20203")
    link(160, 634, "Who Called?", "https://arxiv.org/abs/2610.38109")
    link(
        246,
        634,
        "V33DA",
        "https://huggingface.co/datasets/songbirdini/v33da/tree/d8c4d256864474d1d58810c25ac9c9c4b01d8db2",
    )
    link(
        308,
        634,
        "V33DA++",
        "https://huggingface.co/datasets/songbirdini/v33da_pp/tree/bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7",
    )
    link(386, 634, "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/")
    link(467, 634, "Project repository", "https://github.com/Toolbloxindex/FlockTrace")
    caption(
        L,
        660,
        "V33DA recordings and measurements by Maris Basha and coauthors, licensed under CC BY 4.0. The figure uses cropped and reduced camera views with measured tracks and model overlays. No endorsement is implied. See ATTRIBUTION.md for sources and transformations.",
        520,
        700,
    )
    caption(
        L,
        719,
        "Open FlockTrace.html locally to step through the nine selected examples. See REPRODUCE.md for versions and the optional source-data checks.",
        520,
        736,
    )
    finish()


def build():
    if not __debug__:
        raise SystemExit("enable assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    check()
    for fn in (cover, test, failure, assignment, scope):
        fn()
    c.save()
    if ISSUES:
        raise RuntimeError(sorted(ISSUES))
    v = dest.getvalue()
    doc = PdfReader(io.BytesIO(v))
    assert len(doc.pages) == len(doc.outline) == 5
    pages = [page.extract_text() for page in doc.pages]
    for j, k in enumerate(("49,918", "+6.79", "1,954", "90.84%", "54,365")):
        assert k in pages[j], (k, pages[j][:120])
    print("pages", list(map(len, pages)), "bytes", len(v))
    p = HERE / "FlockTrace.pdf"
    if args.check:
        assert p.read_bytes() == v
    else:
        p.write_bytes(v)


if __name__ == "__main__":
    build()
