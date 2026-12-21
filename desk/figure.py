"""Plot two scored examples from the same flock, using the exact replay overlays."""

from pathlib import Path
import math, json, argparse
import resvg_py, matplotlib
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CACHE = PROJECT / "cache" / "diagram-checks"
INK = "#113334"
DARK = "#0c2527"
PAPER = "#fafaf4"
GRAY = "#486765"
GOLD = "#a44421"
GREEN = "#056d61"


def inner(p):
    s = p.read_text("utf-8")
    return (
        s.split(">", 1)[1]
        .rsplit("</svg>", 1)[0]
        .replace("Segoe UI,Arial,sans-serif", "DejaVu Sans")
    )


def label(x, y, string, size, color, weight=400, anchor="start"):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(string)}</text>'


def panels():
    blob = (PROJECT / "FlockTrace.html").read_text("utf8")
    data = json.loads(
        blob.split('<script type="application/json" id="observations">', 1)[1].split(
            "</script>", 1
        )[0]
    )
    result = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1440" height="1116" viewBox="0 0 1440 1116"><rect width="1440" height="1116" fill="{PAPER}"/>'
    ]
    result.append(label(22, 36, "CAMERA    /    MEASURED TRACKS", 20, INK, 700))
    result.append(label(724, 36, "RADIO    /    TOP VIEW", 20, INK, 700))
    result.append(
        '<rect x="1067" y="21" width="12" height="12" fill="#db7532" transform="rotate(45 1073 27)"/>'
    )
    result.append(label(1090, 34, "Estimate", 19, GRAY))
    result.append(
        '<circle cx="1221" cy="27" r="7" stroke="#1b5353" stroke-width="2.8" fill="none"/>'
    )
    result.append(label(1236, 34, "Visual reference", 19, GRAY))
    for j, y in [(5, 55), (1, 568)]:
        r = data["examples"][j]
        i = len(r["media"]) // 2
        k = r["focus"]
        errors = [math.dist(a, b[2]) for a, b in zip(r["center"]["joint"], r["xyz"][i])]
        result.append(
            f'<svg x="18" y="{y}" width="700" height="456" viewBox="0 0 1982 1292" overflow="hidden"><image x="0" y="-724" width="1982" height="2016" xlink:href="data:image/webp;base64,'
            + r["media"][i]
            + '"/>'
            + inner(CACHE / f"markers-{j}.svg")
            + "</svg>"
        )
        result.append(
            f'<svg x="722" y="{y}" width="700" height="456" viewBox="0 0 700 456">'
            + inner(CACHE / f"plan-{j}.svg")
            + "</svg>"
        )
        tag = "ABCD"[k]
        count = sum(t <= 50.0 for t in errors)
        result.append(
            label(
                21,
                y + 489,
                f"BP05    /    {r['day']}    /    frame {i + 1} of {len(r['media'])}",
                19,
                GRAY,
            )
        )
        result.append(label(725, y + 490, f"{count} of 4 within 5 cm", 21, INK, 700))
        result.append(
            label(
                1417,
                y + 490,
                f"Tag {tag}  ·  {errors[k] / 10:.1f} cm error",
                21,
                GREEN if errors[k] <= 50.0 else GOLD,
                700,
                "end",
            )
        )
    result.append('<path d="M20 1076H1420" stroke="#ccd4ce"/>')
    result.append(
        label(
            21,
            1102,
            "FlockTrace     /     Selected center frames. Distances use all three dimensions.",
            17,
            GRAY,
        )
    )
    result.append(
        label(
            1417,
            1102,
            "V33DA · Maris Basha and coauthors · CC BY 4.0",
            17,
            GRAY,
            400,
            "end",
        )
    )
    result.append("</svg>")
    return "".join(result)


def build():
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    fs = [str(fonts / t) for t in ["DejaVuSans.ttf", "DejaVuSans-Bold.ttf"]]
    return resvg_py.svg_to_bytes(
        svg_string=panels(),
        skip_system_fonts=True,
        font_files=fs,
        font_family="DejaVu Sans",
        sans_serif_family="DejaVu Sans",
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--check", action="store_true")
    o = a.parse_args()
    f = HERE / "comparison.png"
    data = build()
    if o.check:
        assert data == f.read_bytes()
    else:
        f.write_bytes(data)
    print("Figure bytes", len(data))
