"""Offline visuals. Only accept already isolated, bird-only source frames."""

import base64
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK = "#182e39"
MUTED = "#516873"
REAL = "#006f72"
MODEL = "#b7451b"
PAPER = "#faf9f6"
MAT = "#f3eeea"


@lru_cache(None)
def font(n, bold=False):
    for family in (
        "Arial Bold.ttf" if bold else "Arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(family, n)
        except OSError:
            pass
    return ImageFont.load_default(size=n)


def text(d, x, y, label, n=19, color=INK, bold=False, anchor="lm"):
    d.text((x, y), label, font=font(n, bold), fill=color, anchor=anchor)


def source_frames(view, frames, grip, height, n):
    size = view["size"]
    scale = view["span"] * height / size
    dx, dy = np.asarray(grip) - size * scale * np.array(view["pad"])
    if not all((frames / f"{i}.png").is_file() for i in range(n)):
        raise FileNotFoundError(
            f"Expected {n} registered 60 fps bird cutouts starting with 0.png"
        )

    @lru_cache(1)
    def real(i):
        with Image.open(frames / f"{i}.png") as im:
            bird = im.convert("RGBA")
        dst = Image.new("RGB", bird.size, MAT)
        dst.paste(bird, mask=bird.getchannel("A"))
        return dst.transform(
            (size, size),
            Image.Transform.AFFINE,
            (scale, 0, dx, 0, scale, dy),
            Image.Resampling.BICUBIC,
            fillcolor=MAT,
        )

    return real


def movie(page, view, duration, hz, frames, grip, height, out):
    """One 240 Hz replay. Preserve the original clock, including timing errors.

    Inputs are registered 60 fps bird cutouts, 0.png at the trigger time.
    Only rendered model frames are spooled. Each source exposure is held
    over four model ticks in slow motion. No motion interpolation or audio.
    """
    rate = 60
    if hz != 4 * rate:
        raise ValueError("Expected four model samples per source frame")
    n = round(duration * rate)
    size = view["size"]
    out.parent.mkdir(parents=True, exist_ok=True)
    real = source_frames(view, frames, grip, height, n)
    width = 2 * size + 4
    height_px = size + 110
    canvas = Image.new("RGB", (width, height_px), PAPER)
    d = ImageDraw.Draw(canvas)
    text(d, 27, 34, "MONA    /    VIDEO", 22, REAL, True)
    text(d, size + 30, 34, "RIG    /    240 Hz", 22, MODEL, True)
    d.line([(size + 1, 68), (size + 1, size + 68)], fill="#e5ded7", width=3)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height_px}",
            "-r",
            str(rate),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(folder / out.name),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for step, label in ((4, "Real time"), (1, "1/4 speed")):
                d.rectangle((width - 260, 0, width, 64), fill=PAPER)
                text(d, width - 28, 34, label, 23, INK, True, "rm")
                for i in range(0, n * 4, step):
                    if step == 4:
                        for j in range(i, i + 4):
                            png = page.evaluate("motionImage", int(j != 0))
                            (folder / f"{j}.png").write_bytes(base64.b64decode(png))
                    canvas.paste(real(i // 4), (0, 68))
                    with Image.open(folder / f"{i}.png") as im:
                        model = im.convert("RGBA")
                    d.rectangle((size + 4, 68, width, 68 + size), fill=MAT)
                    canvas.paste(model, (size + 4, 68), model)
                    y = height_px - 21
                    d.rectangle((20, y - 4, width, y + 4), fill=PAPER)
                    d.line((26, y, width - 170, y), fill="#d7dfdd", width=5)
                    d.line(
                        (26, y, 26 + (width - 196) * i / (n * 4), y), fill=REAL, width=5
                    )
                    d.rectangle((width - 162, y - 18, width, y + 18), fill=PAPER)
                    text(d, width - 26, y, f"{i / hz:5.3f} s", 20, MUTED, False, "rm")
                    proc.stdin.write(canvas.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg failed")
        (folder / out.name).replace(out)


def chart(path, ref, curves, result):
    """Leave gaps wherever the source annotator could not locate a landmark."""
    rows = result["channels"]
    line_h = 123
    top = 250
    h = top + line_h * len(rows) + 119
    fig = Image.new("RGB", (1770, h), PAPER)
    d = ImageDraw.Draw(fig)
    text(d, 48, 54, "Motion comparison", 38, INK, True)
    text(d, 492, 54, "Real", 25, REAL, True)
    text(d, 610, 54, "Model after phase alignment", 25, MODEL, True)
    text(d, 1720, 54, f"{result['score']:.1f} / 100", 38, INK, True, "rm")
    text(d, 48, 111, "Phase onsets   /   model minus video", 21, MUTED, True)
    text(
        d,
        1720,
        111,
        "Mechanical checks   /   "
        + result.get("mechanics", {}).get("status", "unchecked"),
        21,
        MUTED,
        True,
        "rm",
    )
    bands = ["#f0eee8", "#efe0c9", "#e5f1ef", "#f3dfdc", "#e7e9f1"]
    for i, phase in enumerate(result["phases"]):
        x = 48 + min(330, 1660 / len(result["phases"])) * i
        d.rectangle((x - 4, 131, x + 275, 174), fill=bands[i % len(bands)])
        text(d, x + 8, 151, phase["name"].capitalize(), 21)
        text(d, x + 148, 151, f"{phase['error_ms']:+.1f} ms", 21, MODEL, True)
    left, right = 326, 1207

    def header(x, s):
        text(d, x, 211, s, 18, MUTED, True, "mm")

    header(133, "LANDMARK")
    header(1301, "RMS")
    header(1430, "PEAK ERR")
    header(1614, "JERK POWER")
    # Source times on the x axis. Pale bands and onset markers retain
    # even the short reach, without stretching it to a full panel.
    t = ref["time"]

    def px(x):
        return left + (x - t[0]) / (t[-1] - t[0]) * (right - left)

    times = [p["reference_s"] for p in result["phases"]]
    xx = px(t)
    xaxis = np.linspace(t[0], t[-1], 9)
    for x in xaxis:
        text(d, px(x), 211, f"{x:.2f}s", 17, MUTED, False, "mm")
    for i, (key, row) in enumerate(rows.items()):
        y = top + line_h * i
        cy = y + line_h / 2
        label, unit = key.rsplit("_", 1)
        text(d, 46, cy - 11, label.replace("_", " ").capitalize(), 22, INK, True)
        text(d, 46, cy + 16, "degrees" if unit == "deg" else "body heights", 17, MUTED)
        d.line((40, y, 1725, y), fill="#d3dcd9")
        for j, (a, b) in enumerate(zip(times, times[1:] + [t[-1]])):
            a, b = max(t[0], a), min(t[-1], b)
            if b > a:
                d.rectangle(
                    (px(a), y + 1, px(b), y + line_h - 1), fill=bands[j % len(bands)]
                )
        for x in xaxis:
            d.line((px(x), y + 1, px(x), y + line_h - 1), fill="#d1dcd8")
        a = ref[key]
        b = np.where(np.isfinite(a), curves[key], np.nan)
        lo, hi = np.nanmin([a, b]), np.nanmax([a, b])
        fmt = ".1f" if unit == "deg" else ".3f"
        text(d, left - 14, y + 20, format(hi, fmt), 16, MUTED, False, "rm")
        text(d, left - 14, y + line_h - 20, format(lo, fmt), 16, MUTED, False, "rm")

        def plot(xs, ys, color):
            prev = None
            for u, v in zip(xs, ys):
                if np.isfinite(v):
                    if prev:
                        d.line((*prev, u, v), fill=color, width=3)
                    prev = (u, v)
                else:
                    prev = None

        for vec, color in [(a, REAL), (b, MODEL)]:
            plot(xx, y + 13 + (hi - vec) / max(hi - lo, 1e-7) * (line_h - 26), color)
        for x, metric in [(1301, "rms"), (1430, "peak_error")]:
            text(d, x, cy, format(row[metric], fmt), 22, INK, False, "mm")
        if row["jerk"]:
            pair = np.array([row["jerk"][k + "_power"] for k in ["reference", "model"]])
            for p, color in zip(pair, [REAL, MODEL]):
                plot(
                    np.linspace(1524, 1704, len(p)),
                    cy + 32 - 64 * p / max(pair.max(), 1e-7),
                    color,
                )
    y = h - 80
    text(
        d,
        48,
        y,
        "Time from trigger   /   H = standing crown to grip   /   Screen x right, y down   /   Blank intervals = no measurement",
        20,
        MUTED,
    )
    text(
        d,
        1720,
        y,
        ("Stroke samples" if "jerk_window_s" in result else "Jerk")
        + f"   /   1–{result['jerk_frequencies_hz'][-1]} Hz",
        20,
        MUTED,
        False,
        "rm",
    )
    if "strokes" in result:
        for x, k, c in [(48, "reference", REAL), (792, "model", MODEL)]:
            stats = result["strokes"][k]
            text(
                d,
                x,
                y + 40,
                f"{k.capitalize()}    {stats['count']} sweeps    {stats['rate_hz']:.2f} Hz    interval SD {stats['interval_sd_ms']:.2f} ms",
                22,
                c,
                True,
            )
    fig.save(path)
