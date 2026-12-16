"""Private, post-selection motion comparisons. No image signals enter the search."""

import base64
import io
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import appeal
import motion
import numpy as np
from motion_review import MAT, source_frames, text
from PIL import Image, ImageDraw

MATCH = """Evaluate motion likeness in these 12 chronological pairs. Within each numbered pair
the left is a real bird cutout, the right the model at exactly the same instant.
Compare posture, weight transfer, head direction, wing, toe contact, timing and recovery.
Ignore background, cutout edges, colour, scale, material and lighting. Never infer the
individual high-frequency strokes between these sparse samples. Give an integer score
0–100 for motion agreement (100 indistinguishable, 80 same movement with small
differences, 60 correct action with substantial differences, 40 barely recognizable,
0 unrelated). Set unnatural for visibly implausible animal movement. Set gross for
disturbing anatomy, dislocation, severe clipping or grotesque poses. List concrete
differences with pair numbers, most important first. Only assess the attached image."""
MATCH_SCHEMA = {
    **appeal.SCHEMA,
    "required": [*appeal.SCHEMA["required"], "unnatural"],
    "properties": {**appeal.SCHEMA["properties"], "unnatural": {"type": "boolean"}},
}


def sheets(folder, source, plan, view, frames, grip, height, fractions):
    """Sample the unchanged page, in source time, without the scoring warp."""
    n = round(plan["duration"] * 60)
    ticks = [min(n - 1, round(n * u)) for u in fractions]
    if (
        len(ticks) != 12
        or min(ticks) < 0
        or len(set(ticks)) != 12
        or sorted(ticks) != ticks
    ):
        raise ValueError("Expected twelve distinct chronological frame pairs")
    if (folder / "pairs.png").exists() and (folder / "appeal.png").exists():
        return
    real = source_frames(view, frames, grip, height, n)
    w = 288
    pairs = Image.new("RGB", (3 * (2 * w + 8), 4 * (w + 33)), "#f9f9f8")
    draw = ImageDraw.Draw(pairs)
    size = view["size"]
    grid = Image.new("RGB", (2 * size, 2 * size), MAT)
    with motion.player(plan, view, source=source) as (page, _):
        last = 0
        for i, frame in enumerate(ticks):
            tick = frame * motion.HZ // 60
            buf = page.evaluate("motionImage", tick - last)
            last = tick
            im = Image.open(io.BytesIO(base64.b64decode(buf))).convert("RGBA")
            render = Image.new("RGB", im.size, MAT)
            render.paste(im, mask=im.getchannel("A"))
            x, y = i % 3 * (2 * w + 8), i // 3 * (w + 33)
            text(
                draw,
                x + 10,
                y + 16,
                f"{i + 1:02d}    {frame / 60:.2f} s     /     Video",
                17,
            )
            text(draw, x + w + 14, y + 16, "Model", 17)
            for j, img in enumerate([real(frame), render]):
                pairs.paste(
                    img.resize((w, w), Image.Resampling.LANCZOS), (x + w * j, y + 31)
                )
            if i % 3 == 1:
                grid.paste(render, (i // 3 % 2 * size, i // 6 * size))
    pairs.save(folder / "pairs.png")
    grid.save(folder / "appeal.png")


def strip_prompt(camera, scratch):
    # Keep the existing appeal scale and gross criterion, changing only
    # the description of the image and how findings should be localized.
    context = (
        "Mona is scratching her chin with her foot."
        if scratch
        else "One bird performs a movement."
    )
    return (
        appeal.PROMPT.replace("four renders", "12 chronological renders")
        .replace(
            "the opening view, the face up close from the front, the face up close from the front-left, and the bird from the front-right.",
            f"one fixed {camera} camera, read left to right, top to bottom. {context}",
        )
        .replace("any of the four views", "any of the 12 frames")
        .replace("which view and where", "which frame number and where")
    )


def ask(folder, kind, i, model, scratch=True, *, camera=None):
    """Each draw gets a fresh read-only session, with no previous judgement."""
    out = folder / f"{kind}-{i}.json"
    if out.exists():
        return json.loads(out.read_text())
    if kind == "match":
        prompt = MATCH
        schema = MATCH_SCHEMA
        images = [folder / "pairs.png"]
    else:
        # Preserve appeal.py's rubric, schema and reference. Describe the
        # four motion samples honestly instead of naming the idle cameras.
        prompt = appeal.PROMPT.replace(
            "the opening view, the face up close from the front, the face up close from the front-left, and the bird from the front-right.",
            "four chronological samples of one movement. The bird is grooming itself in the scratch sequence."
            if scratch
            else "four chronological samples of one movement.",
        )
        if camera is not None:
            prompt = strip_prompt(camera, scratch)
        schema = appeal.SCHEMA
        images = [motion.HERE / "target/front.png", folder / "appeal.png"]
    schema_file = folder / f"{kind}-schema.json"
    schema_file.write_text(json.dumps(schema))
    response = out.with_suffix(".txt")
    cmd = [
        "codex",
        "exec",
        "-m",
        model,
        "--ephemeral",
        "-s",
        "read-only",
        "--skip-git-repo-check",
        "--output-schema",
        str(schema_file),
        "-o",
        str(response),
        "-i",
        ",".join(map(str, images)),
        "-",
    ]
    result = subprocess.run(
        cmd,
        cwd=folder,
        text=True,
        capture_output=True,
        input=prompt + "\nUse only the images. Do not call any tools.",
        timeout=180,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"{kind} CLI failed: {result.stderr[-650:]}")
    obj = json.loads(response.read_text())
    if not 0 <= obj["score"] <= 100 or not isinstance(obj["gross"], bool):
        raise ValueError("Invalid judge response")
    out.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    print(kind, i, obj["score"], "gross", obj["gross"], flush=True)
    return obj


def visual_runs(folder, model, n, scratch=True):
    def run(kind):
        return [ask(folder, kind, i, model, scratch) for i in range(n)]

    with ThreadPoolExecutor(2) as pool:
        return dict(zip(("match", "appeal"), pool.map(run, ("match", "appeal"))))


def transfer(directory, report, duration):
    """Clip B is a different gesture. Compare elapsed times and intervals only.

    Combine the contiguous sweep rows. The observable preparation starts at
    foot lift in B and at wing drop in A. Recovery ends at the action end.
    Different stroke counts are expected, so compare rate and SD, not count.
    A duration ratio of two costs half the credit for that phase.
    """
    import csv

    with (directory / "scratch-strokes.csv").open() as f:
        times = [
            float(x["source_pts_s"]) for x in csv.DictReader(f) if x["clip"] == "b"
        ]
    spans = {}
    for line in (directory / "scratch.md").read_text().splitlines():
        if line.startswith("| B |") and "–" in line.split("|")[2]:
            _, _, period, _, action, _ = map(str.strip, line.split("|"))
            spans[action] = list(map(float, period.split("–")))

    def at(prefix):
        return next(v for k, v in spans.items() if k.startswith(prefix))

    actual = motion.rhythm(times)
    model = report["strokes"]["model"]
    expected = np.diff(
        [
            at("Right foot lifts")[0],
            at("Fast reach")[0],
            at("First sweeps")[0],
            at("Head rights")[0],
            *at("Two-foot settle"),
        ]
    )
    observed = np.diff([p["model_s"] for p in report["phases"]] + [duration])
    if min(observed) <= 0 or len(times) < 3:
        raise ValueError("Invalid hold-out timing")
    phase = 100 * np.mean(motion.half(np.log2(observed / expected), 1))
    rate = 100 * motion.half(
        model["rate_hz"] - actual["rate_hz"], 0.10 * actual["rate_hz"]
    )
    scatter = 100 * motion.half(
        model["interval_sd_ms"] - actual["interval_sd_ms"],
        max(2, 0.5 * actual["interval_sd_ms"]),
    )
    return {
        "score": 0.5 * phase + 0.25 * (rate + scatter),
        "durations": phase,
        "rhythm": (rate + scatter) / 2,
        "model_s": observed.tolist(),
        "reference_s": expected.tolist(),
        "reference": actual,
        "model": model,
    }
