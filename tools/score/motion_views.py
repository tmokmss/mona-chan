"""Post-selection orbit review. No camera or judge signal reaches the optimizer."""

import base64
import hashlib
import io
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import motion
import motion_judges as judges
import numpy as np
import rig
from motion_review import INK, MAT, PAPER, text
from PIL import Image, ImageDraw

# Give each wingtip an extra 16 pixels at full extension, at the same
# density as the original 448 px, 2.94-unit portrait.
SIZE, SPAN, FPS = 480, 3.15, 60
SCRIPT = Path(__file__).with_suffix(".js")


def configuration(seed, plan, fractions):
    # The five permanent angles follow the model's axes (+X is bird left).
    # Stratify the random azimuth away from the cardinal directions.
    rng = random.Random(seed)
    orbit = (90 * rng.randrange(4) + rng.uniform(17, 73), rng.uniform(-19, 35))
    views = [
        ("front", 0, 3.43),
        ("left", 90, 3.43),
        ("right", -90, 3.43),
        ("back", 180, 3.43),
        ("above-oblique", 38, 54),
        ("orbit", *orbit),
    ]
    frames = round(plan["duration"] * FPS)
    schedule = [min(frames - 1, round(u * frames)) for u in fractions]
    if len(set(schedule)) != 12 or min(schedule) < 0 or schedule != sorted(schedule):
        raise ValueError("Expected 12 distinct chronological review frames")
    samples = (
        rig.SCRATCH_FRAMES
        if plan == motion.SCRATCH
        else plan.get(
            "outline_frames", np.linspace(1, frames, 41).round().astype(int).tolist()
        )
    )
    if not samples or min(samples) < 1 or max(samples) > frames:
        raise ValueError("Invalid outline schedule")
    return {
        "seed": seed,
        "size": SIZE,
        "span": SPAN,
        "fps": FPS,
        "frames": frames,
        "stills": schedule,
        "outlines": sorted(set(samples)),
        "views": [
            {"name": k, "azimuth": round(x, 4), "elevation": round(y, 4)}
            for k, x, y in views
        ],
    }


def label(view):
    return f"{view['name']}   {view['azimuth']:.1f}° / {view['elevation']:.1f}°"


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


class Contours:
    """Use rig.py's exact same mesh subset, scanlines and neutral subtraction."""

    def __init__(self, topology, config):
        self.rest = rig.array(topology["rest"]["vertices"]).astype(float)
        offset = 0
        parts, weights = [], []
        for mesh in topology["meshes"]:
            parts.append(rig.array(mesh["faces"], "<u4").astype(int) + offset)
            weights.append(rig.array(mesh["mantle"], cols=1).ravel())
            offset += mesh["count"]
        shell = np.vstack(parts)
        w = np.concatenate(weights)[shell].mean(axis=1)
        self.edges, self.eligible = rig.envelope_edges(shell, self.rest, w)
        z = self.rest[shell, 2].mean(axis=1)
        self.height = (
            rig.SIZE
            * np.ptp(self.rest[np.unique(shell[z > -0.43]), 1])
            / config["span"]
        )
        self.samples = {view["name"]: {} for view in config["views"]}

    def sample(self, frame, sample):
        p = rig.array(sample["vertices"]).astype(float)
        for rows, clip in zip(self.samples.values(), sample["clips"], strict=True):
            flags = rig.outline_changes(
                p, self.rest, self.edges, self.eligible, clip, self.height
            )
            rows[str(frame)] = [flag for flag in flags if not flag["in_rest"]]


def strip(frames, view, path):
    grid = Image.new("RGB", (SIZE * 4, (SIZE + 30) * 3 + 46), PAPER)
    draw = ImageDraw.Draw(grid)
    text(draw, 12, 24, label(view), 24, INK, True)
    for i, (frame, im) in enumerate(frames):
        x, y = i % 4 * SIZE, 46 + (i // 4) * (SIZE + 30)
        text(draw, x + 12, y + 15, f"{i + 1:02d}    {frame / FPS:.3f} s", 17)
        grid.paste(im, (x, y + 30))
    grid.save(path)


def render(folder, source, plan, config):
    """A single 240 Hz traversal, including one video frame every four ticks."""
    folder.mkdir(parents=True, exist_ok=True)
    marker = "$('msg').style.display='none';"
    if source.count(marker) != 1:
        raise ValueError("Check page initialization marker")
    code = source.replace(marker, SCRIPT.read_text() + "\n" + marker)
    key = hashlib.sha256(
        (code + json.dumps([plan, config], sort_keys=True)).encode()
    ).hexdigest()
    manifest = folder / "render.json"
    if manifest.exists():
        if json.loads(manifest.read_text())["key"] != key:
            raise ValueError("Orbit capture has different inputs")
        if (
            all((folder / v["name"] / "appeal.png").exists() for v in config["views"])
            and (folder / "motion-grid.mp4").exists()
            and (folder / "outlines.json").exists()
        ):
            return
    save(folder / "cameras.json", config)
    slots = [(i % 3 * SIZE, i // 3 * SIZE) for i in range(6)]
    sheets = [[] for _ in slots]
    width, height = SIZE * 3, SIZE * 2
    canvas = Image.new("RGB", (width, height + 72), PAPER)
    draw = ImageDraw.Draw(canvas)
    for v, (x, y) in zip(config["views"], slots):
        text(draw, x + 10, y + y // SIZE * 36 + 18, label(v), 18, INK, True)
    path = folder / "encoding.mp4"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height + 72}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with motion.player(plan, source=code) as (page, _):
        contours = Contours(page.evaluate("reviewOrbit", config), config)
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as video:
            for frame in range(config["frames"] + 1):
                data = page.evaluate(
                    "orbitFrame",
                    {
                        "steps": motion.HZ // FPS if frame else 0,
                        "geometry": frame in config["outlines"],
                    },
                )
                if data["sample"]:
                    contours.sample(frame, data["sample"])
                if frame == config["frames"]:
                    break
                img = Image.open(io.BytesIO(base64.b64decode(data["image"]))).convert(
                    "RGBA"
                )
                bg = Image.new("RGB", img.size, MAT)
                bg.paste(img, mask=img.getchannel("A"))
                for i, (x, y) in enumerate(slots):
                    tile = bg.crop((x, y, x + SIZE, y + SIZE))
                    canvas.paste(tile, (x, y + (i // 3 + 1) * 36))
                    if frame in config["stills"]:
                        sheets[i].append((frame, tile))
                video.stdin.write(canvas.tobytes())
            video.stdin.close()
            if video.wait():
                raise RuntimeError("Grid video encoding failed")
    path.replace(folder / "motion-grid.mp4")
    for view, images in zip(config["views"], sheets):
        out = folder / view["name"]
        out.mkdir(exist_ok=True)
        strip(images, view, out / "appeal.png")
    save(folder / "outlines.json", contours.samples)
    save(manifest, {"key": key, "frames": config["frames"], "page_errors": []})


def summarize(draws, config, outlines, repeats):
    """Use the minimum of six means, not the mean of three draws' minima."""
    cameras = {}
    for view in config["views"]:
        name = view["name"]
        runs = draws[name]
        rows = outlines[name]
        if len(runs) != repeats or {int(i) for i in rows} != set(config["outlines"]):
            raise ValueError(f"Incomplete review for {name}")
        scores = [j["score"] for j in runs]
        cameras[name] = {
            "scores": scores,
            "mean": float(np.mean(scores)),
            "sd": float(np.std(scores, ddof=1)),
            "gross": sum(j["gross"] for j in runs),
            **{
                kind: sorted(
                    int(i)
                    for i, flags in rows.items()
                    if any(f["kind"] == kind for f in flags)
                )
                for kind in ("flat", "crease")
            },
        }
    worst = min(cameras, key=lambda k: cameras[k]["mean"])
    return {
        "config": config,
        "cameras": cameras,
        "worst": worst,
        "minimum": cameras[worst]["mean"],
        "noise": cameras[worst]["sd"],
        "gross": sum(v["gross"] for v in cameras.values()),
        "runs": len(cameras) * repeats,
    }


def grade(folder, config, model, repeats, scratch, baseline_cache=None):
    """Cache only identical incumbent strips. Every new orbit gets fresh reads."""
    if json.loads((folder / "cameras.json").read_text()) != config:
        raise ValueError("The review camera schedule changed")
    ref = (motion.HERE / "target/front.png").read_bytes()

    def camera(v):
        name = v["name"]
        dest = folder / name
        signature = hashlib.sha256(
            (model + judges.strip_prompt(label(v), scratch)).encode()
            + ref
            + (dest / "appeal.png").read_bytes()
        ).hexdigest()
        marker = dest / "judge.json"
        if marker.exists() and json.loads(marker.read_text()) != signature:
            raise ValueError("The judge or its strip changed during this round")
        save(marker, signature)
        cached = baseline_cache / signature if baseline_cache else None
        if cached and cached.is_file():
            draws = json.loads(cached.read_text())
            for i, obj in enumerate(draws):
                save(dest / f"appeal-{i}.json", obj)
        else:
            draws = []
            for i in range(repeats):
                for attempt in range(3):
                    try:
                        obj = judges.ask(
                            dest, "appeal", i, model, scratch, camera=label(v)
                        )
                        break
                    except (
                        subprocess.TimeoutExpired,
                        RuntimeError,
                        json.JSONDecodeError,
                    ):
                        if attempt == 2:
                            raise
                        time.sleep(3 * (1 + attempt))
                draws.append(obj)
            if cached:
                cached.parent.mkdir(parents=True, exist_ok=True)
                save(cached, draws)
        return name, draws

    with ThreadPoolExecutor(3) as pool:
        draws = dict(pool.map(camera, config["views"]))
    for name, runs in draws.items():
        print(
            "camera",
            name,
            [x["score"] for x in runs],
            "gross",
            sum(x["gross"] for x in runs),
            flush=True,
        )
    result = summarize(
        draws, config, json.loads((folder / "outlines.json").read_text()), repeats
    )
    save(folder / "review.json", result)
    return result


def review(folder, source, plan, config, model, repeats, cache=None):
    render(folder, source, plan, config)
    result = grade(folder, config, model, repeats, plan == motion.SCRATCH, cache)
    print("Six-view review", brief(result), flush=True)
    return result


def brief(report):
    orbit = report["config"]["views"][-1]
    return (
        f"views_gross {report['gross']}/{report['runs']} "
        f"worst {report['worst']} {report['minimum']:.2f} ±{report['noise']:.2f} "
        f"orbit {orbit['azimuth']:.4f}/{orbit['elevation']:.4f} seed {report['config']['seed']}"
    )


def reasons(base, trial):
    if base["config"] != trial["config"] or base["runs"] != trial["runs"]:
        raise ValueError("Unpaired multi-view hold-outs")
    failed = []
    if trial["gross"] > base["gross"]:
        failed.append("views_gross")
    if trial["minimum"] < base["minimum"] - base["noise"] - 1e-7:
        failed.append("worst_camera")
    # Keep the original absolute rig gate. At extra angles even a neutral
    # transition can trip a scanline; allow no increase for that camera.
    for name, camera in trial["cameras"].items():
        if len(camera["flat"]) > len(base["cameras"][name]["flat"]):
            failed.append("flat " + name)
    return failed


def table(base, trial):
    rows = [
        "# Multi-view review",
        "",
        "Incumbent → locked trial. Each score is the mean ± sample SD of three independent reads. Gross counts are per three reads. Outline columns count flagged frames out of "
        + str(len(base["config"]["outlines"]))
        + ".",
        "",
        "Camera | Azimuth / elevation | Appeal | Gross | Flat | Crease",
        "---|---|---|---|---|---",
    ]
    for v in base["config"]["views"]:
        name = v["name"]
        pair = [x["cameras"][name] for x in (base, trial) if x]
        cells = [
            " → ".join(f"{c['mean']:.2f} ±{c['sd']:.2f}" for c in pair),
            " → ".join(str(c["gross"]) for c in pair),
        ]
        for kind in ("flat", "crease"):
            cells.append(" → ".join(str(len(c[kind])) for c in pair))
        rows.append(" | ".join([name, f"{v['azimuth']}° / {v['elevation']}°", *cells]))
    rows.extend(["", "Incumbent · " + brief(base), ""])
    if trial:
        rows.append("Trial · " + brief(trial))
        rows.extend(
            ["", "Six-camera gate · " + (", ".join(reasons(base, trial)) or "clear")]
        )
    rows.extend(
        ["", "Worst-camera floor · " + f"{base['minimum'] - base['noise']:.2f}", ""]
    )
    return "\n".join(rows)
