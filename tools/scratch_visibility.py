"""Measure scratch visibility without changing the motion score or any gates.

Render the same pose with and without each region. Wing width means
visible pixels divided by occupied rows. A hidden eye and bill
do not imply a missing head. Use the counts to locate views worth watching.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools/score'))
import motion
import motion_views
from tune import DEFAULT_FRACTIONS


def instrument(html):
    hook = motion_views.SCRIPT.read_text()
    # Reuse the review camera configuration and viewport order, but
    # read pixels synchronously instead of compressing a PNG per tick.
    start = hook.index("    return {image:renderer")
    end = hook.index("  return {rest:sample()", start)
    hook = (hook[:start] + "  };\n"
            + Path(__file__).with_suffix(".js").read_text() + "\n" + hook[end:])
    for token, code in [
        ("headG.add(closedBill);", "window.auditClosed=closedBill;"),
        ("$('msg').style.display='none';", hook),
    ]:
        if html.count(token) != 1:
            raise ValueError("Check offline capture hook at " + token)
        html = html.replace(token, code + token)
    return html


def summarize(frames, i):
    active = [x for x in frames if x["raking"]]
    if not active:
        raise ValueError("Scratch never reached the jaw")
    wing = [x["wing"][i] for x in active]
    hock = [x["hock"][i]["pixels"] for x in active]
    face = [x["face"][i]["pixels"] for x in active]
    return {
        "leg_top_visible_frames": sum(x["leg"][i]["pixels"] > 0 for x in frames),
        "first_leg_top_tick": next(
            (x["tick"] for x in frames if x["leg"][i]["pixels"]), None
        ),
        "leg_top_peak_rgb_delta": max(x["leg"][i]["peak"] for x in frames),
        "raking_frames": len(active),
        "hock_visible_frames": sum(x["hock"][i]["pixels"] > 0 for x in frames),
        "hock_visible_while_raking": sum(n > 0 for n in hock),
        "median_raking_hock_pixels": float(np.median(hock)),
        "peak_raking_hock_pixels": max(hock),
        "both_eye_and_bill_hidden": face.count(0),
        "median_eye_and_bill_pixels": float(np.median(face)),
        "median_wing_pixels": float(np.median([w["pixels"] for w in wing])),
        "median_wing_width_px": round(float(np.median([
            w["pixels"] / max(w["rows"], 1) for w in wing
        ])), 2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--html", type=Path, default=ROOT / "index.html")
    ap.add_argument("--seed", type=int, required=True, help="Use the round's camera seed")
    ap.add_argument("--stride", type=int, choices=[1, 2, 4, 8, 12], default=4,
                    help="Ticks between renders at 240 Hz (default 4 = 60 fps)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.resolve().is_relative_to(ROOT):
        ap.error("Save the review outside the repository")
    cfg = motion_views.configuration(args.seed, motion.SCRATCH, DEFAULT_FRACTIONS)
    cfg["size"] = 384
    ticks = round(motion.SCRATCH["duration"] * motion.HZ)
    frames = []
    with motion.player(motion.SCRATCH, source=instrument(args.html.read_text())) as (pg, _):
        pg.evaluate("reviewOrbit", cfg)
        for tick in range(args.stride, ticks + 1, args.stride):
            frames.append({"tick": tick, **pg.evaluate("auditScratch", args.stride)})
    result = {
        "hz": motion.HZ // args.stride,
        "frames": len(frames),
        "size": cfg["size"],
        "seed": args.seed,
        "views": {v["name"]: {**v, **summarize(frames, i)}
                  for i, v in enumerate(cfg["views"])},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
