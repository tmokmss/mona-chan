"""Compare one button motion with a privately tracked clip. No frame matching.

Point weights and provisional tolerances for a 100-point scale
For scratching the weighted geometric mean gives 34% to aligned RMS,
8% to extrema, 10% to phase timing, 18% to rhythm and 30% to jerk.
The latter two together test the repeated action. A single reach and
release should earn little credit if the working foot or head never moves.
Rate, interval scatter and count must all agree. Use the measured event
times for cadence. In the interior of the stroke phase sample the rig
at the video's observation times to compare sampled jitter, including
aliases. An apparent 12 Hz trace cannot identify a true 18 Hz frequency.
Compare spectral shape times power agreement, equally across toe, skull
and tip. The other channels include hand-interpolated angles and retain
their RMS and peak weights. Keep native peaks and high-band diagnostics.
For other actions retain the original additive 45/10/15/15 trajectory,
peak, timing and smoothness weights, normalized over available terms.
Half credit at .10 H or 15 degrees RMS (8 for gape), 1.5x these scales
for peaks, 80 ms per boundary, 10% for rate/count and half the target SD
for scatter. Timing excludes a global shift. Raw offsets remain visible.
Mechanics gate review separately. Never treat this number as approval.

Another action can use --track CSV --plan JSON. Use the same column names
(omit unobserved channels). Example plan with first threshold crossings in
sequence, in model seconds relative to the click:
{"button":"座る","duration":3,"clip":"a","side":"L","phases":[
 {"name":"lower","label":"lower","signal":"head_y_H","above":-0.8},
 {"name":"hold","label":"hold","signal":"head_y_H","above":-0.65}]}
"label" defaults to name. "below" also works. Optional start is the source
time corresponding to the click. Without keys.json, use a frontal camera.
"""

import argparse
import csv
import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright
from scipy import signal
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from score import GL_ARGS, HERE, still_pose

ROOT = HERE.parents[1]
PRIVATE = ROOT / "ref/scratch"
HZ = 240
WEIGHTS = {"rms": 45, "peaks": 10, "timing": 15, "rhythm": 15, "smoothness": 15}
SCRATCH_WEIGHTS = {"rms": 34, "peaks": 8, "timing": 10, "rhythm": 18, "smoothness": 30}
CHANNELS = {
    "toe_x_H": 1,
    "toe_y_H": 1,
    "head_x_H": 1,
    "head_y_H": 1,
    "bill_x_H": 1,
    "bill_y_H": 1,
    "head_roll_deg": 3,
    "head_pitch_deg": 3,
    "bill_gape_deg": 1,
    "wing_tip_drop_H": 2,
    "body_lean_deg": 2,
}


@contextmanager
def player(plan, view=None, bad=False, *, source=None):
    html = still_pose(
        source if source is not None else (ROOT / "index.html").read_text()
    )
    hook = HERE.joinpath("motion_capture.js").read_text()
    inserts = {
        "poseBill=makeMouth": "window.motionHorn=billGeometry.attributes.position;",
        "$('msg').style.display='none';": hook,
    }
    if bad:
        # Ablate the head tip/roll and drive the foot with a perfect oscillator.
        # Only this in-memory page changes. Still measure the resulting bones.
        inserts["  return {t,load,drop,flare,flick,r,arch,bank"] = """
        face.slerp(new THREE.Quaternion().setFromEuler(
          new THREE.Euler(0,toward*rad,0,'YXZ')),arch);
        if(arch>.99){
          r.out=.5+.5*Math.cos(2*Math.PI*18*t);
          r.nod=r.drag=r.fan=0;
        }
        """
    for marker, code in inserts.items():
        if html.count(marker) != 1:
            raise ValueError(f"Check motion hook at {marker}")
        html = html.replace(marker, code + marker)
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=GL_ARGS)
        page = browser.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console", lambda m: errors.append(m.text) if m.type == "error" else None
        )
        page.route(
            "http://mona.local/index.html**",
            lambda q: q.fulfill(body=html, content_type="text/html"),
        )
        page.route(
            "http://mona.local/model/*",
            lambda q: q.fulfill(
                path=str(ROOT / "model" / q.request.url.split("/")[-1])
            ),
        )
        page.goto("http://mona.local/index.html?dev=1")
        page.wait_for_function("()=>!!window.motionStart", timeout=60000)
        meta = page.evaluate(
            "motionStart",
            {
                "button": plan["button"],
                "hz": HZ,
                "side": plan.get("side", "L"),
                "view": view,
            },
        )
        yield page, meta
        browser.close()
    if errors:
        raise RuntimeError(errors)


def capture(plan, bad=False, *, source=None):
    with player(plan, bad=bad, source=source) as (page, meta):
        rows = [meta["rest"]]
        ticks = round(plan["duration"] * HZ)
        for i in range(0, ticks, 60):
            rows.extend(page.evaluate("motionRead", min(60, ticks - i)))
    raw = {k: np.array([row[k] for row in rows]) for k in rows[0]}
    raw["crown"] = np.array(meta["crown"])
    raw["time"] = np.arange(ticks + 1) / HZ
    return raw


def reference(path, clip):
    with path.open(encoding="utf-8-sig") as f:
        rows = [row for row in csv.DictReader(f) if row.get("clip", clip) == clip]
    if len(rows) < 8:
        raise ValueError(f"Not enough data for {clip}")
    series = {
        k: np.array([float(row.get(k) or "nan") for row in rows])
        for k in ["time_s", *CHANNELS, "origin_x_px", "origin_y_px", "height_px"]
    }
    series = {k: v for k, v in series.items() if np.isfinite(v).any()}
    series["time"] = series.pop("time_s")
    if not np.all(np.diff(series["time"]) > 0):
        raise ValueError("Track must be in increasing time order")
    series["phase"] = np.array([row["phase"] for row in rows])
    return series


def camera(raw, angles):
    """Fixed pinhole. Project the standing crown and grip once, never re-scale."""
    origin = raw["grip"][0]
    target = origin + np.array([0, 0.58, 0.12])
    rotation = Rotation.from_euler("YX", [angles[0], -angles[1]], degrees=True)
    eye = target + 8 * rotation.as_matrix()[:, 2]

    def pixels(points):
        p = (points - eye) @ rotation.as_matrix()
        return p[..., :2] * [-8, 8] / p[..., 2:3]

    foot = pixels(origin)
    h = foot[1] - pixels(raw["crown"])[1]

    def project(x):
        return (pixels(x) - foot) / h

    # Frame the movie with a known grip and scale in both panels.
    span = 1.52
    pad = [0.46, 0.785]
    size = 640
    view = {
        "size": size,
        "eye": eye.tolist(),
        "target": target.tolist(),
        "fov": float(np.degrees(2 * np.arctan(span * h / 16))),
        "offset": ((0.5 + foot / (span * h) - pad) * size).tolist(),
        "pad": pad,
        "span": span,
    }
    return project, view, rotation


def fit_camera(raw, ref, start, keys, clip):
    times = np.array(
        [
            k["time_s"]
            for k in keys
            if Path(k["clip"]).stem == clip
            and ref["time"][0] <= k["time_s"] <= ref["time"][-1]
        ]
    )

    # keys.json gives the frame times and support. The associated 2D
    # landmarks are in the track. Fit just two angles with a near-frontal
    # prior, no per-key translation, pose adjustment or time search.
    def residual(angles):
        project, _, _ = camera(raw, angles)
        errors = [np.array(angles) / [12, 6] * 0.06]
        for part in ["head", "bill"]:
            xy = project(raw[part])
            for i, axis in enumerate("xy"):
                key = f"{part}_{axis}_H"
                if key in ref:
                    e = np.interp(times - start, raw["time"], xy[:, i]) - np.interp(
                        times, ref["time"], ref[key]
                    )
                    errors.append(e[np.isfinite(e)])
        return np.concatenate(errors)

    fit = least_squares(
        residual, [0, 0], bounds=([-18, -10], [18, 10]), loss="soft_l1", f_scale=0.06
    )
    errors = residual(fit.x)[2:]
    return {
        "angles_deg": fit.x.tolist(),
        "keys": len(times),
        "key_rms_H": float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
    }


def landmarks(raw, angles):
    project, view, rotation = camera(raw, angles)
    model = {"time": raw["time"], "arm": raw["arm"], "bill_gape_deg": raw["gape"]}
    for part in ["toe", "head", "bill", "pad"]:
        model[part + "_x_H"], model[part + "_y_H"] = project(raw[part]).T
    model["head_pitch_deg"] = np.degrees(
        np.arcsin(np.clip((model["head_y_H"] - model["bill_y_H"]) / 0.41, -1, 1))
    )
    # Intrinsic roll about the skull's forward axis, positive screen-right.
    skull = rotation.inv() * Rotation.from_quat(raw["skull"])
    model["head_roll_deg"] = -skull.as_euler("YXZ", degrees=True)[:, 2]
    dx, dy = (project(raw["upper"]) - project(raw["lower"])).T
    model["body_lean_deg"] = np.degrees(np.arctan2(dx, -dy))
    lowest = project(raw["primaries"])[..., 1].max(axis=1)
    model["wing_tip_drop_H"] = lowest - lowest[0]
    h = raw["crown"][1] - raw["grip"][0, 1]
    model["gap"] = np.linalg.norm(raw["toe"] - raw["chin"], axis=1) / h
    model["sweep"] = raw["sweep"] / h
    return model, view


# Thresholds on observed channels only. No access to the animation's
# keyframes, stroke table, phase clock or planted IK targets.
SCRATCH = {
    "button": "かく",
    "duration": 5,
    "clip": "a",
    "side": "L",
    "phases": [
        {"name": "wing down", "signal": "arm", "above": 0.0001},
        {"name": "reach", "signal": "pad_x_H", "above": 0.40},
        {"name": "strokes", "label": "chin up", "signal": "gap", "below": 0.06},
        {
            "name": "release",
            "label": "lower",
            "signal": "gap",
            "above": 0.06,
            "sustain": 0.1,
        },
        {
            "name": "recovery",
            "label": "rebalance",
            "signal": "pad_y_H",
            "above": -0.005,
        },
    ],
}


def scratch_times(notes):
    # The wing has already dropped in the first CSV row. Read the five
    # boundaries from the private timing table, including the end of
    # withdrawal (the balancing flutter overlaps the release).
    spans = {}
    for line in notes.read_text().splitlines():
        if line.startswith("| A |") and "–" in line.split("|")[2]:
            _, _, period, _, action, _ = map(str.strip, line.split("|"))
            spans[action] = list(map(float, period.split("–")))

    def event(prefix):
        return next(t for name, t in spans.items() if name.startswith(prefix))

    return [
        event("Left primaries")[0],
        event("Leg clears")[0],
        event("Chin high")[0],
        *event("Foot swings"),
    ]


def phase_times(track, plan):
    times = []
    for rule in plan["phases"]:
        if "signal" in rule:
            values = track[rule["signal"]]
            ok = values > rule["above"] if "above" in rule else values < rule["below"]
        else:
            ok = track["phase"] == rule.get("label", rule["name"])
        # An outward sweep can clear the jaw by more than the contact
        # radius. Mark the first sample of a sustained departure only.
        if rule.get("sustain"):
            n = round(rule["sustain"] / np.median(np.diff(track["time"])))
            ok = np.convolve(np.pad(ok, (0, n - 1)), np.ones(n), mode="valid") == n
        candidates = track["time"][
            ok & (track["time"] > (times[-1] if times else -np.inf))
        ]
        if not len(candidates):
            raise ValueError("Missing motion boundary: " + rule["name"])
        times.append(candidates[0])
    return np.array(times)


def model_events(model, start, stop, channel="sweep", prominence=0.012):
    # Peaks of claw excursion in the contact window. An outward flick
    # merging with withdrawal has no local maximum. Count it only if a
    # separate trough and full outward travel precede the crossing.
    t = model["time"]
    j = (t >= start) & (t < stop)
    x = model[channel][j]
    if not len(x):
        return np.array([])
    idx = signal.find_peaks(x, distance=HZ // 36, prominence=prominence)[0]
    if len(idx):
        trough = min(x[idx[-1] :])
        recent_high = np.median(x[idx[-5:]])
        travel = max(prominence, 0.8 * (recent_high - trough))
        if len(x) - 1 - idx[-1] >= HZ // 36 and x[-1] - trough >= travel:
            idx = np.append(idx, len(x) - 1)
    return t[j][idx]


def half(err, scale):
    return 1 / (1 + (err / scale) ** 2)


def rhythm(events):
    dt = 1000 * np.diff(events)
    return {
        "count": len(events),
        "rate_hz": 1000 / dt.mean() if len(dt) else 0,
        "interval_sd_ms": dt.std() if len(dt) else 0,
        "interval_mean_ms": dt.mean() if len(dt) else None,
    }


def rhythm_score(a, b):
    if b["count"] < 2:
        return 0.0
    return (
        0.4 * half(a["rate_hz"] - b["rate_hz"], 0.1 * a["rate_hz"])
        + 0.4
        * half(
            a["interval_sd_ms"] - b["interval_sd_ms"], max(2, 0.5 * a["interval_sd_ms"])
        )
        + 0.2 * half(a["count"] - b["count"], 0.1 * a["count"])
    )


def jerk(x, fs, strokes=False):
    # Third differences in physical units. Exclude the Nyquist bin.
    j = np.diff(x, n=3) * fs**3
    f, p = signal.welch(
        j, fs, nperseg=min(len(j), round(fs)), nfft=round(fs), detrend=False
    )
    keep = (f > 0) & ((f < fs / 2) if strokes else (f <= fs / 3))
    return p[keep] * (f[1] - f[0])


def smoothness(a, b, fs, strokes=False):
    p, q = jerk(a, fs, strokes), jerk(b, fs, strokes)
    x, y = p.sum(), q.sum()
    # Bhattacharyya overlap detects concentrated periodic power. Power
    # ratio separately catches jitter or over-damping with a similar shape.
    if min(x, y) < 1e-12:
        shape = power = float(max(x, y) < 1e-12)
    else:
        shape = np.sqrt((p / x) * (q / y)).sum()
        power = half(np.log2(y / x), 2.0)
    return {
        "score": 100 * shape * power if strokes else 50 * (shape + power),
        "power_match": power,
        "overlap": shape,
        "reference_power": p.tolist(),
        "model_power": q.tolist(),
    }


def aligned(ref, model, rt, mt, key, fs):
    """Rigid shift outside the anchors, linear time warp within each phase.
    Sample densely before anti-aliasing. Never fill missing track observations.
    """
    t = ref["time"]
    ratio = max(1, round(HZ / fs))
    dense = np.linspace(t[0], t[-1], ratio * (len(t) - 1) + 1)
    # np.interp holds the end *offset* past the first and last anchors.
    query = dense + np.interp(dense, rt, mt - rt)

    def sample(times):
        return np.interp(times, model["time"], model[key], left=np.nan, right=np.nan)

    if np.allclose(np.diff(model["time"]), 1 / fs, atol=2e-6):
        at = t + np.interp(t, rt, mt - rt)
        # A translated track stays on the original grid, including any blanks.
        if len(at) == len(model["time"]) and np.allclose(
            at, model["time"], rtol=0, atol=1e-8
        ):
            return model[key]
        return sample(at)
    y = sample(query)
    if not np.isfinite(y).all():
        raise ValueError(
            "Aligned motion is outside the capture. Increase plan duration."
        )
    # The low-pass filter can ring at an abrupt closure (negative gape).
    return signal.resample_poly(y, 1, ratio, padtype="line").clip(y.min(), y.max())


def native_stats(model, rt, mt, key, t, mask, fs, aligned_values):
    """Unfiltered extrema within annotated intervals. Omit gaps, including
    the missing wing tip. Also disclose high-frequency motion that the
    video cannot resolve, using a native-rate spectrum in the longest run.
    """
    source_time = model["time"] + np.interp(model["time"], mt, rt - mt)
    valid = np.interp(source_time, t, mask.astype(float), left=0, right=0) > 0.999999
    native = model[key][valid]
    lo, hi = aligned_values.min(), aligned_values.max()
    if len(native):
        # Include exact endpoints between ticks (linear interpolation has
        # no extrema between successive observations).
        endpoints = np.interp(t[mask], source_time, model[key])
        lo = min(native.min(), endpoints.min())
        hi = max(native.max(), endpoints.max())
    stats = {"model_range": [lo, hi]}
    rate = round(1 / np.median(np.diff(model["time"])))
    if rate > fs and valid.any():
        i = longest_run(valid)
        if len(i) >= rate:
            f, p = signal.welch(model[key][i], rate, nperseg=rate)
            stats["model_above_nyquist_rms"] = np.sqrt(p[f > fs / 2].sum())
    return stats


def longest_run(mask):
    idx = np.flatnonzero(mask)
    return max(np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1), key=len)


def compare(ref, model, rt, mt, names, events=None):
    rt, mt = np.asarray(rt), np.asarray(mt)
    if (
        len(rt) != len(names)
        or len(mt) != len(names)
        or np.any(np.diff(rt) <= 0)
        or np.any(np.diff(mt) <= 0)
    ):
        raise ValueError("Expected strictly increasing corresponding phase boundaries")
    fs = round(1 / np.median(np.diff(ref["time"])))
    if not np.allclose(np.diff(ref["time"]), 1 / fs, atol=2e-6):
        raise ValueError("Use a uniformly sampled reference track")
    offsets = mt - rt
    timing = offsets - offsets[0]
    repeated = events is not None and "strokes" in names and "release" in names
    if repeated:
        lo = rt[names.index("strokes")] + 0.12
        hi = rt[names.index("release")] - 0.12
        interior = (ref["time"] >= lo) & (ref["time"] <= hi)
        query = ref["time"] + np.interp(ref["time"], rt, mt - rt)
    report = {
        "phases": [
            {
                "name": k,
                "reference_s": x,
                "model_s": y,
                "error_ms": (y - x) * 1000,
                "relative_error_ms": z * 1000,
            }
            for k, x, y, z in zip(names, rt, mt, timing)
        ],
        "reference_hz": fs,
        "jerk_frequencies_hz": list(
            range(1, (fs + 1) // 2 if repeated else fs // 3 + 1)
        ),
        "channels": {},
    }
    curves = {}
    for k in CHANNELS:
        if k not in ref:
            continue
        a = ref[k]
        b = aligned(ref, model, rt, mt, k, fs)
        mask = np.isfinite(a)
        if not np.isfinite(b[mask]).all():
            raise ValueError(f"Missing model samples in {k}")
        # The tracked toe is a snapshot. Filtering just the model
        # before observing it removes the sweeps present in the video.
        if repeated and (
            len(model["time"]) != len(query) or not np.allclose(model["time"], query)
        ):
            b[interior] = np.interp(query[interior], model["time"], model[k])
        curves[k] = b
        u, v = a[mask], b[mask]
        rms = np.sqrt(np.mean((u - v) ** 2))
        # Worst signed-extremum discrepancy, so a deep dip cannot cancel a high peak.
        stats = native_stats(model, rt, mt, k, ref["time"], mask, fs, v)
        low, high = stats["model_range"]
        peak = max(abs(u.min() - low), abs(u.max() - high))
        scale = 0.10 if k.endswith("_H") else 8 if k == "bill_gape_deg" else 15
        # Never differentiate across missing samples. Use the longest measured run.
        segment = longest_run(mask & interior if repeated else mask)
        spec = (
            smoothness(a[segment], b[segment], fs, repeated)
            if len(segment) >= fs
            else None
        )
        report["channels"][k] = dict(
            samples=len(u),
            rms=rms,
            peak_error=peak,
            reference_range=[u.min(), u.max()],
            **stats,
            rms_score=100 * half(rms, scale),
            peak_score=100 * half(peak, scale * 1.5),
            jerk=spec,
        )
    rows = report["channels"]

    def average(metric):
        keys = [k for k, row in rows.items() if metric(row) is not None]
        return (
            np.average(
                [metric(rows[k]) for k in keys], weights=[CHANNELS[k] for k in keys]
            )
            if keys
            else None
        )

    parts = {
        "rms": average(lambda v: v["rms_score"]),
        "peaks": average(lambda v: v["peak_score"]),
        "timing": 100 * np.mean(half(timing[1:], 0.08)) if len(timing) > 1 else None,
        "smoothness": average(lambda v: v["jerk"]["score"] if v["jerk"] else None),
    }
    if events is not None:
        a, b = map(rhythm, events)
        report["strokes"] = {"reference": a, "model": b}
        parts["rhythm"] = 100 * rhythm_score(a, b)
    parts = {k: v for k, v in parts.items() if v is not None}
    report["components"] = parts
    report["score"] = np.average(
        list(parts.values()), weights=[WEIGHTS[k] for k in parts]
    )
    if repeated:
        # Each tracked point gets two coordinate votes, independent of
        # the hand-annotated pose angles and the static wing.
        activity = [
            row["jerk"]["score"]
            for k, row in rows.items()
            if k.endswith(("_x_H", "_y_H")) and row["jerk"]
        ]
        if activity:
            parts["smoothness"] = np.mean(activity)
        if b["count"] >= 2:
            parts["rhythm"] = (
                100
                * half(
                    a["interval_sd_ms"] - b["interval_sd_ms"],
                    max(2, 0.5 * a["interval_sd_ms"]),
                )
                * half(a["rate_hz"] - b["rate_hz"], 0.1 * a["rate_hz"])
                * half(a["count"] - b["count"], 0.1 * a["count"])
            )
        values = np.array(list(parts.values()))
        report["score"] = (
            float(
                np.exp(
                    np.average(
                        np.log(values), weights=[SCRATCH_WEIGHTS[k] for k in parts]
                    )
                )
            )
            if np.all(values > 0)
            else 0.0
        )
        report["jerk_window_s"] = [lo, hi]
    report["score"] = min(100.0, report["score"])
    return report, curves


def gates(path):
    """Keep the rig's flags intact. A high trajectory score cannot clear them."""
    data = json.loads(path.read_text())
    scratch = data["scratch"]
    issues = {}
    for name, row in data["samples"].items():
        for flag in row["flags"]:
            issues.setdefault(flag, []).append(name)
    for flag in scratch["foot"]["flags"]:
        issues["foot " + flag] = scratch["foot"].get("failed_strokes", {}).get(flag, [])
    solid = scratch.get("solid", {})
    if (not solid.get("ticks") or solid["ticks"] != scratch.get("ticks")
            or not solid.get("shaft_triangles") or "shaft_crossings" not in solid):
        issues["incomplete digit check"] = []
    elif (solid["failed_ticks"] or solid["crossings"] or solid["inside"]
          or solid["shaft_crossings"] or solid["flags"]):
        issues["digit penetration"] = list(solid["parts"])
    if scratch["max_slip"] > 0.001:
        issues["grip slip"] = []
    if data["errors"]:
        issues["page errors"] = data["errors"]
    return {
        "status": "flagged" if issues else "clear",
        "flags": issues,
        "inverted": sum(v["inverted"] for v in data["samples"].values()),
        "samples": len(data["samples"]),
        "max_slip": scratch["max_slip"],
        "solid": solid,
        "contact_gap": scratch["foot"].get("worst", {}).get("max_gap"),
        "units": data["units"],
        "source": path.name,
    }


def shifted_control(ref, rt, names, events):
    dt = 0.75
    control = {**ref, "time": ref["time"] + dt}
    pair = None if events is None else (events, events + dt)
    score, _ = compare(ref, control, rt, rt + dt, names, pair)
    return score["score"]


def parse():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--track", type=Path, default=PRIVATE / "scratch-track.csv")
    ap.add_argument(
        "--plan", type=Path, help="Alternative button and ordered phase rules (JSON)"
    )
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument(
        "--sanity",
        action="store_true",
        help="Also replay a deliberately bad scratch and a translated track",
    )
    ap.add_argument(
        "--review", type=Path, help="Outside the checkout. Write motion-side.mp4 here."
    )
    ap.add_argument(
        "--frames",
        type=Path,
        help="Private bird-only 60 fps cutouts (0.png, 1.png, ...)",
    )
    ap.add_argument(
        "--frame-grip",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="Support in those cutouts, pixels",
    )
    ap.add_argument(
        "--skip-gates",
        action="store_true",
        help="Quick iteration only. Mark mechanical gate unchecked.",
    )
    args = ap.parse_args()
    if args.review:
        if args.review.resolve().is_relative_to(ROOT.resolve()):
            ap.error("Keep the private video outside the checkout")
        if not args.frames or not args.frame_grip:
            ap.error("--review requires registered --frames and --frame-grip X Y")
    return args


def frozen_control(ref, rt, names, events):
    """Retain the perfect phase and event annotations but freeze stroke poses."""
    fixed = {k: v.copy() for k, v in ref.items()}
    moving = (ref["time"] >= rt[names.index("strokes")]) & (
        ref["time"] <= rt[names.index("release")]
    )
    for k in CHANNELS:
        if k in fixed:
            fixed[k][moving] = np.nanmedian(fixed[k][moving])
    return compare(ref, fixed, rt, rt, names, (events, events))[0]["score"]


def training(track, plan, raw, *, scratch=True, camera_fit=None):
    """Freeze registration and the clip clock once for all parameter trials."""
    directory = track.parent
    clip = plan.get("clip", "a")
    ref = reference(track, clip)
    start = plan.get("start", float(np.floor(ref["time"][0])))
    names = [r["name"] for r in plan["phases"]]
    events = None
    labels = [
        {k: v for k, v in p.items() if k in ("name", "label")} for p in plan["phases"]
    ]
    rt = phase_times(ref, {"phases": labels}) - start
    boundary_source = "track labels"
    if scratch:
        notes = directory / "scratch.md"
        if notes.exists():
            # Check that the higher-resolution timing notes and the
            # phase labels still agree where the track covers the onset.
            precise = np.array(scratch_times(notes)) - start
            if np.max(np.abs(precise[1:] - rt[1:])) > 0.04:
                raise ValueError("Scratch timing table disagrees with the track")
            rt = precise
            boundary_source = "scratch timing table"
        else:
            raise FileNotFoundError(
                "The CSV begins mid-drop. The wing onset requires scratch.md"
            )
        with (directory / "scratch-strokes.csv").open() as f:
            events = (
                np.array(
                    [
                        float(r["source_pts_s"])
                        for r in csv.DictReader(f)
                        if r["clip"] == clip
                    ]
                )
                - start
            )
    keys = directory / "keys.json"
    if scratch and not keys.exists():
        raise FileNotFoundError(
            "Clip A requires its private keys.json camera annotations"
        )
    fit = camera_fit or fit_camera(
        raw, ref, start, json.loads(keys.read_text()) if keys.exists() else [], clip
    )
    ref["time"] -= start

    def evaluate(data):
        model, view = landmarks(data, fit["angles_deg"])
        mt = phase_times(model, plan)
        pair = None if events is None else (events, model_events(model, *mt[2:4]))
        result, curves = compare(ref, model, rt, mt, names, pair)
        result.update(
            camera=fit,
            model_hz=HZ,
            clip=clip,
            track_window_s=ref["time"][[0, -1]].tolist(),
            source_start_s=start,
            boundary_source=boundary_source,
            weights=SCRATCH_WEIGHTS if scratch else WEIGHTS,
            channel_weights=CHANNELS,
            page_errors=[],
            owner_review_required=True,
        )
        return result, curves, view

    # Keep sanity controls out of the search and all hold-out scores.
    def controls():
        result = {"shifted_750ms": shifted_control(ref, rt, names, events)}
        if scratch:
            result["frozen_strokes"] = frozen_control(ref, rt, names, events)
        return result

    return ref, evaluate, controls


def main():
    from motion_review import chart, movie

    args = parse()
    args.out.mkdir(parents=True, exist_ok=True)
    scratch = args.plan is None
    plan = SCRATCH if scratch else json.loads(args.plan.read_text())
    raw = capture(plan)
    ref, evaluate, control = training(args.track, plan, raw, scratch=scratch)
    result, curves, view = evaluate(raw)
    if args.sanity:
        sanity = control()
        if scratch:
            bad, _, _ = evaluate(capture(plan, bad=True))
            sanity["level_head_sine"] = {
                "score": bad["score"],
                "components": bad["components"],
                "strokes": bad["strokes"],
            }
        result["sanity"] = sanity
        print("Controls", json.dumps(sanity), flush=True)
    result["mechanics"] = {"status": "unchecked"}
    if scratch and not args.skip_gates:
        replay = subprocess.run(
            [sys.executable, str(HERE / "rig.py"), "--scratch", "--out", str(args.out)],
            check=False,
        )
        if replay.returncode != 3:
            replay.check_returncode()
        result["mechanics"] = gates(args.out / "rig-scratch.json")
    print(f"Motion {result['score']:.2f}   mechanics {result['mechanics']['status']}")
    for k, v in result["channels"].items():
        print(f"{k:20} RMS {v['rms']:8.4f}   peak {v['peak_error']:8.4f}")
    (args.out / "motion.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    chart(args.out / "motion.png", ref, curves, result)
    if args.review:
        with player(plan, view) as (page, _):
            movie(
                page,
                view,
                plan["duration"],
                HZ,
                args.frames,
                args.frame_grip,
                float(np.median(ref["height_px"])),
                args.review / "motion-side.mp4",
            )
    if scratch and not args.skip_gates and replay.returncode:
        raise SystemExit(replay.returncode)


if __name__ == "__main__":
    main()
