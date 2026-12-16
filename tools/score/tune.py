"""One budgeted round of motion fitting. No merge, commits, or remote writes.

Example (use absolute paths). Inputs to the two image judges are isolated bird
cutouts and renders only. The scratch experiment uses three independent reads
of each judge before searching and three on the frozen challenger.
  python3 tools/score/tune.py --review DIR --frames DIR --frame-grip X Y --package

The wall budget covers parameter search and mechanical qualification. Calibration,
hold-outs and the movie are outside that budget. Only --apply may replace a
parameter file, atomically, on acceptance. For a structural round supply a
separate --challenger HTML. Review its changes outside this tool. To resume a
series after owner review use --resume. Repeat rounds with --rounds N.

For another motion supply a --track CSV, --plan (as in motion.py) with asset,
bounds (dotted parameter names), sample_fractions and rig_args. The latter must
select the new action's mechanical checker and produce the same gate summary.
Scratch-specific transfer/drawing judges stay isolated in the scratch adapter.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import motion
import motion_judges as judges
import motion_search as search
import motion_views as views
import numpy as np
from motion_review import chart, movie

HERE = motion.HERE
ROOT = motion.ROOT
DEFAULT_FRACTIONS = [
    0.052,
    0.12,
    0.144,
    0.164,
    0.26,
    0.36,
    0.51,
    0.67,
    0.806,
    0.85,
    0.88,
    0.928,
]
REPEATS = 3


def save(path, data):
    temp = path.with_suffix(".partial")
    temp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def prepare(folder, source, spec, asset):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "index.html"
    content = search.inline(source, spec, asset)
    if path.exists() and path.read_text() != content:
        raise ValueError(f"Cache mismatch at {folder}")
    if not path.exists():
        path.write_text(content)
    if not (folder / "model").exists():
        (folder / "model").symlink_to(ROOT / "model", target_is_directory=True)
    save(folder / "parameters.json", spec)
    return path


def judge(script, folder, output, args=(), timeout=600):
    output.mkdir(exist_ok=True, parents=True)
    cmd = [
        sys.executable,
        "-u",
        str(HERE / script),
        "--html",
        str(folder / "index.html"),
        "--out",
        str(output),
        *args,
    ]
    with (output / f"{Path(script).stem}.log").open("w") as log:
        result = subprocess.run(
            cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False
        )
        if (
            script == "rig.py"
            and "--scratch" in args
            and result.returncode == 3
            and read(output / "rig-scratch.json")["scratch"]["solid"]["flags"]
        ):
            return
        result.check_returncode()


def hard_failures(gate):
    # rig.py also annotates large volume changes and sharp silhouette
    # corners in the original asset. Keep them visible in the report.
    if gate["status"] not in ("clear", "flagged"):
        return ["unchecked"]
    failures = [k for k in gate["flags"] if not k.startswith(("volume ", "crease "))]
    if gate["status"] == "flagged" and not gate["flags"]:
        failures.append("unclassified gate failure")
    if gate["inverted"]:
        failures.append("reversal")
    return failures


def mechanics(folder, plan, timeout):
    if "rig_args" in plan:
        path = folder / "gates.json"
        if not path.exists():
            judge("rig.py", folder, folder, plan["rig_args"], timeout)
        return read(path)
    path = folder / "rig-scratch.json"
    if not path.exists():
        judge("rig.py", folder, folder, ["--scratch"], timeout)
    result = motion.gates(path)
    data = read(path)
    if data["scratch"]["ticks"] != round(plan["duration"] * motion.HZ):
        raise ValueError("Incomplete rig trajectory")
    result["blocking"] = hard_failures(result)
    return result


def qualify(folder, proposals, start_score, source, plan, asset, deadline):
    """Lazy constraints. A failed proposal cannot be the seed of a round."""
    for i, item in enumerate(proposals["choices"]):
        if item["score"] <= start_score or time.monotonic() >= deadline:
            continue
        target = folder / f"trial-{i + 1}"
        prepare(target, source, item["parameters"], asset)
        try:
            gate = mechanics(target, plan, max(1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            print("Rig budget reached. No partial checks accepted.", flush=True)
            break
        blocks = hard_failures(gate)
        print(
            target.name,
            round(item["score"], 3),
            "blocked" if blocks else "feasible",
            blocks,
            flush=True,
        )
        if not blocks:
            return target, item, gate
    return None


def holdouts(folder, report, source, view, plan, args, reports=None):
    """Call only on the incumbent or the single locked post-gate finalist."""
    result = {}
    if not args.plan:
        b = []
        for i, rep in enumerate(reports or [report] * REPEATS):
            timing = judges.transfer(args.track.parent, rep, plan["duration"])
            save(folder / f"transfer-{i}.json", timing)
            b.append(timing)
        result.update(
            transfer=[x["score"] for x in b],
            duration=[x["durations"] for x in b],
            rhythm=[x["rhythm"] for x in b],
        )
        drawings = []
        for i in range(REPEATS):
            out = folder / f"draw{i + 1}"
            if not (out / "scratch.json").exists():
                judge("scratch.py", folder, out)
            drawings.append(read(out / "scratch.json"))
        result.update(
            drawings=[d["mean"] for d in drawings],
            poses=[[p["score"] for p in d["poses"]] for d in drawings],
        )
    judges.sheets(
        folder,
        source,
        plan,
        view,
        args.frames,
        args.frame_grip,
        args.height,
        plan.get("sample_fractions", DEFAULT_FRACTIONS),
    )
    visuals = judges.visual_runs(folder, args.judge, REPEATS, scratch=not args.plan)
    for name, draws in visuals.items():
        result[name] = [q["score"] for q in draws]
        result[name + "_gross"] = sum(q["gross"] for q in draws)
    result["unnatural"] = sum(q["unnatural"] for q in visuals["match"])
    save(folder / "holdouts.json", result)
    return result


def summary(results):
    return {
        name: {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}
        for name, values in results.items()
        if isinstance(values, list) and name != "poses"
    }


def decide(before, after):
    """One baseline sample SD, with only a rounding epsilon for deterministic
    judges. Never use a noisy challenger's variance to widen the tolerance.
    """
    reasons = []
    if after["score"] <= before["score"] + 1e-7:
        reasons.append("no training gain")
    reasons.extend(hard_failures(after["mechanics"]))
    base, trial = before["holdouts"], after["holdouts"]
    a, b = summary(base), summary(trial)
    for k, x in a.items():
        if b[k]["mean"] < x["mean"] - x["sd"] - 1e-7:
            reasons.append(k)
    for k in ("match_gross", "appeal_gross"):
        if trial[k] > base[k]:
            reasons.append(k)
    if trial["unnatural"] > base["unnatural"]:
        reasons.append("unnatural")
    if "views" in base or "views" in trial:
        reasons.extend(views.reasons(base["views"], trial["views"]))
    return reasons


def merge_blockers(report):
    """Advancing a private incumbent does not authorize publication."""
    h = report["holdouts"]
    blocked = [k for k in ("appeal_gross", "match_gross") if h[k]]
    if h.get("views", {}).get("gross"):
        blocked.append("views_gross")
    return blocked


def log_round(path, n, baseline, candidate, reason):
    def metrics(rep):
        if not rep:
            return "no qualified trial"
        h = rep["holdouts"]
        vals = " ".join(f"{k} {v['mean']:.2f}" for k, v in summary(h).items())
        orbit = " " + views.brief(h["views"]) if "views" in h else ""
        return f"A {rep['score']:.2f} {vals} appeal_gross {h['appeal_gross']}/{len(h['appeal'])} match_gross {h['match_gross']}/{len(h['match'])} unnatural {h['unnatural']}{orbit}"

    outcome = "rejected (" + ", ".join(reason) + ")" if reason else "accepted"
    with path.open("a") as stream:
        stream.write(
            f"- {n:03d}  {metrics(baseline)} → {metrics(candidate)} — {outcome}\n"
        )


def package(folder, source, plan, view, ref, curves, result, args):
    """Unwarped footage is private and separate from the aligned plot."""
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "motion.json", result)
    chart(folder / "motion.png", ref, curves, result)
    if not (folder / "motion-side.mp4").is_file():
        with motion.player(plan, view, source=source) as (page, _):
            movie(
                page,
                view,
                plan["duration"],
                motion.HZ,
                args.frames,
                args.frame_grip,
                args.height,
                folder / "motion-side.mp4",
            )


def fingerprint(args, source, plan, spec):
    # Any change to the page, calibration, measurement code, model or judges
    # invalidates the render cache. Hash private inputs locally only.
    files = [
        *sorted(HERE.glob("*.py")),
        *sorted(HERE.glob("*.js")),
        *sorted((ROOT / "model").glob("mona*")),
        args.track,
        HERE / "target/front.png",
        *sorted((HERE / "target").glob("scratch-*.png")),
    ]
    if not args.plan:
        files += [
            args.track.with_name(x) for x in ("scratch.md", "scratch-strokes.csv")
        ]
    if args.track.with_name("keys.json").is_file():
        files.append(args.track.with_name("keys.json"))
    files.extend(args.frames / f"{i}.png" for i in range(round(plan["duration"] * 60)))
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    return search.digest(
        [source, plan, spec, args.frame_grip, args.height, args.judge, hashes]
    )


def calibrated(args, source, plan, asset, initial):
    key = fingerprint(args, source, plan, initial)
    folder = args.review / "cache" / key
    path = prepare(folder, source, initial, asset)
    if not (folder / "full.npz").is_file():
        np.savez(folder / "full.npz", **motion.capture(plan, source=path.read_text()))
    with np.load(folder / "full.npz") as archive:
        raw = dict(archive)
    # A structural promotion must not refit the camera to its new poses.
    camera = args.review / "camera.json"
    ref, evaluate, _ = motion.training(
        args.track,
        plan,
        raw,
        scratch=not args.plan,
        camera_fit=read(camera) if camera.exists() else None,
    )
    report, curves, view = evaluate(raw)
    if not camera.exists():
        save(camera, report["camera"])
    previous = folder / "motion.json"
    if previous.exists() and read(previous)["camera"] != report["camera"]:
        raise ValueError(
            "The cached render used another camera. Choose a fresh review directory."
        )
    report["mechanics"] = mechanics(folder, plan, 600)
    if not (folder / "holdouts.json").exists():
        # Repeat deterministic channels independently, including the actual
        # contact detector. Never substitute three copies of a noisy score.
        repeats = [report]
        with search.sampler(source, plan, asset) as sample:
            for _ in range(REPEATS - 1):
                replay = sample(initial)
                if not all(
                    np.allclose(v, replay[k], atol=1e-7, rtol=0) for k, v in raw.items()
                ):
                    raise ValueError("Non-repeatable baseline")
                repeats.append(evaluate(replay)[0])
        holdouts(folder, report, path.read_text(), view, plan, args, repeats)
    report["holdouts"] = read(folder / "holdouts.json")
    report["noise"] = summary(report["holdouts"])
    save(folder / "motion.json", report)
    chart(folder / "motion.png", ref, curves, report)
    print("baseline", report["score"], report["noise"], flush=True)
    return key, folder, raw, ref, evaluate, (report, curves, view)


def checkpoint(state, accepted):
    if accepted:
        state["accepted"] += 1
        state["misses"] = 0
    else:
        state["misses"] += 1
    if state["misses"] >= 3:
        return "three rounds without acceptance"
    if accepted and state["accepted"] % 5 == 0:
        return "five accepted rounds"
    return ""


def apply_parameters(path, current, params):
    # Do not overwrite a concurrently edited incumbent.
    if read(path) != current:
        raise RuntimeError("Parameters changed during review")
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        tmp.write(json.dumps(params, indent=2) + "\n")
    os.chmod(tmp.name, path.stat().st_mode)
    os.replace(tmp.name, path)


def run_round(args, state):
    plan = read(args.plan) if args.plan else motion.SCRATCH
    asset = plan.get("asset", "scratch.json")
    parameters = ROOT / "model" / asset
    if (
        parameters.resolve().parent != (ROOT / "model").resolve()
        or parameters.suffix != ".json"
    ):
        raise ValueError("Choose a motion data file under model/")
    initial = read(parameters)
    incumbent = (ROOT / "index.html").read_text()
    source = args.challenger.read_text() if args.challenger else incumbent
    bounds = search.local_bounds(
        initial, plan["bounds"] if args.plan else search.BOUNDS, args.radius
    )
    key, basefolder, raw, ref, evaluate, base = calibrated(
        args, incumbent, plan, asset, initial
    )
    before, curves, view = base
    n = state["round"] + 1
    folder = args.review / f"round-{n:03}"
    folder.mkdir(exist_ok=True, parents=True)
    seed = args.seed + n - 1
    cameras = views.configuration(
        seed, plan, plan.get("sample_fractions", DEFAULT_FRACTIONS)
    )
    config = {
        "views": cameras,
        "incumbent": key,
        "source": search.digest(source),
        "seed": seed,
        "limit": args.trials,
        "seconds": args.seconds,
        "bounds": bounds,
    }
    manifest = folder / "config.json"
    if manifest.exists() and read(manifest) != config:
        raise ValueError(
            "Interrupted round has different inputs. Use a fresh review directory."
        )
    save(manifest, config)
    # Calibrate on this round's orbit before search. Do not overwrite the
    # orbit-independent cache shared by multiple rounds.
    baseline_views = folder / "baseline-views"
    before["holdouts"]["views"] = views.review(
        baseline_views,
        (basefolder / "index.html").read_text(),
        plan,
        cameras,
        args.judge,
        REPEATS,
        args.review / "camera-noise",
    )
    # A structural challenger must reproduce its own full capture in
    # preview mode. The incumbent's camera stays frozen for both.
    if args.challenger:
        raw = motion.capture(plan, source=search.inline(source, initial, asset))
    deadline = time.monotonic() + args.seconds
    if not (folder / "search.json").exists():
        search.propose(
            folder,
            source,
            plan,
            asset,
            initial,
            raw,
            evaluate,
            seed,
            args.trials,
            min(deadline, time.monotonic() + args.seconds * 0.5),
            bounds,
        )
    proposals = read(folder / "search.json")
    qualified = qualify(
        folder, proposals, before["score"], source, plan, asset, deadline
    )
    after = None
    reason = ["no mechanically qualified improvement"]
    if qualified:
        target, item, gate = qualified
        path = target / "index.html"
        if not (target / "full.npz").exists():
            np.savez(
                target / "full.npz", **motion.capture(plan, source=path.read_text())
            )
        with np.load(target / "full.npz") as archive:
            after, trial_curves, trial_view = evaluate(archive)
        if abs(after["score"] - item["score"]) > 1e-6:
            raise ValueError("Full render did not confirm the proposed gain")
        # Lock one trial BEFORE opening the hold-out. Never go back to
        # the ranking after reading any of its transfer or visual results.
        save(
            folder / "locked.json", {"candidate": target.name, "score": after["score"]}
        )
        after["mechanics"] = gate
        after["holdouts"] = holdouts(
            target, after, path.read_text(), trial_view, plan, args
        )
        after["holdouts"]["views"] = views.review(
            target / "views", path.read_text(), plan, cameras, args.judge, REPEATS
        )
        save(target / "holdouts.json", after["holdouts"])
        reason = decide(before, after)
        save(target / "motion.json", after)
        chart(target / "motion.png", ref, trial_curves, after)
    (folder / "cameras.md").write_text(
        views.table(
            before["holdouts"]["views"], after["holdouts"]["views"] if after else None
        )
    )
    accepted = not reason
    stop = checkpoint(state, accepted)
    winner = target if accepted else basefolder
    if args.package or stop:
        # Always identify the owner-facing incumbent. An unsuccessful
        # trial is available separately for diagnosis, never promoted.
        if accepted:
            package(
                folder / "owner",
                path.read_text(),
                plan,
                trial_view,
                ref,
                trial_curves,
                after,
                args,
            )
        else:
            package(
                folder / "owner",
                (basefolder / "index.html").read_text(),
                plan,
                view,
                ref,
                curves,
                before,
                args,
            )
            if after and args.package:
                package(
                    target,
                    path.read_text(),
                    plan,
                    trial_view,
                    ref,
                    trial_curves,
                    after,
                    args,
                )
        owner = folder / "owner"
        shutil.copyfile(winner / "pairs.png", owner / "pairs.png")
        shutil.copyfile(folder / "cameras.md", owner / "cameras.md")
        orbit = target / "views" if accepted else baseline_views
        shutil.copyfile(orbit / "motion-grid.mp4", owner / "motion-grid.mp4")
        if after and not accepted:
            shutil.copyfile(
                target / "views/motion-grid.mp4", owner / "rejected-grid.mp4"
            )
    save(
        folder / "result.json",
        {
            "before": before,
            "after": after,
            "accepted": accepted,
            "merge_blockers": merge_blockers(after if accepted else before),
            "reasons": reason,
            "checkpoint": stop,
            "winner": str(winner.relative_to(args.review)),
        },
    )
    log_round(args.review / "log.md", n, before, after, reason)
    if accepted and args.apply:
        apply_parameters(parameters, initial, item["parameters"])
    state.update(round=n, stop=stop)
    save(args.review / "state.json", state)
    print((args.review / "log.md").read_text().splitlines()[-1])
    return accepted


def parse():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--review",
        type=Path,
        required=True,
        help="Private work and output directory outside git",
    )
    ap.add_argument(
        "--frames", type=Path, required=True, help="Bird-only registered 60 fps frames"
    )
    ap.add_argument("--frame-grip", nargs=2, type=float, required=True)
    ap.add_argument(
        "--height",
        type=float,
        help="Standing height in the registered cutouts, default from track",
    )
    ap.add_argument("--track", type=Path, default=motion.PRIVATE / "scratch-track.csv")
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--judge", default="gpt-6.3-astra")
    ap.add_argument("--seconds", type=int, default=3600)
    ap.add_argument("--trials", type=int, default=128)
    ap.add_argument(
        "--radius",
        type=float,
        default=1,
        help="Fraction of the parameter range to explore on either side of the seed",
    )
    ap.add_argument("--seed", type=int, default=184)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument(
        "--apply", action="store_true", help="Install accepted parameters only"
    )
    ap.add_argument(
        "--package",
        action="store_true",
        help="Also make the owner video before a checkpoint",
    )
    ap.add_argument(
        "--resume", action="store_true", help="Start again after an owner checkpoint"
    )
    ap.add_argument(
        "--challenger",
        type=Path,
        help="Separate, experimental page with structural changes",
    )
    args = ap.parse_args()
    args.review = args.review.resolve()
    if args.review.is_relative_to(ROOT.resolve()):
        ap.error("Use a private folder outside the checkout")
    if args.challenger and (args.apply or args.rounds != 1):
        ap.error(
            "Review structural changes with their tuned data together, one isolated round at a time"
        )
    if args.rounds > 1 and not args.apply:
        ap.error(
            "Multiple rounds require --apply so the next seed is the accepted incumbent"
        )
    if not 0 < args.radius <= 1:
        ap.error("Choose a search radius in (0, 1]")
    if min(args.trials, args.rounds, args.seconds) < 1:
        ap.error("Budgets must be positive")
    if args.plan:
        plan = read(args.plan)
        if not all(k in plan for k in ("rig_args", "asset", "bounds")):
            ap.error("Define asset, bounds and rig_args for a new motion")
        times = plan.get("sample_fractions", DEFAULT_FRACTIONS)
        if (
            len(times) != 12
            or sorted(times) != times
            or min(times) < 0
            or max(times) >= 1
        ):
            ap.error("Use 12 ordered sample fractions in [0,1)")
    if args.height is None:
        clip = read(args.plan).get("clip", "a") if args.plan else "a"
        args.height = float(np.median(motion.reference(args.track, clip)["height_px"]))
    return args


def main():
    args = parse()
    args.review.mkdir(parents=True, exist_ok=True)
    path = args.review / "state.json"
    state = (
        read(path)
        if path.exists()
        else {"round": 0, "misses": 0, "accepted": 0, "stop": ""}
    )
    if args.resume and state["stop"]:
        state.update(misses=0, stop="")
    for _ in range(args.rounds):
        if state["stop"]:
            break
        run_round(args, state)
    if state["stop"]:
        print("Owner review required:", state["stop"])


if __name__ == "__main__":
    main()
