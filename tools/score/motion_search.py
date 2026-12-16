"""Bounded, seeded search on training curves. No hold-out data is loaded here."""

import copy
import hashlib
import json
import time
from contextlib import contextmanager

import motion
import numpy as np


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def inline(source, spec, asset):
    marker = f"await fetch('model/{asset}').then(r=>r.json())"
    if source.count(marker) != 1:
        raise ValueError("Missing data hook for " + asset)
    return source.replace(
        marker, json.dumps(spec, allow_nan=False).replace("<", r"\u003c")
    )


def replace_once(html, old, new):
    if html.count(old) != 1:
        raise ValueError("Stale trial hook: " + old)
    return html.replace(old, new)


def scratch_preview(html):
    # Keep the full 240 Hz IK and wing stations. Only write the nine sampled
    # primary vertices. The search page does not need normals, fur or a GPU
    # readback. Validate this shortcut against the full page before selection.
    html = replace_once(
        html,
        "for(let i=0;i<P.count;i++){\n      const card=",
        """for(let k=0;k<(window.trial ? window.tipIndices.length : P.count);k++){
      const i=window.trial?window.tipIndices[k]:k;
      const card=""",
    )
    html = replace_once(
        html,
        "    P.needsUpdate=true;\n    g.computeVertexNormals();",
        "    if(window.trial) return;\n    P.needsUpdate=true;\n    g.computeVertexNormals();",
    )
    html = replace_once(
        html,
        "  if(action||preview==='stand'){",
        "  if(window.trial){ wings.L.update(dt); return; }\n  if(action||preview==='stand'){",
    )
    html = replace_once(
        html,
        "  shapeCoat(env.loft,env.jaw);",
        "  if(!window.trial) shapeCoat(env.loft,env.jaw);",
    )
    html = replace_once(
        html,
        "  const state={mode:'',amount:0,update,mesh,pet,rest:",
        """  const resetSprings=()=>{
    const l=lift.slice(),v=velocity.slice();
    return ()=>{lift.set(l);velocity.set(v);last='';};
  };
  const state={mode:'',amount:0,update,mesh,pet,resetSprings,rest:""",
    )
    return replace_once(
        html,
        "$('msg').style.display='none';",
        """
    const springReset=wings.L.resetSprings(), startTime=env.time, startPuff=puffCur;
    {
      const {vanes,rows,columns}=wings.L.mesh.userData;
      window.tipIndices=vanes.flatMap((v,i)=>v.row==='Primary'?
        [((i+1)*rows-1)*columns+Math.floor(columns/2)]:[]);
    }
    window.replay=spec=>{
      if(window.trial) scratchButton.click();
      window.trial=true;
      if(!scratch||scratch.time!==0) throw Error('Missing fresh scratch');
      Object.assign(scratchSpec,spec);
      scratchKeys.splice(0,scratchKeys.length,...spec.keys);
      rakeDigits.splice(0,rakeDigits.length,...spec.foot.digits);
      configureSweeps(spec);
      env.time=startTime;puffCur=startPuff;springReset();blink.next=Infinity;
      return JSON.stringify(window.motionRead(Math.round(240*spec.duration)));
    };
    $('msg').style.display='none';""",
    )


@contextmanager
def sampler(source, plan, asset):
    if asset != "scratch.json":
        yield lambda spec: motion.capture(plan, source=inline(source, spec, asset))
        return
    with motion.player(plan, source=scratch_preview(source)) as (page, meta):

        def replay(spec):
            rows = [meta["rest"], *json.loads(page.evaluate("replay", spec))]
            raw = {k: np.array([row[k] for row in rows]) for k in rows[0]}
            raw["time"] = np.arange(len(rows)) / motion.HZ
            raw["crown"] = np.array(meta["crown"])
            return raw

        yield replay


# Absolute bounds stay fixed across restarts. Angles in degrees, positions
# in GLB units, times in seconds. Structural corrective fits stay frozen.
BOUNDS = {
    "skull.pitch": [37, 46],
    "skull.roll": [43, 54],
    "skull.yaw": [91, 102],
    "skull.pitchSweep": [-13, -3],
    "skull.rollSweep": [-14, -4],
    "skull.pitchLate": [-18, -3],
    "skull.rollLate": [-17, 7],
    "skull.pitchReturn": [-39, -18],
    "skull.rollReturn": [-42, -13],
    "skull.yawLate": [-9, 6],
    "skull.yawReturn": [-10, 5],
    "pelvis.bank": [8, 13],
    "pelvis.bankEnd": [-5, 7],
    "pelvis.reachSink": [0.105, 0.146],
    "jaw.open": [18, 24],
    "jaw.pulse": [0.6, 2.4],
    "windows.around.0": [0.61, 0.665],
    "windows.relax.0": [2.8, 3.27],
    "windows.sweep.3": [4.04, 4.20],
    "stroke.amplitude": [0.86, 1.18],
    "ease": [0.78, 1],
}


def parameter(spec, name, value=None):
    obj = spec
    for part in name.split("."):
        parent = obj
        key = int(part) if isinstance(parent, list) else part
        obj = parent[key]
    if value is not None:
        parent[key] = float(value)
    return obj


def vector(spec, bounds):
    return np.array([parameter(spec, name) for name in bounds])


def trial(spec, bounds, x):
    candidate = copy.deepcopy(spec)
    for k, v in zip(bounds, x):
        parameter(candidate, k, round(float(v), 6))
    return candidate


def local_bounds(base, bounds, radius):
    """Scale each side of the search box about the incumbent, including edge seeds."""
    if not 0 < radius <= 1:
        raise ValueError("Choose a search radius in (0, 1]")
    if radius == 1:
        return bounds
    result = {}
    for name, (lo, hi) in bounds.items():
        x = parameter(base, name)
        if not lo <= x <= hi:
            raise ValueError(f"{name} seed outside bounds")
        result[name] = [x - radius * (x - lo), x + radius * (hi - x)]
    return result


def search(base, bounds, score, seed, limit, deadline):
    """Bounded cross-entropy proposals with antithetic Gaussian samples.
    Ranking uses A only. Output is a *shortlist*, never an incumbent.
    Mesh feasibility is expensive so only improving proposals can reach
    the exact checks. Wall-clock truncation discards incomplete generations.
    """
    rng = np.random.default_rng(seed)
    lo, hi = np.array(list(bounds.values())).T
    initial = vector(base, bounds)
    if np.any(initial < lo) or np.any(initial > hi) or np.any(hi <= lo):
        raise ValueError("Starting parameters outside bounds")
    center = (initial - lo) / (hi - lo)
    sigma = np.full_like(center, 0.22)
    pool = {}
    pop = min(16, limit)
    for gen in range(limit // pop):
        scores = []
        noise = rng.standard_normal(((pop + 1) // 2, len(lo)))
        for delta in np.vstack((noise, -noise))[:pop]:
            if time.monotonic() >= deadline:
                return pool
            x = np.clip(center + delta * sigma, 0, 1)
            spec = trial(base, bounds, lo + (hi - lo) * x)
            scores.append((score(spec), spec, x))
        scores.sort(key=lambda v: -v[0])
        for value, spec, _ in scores:
            if value > 0:
                pool[digest(spec)] = (value, spec)
        elite = [x for value, _, x in scores[: max(2, pop // 4)] if value > 0]
        if elite:
            center = 0.25 * center + 0.75 * np.mean(elite, axis=0)
            sigma = np.maximum(0.035, 0.4 * sigma + 0.6 * np.std(elite, axis=0))
        else:
            sigma *= 0.5
        print(f"generation {gen + 1}: top proposal {scores[0][0]:.3f}", flush=True)
    return pool


def shortlist(base, bounds, pool, score):
    """Back off towards the feasible seed when an elite violates the rig."""
    if not pool:
        return
    ranked = sorted(pool.values(), key=lambda a: -a[0])
    yield ranked[0]
    a, b = vector(base, bounds), vector(ranked[0][1], bounds)
    for fraction in (0.5, 0.25, 0.125, 0.0625):
        candidate = trial(base, bounds, a + (b - a) * fraction)
        yield score(candidate), candidate
    # A structural challenger may improve A even without retuning any angles.
    yield score(base), base
    yield from ranked[1:]


def propose(
    folder, source, plan, asset, initial, raw, evaluate, seed, limit, deadline, bounds
):
    """Return a score-ordered shortlist; all state lives under the round folder."""
    start = time.monotonic()
    path = folder / "search.json"
    history = folder / "trials.jsonl"
    cache = {}
    if history.exists():
        for row in history.read_text().splitlines():
            item = json.loads(row)
            cache[digest(item["parameters"])] = item["score"]
    with sampler(source, plan, asset) as sample:
        preview = sample(initial)
        if any(
            not np.allclose(v, preview[k], atol=1e-7, rtol=0) for k, v in raw.items()
        ):
            raise ValueError("Trial page differs from the full page")

        def score(spec):
            key = digest(spec)
            if key not in cache:
                measured = sample(spec)
                try:
                    result = evaluate(measured)[0]
                    value = result["score"]
                    # Early screen only. The exact gate measures every
                    # standing toe, the entire chain and the mesh separately.
                    if (
                        np.linalg.norm(
                            measured["grip"] - measured["grip"][0], axis=1
                        ).max()
                        > 0.001
                    ):
                        value = 0.0
                except ValueError as error:
                    if not str(error).startswith(
                        ("Missing motion boundary", "Aligned motion")
                    ):
                        raise
                    value = 0.0
                with history.open("a") as f:
                    print(
                        json.dumps(
                            {"parameters": spec, "score": value}, allow_nan=False
                        ),
                        file=f,
                    )
                cache[key] = value
            return cache[key]

        pool = search(initial, bounds, score, seed, limit, deadline)
        choices = []
        for value, spec in shortlist(initial, bounds, pool, score):
            choices.append({"score": value, "parameters": spec})
            if len(choices) >= 8 or time.monotonic() >= deadline:
                break
    data = {
        "seed": seed,
        "trials": len(cache),
        "wall_s": time.monotonic() - start,
        "choices": choices,
    }
    path.write_text(json.dumps(data, allow_nan=False))
    return data
