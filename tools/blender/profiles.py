"""Measures the bird's outline in the six-view reference (tools/score/target) as blueprint profiles for build_bird.py.
side (left view, and the right view mirrored): top and bottom of the outline at each depth z; top view: half width at each z;
front view: half width at each height y. Beak and legs (pink) are left out. All in page units: z forward, y up, beak tip to tail tip 2.3.
Writes profiles.json and profiles.png (the profiles drawn over the views, to check them)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "score"))
import score

LENGTH = 2.3

def load(name, mirror=False):
    r = np.asarray(Image.open(HERE.parent / "score/target" / f"{name}.png").convert("RGB")).astype(float)
    if mirror: r = r[:, ::-1]
    m = score.ref_mask(r); lab = score.lab(r)
    pl, npk = ndi.label((lab[..., 1] > 14) & m)
    ys = np.nonzero(m)[0]; mid = ys.min() + 0.5 * np.ptp(ys)
    blobs = [(k, ndi.center_of_mass(pl == k)[0], (pl == k).sum()) for k in range(1, npk + 1)]
    upper = [b for b in blobs if b[1] < mid]
    beak = pl == max(upper, key=lambda b: b[2])[0] if upper else np.zeros_like(m)            # the largest pink in the upper half; the eye rings stay
    legs = np.isin(pl, [b[0] for b in blobs if b[1] >= mid])
    body = ndi.binary_opening(m & ~ndi.binary_dilation(legs | beak, iterations=2), iterations=3)   # thin toes and claws go too
    lab_, n = ndi.label(body); body = lab_ == (np.argmax(ndi.sum(body, lab_, range(1, n + 1))) + 1)
    load.legs = legs
    return r, m, body, beak

def main():
    out = {}
    # side: left view as is (beak to the image left = +z), right view mirrored; average the two
    sides = [load("left"), load("right", mirror=True)]
    cols = []
    for r, m, body, beak in sides:
        ys, xs = np.nonzero(m); tip = xs.min(); tail = xs.max()      # beak tip and tail tip columns
        face = np.nonzero(beak.any(0))[0].max() - 6                 # the face: a little ahead of where the beak meets the feathers
        body = body | ndi.binary_dilation(beak, iterations=3)        # the beak fills the gap it left in the face columns
        k = LENGTH / (tail - tip)
        prof = {}
        for x in range(face, tail + 1):
            c = np.nonzero(body[:, x])[0]
            if len(c): prof[x] = (c.min(), c.max())
        # belly line: the legs leave a gap below the body; keep the topmost run of each column
        for x in prof:
            c = np.nonzero(body[:, x])[0]; runs = np.split(c, np.nonzero(np.diff(c) > 1)[0] + 1); prof[x] = (runs[0].min(), runs[0].max())
        ground = ys.max()
        cols.append(dict(tip=tip, k=k, prof=prof, ground=ground, m=m, face=face))
    # z of a column: beak tip at z = +1.15 + offset; we put the beak tip at z = 1.15 and the tail tip at -1.15 and y = 0 at the ground line
    zs = np.linspace(1.15, -1.15, 231)
    top, bot = [], []
    for z in zs:
        t, b = [], []
        for c in cols:
            x = int(round(c["tip"] + (1.15 - z) / c["k"]))
            if x in c["prof"]:
                y0, y1 = c["prof"][x]; t.append((c["ground"] - y0) * c["k"]); b.append((c["ground"] - y1) * c["k"])
        top.append(float(np.mean(t)) if t else None); bot.append(float(np.mean(b)) if b else None)
    out["side"] = {"z": zs.round(4).tolist(), "top": top, "bottom": bot, "face": float(np.mean([1.15 - (c['face'] - c['tip']) * c['k'] for c in cols]))}
    # top view: beak tip up in the image (bird's front = image top); half width per z, matched on the beak-tip-to-tail-tip length
    for name, flip in (("top", False), ("bottom", False)):
        r, m, body, pink = load(name)
        ys, xs = np.nonzero(m); tip, tail = ys.min(), ys.max(); k = LENGTH / (tail - tip)
        w = []
        for z in zs:
            y = int(round(tip + (1.15 - z) / k)); c = np.nonzero(body[y])[0] if 0 <= y < body.shape[0] else []
            if len(c):
                cx = (body.shape[1] - 1) / 2 if False else np.nonzero(m.any(0))[0].mean()
                w.append(float((c.max() - c.min()) / 2 * k))
            else: w.append(None)
        out[name] = {"z": zs.round(4).tolist(), "half": w}
    # front view: half width per height y, matched on the crown height of the side view
    side_top = max(t for t in top if t is not None)
    for name in ("front", "back"):
        r, m, body, pink = load(name)
        ys, xs = np.nonzero(body); crown = ys.min(); ground = np.nonzero(m)[0].max()
        k = side_top / (ground - crown)
        yy = np.linspace(0, side_top, 120); w = []
        for y in yy:
            row = int(round(ground - y / k)); c = np.nonzero(body[row])[0] if 0 <= row < body.shape[0] else []
            w.append(float((c.max() - c.min()) / 2 * k) if len(c) else None)
        out[name] = {"y": yy.round(4).tolist(), "half": w}
    (HERE / "profiles.json").write_text(json.dumps(out))
    # check image: side profile and widths drawn in page units
    S = 200; im = Image.new("RGB", (int(2.6 * S) * 2, int(1.8 * S)), "white"); d = ImageDraw.Draw(im)
    P = lambda z, y, ox=0: (ox + (1.3 - z) * S, (1.6 - y) * S)
    pts_t = [P(z, t) for z, t in zip(zs, top) if t is not None]; pts_b = [P(z, b) for z, b in zip(zs, bot) if b is not None]
    d.line(pts_t, fill="black", width=2); d.line(pts_b, fill="black", width=2)
    for name, colr in (("top", "blue"), ("bottom", "green")):
        pts = [P(z, 0.9 + h, 2.6 * S) for z, h in zip(zs, out[name]["half"]) if h is not None]; d.line(pts, fill=colr, width=2)
        pts = [P(z, 0.9 - h, 2.6 * S) for z, h in zip(zs, out[name]["half"]) if h is not None]; d.line(pts, fill=colr, width=2)
    for name, colr in (("front", "red"), ("back", "orange")):
        pts = [((2.6 + 1.3) * S + h * S, (1.6 - y) * S) for y, h in zip(out[name]["y"], out[name]["half"]) if h is not None]; d.line(pts, fill=colr, width=2)
    im.save(HERE / "profiles.png")
    print("ok")

if __name__ == "__main__":
    main()
