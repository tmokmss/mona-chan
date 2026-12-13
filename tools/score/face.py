"""Scores how closely the model's face matches the face reference in target/ (face-front, face-left, face-right, face-top, face-bottom: the head drawn from the owner's photos).
Renders the head up close from the same five views (front seen from 10° below, as the front reference shows the lower bill; left, right and top on their axes, bottom from the front 55° below, looking up at the chin past the breast; bill up in the top and bottom views; far camera, narrow field, perch hidden, lit evenly from the viewer like score.py). Only the head counts: the neck and body
below the line from the throat to the nape (NECK, drawn on each reference) are left out, as the reference draws them as it likes. The render is lined up with the reference: the scale, rotation
and shift that make the head silhouettes without the beak overlap best (intersection over union).
The beak (the largest red-pink patch) is left out of the alignment, so a beak that is too long, too thin or set too high loses points instead of moving the head.
  head    = intersection over union of the head silhouettes without the beak
  beak    = intersection over union of the beaks
  eye     = intersection over union of the eyes (the pink eye rings with what they enclose), so too small or misplaced eyes lose points
  pattern, colour = as in score.py, over the overlap
score per view = 25 head + 25 beak + 20 eye + 15 pattern + 15 colour (0-100), without the eye in the top and bottom views, where only slivers of the rings show (scaled back to 0-100); the total is the mean over the views.
Writes out/face.json and out/face-<view>.png (reference | model | silhouettes: white both, red reference only, blue model only, beaks in pink, eyes in yellow (dark: reference only, cyan: model only) | colour difference).
With --sleep, compare the settled sleeping head to sleep-front and sleep-left using the same eye mask and weights. Writes out/sleep.json and out/sleep-*.png.
usage: python3 face.py [--sleep] [--html ../../index.html] [--out out]"""
import asyncio, argparse, json, math
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from PIL import Image, ImageDraw
from playwright.async_api import async_playwright
import score

HERE = Path(__file__).resolve().parent
VIEWS = ("front", "left", "right", "top", "bottom")
# how far below the beak's level each view looks from (degrees)
BELOW = {"front": 10, "left": 0, "right": 0, "top": 0, "bottom": 55}
# the neck and body in each reference (x, y as fractions of the frame), below the line from the throat along the bottom of the cheek to the nape: left out of every comparison
NECK = {"front": [(0, 0.58), (1, 0.58), (1, 1), (0, 1)],
        "left": [(0, 0.46), (0.28, 0.48), (0.35, 0.53), (0.52, 0.53), (0.64, 0.46), (0.73, 0.34), (1, 0.34), (1, 1), (0, 1)],
        "right": [(1, 0.42), (0.66, 0.42), (0.55, 0.47), (0.40, 0.47), (0.28, 0.40), (0.22, 0.28), (0, 0.28), (0, 1), (1, 1)],
        "top": [(0, 0.70), (1, 0.70), (1, 1), (0, 1)],
        "bottom": [(0, 0.62), (1, 0.62), (1, 1), (0, 1)]}
S = score.S

def views(sleep):
    return ("front", "left") if sleep else VIEWS

async def render(html, out, sleep=False):
    if sleep:
        html = html.replace("window.__fn={", "window.__fn={frame,", 1)
    async with async_playwright() as pw:
        b = await pw.chromium.launch(args=score.GL_ARGS)
        pg = await score.open_page(b, html)
        for name in views(sleep):
            await score.set_view(pg, "front" if name == "bottom" else name)
            await pg.evaluate("""(below)=>{const T=window.__THREE, c=window.__cam, box=new T.Box3().setFromObject(window.__fn.headG), t=box.getCenter(new T.Vector3()), r=box.getSize(new T.Vector3()).length()/2;
                const d=c.position.clone().sub(window.__ctl.target).normalize(), a=below*Math.PI/180; d.multiplyScalar(Math.cos(a)).addScaledVector(c.up,-Math.sin(a)).normalize(); c.fov=2*Math.atan(1.2*r/80)*180/Math.PI; c.updateProjectionMatrix();
                c.position.copy(t).addScaledVector(d,80); window.__ctl.target.copy(t); c.lookAt(t); window.__ctl.update();}""", BELOW[name])
            if sleep:
                # Both drawings use the awake framing. Save that camera in
                # head space and register on the same silhouette. The puffed
                # shoulder would otherwise be mistaken for the nape.
                await pg.evaluate("""name=>{
                    const {headG}=window.__fn, T=window.__THREE, c=window.__cam;
                    const inv=headG.getWorldQuaternion(new T.Quaternion()).invert();
                    const offset=c.position.clone().sub(headG.getWorldPosition(new T.Vector3()));
                    window.__poses??={};
                    window.__poses[name]={offset:offset.applyQuaternion(inv), inv,
                        q:inv.clone().multiply(c.quaternion), fov:c.fov};
                }""", name)
            path = f"sleep-align-{name}.png" if sleep else f"face-model-{name}.png"
            (out / path).write_bytes(await score.shoot(pg))
        if sleep:
            # open_page fixes dt to 1/60 and stops the render loop. Settle
            # the tuck once, then photograph both views at the same breath.
            await pg.evaluate("""()=>{
                const {frame}=window.__fn;
                document.getElementById('bSleep').click();
                for(let i=0;i<300;i++) frame();
            }""")
            for name in views(sleep):
                await score.set_view(pg, name)
                await pg.evaluate("""name=>{
                    const {headG}=window.__fn, T=window.__THREE, c=window.__cam;
                    const {offset,inv,q,fov}=window.__poses[name];
                    const rot=headG.getWorldQuaternion(new T.Quaternion());
                    c.position.copy(offset).applyQuaternion(rot).add(headG.getWorldPosition(new T.Vector3()));
                    c.quaternion.copy(rot).multiply(q);
                    c.fov=fov; c.updateProjectionMatrix();
                    const turn=rot.multiply(inv), U=window.__shellU;
                    window.__studio.key.position.applyQuaternion(turn);
                    for(const u of [U.uKey,U.uRim,U.uFill]) u.value.applyQuaternion(turn);
                }""", name)
                (out / f"sleep-model-{name}.png").write_bytes(await score.shoot(pg))
        await b.close()
    if pg.errs: raise SystemExit("page errors: " + "; ".join(pg.errs))

def beak_mask(rgb, m):
    lab_, n = ndi.label((score.classes(score.lab(rgb)) == 4) & m)
    if n == 0: return np.zeros_like(m)
    return ndi.binary_fill_holes(ndi.binary_closing(lab_ == np.argmax(ndi.sum(m, lab_, range(1, n + 1))) + 1, iterations=2))

def eye_mask(rgb, m):
    """The eyes: the red-pink patches other than the beak (the eye rings) with what they enclose."""
    lab_, n = ndi.label((score.classes(score.lab(rgb)) == 4) & m)
    if n < 2: return np.zeros_like(m)
    sizes = ndi.sum(m, lab_, range(1, n + 1)); beak = np.argmax(sizes) + 1
    eyes = ndi.binary_fill_holes(ndi.binary_closing((lab_ > 0) & (lab_ != beak), iterations=2))
    # A highlight or feather can break a thin diagonal rim. Bridge gaps up
    # to about 1% of the frame with a square, then keep only the repairs
    # connected to a newly enclosed interior. This leaves closed eyes and
    # scattered pink flecks at their original outlines.
    radius = max(1, round(0.005 * min(m.shape)))
    bridged = ndi.binary_closing(eyes, structure=np.ones((3, 3), bool), iterations=radius)
    filled = ndi.binary_fill_holes(bridged)
    repair = ndi.binary_propagation(filled & ~bridged, mask=filled & ~eyes)
    return (eyes | repair) & ~ndi.binary_dilation(lab_ == beak, iterations=2)

def warp(img, s, th, C, cval):
    """img scaled by s and turned by th about its centre, on a C x C canvas centred on it."""
    h, w = img.shape[:2]; c, sn = math.cos(th), math.sin(th)
    M = np.array([[c, sn], [-sn, c]]) / s; off = np.array([h / 2, w / 2]) - M @ np.array([C / 2, C / 2])
    f = lambda a: ndi.affine_transform(a.astype(float), M, off, output_shape=(C, C), order=1, cval=cval)
    return f(img) if img.ndim == 2 else np.stack([f(img[..., k]) for k in range(3)], -1)

def best_shift(G, W, Mc):
    """The placement of the frame on the canvas Mc that maximises the intersection over union of G and Mc inside the window W."""
    inter = fftconvolve(Mc, G[::-1, ::-1], mode="valid"); mw = fftconvolve(Mc, W[::-1, ::-1], mode="valid")
    iou = inter / np.maximum(G.sum() + mw - inter, 1); i = np.unravel_index(np.argmax(iou), iou.shape)
    return float(iou[i]), i

def search(G, W, head, f, grid):
    g, w = G[::f, ::f], W[::f, ::f]; best = None
    for s, th in grid:
        iou, sh = best_shift(g, w, (warp(head, s / f, th, 2 * g.shape[0], 0) > 0.5).astype(float))
        if best is None or iou > best[0]: best = (iou, s, th, sh)
    return best

def align(G, W, head):
    """Scale, rotation (at most 7 degrees: both heads are level, so a tilted head loses points) and shift that line the model's head up with the reference:
    a coarse search at a quarter of the resolution, then a fine one."""
    _, s0, t0, _ = search(G, W, head, 4, [(0.3 * 1.04 ** i, math.radians(j)) for i in range(46) for j in range(-6, 7, 2)])
    return search(G, W, head, 1, [(s0 * 1.01 ** i, t0 + math.radians(j)) for i in range(-4, 5) for j in range(-1, 2)])

def model(path):
    m = np.asarray(Image.open(path).convert("RGBA")).astype(float); a = m[..., 3:] / 255
    mrgb = m[..., :3] * a + 255 * (1 - a); mm = m[..., 3] > 128
    return mrgb, mm, beak_mask(mrgb, mm)

def compare(out, sleep=False):
    prefix = "sleep" if sleep else "face"
    report = {"views": {}}; r = round(S * 0.012); sig = S * 0.003
    for name in views(sleep):
        g = np.asarray(Image.open(HERE / "target" / f"{prefix}-{name}.png").convert("RGB").resize((S, S), Image.LANCZOS)).astype(float)
        gm = score.ref_mask(g); gb = beak_mask(g, gm)
        w = Image.new("L", (S, S), 0); ImageDraw.Draw(w).rectangle((S * 0.02, S * 0.02, S * 0.98, S * 0.98), fill=1); ImageDraw.Draw(w).polygon([(x * S, y * S) for x, y in NECK[name]], fill=0)
        W = np.asarray(w, float); Wb = W > 0
        mrgb, mm, mb = model(out / f"{prefix}-model-{name}.png")
        if sleep:
            _, silhouette, bill = model(out / f"sleep-align-{name}.png")
        else:
            silhouette, bill = mm, mb
        _, s, th, (dy, dx) = align((gm & ~gb).astype(float) * W, W, (silhouette & ~bill).astype(float))
        cut = lambda x: x[dy:dy + S, dx:dx + S]
        ar = cut(warp(mrgb, s, th, 2 * S, 255)); am = cut(warp(mm.astype(float), s, th, 2 * S, 0)) > 0.5; ab = cut(warp(mb.astype(float), s, th, 2 * S, 0)) > 0.5
        head = (gm & ~gb & am & ~ab & Wb).sum() / max(1, ((gm & ~gb | am & ~ab) & Wb).sum())
        beak = (gb & ab).sum() / max(1, (gb | ab).sum())
        ge, me = eye_mask(g, gm), eye_mask(ar, am); eye = (ge & me).sum() / max(1, (ge | me).sum())
        gl = score.lab(np.stack([ndi.gaussian_filter(g[..., c], sig) for c in range(3)], -1)); ml = score.lab(np.stack([ndi.gaussian_filter(ar[..., c], sig) for c in range(3)], -1))
        core = ndi.binary_erosion(gm & am & Wb, iterations=r)
        de, dE, agree = score.markings(gl, ml, core, r)
        sc = 25 * head + 25 * beak + 20 * eye + 15 * agree + 15 * max(0.0, 1 - dE / 30)
        if name in ("top", "bottom"): sc = (sc - 20 * eye) / 0.8
        report["views"][name] = {"score": round(float(sc), 1), "head_iou": round(float(head), 3), "beak_iou": round(float(beak), 3), "eye_iou": round(float(eye), 3), "eye_area_ratio": round(float(me.sum() / max(1, ge.sum())), 2), "pattern_agree": round(agree, 3),
                                 "colour_dE": round(dE, 1), "beak_area_ratio": round(float(ab.sum() / max(1, gb.sum())), 2)}
        sil = np.zeros((S, S, 3), np.uint8); sil[gm & am] = 255; sil[gm & ~am] = [220, 40, 40]; sil[am & ~gm] = [40, 90, 230]
        sil[ge & me] = [255, 220, 80]; sil[ge & ~me] = [200, 140, 0]; sil[me & ~ge] = [0, 200, 200]; sil[gb & ab] = [250, 170, 190]; sil[gb & ~ab] = [200, 0, 90]; sil[ab & ~gb] = [120, 60, 220]; sil[~Wb] //= 3
        heat = np.zeros((S, S, 3), np.uint8); hh = np.clip(de / 40, 0, 1); heat[..., 0] = (hh * 255 * core).astype(np.uint8); heat[..., 1] = ((1 - hh) * 160 * core).astype(np.uint8)
        Image.fromarray(np.hstack([g.astype(np.uint8), np.clip(ar, 0, 255).astype(np.uint8), sil, heat])).save(out / f"{prefix}-{name}.png")
    report["total"] = round(float(np.mean([v["score"] for v in report["views"].values()])), 1)
    (out / f"{prefix}.json").write_text(json.dumps(report, indent=1))
    print(f"{prefix} {report['total']}")
    for n, v in report["views"].items(): print(f"  {n:6s} {v['score']:5.1f}  head {v['head_iou']:.3f}  beak {v['beak_iou']:.3f} (area x{v['beak_area_ratio']})  eye {v['eye_iou']:.3f} (area x{v['eye_area_ratio']})  pattern {v['pattern_agree']:.3f}  dE {v['colour_dE']:.1f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--html", default=str(HERE.parents[1] / "index.html")); ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--sleep", action="store_true", help="compare the sleeping front and left views")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    html = score.prep(Path(a.html).read_text(encoding="utf-8")).replace("window.__fn={", "window.__THREE=THREE;window.__fn={headG,bird,", 1)
    asyncio.run(render(html, out, a.sleep)); compare(out, a.sleep)
