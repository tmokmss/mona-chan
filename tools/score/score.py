"""Scores how closely the model matches the six-view reference in target/ (front, left, back, right, top, bottom).
Renders the model from the same six axis views (far camera, narrow field: nearly orthographic, perch hidden, read from the canvas with its alpha),
scales all renders by one factor so their silhouettes match the reference in size, centres each view, and compares:
  shape   = intersection over union of the silhouettes
  pattern = share of overlapping pixels in the same colour class (black / dark grey / grey / white / red-pink)
  colour  = 1 - mean CIELAB difference / 30 over the overlap, both images blurred to ignore feather-scale texture
score per view = 40 shape + 30 pattern + 30 colour (0-100); the total is the mean over the views.
Writes out/score.json and out/<view>.png (reference | model | silhouettes: white both, red reference only, blue model only | colour difference).
usage: python3 score.py [--html ../../index.html] [--out out]"""
import asyncio, argparse, json, math, base64
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from playwright.async_api import async_playwright

HERE = Path(__file__).resolve().parent
VIEWS = {  # camera direction from the bird (x = bird's left, y = up, z = forward) and screen up
    "front": ((0, 0, 1), (0, 1, 0)), "left": ((1, 0, 0), (0, 1, 0)), "back": ((0, 0, -1), (0, 1, 0)),
    "right": ((-1, 0, 0), (0, 1, 0)), "top": ((0, 1, 0), (0, 0, 1)), "bottom": ((0, -1, 0), (0, 0, 1))}
TARGET, DIST, FOV, SIZE = (0, 0.2, 0.1), 80, 3.6, 800

async def render(html_path, out):
    hook = "window.__cam=camera;window.__ctl=controls;window.__scene=scene;window.__r=renderer;\n$('msg').style.display='none';"
    html = Path(html_path).read_text(encoding="utf-8").replace("$('msg').style.display='none';", hook, 1).replace("const blink={t:-1,next:2,", "const blink={t:-1,next:1e9,")
    async with async_playwright() as pw:
        b = await pw.chromium.launch(args=["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
        pg = await b.new_page(viewport={"width": SIZE, "height": SIZE}); errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.route("http://mona.local/index.html", lambda r: r.fulfill(body=html, content_type="text/html"))
        await pg.goto("http://mona.local/index.html"); await pg.wait_for_timeout(1500); await pg.uncheck("#idle")
        await pg.evaluate("()=>window.__scene.children.forEach(o=>{ if(o.geometry&&o.geometry.type==='CylinderGeometry') o.visible=false; })")
        for name, (d, up) in VIEWS.items():
            pos = [TARGET[i] + DIST * d[i] for i in range(3)]
            await pg.evaluate("""([p,t,u,f])=>{const c=window.__cam;c.fov=f;c.near=1;c.far=500;c.updateProjectionMatrix();window.__ctl.maxDistance=500;
                c.up.set(...u);c.position.set(...p);window.__ctl.target.set(...t);c.lookAt(...t);window.__ctl.update();}""", [pos, list(TARGET), list(up), FOV])
            await pg.wait_for_timeout(1200)
            url = await pg.evaluate("()=>{window.__r.render(window.__scene,window.__cam); return window.__r.domElement.toDataURL('image/png');}")   # read the canvas itself to keep its alpha
            (out / f"model-{name}.png").write_bytes(base64.b64decode(url.split(",")[1]))
        await b.close()
    if errs: raise SystemExit("page errors: " + "; ".join(errs))

def lab(rgb):
    c = rgb / 255.0; c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T / [0.9505, 1.0, 1.089]
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)

def classes(L):
    l, a, b = L[..., 0], L[..., 1], L[..., 2]; chroma = np.hypot(a, b)
    k = np.select([a > 18, l < 32, l < 52, l < 72], [4, 0, 1, 2], 3)   # 4 red-pink, 0 black, 1 dark grey, 2 grey, 3 white / cream
    return np.where((k == 3) & (chroma > 25), 2, k)

def ref_mask(rgb):
    m = (rgb.min(-1) < 236) | (rgb.max(-1) - rgb.min(-1) > 18)        # not the white background
    lab_, n = ndi.label(ndi.binary_closing(m, iterations=2))
    if n == 0: return m
    big = np.argmax(ndi.sum(m, lab_, range(1, n + 1))) + 1
    return ndi.binary_fill_holes(lab_ == big)

def bbox(m):
    ys, xs = np.where(m); return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1

def place(rgb, m, scale, size):
    """Scale the bird by `scale` and centre its silhouette's centroid on a size x size canvas."""
    x0, y0, x1, y1 = bbox(m); w, h = x1 - x0, y1 - y0
    W, H = max(1, round(w * scale)), max(1, round(h * scale))
    crgb = np.asarray(Image.fromarray(rgb[y0:y1, x0:x1].astype(np.uint8)).resize((W, H), Image.LANCZOS)).astype(float)
    cm = np.asarray(Image.fromarray((m[y0:y1, x0:x1] * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)) > 127
    cy, cx = ndi.center_of_mass(cm); ox, oy = round(size / 2 - cx), round(size / 2 - cy)
    out_rgb = np.full((size, size, 3), 255.0); out_m = np.zeros((size, size), bool)
    sx0, sy0 = max(0, -ox), max(0, -oy); dx0, dy0 = max(0, ox), max(0, oy)
    ww, hh = min(W - sx0, size - dx0), min(H - sy0, size - dy0)
    out_rgb[dy0:dy0 + hh, dx0:dx0 + ww] = crgb[sy0:sy0 + hh, sx0:sx0 + ww]; out_m[dy0:dy0 + hh, dx0:dx0 + ww] = cm[sy0:sy0 + hh, sx0:sx0 + ww]
    return out_rgb, out_m

def compare(out):
    ref, mod = {}, {}
    for name in VIEWS:
        r = np.asarray(Image.open(HERE / "target" / f"{name}.png").convert("RGB")).astype(float); ref[name] = (r, ref_mask(r))
        m = np.asarray(Image.open(out / f"model-{name}.png").convert("RGBA")).astype(float)
        a = m[..., 3:] / 255; mod[name] = (m[..., :3] * a + 255 * (1 - a), m[..., 3] > 128)
    # one scale for every view: the reference sheet and the renders are each drawn at a single scale
    ratios = [math.sqrt(ref[n][1].sum() / mod[n][1].sum()) for n in VIEWS]
    S = 480; rs = {n: 0.8 * S / max(np.ptp(np.where(ref[n][1])[0]), np.ptp(np.where(ref[n][1])[1])) for n in VIEWS}
    k = float(np.median([rs[n] for n in VIEWS]))
    report = {"scale_model_to_reference": float(np.median(ratios)), "views": {}}
    for name in VIEWS:
        rr, rm = place(*ref[name], k, S); mr, mm = place(*mod[name], k * float(np.median(ratios)), S)
        inter, union = rm & mm, rm | mm; iou = inter.sum() / union.sum()
        sig = S * 0.012
        rl = lab(np.stack([ndi.gaussian_filter(rr[..., c], sig) for c in range(3)], -1)); ml = lab(np.stack([ndi.gaussian_filter(mr[..., c], sig) for c in range(3)], -1))
        core = ndi.binary_erosion(inter, iterations=int(sig * 2))
        de = np.linalg.norm(rl - ml, axis=-1); dE = float(de[core].mean()) if core.any() else 100.0
        agree = float((classes(rl) == classes(ml))[core].mean()) if core.any() else 0.0
        score = 40 * iou + 30 * agree + 30 * max(0.0, 1 - dE / 30)
        report["views"][name] = {"score": round(score, 1), "shape_iou": round(float(iou), 3), "pattern_agree": round(agree, 3), "colour_dE": round(dE, 1)}
        sil = np.full((S, S, 3), 0, np.uint8); sil[inter] = 255; sil[rm & ~mm] = [220, 40, 40]; sil[mm & ~rm] = [40, 90, 230]
        heat = np.zeros((S, S, 3), np.uint8); h = np.clip(de / 40, 0, 1); heat[..., 0] = (h * 255 * core).astype(np.uint8); heat[..., 1] = ((1 - h) * 160 * core).astype(np.uint8)
        Image.fromarray(np.hstack([rr.astype(np.uint8), mr.astype(np.uint8), sil, heat])).save(out / f"{name}.png")
    report["total"] = round(float(np.mean([v["score"] for v in report["views"].values()])), 1)
    (out / "score.json").write_text(json.dumps(report, indent=1))
    print(f"total {report['total']}")
    for n, v in report["views"].items(): print(f"  {n:7s} {v['score']:5.1f}  shape {v['shape_iou']:.3f}  pattern {v['pattern_agree']:.3f}  dE {v['colour_dE']:.1f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--html", default=str(HERE.parents[1] / "index.html")); ap.add_argument("--out", default=str(HERE / "out")); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    asyncio.run(render(a.html, out)); compare(out)
