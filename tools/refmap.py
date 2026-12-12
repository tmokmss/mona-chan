"""Lays the reference's beak and leg outlines over the model in score.py's six views, in the page's units.
score.py scales and centres each view on its own, so the same mapping (reference pixel -> score canvas -> model render pixel -> view plane) is used here,
on renders made at twice the resolution.
Writes <out>/overlay-<view>.png (model render with the reference's pink parts outlined: beak red, legs blue), <out>/overlay-head.png and overlay-feet.png
(enlarged crops of those) and <out>/refparts.json (per view the outline points of beak and legs on the view plane: [right, up] in page units).
usage: python3 tools/refmap.py [--html index.html] [--out shots/ref]"""
import argparse, asyncio, json, math, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from playwright.async_api import async_playwright

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "score")); sys.path.insert(0, str(HERE / "blender"))
import score, profiles


async def render(html_path, out):
    html = score.prep(Path(html_path).read_text(encoding="utf-8"))
    async with async_playwright() as pw:
        b = await pw.chromium.launch(args=score.GL_ARGS)
        pg = await (await b.new_context(viewport={"width": 1100, "height": 1100}, device_scale_factor=2)).new_page(); errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.route("http://mona.local/index.html", lambda r: r.fulfill(body=html, content_type="text/html"))
        await pg.route("http://mona.local/model/*", lambda r: r.fulfill(path=str(HERE.parent / "model" / r.request.url.rsplit("/", 1)[1])))
        await pg.goto("http://mona.local/index.html"); await pg.wait_for_function("()=>getComputedStyle(document.getElementById('msg')).display==='none'", timeout=90000); await pg.wait_for_timeout(800); await pg.uncheck("#idle")
        await pg.evaluate("()=>window.__scene.children.forEach(o=>{ if(o.geometry&&o.geometry.type==='CylinderGeometry') o.visible=false; })")
        for name in score.VIEWS:
            await score.set_view(pg, name); await pg.wait_for_timeout(1500)
            (out / f"hi-{name}.png").write_bytes(await score.shoot(pg))
        await b.close()
    if errs: raise SystemExit("page errors: " + "; ".join(errs))

def frame(name):
    d, up = (np.array(a, float) for a in score.VIEWS[name]); return d, up, np.cross(up, d)

def outline(mask):
    e = mask & ~ndi.binary_erosion(mask); ys, xs = np.nonzero(e); return xs, ys

def overlay(out):
    res = {}; crops = {"head": [], "feet": []}
    for name in score.VIEWS:
        r, m, body, beak = profiles.load(name); legs = profiles.load.legs
        im = np.asarray(Image.open(out / f"hi-{name}.png").convert("RGBA")).astype(float); mm = im[..., 3] > 128
        kr, km = score.scales(m, mm); xr, xm = score.place_xf(m, kr, 480), score.place_xf(mm, km, 480)
        ref_to_px = lambda x, y: score.from_canvas(xm, *score.to_canvas(xr, x, y))
        d, up, right = frame(name); T = np.array(score.TARGET, float)
        H, W = im.shape[:2]; PX = H / (2 * score.DIST * math.tan(math.radians(score.FOV / 2)))   # render pixels per page unit at the target plane (the field of view is vertical)
        a = im[..., 3:] / 255; ov = (im[..., :3] * a + 255 * (1 - a)).astype(np.uint8); res[name] = {"right": right.tolist(), "up": up.tolist()}
        box = {}
        for part, mask, colr in (("beak", beak, (255, 0, 0)), ("legs", legs, (0, 60, 255))):
            if not mask.any(): continue
            xs, ys = outline(mask); px, py = ref_to_px(xs.astype(float), ys.astype(float))
            res[name][part] = np.round(np.stack([(px - (W - 1) / 2) / PX + T @ right, ((H - 1) / 2 - py) / PX + T @ up], 1), 4).tolist()
            sub = ndi.zoom(mask.astype(float), 8, order=1) > 0.5; sx, sy = outline(sub); qx, qy = ref_to_px((sx + 0.5) / 8 - 0.5, (sy + 0.5) / 8 - 0.5)
            qx, qy = np.round(qx).astype(int), np.round(qy).astype(int); ok = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H); ov[qy[ok], qx[ok]] = colr
            box[part] = (px.min(), py.min(), px.max(), py.max())
        ys, xs = np.nonzero(mm); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        Image.fromarray(ov[max(0, y0 - 40):y1 + 80, max(0, x0 - 40):x1 + 40]).save(out / f"overlay-{name}.png")
        for part, key, pad in (("beak", "head", 0.38), ("legs", "feet", 0.25)):
            if part not in box: continue
            bx0, by0, bx1, by1 = box[part]; cx, cy, h = (bx0 + bx1) / 2, (by0 + by1) / 2, pad * PX
            c = Image.fromarray(ov).crop((int(cx - h * 1.2), int(cy - h), int(cx + h * 1.2), int(cy + h))).resize((600, 500), Image.LANCZOS); crops[key].append(c)
    for key, cs in crops.items():
        m = Image.new("RGB", (1800, 500 * ((len(cs) + 2) // 3)), "white"); [m.paste(c, ((i % 3) * 600, (i // 3) * 500)) for i, c in enumerate(cs)]; m.save(out / f"overlay-{key}.png")
    (out / "refparts.json").write_text(json.dumps(res))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--html", default=str(HERE.parent / "index.html")); ap.add_argument("--out", default=str(HERE.parent / "shots/ref")); ap.add_argument("--no-render", action="store_true"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if not a.no_render: asyncio.run(render(a.html, out))
    overlay(out); print("ok")
