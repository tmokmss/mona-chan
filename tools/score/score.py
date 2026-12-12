"""Scores how closely the model matches the six-view reference in target/ (front, left, back, right, top, bottom).
Renders the model from the same six axis views (far camera, narrow field: nearly orthographic, perch hidden, read from the canvas with its alpha),
scales each render so its silhouette has the reference's area, centres each view, and compares:
  shape   = intersection over union of the silhouettes
  pattern = share of overlapping pixels whose colour class (black / dark grey / grey / white / red-pink) the other image has within a small radius, both ways
  colour  = 1 - mean CIELAB difference / 30 over the overlap, each pixel against the closest colour of the other image within that radius, both ways,
            plus the difference in local lightness contrast (how much the colour varies within that radius)
The radius forgives small misplacements of a pattern without blurring: a blurred or smeared render has in-between colours the reference has nowhere nearby, so it loses points.
score per view = 40 shape + 30 pattern + 30 colour (0-100); the total is the mean over the views.
Writes out/score.json and out/<view>.png (reference | model | silhouettes: white both, red reference only, blue model only | colour difference).
usage: python3 score.py [--html ../../index.html] [--out out]"""
import asyncio, argparse, json, math, base64, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from playwright.async_api import async_playwright

HERE = Path(__file__).resolve().parent
# WebGL on the Mac's GPU (Metal); elsewhere SwiftShader renders it on the CPU
GL_ARGS = ["--use-angle=metal", "--ignore-gpu-blocklist"] if sys.platform == "darwin" else ["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"]
VIEWS = {  # camera direction from the bird (x = bird's left, y = up, z = forward) and screen up
    "front": ((0, 0, 1), (0, 1, 0)), "left": ((1, 0, 0), (0, 1, 0)), "back": ((0, 0, -1), (0, 1, 0)),
    "right": ((-1, 0, 0), (0, 1, 0)), "top": ((0, 1, 0), (0, 0, 1)), "bottom": ((0, -1, 0), (0, 0, 1))}
# Frame the full bird tightly enough for even the short front silhouette
# to fill 80% of S. Changing the lens leaves the perspective unchanged.
TARGET, DIST, FOV = (0, 0.2, 0.1), 80, 2.2
S = 960  # comparison canvas, shared with the face judge
SIZE = round(S * 5 / 3)

HOOK = "window.__cam=camera;window.__ctl=controls;window.__scene=scene;window.__r=renderer;window.__shellU=shellU;window.__fn={sdf,sdfN,body,V3};\n$('msg').style.display='none';"

def prep(html):
    """index.html with hooks for the camera, the renderer and the body surface, and no blinking."""
    return html.replace("$('msg').style.display='none';", HOOK, 1).replace("const blink={t:-1,next:2,", "const blink={t:-1,next:1e9,")

def still_pose(html):
    """Settle one neutral pose before either pixel judge measures or frames it."""
    # Keep the page's actual physics. Run two seconds (three breaths) at
    # fixed dt, starting with the head level. Only shoot() should render.
    loop = "renderer.render(scene,camera);\n  requestAnimationFrame(frame);"
    start = "$('msg').style.display='none';\nframe();"
    if html.count(loop) != 1 or html.count(start) != 1:
        raise ValueError("Cannot freeze the animation. Check the index.html frame hooks.")
    return html.replace(loop, "").replace(start, """
        ro.disconnect();
        idleEl.checked=false;
        blink.next=Infinity;
        clock.getDelta=()=>1/60;
        for(let i=0;i<120;i++) frame();
        $('msg').style.display='none';
    """)

async def open_page(browser, html):
    html = still_pose(html)
    pg = await browser.new_page(viewport={"width": SIZE, "height": SIZE}); pg.errs = []
    pg.on("pageerror", lambda e: pg.errs.append(str(e)))
    await pg.route("http://mona.local/index.html", lambda r: r.fulfill(body=html, content_type="text/html"))
    await pg.route("http://mona.local/model/*", lambda r: r.fulfill(path=str(HERE.parents[1] / "model" / r.request.url.rsplit("/", 1)[1])))
    await pg.goto("http://mona.local/index.html")
    await pg.wait_for_function("()=>getComputedStyle(document.getElementById('msg')).display==='none'", timeout=60000)
    # The responsive stage caps its height at 700 CSS pixels. Give the
    # judges a square drawing buffer independent of the page layout.
    await pg.evaluate("""size=>{
        const r=window.__r, c=window.__cam;
        r.setPixelRatio(1); r.setSize(size,size,false);
        c.aspect=1; c.updateProjectionMatrix();
    }""", SIZE)
    await pg.evaluate("()=>window.__scene.children.forEach(o=>{ if(o.geometry&&o.geometry.type==='CylinderGeometry') o.visible=false; })")
    return pg

async def set_view(pg, name):
    """Camera on the view's axis, lit evenly from the viewer like the reference (no top light shading the belly)."""
    d, up = VIEWS[name]; pos = [TARGET[i] + DIST * d[i] for i in range(3)]
    await pg.evaluate("""([p,t,u,f])=>{const c=window.__cam;c.fov=f;c.near=1;c.far=500;c.updateProjectionMatrix();window.__ctl.maxDistance=500;
        c.up.set(...u);c.position.set(...p);window.__ctl.target.set(...t);c.lookAt(...t);window.__ctl.update();
        const d=c.position.clone().normalize(), S=window.__scene;
        S.traverse(o=>{ if(o.isLight) o.intensity=0; });
        if(!window.__studio){ const L=window.__studio={hemi:new (S.children.find(o=>o.isHemisphereLight).constructor)(0xffffff,0xffffff,1), key:new (S.children.find(o=>o.isDirectionalLight).constructor)(0xffffff,1)}; S.add(L.hemi,L.key); }
        window.__studio.hemi.intensity=1.6; window.__studio.key.intensity=1.6; window.__studio.key.position.copy(d);
        const U=window.__shellU; U.uKey.value.copy(d); U.uRim.value.copy(d).negate(); U.uFill.value.copy(d).negate();}""", [pos, list(TARGET), list(up), FOV])

async def shoot(pg):
    """The canvas as PNG bytes, read from the canvas itself to keep its alpha."""
    url = await pg.evaluate("()=>{window.__r.render(window.__scene,window.__cam); return window.__r.domElement.toDataURL('image/png');}")
    return base64.b64decode(url.split(",")[1])

async def render(html_path, out):
    async with async_playwright() as pw:
        b = await pw.chromium.launch(args=GL_ARGS)
        pg = await open_page(b, prep(Path(html_path).read_text(encoding="utf-8")))
        for name in VIEWS:
            await set_view(pg, name)
            (out / f"model-{name}.png").write_bytes(await shoot(pg))
        await b.close()
    if pg.errs: raise SystemExit("page errors: " + "; ".join(pg.errs))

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

def place_xf(m, scale, size):
    """Where place() puts the silhouette m: crop box (x0, y0, w, h), scaled size (W, H) and offset (ox, oy) on the canvas."""
    x0, y0, x1, y1 = bbox(m); w, h = x1 - x0, y1 - y0
    W, H = max(1, round(w * scale)), max(1, round(h * scale))
    cm = np.asarray(Image.fromarray((m[y0:y1, x0:x1] * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)) > 127
    cy, cx = ndi.center_of_mass(cm)
    return x0, y0, w, h, W, H, round(size / 2 - cx), round(size / 2 - cy), cm

def to_canvas(xf, x, y):
    x0, y0, w, h, W, H, ox, oy = xf[:8]
    return (x - x0 + 0.5) * W / w - 0.5 + ox, (y - y0 + 0.5) * H / h - 0.5 + oy

def from_canvas(xf, cx, cy):
    x0, y0, w, h, W, H, ox, oy = xf[:8]
    return (cx - ox + 0.5) * w / W - 0.5 + x0, (cy - oy + 0.5) * h / H - 0.5 + y0

def place(rgb, m, scale, size):
    """Scale the bird by `scale` and centre its silhouette's centroid on a size x size canvas."""
    x0, y0, w, h, W, H, ox, oy, cm = place_xf(m, scale, size)
    crgb = np.asarray(Image.fromarray(rgb[y0:y0 + h, x0:x0 + w].astype(np.uint8)).resize((W, H), Image.LANCZOS)).astype(float)
    out_rgb = np.full((size, size, 3), 255.0); out_m = np.zeros((size, size), bool)
    sx0, sy0 = max(0, -ox), max(0, -oy); dx0, dy0 = max(0, ox), max(0, oy)
    ww, hh = min(W - sx0, size - dx0), min(H - sy0, size - dy0)
    out_rgb[dy0:dy0 + hh, dx0:dx0 + ww] = crgb[sy0:sy0 + hh, sx0:sx0 + ww]; out_m[dy0:dy0 + hh, dx0:dx0 + ww] = cm[sy0:sy0 + hh, sx0:sx0 + ww]
    return out_rgb, out_m

def scales(rm, mm, S=480):
    """Scale factors that place() uses for the reference and the model silhouettes of one view."""
    k = 0.8 * S / max(np.ptp(np.where(rm)[0]), np.ptp(np.where(rm)[1]))
    return k, k * math.sqrt(rm.sum() / mm.sum())

def markings(ref, model, core, r):
    """Bidirectional nearest colour and class matches within a disk, plus local contrast.

    At double resolution there are 16x as many pixel pairs. Visit each pair
    once for both directions and both metrics, just around the scored area.
    Eroding the overlap by r already excluded the outer r pixels.
    """
    de = np.zeros(core.shape)
    if not core.any():
        return de, 100.0, 0.0
    x0, y0, x1, y1 = bbox(core)
    crop = np.s_[y0-r:y1+r, x0-r:x1+r]
    a, b = ref[crop], model[crop]
    ac, bc = classes(a), classes(b)
    h, w = ac.shape
    ab, ba = np.full((2, h, w), np.inf)
    am, bm = np.zeros((2, h, w), bool)
    # Contiguous channel planes make the inner loop much cheaper.
    a, b = (np.ascontiguousarray(t.transpose(2, 0, 1)) for t in (a, b))
    for dy in range(-r, r+1):
        for dx in range(-r, r+1):
            if dx*dx + dy*dy > r*r:
                continue
            i = np.s_[max(0,-dy):min(h,h-dy), max(0,-dx):min(w,w-dx)]
            j = np.s_[max(0,dy):min(h,h+dy), max(0,dx):min(w,w+dx)]
            dist2 = sum((p[i]-q[j])**2 for p, q in zip(a, b))
            np.minimum(ab[i], dist2, out=ab[i])
            np.minimum(ba[j], dist2, out=ba[j])
            match = ac[i] == bc[j]
            am[i] |= match
            bm[j] |= match

    def contrast(lightness):
        size = 2*r+1
        return np.sqrt(np.maximum(0, ndi.uniform_filter(lightness**2, size) -
                                  ndi.uniform_filter(lightness, size)**2))

    de[crop] = (np.sqrt(ab) + np.sqrt(ba))/2 + np.abs(contrast(a[0]) - contrast(b[0]))
    mask = core[crop]
    agree = (am[mask].mean() + bm[mask].mean()) / 2
    return de, float(de[core].mean()), float(agree)

def compare(out):
    ref, mod = {}, {}
    for name in VIEWS:
        r = np.asarray(Image.open(HERE / "target" / f"{name}.png").convert("RGB")).astype(float); ref[name] = (r, ref_mask(r))
        m = np.asarray(Image.open(out / f"model-{name}.png").convert("RGBA")).astype(float)
        a = m[..., 3:] / 255; mod[name] = (m[..., :3] * a + 255 * (1 - a), m[..., 3] > 128)
    # each view is scaled on its own: the generated sheet draws the bird at a different size in each cell (the front view is 12% taller than the side views)
    report = {"views": {}}
    for name in VIEWS:
        kr, km = scales(ref[name][1], mod[name][1], S)
        rr, rm = place(*ref[name], kr, S); mr, mm = place(*mod[name], km, S)
        inter, union = rm & mm, rm | mm; iou = inter.sum() / union.sum()
        sig, r = S * 0.003, round(S * 0.012)
        rl = lab(np.stack([ndi.gaussian_filter(rr[..., c], sig) for c in range(3)], -1)); ml = lab(np.stack([ndi.gaussian_filter(mr[..., c], sig) for c in range(3)], -1))
        core = ndi.binary_erosion(inter, iterations=r)
        de, dE, agree = markings(rl, ml, core, r)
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
