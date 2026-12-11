"""Fits the body shape correction (shapeMap in index.html) to the silhouettes of the six-view reference in target/ and bakes it into index.html.
shapeMap moves the body surface out or in along directions from the body origin (4-degree map); the head keeps its own shape.
Each round renders the six views, lays the model and reference silhouettes over each other as score.py does, and for every map direction whose
surface point lies on the model's outline in a view, reads how far the reference outline is (the difference of the two outlines' distance fields
at that point). Those distances, averaged over the views and smoothed over the map, move the surface. Pink legs and the tail are left out of
both silhouettes, so only the body outline counts.
Run colorfit.py afterwards, and tools/headmap/run.sh: the surface under the maps moved.
usage: python3 shapefit.py [--iters 6]"""
import asyncio, argparse, base64, io
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from playwright.async_api import async_playwright
import score

HERE = Path(__file__).resolve().parent
INDEX = HERE.parents[1] / "index.html"
W, H, UNIT = 90, 45, 0.005
MARK_A, MARK_B = "/* body shape correction", "/* one continuous surface"
PX_PER_UNIT = score.SIZE / (2 * score.DIST * np.tan(np.radians(score.FOV / 2)))   # model render pixels per world unit at the target

def block(d):
    q = (np.clip(np.round(d / UNIT), -127, 127).astype(np.int16) & 255).astype(np.uint8)
    b64 = base64.b64encode(q.tobytes()).decode()
    return f"""/* body shape correction fitted to the six-view reference silhouettes (tools/score/shapefit.py): how far the body surface moves out along each
   direction from the body origin, on a 4-degree map (rows from el 90 down, columns from az -180), a signed byte of {UNIT} each. The head keeps its own shape. */
const shapeMap=(()=>{{
  const W={W}, H={H}, s=atob('{b64}'), D=new Float32Array(W*H);
  for(let i=0;i<W*H;i++) D[i]=(((s.charCodeAt(i)^128)-128))*{UNIT};
  const at=(x,y)=>D[Math.min(H-1,Math.max(0,y))*W+((x%W)+W)%W];
  return p=>{{ const r=Math.hypot(p.x,p.y,p.z)||1, x=(Math.atan2(p.x,p.z)*180/Math.PI+180)/4-0.5, y=(90-Math.asin(Math.max(-1,Math.min(1,p.y/r)))*180/Math.PI)/4-0.5;
    const x0=Math.floor(x), y0=Math.floor(y), fx=x-x0, fy=y-y0;
    return (at(x0,y0)*(1-fx)+at(x0+1,y0)*fx)*(1-fy)+(at(x0,y0+1)*(1-fx)+at(x0+1,y0+1)*fx)*fy; }};
}})();
"""

def with_map(html, d):
    a, b = html.index(MARK_A), html.index(MARK_B)
    return html[:a] + block(d) + html[b:]

SURF_JS = """([W,H])=>{
  const {surf,sdfN,headW,bodyParam,V3}=window.__fn, O=new V3(), out=[];
  for(let y=0;y<H;y++) for(let x=0;x<W;x++){
    const az=((x+0.5)*4-180)*Math.PI/180, el=(90-(y+0.5)*4)*Math.PI/180, d=new V3(Math.cos(el)*Math.sin(az),Math.sin(el),Math.cos(el)*Math.cos(az));
    const p=surf(O,d), n=sdfN(p); out.push(p.x,p.y,p.z,n.x,n.y,n.z,headW(p),bodyParam(p).normalize().y);
  }
  return out; }"""

def body_mask(rgba):
    """Silhouette without the pink legs and beak and without the dark tail beyond the body."""
    a = rgba[..., 3] > 128 if rgba.shape[-1] == 4 else score.ref_mask(rgba)
    rgb = rgba[..., :3]
    lab = score.lab(rgb); pink = lab[..., 1] > 12
    m = a & ~pink
    m = ndi.binary_opening(m, iterations=2)
    lab_, n = ndi.label(m)
    if n > 1: m = lab_ == (np.argmax(ndi.sum(m, lab_, range(1, n + 1))) + 1)
    return ndi.binary_fill_holes(m)

def sdist(m):
    return ndi.distance_transform_edt(~m) - ndi.distance_transform_edt(m)   # positive outside

async def main(iters):
    html0 = INDEX.read_text(encoding="utf-8")
    if MARK_A not in html0:
        html0 = html0.replace(MARK_B, block(np.zeros(W * H)) + MARK_B, 1)
        html0 = html0.replace("return smin((bp.length()-1)*0.7,(q.length()-RH)*0.86,0.22); };", "return smin((bp.length()-1)*0.7-shapeMap(p)*(1-headW(p)),(q.length()-RH)*0.86,0.22); };", 1)
    ref = {}
    for n in score.VIEWS:
        r = np.asarray(Image.open(HERE / "target" / f"{n}.png").convert("RGB")).astype(float)
        ref[n] = (r, score.ref_mask(r))
    d = np.zeros(W * H)
    hook = "window.__fn={surf,sdf,sdfN,body,V3,headW,bodyParam};"
    async with async_playwright() as pw:
        b = await pw.chromium.launch(args=["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
        for it in range(iters + 1):
            html = score.prep(with_map(html0, d)).replace("window.__fn={surf,sdf,sdfN,body,V3};", hook)
            pg = await score.open_page(b, html)
            T = np.array(await pg.evaluate(SURF_JS, [W, H])).reshape(-1, 8); P, N, hw, da = T[:, :3], T[:, 3:6], T[:, 6], T[:, 7]
            acc, wsum, ious = np.zeros(W * H), np.zeros(W * H), []
            for n in score.VIEWS:
                await score.set_view(pg, n); await pg.wait_for_timeout(300)
                a = np.asarray(Image.open(io.BytesIO(await score.shoot(pg))).convert("RGBA")).astype(float)
                xy = np.array(await pg.evaluate(PROJ_JS, P.ravel().tolist())).reshape(-1, 2)
                mm_full = a[..., 3] > 128
                kr, km = score.scales(ref[n][1], mm_full)
                xr, xm = score.place_xf(ref[n][1], kr, 480), score.place_xf(mm_full, km, 480)
                # body silhouettes on the shared canvas
                def on_canvas(mask, xf):
                    x0, y0, w, h, Wc, Hc, ox, oy = xf[:8]
                    cm = np.asarray(Image.fromarray((mask[y0:y0 + h, x0:x0 + w] * 255).astype(np.uint8)).resize((Wc, Hc), Image.BILINEAR)) > 127
                    out = np.zeros((480, 480), bool); sx0, sy0 = max(0, -ox), max(0, -oy); dx0, dy0 = max(0, ox), max(0, oy)
                    ww, hh = min(Wc - sx0, 480 - dx0), min(Hc - sy0, 480 - dy0)
                    out[dy0:dy0 + hh, dx0:dx0 + ww] = cm[sy0:sy0 + hh, sx0:sx0 + ww]; return out
                rb = on_canvas(body_mask(ref[n][0]), xr)
                rgb = a[..., :3] * (a[..., 3:] / 255) + 255 * (1 - a[..., 3:] / 255)
                mb = on_canvas(body_mask(np.concatenate([rgb, a[..., 3:]], -1)), xm)
                ious.append((rb & mb).sum() / (rb | mb).sum())
                diff = sdist(rb) - sdist(mb)                        # > 0: the reference outline is inside the model's here
                cx, cy = score.to_canvas(xm, xy[:, 0], xy[:, 1])
                dv = ndi.map_coordinates(diff, [cy, cx], order=1, mode="nearest")
                v = np.array(score.VIEWS[n][0], float)
                on_edge = np.abs(ndi.map_coordinates(sdist(mb), [cy, cx], order=1, mode="nearest")) < 4   # not hidden behind another part
                wt = np.clip(1 - np.abs(N @ v) / 0.35, 0, 1) ** 2 * on_edge * (1 - hw) * np.clip((da + 0.8) / 0.25, 0, 1)   # outline points of the body, away from the head and the tail root
                acc += wt * (-dv) / (PX_PER_UNIT * km); wsum += wt
            await pg.close()
            print(f"round {it}: body silhouette IoU " + " ".join(f"{x:.3f}" for x in ious) + f"  mean {np.mean(ious):.4f}", flush=True)
            if it == iters: break
            step = np.where(wsum > 0.05, acc / np.maximum(wsum, 1e-6), 0)
            # spread over the map: directions no outline sees follow their neighbours
            g = lambda z: ndi.gaussian_filter(z.reshape(H, W), 2.0, mode=["nearest", "wrap"]).ravel()
            step = g(step * np.minimum(wsum, 1)) / np.maximum(g(np.minimum(wsum, 1)), 1e-3)
            d = np.clip(d + 0.7 * step, -0.4, 0.4)
        await b.close()
    INDEX.write_text(with_map(html0, d), encoding="utf-8")
    print("baked shapeMap into index.html")

PROJ_JS = """(P)=>{ const {body,V3}=window.__fn, c=window.__cam, el=window.__r.domElement, out=[], v=new V3();
  body.updateMatrixWorld(true);
  for(let i=0;i<P.length;i+=3){ v.set(P[i],P[i+1],P[i+2]).applyMatrix4(body.matrixWorld).project(c); out.push((v.x+1)/2*el.width-0.5,(1-v.y)/2*el.height-0.5); }
  return out; }"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--iters", type=int, default=6); a = ap.parse_args()
    asyncio.run(main(a.iters))
