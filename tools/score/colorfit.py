"""Fits the body tone map (bodyMap in index.html) to the six-view reference in target/ and bakes it into index.html.
Each texel of the map (a direction from the body origin, 2 degrees) is a point on the body surface. The script projects it into every view
where it faces the camera and nothing of the body is in front of it, and reads the reference's lightness there (pink legs and beak, the black
tail and the background are left out and filled from their surroundings). It starts from those lightnesses, then repeats: render the model
under the scoring light, compare its lightness with the reference pixel by pixel, and move each texel by the mean difference it sees.
The head keeps its own colours (headColor and capMap); this map colours the body skin, body feathers and wings.
Run after changing the body shape, after score.py's views or the reference changed.
usage: python3 colorfit.py [--iters 6]"""
import asyncio, argparse, base64, io, math
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from playwright.async_api import async_playwright
import score

HERE = Path(__file__).resolve().parent
INDEX = HERE.parents[1] / "index.html"
W, H = 180, 90
TONE = [(0, "#141517"), (0.55, "#8d9197"), (1, "#f7f5f0")]
MARK_A, MARK_B = "/* body tone", "/* white streaks on the black cap"

def block(l, w):
    b64 = base64.b64encode(np.stack([l, w], -1).astype(np.uint8).tobytes()).decode()
    tone = ",".join(f"[{t},col('{c}')]" for t, c in TONE)
    return f"""/* body tone fitted to the six-view reference (tools/score/colorfit.py): directions from the body origin on a 2-degree map (rows from el 90 down,
   columns from az -180). Each texel: lightness (0 = black, 1 = white, through the TONE ramp) and whether any view saw it, a byte each. */
const bodyMap=(()=>{{
  const W={W}, H={H}, s=atob('{b64}'), L=new Float32Array(W*H), Wt=new Float32Array(W*H);
  for(let i=0;i<W*H;i++){{ L[i]=s.charCodeAt(2*i)/255; Wt[i]=s.charCodeAt(2*i+1)/255; }}
  const at=(a,x,y)=>a[Math.min(H-1,Math.max(0,y))*W+((x%W)+W)%W];
  const bil=(a,x,y)=>{{ const x0=Math.floor(x), y0=Math.floor(y), fx=x-x0, fy=y-y0; return (at(a,x0,y0)*(1-fx)+at(a,x0+1,y0)*fx)*(1-fy)+(at(a,x0,y0+1)*(1-fx)+at(a,x0+1,y0+1)*fx)*fy; }};
  return p=>{{ const u=p.clone().normalize(), x=(Math.atan2(u.x,u.z)*180/Math.PI+180)/2-0.5, y=(90-Math.asin(Math.max(-1,Math.min(1,u.y)))*180/Math.PI)/2-0.5;
    const w=bil(Wt,x,y); return {{l:w>0?bil(L,x,y)*w/Math.max(w,1e-6):0, w}}; }};
}})();
const TONE=[{tone}];
const bodyTone=(p,c,k=1)=>{{ const m=bodyMap(p); if(m.w<=0) return c;
  const i=m.l<TONE[1][0]?0:1, t=(m.l-TONE[i][0])/(TONE[i+1][0]-TONE[i][0]);
  return c.lerp(TONE[i][1].clone().lerp(TONE[i+1][1],t).multiplyScalar(k),m.w); }};
"""

def with_map(html, l, w):
    a, b = html.index(MARK_A), html.index(MARK_B)
    return html[:a] + block(l, w) + html[b:]

TEXELS_JS = """async ([W,H,views])=>{
  const {surf,sdfN,sdf,body,V3}=window.__fn, O=new V3(), N=W*H, P=new Float32Array(N*3), Nn=new Float32Array(N*3);
  for(let y=0;y<H;y++) for(let x=0;x<W;x++){
    const az=((x+0.5)*2-180)*Math.PI/180, el=(90-(y+0.5)*2)*Math.PI/180, d=new V3(Math.cos(el)*Math.sin(az),Math.sin(el),Math.cos(el)*Math.cos(az));
    const p=surf(O,d), n=sdfN(p), i=y*W+x; P.set([p.x,p.y,p.z],i*3); Nn.set([n.x,n.y,n.z],i*3);
  }
  const vis={}, q=new V3();
  for(const [name,dir] of views){
    const v=new Uint8Array(N);
    for(let i=0;i<N;i++){ let free=1;
      for(let s=0.04;s<4;s+=0.03){ q.set(P[i*3]+dir[0]*s,P[i*3+1]+dir[1]*s,P[i*3+2]+dir[2]*s); if(sdf(q)<-0.01){ free=0; break; } }
      v[i]=free; }
    vis[name]=Array.from(v);
  }
  return {P:Array.from(P),N:Array.from(Nn),vis};
}"""

PROJ_JS = """(P)=>{ const {body,V3}=window.__fn, c=window.__cam, el=window.__r.domElement, out=[], v=new V3();
  body.updateMatrixWorld(true);
  for(let i=0;i<P.length;i+=3){ v.set(P[i],P[i+1],P[i+2]).applyMatrix4(body.matrixWorld).project(c); out.push((v.x+1)/2*el.width-0.5,(1-v.y)/2*el.height-0.5); }
  return out; }"""

def lightness(rgb, sig=2.0):
    return score.lab(np.stack([ndi.gaussian_filter(rgb[..., c], sig) for c in range(3)], -1))

def fill(a, ok):
    """Values where ok is False taken from the nearest pixel where it is True."""
    idx = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    return a[tuple(idx)]

def sample(img, x, y):
    return ndi.map_coordinates(img, [y, x], order=1, mode="nearest")

def ramp_inv(L):
    """Map lightness L* to the map value whose TONE colour has that lightness."""
    pts = [(t, score.lab(np.array([[int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)]], float))[0, 0]) for t, c in TONE]
    return np.interp(L, [p[1] for p in pts], [p[0] for p in pts])

async def main(iters):
    html0 = INDEX.read_text(encoding="utf-8")
    ref = {}
    for n in score.VIEWS:
        r = np.asarray(Image.open(HERE / "target" / f"{n}.png").convert("RGB")).astype(float); m = score.ref_mask(r)
        lab = lightness(r)
        ok = ndi.binary_erosion(m, iterations=3) & (lab[..., 1] < 12) & (lab[..., 0] > 18)   # leave out the edge, pink legs and beak, black tail
        ref[n] = dict(m=m, L=fill(lab[..., 0], ok))
    async with async_playwright() as pw:
        b = await pw.chromium.launch(args=["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
        pg = await score.open_page(b, score.prep(html0))
        T = await pg.evaluate(TEXELS_JS, [W, H, [[n, list(d)] for n, (d, _) in score.VIEWS.items()]])
        P, Nn = np.array(T["P"]).reshape(-1, 3), np.array(T["N"]).reshape(-1, 3)
        proj = {}
        for n in score.VIEWS:
            await score.set_view(pg, n); xy = np.array(await pg.evaluate(PROJ_JS, P.ravel().tolist())).reshape(-1, 2)
            face = np.clip(Nn @ np.array(score.VIEWS[n][0], float), 0, 1)
            proj[n] = dict(x=xy[:, 0], y=xy[:, 1], wt=face ** 2 * np.array(T["vis"][n]) * (face > 0.25))
        await pg.close()
        wsum = sum(p["wt"] for p in proj.values())
        seen = wsum > 1e-3
        l = None
        for it in range(iters + 1):
            html = score.prep(html0 if l is None else with_map(html0, np.round(l * 255), seen * 255))
            pg = await score.open_page(b, html)
            shots = {}
            for n in score.VIEWS:
                await score.set_view(pg, n); await pg.wait_for_timeout(600)
                shots[n] = np.asarray(Image.open(io.BytesIO(await score.shoot(pg))).convert("RGBA")).astype(float)
            await pg.close()
            err, acc = [], np.zeros(W * H)
            for n in score.VIEWS:
                a = shots[n]; mm = a[..., 3] > 128; rgb = a[..., :3] * (a[..., 3:] / 255) + 255 * (1 - a[..., 3:] / 255)
                kr, km = score.scales(ref[n]["m"], mm)
                xr, xm = score.place_xf(ref[n]["m"], kr, 480), score.place_xf(mm, km, 480)
                cx, cy = score.to_canvas(xm, proj[n]["x"], proj[n]["y"]); rx, ry = score.from_canvas(xr, cx, cy)
                Lref = sample(ref[n]["L"], rx, ry)
                if l is None:
                    acc += proj[n]["wt"] * Lref
                else:
                    lab = lightness(rgb)
                    okm = ndi.binary_erosion(mm, iterations=3) & (lab[..., 1] < 12) & (lab[..., 0] > 18)
                    Lm = fill(lab[..., 0], okm)
                    d = Lref - sample(Lm, proj[n]["x"], proj[n]["y"])
                    acc += proj[n]["wt"] * d; err.append(float(np.abs(d)[proj[n]["wt"] > 0.05].mean()))
            if l is None:
                l = ramp_inv(np.where(seen, acc / np.maximum(wsum, 1e-6), 60))
                print("start from the reference lightness", flush=True)
            else:
                print(f"iteration {it}: mean |dL*| {np.mean(err):.2f}", flush=True)
                if it == iters: break
                l = np.clip(l + 0.8 * np.where(seen, acc / np.maximum(wsum, 1e-6), 0) / 85, 0, 1)
            l = ndi.gaussian_filter(l.reshape(H, W), 0.7, mode="wrap").ravel()
        await b.close()
    INDEX.write_text(with_map(html0, np.round(l * 255), seen * 255), encoding="utf-8")
    Image.fromarray(np.round(l.reshape(H, W) * 255).astype(np.uint8)).save(HERE / "out" / "bodymap.png")
    print("baked bodyMap into index.html")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--iters", type=int, default=6); a = ap.parse_args()
    (HERE / "out").mkdir(exist_ok=True)
    asyncio.run(main(a.iters))
