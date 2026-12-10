"""Bake bodymap.png into index.html as bodyMap: per 2-degree texel, 4 bits of brightness (0 = black cap, 1 = white cheek) and 4 bits of confidence."""
import numpy as np, base64
from pathlib import Path
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
im = np.asarray(Image.open("bodymap.png").convert("RGB")).astype(float) / 255
l = np.round(np.minimum(im[..., 0], 0.65) * 15).astype(np.uint8)   # whites come from the belly in bodyColor; photo whites on the body are misplaced belly and light.astype(np.uint8); w = np.round(im[..., 1] * 15).astype(np.uint8)
w = np.round(im[..., 1] * 15).astype(np.uint8)
b64 = base64.b64encode((l << 4 | w).astype(np.uint8).tobytes()).decode()
code = f"""/* body tone from the photos: directions from the body origin on a 2-degree map (rows from el 90 down, columns from az -180), as made by tools/headmap/run.sh.
   Each texel: brightness (0 = the black cap, 1 = the white cheek) and how confidently the photos saw it. */
const bodyMap=(()=>{{
  const W=180, H=90, s=atob('{b64}'), L=new Float32Array(W*H), Wt=new Float32Array(W*H);
  for(let i=0;i<s.length;i++){{ const b=s.charCodeAt(i); L[i]=(b>>4)/15; Wt[i]=(b&15)/15; }}
  const at=(a,x,y)=>a[Math.min(H-1,Math.max(0,y))*W+((x%W)+W)%W];
  const bil=(a,x,y)=>{{ const x0=Math.floor(x), y0=Math.floor(y), fx=x-x0, fy=y-y0; return (at(a,x0,y0)*(1-fx)+at(a,x0+1,y0)*fx)*(1-fy)+(at(a,x0,y0+1)*(1-fx)+at(a,x0+1,y0+1)*fx)*fy; }};
  return p=>{{ const u=p.clone().normalize(), x=(Math.atan2(u.x,u.z)*180/Math.PI+180)/2-0.5, y=(90-Math.asin(Math.max(-1,Math.min(1,u.y)))*180/Math.PI)/2-0.5;
    const w=bil(Wt,x,y); return {{l:w>0?bil(L,x,y)*w/Math.max(w,1e-6):0, w}}; }};
}})();
const TONE=[[0,col('#1c1d20')],[0.55,col('#8d9197')],[1,col('#f3ece0')]];
const bodyTone=(p,c,k=1,keep=0)=>{{ const m=bodyMap(p), w=m.w*(1-keep); if(w<=0) return c;   // keep: how much of c stays as it is (the white belly)
  const i=m.l<TONE[1][0]?0:1, t=(m.l-TONE[i][0])/(TONE[i+1][0]-TONE[i][0]);
  return c.lerp(TONE[i][1].clone().lerp(TONE[i+1][1],t).multiplyScalar(k),w); }};
"""
p = ROOT / "index.html"; s = p.read_text(encoding="utf-8")
if "/* body tone from the photos" in s:
    a = s.index("/* body tone from the photos"); b = s.index("/* white streaks on the black cap")
else:
    a = b = s.index("/* white streaks on the black cap")
p.write_text(s[:a] + code + s[b:], encoding="utf-8"); print(len(b64), "base64 chars")
