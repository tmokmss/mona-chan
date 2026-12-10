"""Bake headmap.png (photo luminance on the head's longitude/latitude map) into a 4-bit white-streak mask inside index.html."""
import numpy as np, base64, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
from PIL import Image
im = np.asarray(Image.open("headmap.png").convert("RGB")).astype(float)
L = im[..., 0] / 255; seen = im[..., 1] > 0
t = np.clip((L - 0.4) / 0.4, 0, 1); m = t * t * (3 - 2 * t) * seen
m = m[:120]                                    # el 90 .. -30, 1 degree per texel
q = np.round(m * 15).astype(np.uint8).ravel(); packed = (q[0::2] << 4 | q[1::2]).astype(np.uint8)
b64 = base64.b64encode(packed.tobytes()).decode()
code = f"""/* white streaks on the black cap: the photos projected onto a longitude/latitude map of the head (1 degree per texel, rows from el 90 down to el -30,
   columns from az -180, az positive = the bird's left), thresholded on brightness, 4 bits per texel. */
const capMap=(()=>{{
  const W=360, H=120, s=atob('{b64}'), d=new Float32Array(W*H);
  for(let i=0;i<s.length;i++){{ const b=s.charCodeAt(i); d[2*i]=(b>>4)/15; d[2*i+1]=(b&15)/15; }}
  const at=(x,y)=>d[Math.min(H-1,Math.max(0,y))*W+((x%W)+W)%W];
  return u=>{{ const x=(Math.atan2(u.x,u.z)*180/Math.PI+180)-0.5, y=(90-Math.asin(Math.max(-1,Math.min(1,u.y)))*180/Math.PI)-0.5;
    const x0=Math.floor(x), y0=Math.floor(y), fx=x-x0, fy=y-y0;
    return (at(x0,y0)*(1-fx)+at(x0+1,y0)*fx)*(1-fy)+(at(x0,y0+1)*(1-fx)+at(x0+1,y0+1)*fx)*fy; }};
}})();
"""
p = str(ROOT / "index.html"); s = open(p, encoding="utf-8").read()
a = s.index("/* white streaks on the black cap"); b = s.index("function headColor(u,r){")
s = s[:a] + code + s[b:]; open(p, "w", encoding="utf-8").write(s); print(len(b64), "base64 chars")
