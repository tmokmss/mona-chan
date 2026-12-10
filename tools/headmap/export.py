import asyncio, json, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
from playwright.async_api import async_playwright
JS = r"""
window.__export=()=>{ const MW=360, MH=180, out=new Float32Array(MW*MH*7);
  for(let y=0;y<MH;y++) for(let x=0;x<MW;x++){
    const az=(x+0.5)/MW*360-180, el=90-(y+0.5)/MH*180, a=az*Math.PI/180, e=el*Math.PI/180;
    const u=new THREE.Vector3(Math.cos(e)*Math.sin(a),Math.sin(e),Math.cos(e)*Math.cos(a));
    const p=surf(CH,u), n=sdfN(p), q=p.clone().addScaledVector(n,0.04).sub(CH), i=(y*MW+x)*7, hc=headColor(u,0.5);
    out[i]=q.x; out[i+1]=q.y; out[i+2]=q.z; out[i+3]=n.x; out[i+4]=n.y; out[i+5]=n.z; out[i+6]=0.3*hc.r+0.59*hc.g+0.11*hc.b; }
  return Array.from(out); };
"""
async def main():
    html = open(str(ROOT / "index.html"), encoding="utf-8").read().replace("c.lerp(C.cheek,0.92*capMap(u)*(1-cheek));","").replace("$('msg').style.display='none';", JS + "\n$('msg').style.display='none';", 1)
    async with async_playwright() as pw:
        b = await pw.chromium.launch(args=["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
        pg = await b.new_page()
        await pg.route("http://mona.local/index.html", lambda r: r.fulfill(body=html, content_type="text/html"))
        await pg.goto("http://mona.local/index.html"); await pg.wait_for_timeout(1500)
        a = np.array(await pg.evaluate("window.__export()"), dtype=np.float32).reshape(180, 360, 7)
        np.save("headsurf.npy", a); print(a.shape)
        await b.close()
asyncio.run(main())
