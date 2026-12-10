"""Body surface points for a 2-degree map of directions from the body origin (the frame the body feathers take their colour in)."""
import asyncio, numpy as np
from pathlib import Path
from playwright.async_api import async_playwright
ROOT = Path(__file__).resolve().parents[2]
JS = r"""
window.__export=()=>{ const MW=180, MH=90, out=new Float32Array(MW*MH*7);
  for(let y=0;y<MH;y++) for(let x=0;x<MW;x++){
    const az=(x+0.5)/MW*360-180, el=90-(y+0.5)/MH*180, a=az*Math.PI/180, e=el*Math.PI/180;
    const u=new THREE.Vector3(Math.cos(e)*Math.sin(a),Math.sin(e),Math.cos(e)*Math.cos(a));
    const p=surf(new THREE.Vector3(),u), n=sdfN(p), i=(y*MW+x)*7;
    out[i]=p.x; out[i+1]=p.y; out[i+2]=p.z; out[i+3]=n.x; out[i+4]=n.y; out[i+5]=n.z; out[i+6]=headW(p); }
  return Array.from(out); };
"""
async def main():
    html = (ROOT / "index.html").read_text(encoding="utf-8").replace("$('msg').style.display='none';", JS + "\n$('msg').style.display='none';", 1)
    async with async_playwright() as pw:
        b = await pw.chromium.launch(args=["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
        pg = await b.new_page()
        await pg.route("http://mona.local/index.html", lambda r: r.fulfill(body=html, content_type="text/html"))
        await pg.goto("http://mona.local/index.html"); await pg.wait_for_timeout(1500)
        np.save("bodysurf.npy", np.array(await pg.evaluate("window.__export()"), dtype=np.float32).reshape(90, 180, 7))
        await b.close()
asyncio.run(main())
