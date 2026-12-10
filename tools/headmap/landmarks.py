import asyncio, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
from playwright.async_api import async_playwright
JS = r"""
scene.updateMatrixWorld(true);
const beakM=headG.children.find(m=>m.geometry&&m.geometry.attributes.color&&m.geometry.attributes.position.count===41*65);
const P=beakM.geometry.attributes.position, v=new THREE.Vector3(), W=(i)=>beakM.localToWorld(v.fromBufferAttribute(P,i).clone());
const NA=64, ring=(i,j)=>W(i*(NA+1)+j);
const exitRing=j=>{ for(let i=0;i<=40;i++){ if(sdf(ring(i,j))>0.04) return ring(i,j); } return ring(40,j); };
const out={eyeR:new THREE.Vector3().copy(eyePos[0]).add(NP), eyeL:new THREE.Vector3().copy(eyePos[1]).add(NP), tip:ring(40,0),
  culmen:exitRing(NA/4), chin:exitRing(3*NA/4), gapeL:exitRing(0), gapeR:exitRing(NA/2), CH:CH.clone(), RH, legR:surf(new THREE.Vector3(),new THREE.Vector3(-0.45,-1,0.05).normalize()), legL:surf(new THREE.Vector3(),new THREE.Vector3(0.45,-1,0.05).normalize())};
window.__lm=JSON.parse(JSON.stringify(out));
"""
async def main():
    html = open(str(ROOT / "index.html"), encoding="utf-8").read().replace("$('msg').style.display='none';", JS + "\n$('msg').style.display='none';", 1)
    async with async_playwright() as pw:
        b = await pw.chromium.launch(args=["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
        pg = await b.new_page(); errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.route("http://mona.local/index.html", lambda r: r.fulfill(body=html, content_type="text/html"))
        await pg.goto("http://mona.local/index.html"); await pg.wait_for_timeout(1500)
        lm = await pg.evaluate("window.__lm"); print(errs or "")
        json.dump(lm, open("landmarks3d.json", "w"), indent=1); print(json.dumps(lm))
        await b.close()
asyncio.run(main())
