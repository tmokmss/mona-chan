"""Close looks at the parts people judge first: the head and beak (side, front, three-quarter, from below) and the legs and feet (side, front, three-quarter),
in the page's own lighting with the perch, plus the whole bird at rest, puffed, in wind and from behind. Writes <out>/look-*.png and prints page errors.
usage: python3 tools/look.py [--html index.html] [--out shots] [--only head,eyes,feet,bird,states]"""
import asyncio, argparse, io, sys
from pathlib import Path
from PIL import Image
from playwright.async_api import async_playwright

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "score"))
import score


# name: (part, direction from the part to the camera in the bird's frame, distance as a multiple of the part's radius)
SHOTS = {
    "head": [("head", (1, 0.05, 0.05), 1.15), ("head", (0, 0.05, 1), 1.15), ("head", (0.7, 0.15, 0.7), 1.15), ("head", (0.6, -0.5, 0.75), 1.15), ("head", (-1, 0.05, 0.05), 1.15), ("head", (0.25, 0.9, 0.5), 1.15)],
    "feet": [("feet", (1, 0.1, 0), 1.3), ("feet", (0, 0.1, 1), 1.3), ("feet", (0.7, 0.45, 0.7), 1.3), ("feet", (0.9, 0.3, 0.45), 1.0), ("feet", (-0.6, 0.2, -0.8), 1.3), ("feet", (-0.75, 0.35, 0.6), 1.0)],
    "eyes": [("eyeL", (1, 0.1, 0.45), 1.0), ("eyeL", (0.45, 0.15, 1), 1.0), ("eyeL", (0.8, 0.9, 0.2), 1.0), ("eyeR", (-1, 0.1, 0.45), 1.0), ("eyeR", (-0.45, 0.15, 1), 1.0), ("eyeR", (-1, -0.3, -0.5), 1.0)],
    "bird": [("bird", (1, 0.05, 0), 1.25), ("bird", (0, 0.05, 1), 1.25), ("bird", (0.6, 0.2, 0.8), 1.25), ("bird", (-0.7, 0.2, 0.6), 1.25), ("bird", (-0.5, 0.3, -0.8), 1.25), ("bird", (0.4, -0.45, 0.8), 1.25)],
}

async def main(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    html = score.prep(Path(a.html).read_text(encoding="utf-8")).replace("window.__fn={", "window.__THREE=THREE;window.__fn={headG,bird,LEG,PC,eyesB,", 1)
    async with async_playwright() as pw:
        b = await pw.chromium.launch(args=score.GL_ARGS)
        pg = await b.new_page(viewport={"width": 760, "height": 900}); errs = []
        pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: m.type == "error" and errs.append(m.text))
        await pg.route("http://mona.local/index.html", lambda r: r.fulfill(body=html, content_type="text/html"))
        await pg.route("http://mona.local/model/*", lambda r: r.fulfill(path=str(HERE.parent / "model" / r.request.url.rsplit("/", 1)[1])))
        await pg.goto("http://mona.local/index.html")
        await pg.wait_for_function("()=>getComputedStyle(document.getElementById('msg')).display==='none'", timeout=90000)
        await pg.uncheck("#idle"); await pg.wait_for_timeout(1200)
        stage = pg.locator("#stage")
        for name, shots in SHOTS.items():
            if name not in a.only: continue
            ims = []
            for part, d, k in shots:
                await pg.evaluate("""([d,part,k])=>{const T=window.__THREE, F=window.__fn; let c, r;
                    if(part==='feet'){ c=F.LEG[0].F.clone().add(F.LEG[1].F).multiplyScalar(0.5).add(new T.Vector3(0,0.1,-0.03)); r=0.42; }
                    else if(part.startsWith('eye')){ c=F.eyesB[part==='eyeL'?1:0].clone(); r=0.2; }
                    else { const box=new T.Box3().setFromObject(part==='head'?F.headG:F.bird); c=box.getCenter(new T.Vector3()); r=box.getSize(new T.Vector3()).length()/2; }
                    const cam=window.__cam, v=new T.Vector3(...d).normalize(); cam.fov=24; cam.near=0.05; cam.updateProjectionMatrix(); cam.up.set(0,1,0); window.__ctl.minDistance=0.2;
                    cam.position.copy(c).addScaledVector(v, r*k/Math.tan(12*Math.PI/180)/1.25); window.__ctl.target.copy(c); cam.lookAt(c); window.__ctl.update();}""", [list(d), part, k])
                await pg.wait_for_timeout(350)
                ims.append(Image.open(io.BytesIO(await stage.screenshot())).convert("RGB"))
            w, h = ims[0].size; m = Image.new("RGB", (3 * w, 2 * h)); [m.paste(x, ((i % 3) * w, (i // 3) * h)) for i, x in enumerate(ims)]
            m.save(out / f"look-{name}.png")
        if "states" in a.only:
            await pg.reload(); await pg.wait_for_function("()=>getComputedStyle(document.getElementById('msg')).display==='none'", timeout=90000); await pg.wait_for_timeout(1500)
            ims = [Image.open(io.BytesIO(await stage.screenshot())).convert("RGB")]
            await pg.click("#bFuku"); await pg.wait_for_timeout(2500); ims.append(Image.open(io.BytesIO(await stage.screenshot())).convert("RGB"))
            await pg.fill("#wind", "0.9"); await pg.dispatch_event("#wind", "input"); await pg.wait_for_timeout(1500); ims.append(Image.open(io.BytesIO(await stage.screenshot())).convert("RGB"))
            await pg.click("#bHop"); await pg.wait_for_timeout(1200); ims.append(Image.open(io.BytesIO(await stage.screenshot())).convert("RGB"))
            await pg.click("#bShake"); await pg.wait_for_timeout(500); ims.append(Image.open(io.BytesIO(await stage.screenshot())).convert("RGB"))
            await pg.click("#bPet"); await pg.wait_for_timeout(1200); ims.append(Image.open(io.BytesIO(await stage.screenshot())).convert("RGB"))
            w, h = ims[0].size; m = Image.new("RGB", (3 * w, 2 * h)); [m.paste(x, ((i % 3) * w, (i // 3) * h)) for i, x in enumerate(ims)]
            m.save(out / "look-states.png")
        await b.close()
    print("errors:", errs or "none")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--html", default=str(HERE.parent / "index.html")); ap.add_argument("--out", default=str(HERE.parent / "shots")); ap.add_argument("--only", default="head,eyes,feet,bird,states")
    a = ap.parse_args(); a.only = a.only.split(","); asyncio.run(main(a))
