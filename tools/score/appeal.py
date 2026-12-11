"""Asks a vision-language model (Codex CLI) whether the model looks like a natural, appealing pet bird to a person, or creepy / grotesque.
score.py and vlm_score.py judge likeness in small far views; this looks at the page as people see it: the opening view, the face up close
from the front and from the front-left, and the bird from the front-right, in the page's own lighting with the perch.
Writes out/appeal.png (the four shots) and out/appeal.json: score 0-100, gross (true when a person would find it off-putting), issues.
usage: python3 appeal.py [--html ../../index.html] [--out out]"""
import asyncio, argparse, io, json, subprocess
from pathlib import Path
from PIL import Image
from playwright.async_api import async_playwright
import score

HERE = Path(__file__).resolve().parent
PROMPT = """The first attached image is a reference picture of a real pet Java sparrow. The second image shows four renders of a 3D model of that bird in a web page:
the opening view, the face up close from the front, the face up close from the front-left, and the bird from the front-right.
Judge how a typical person would feel looking at the model, not how closely it matches the reference:
100 = a natural, cute, well-made 3D bird anyone would be happy to look at; 80 = pleasant with small flaws; 60 = clearly a bird but odd or unpolished;
40 = off-putting; 20 = creepy, uncanny or grotesque (for example smeared, doubled or misplaced eyes, a face like a mask or a smudge, a beak like a ball,
melted, lumpy or swollen shapes, hairy or mouldy-looking fringe, skin-like or dirty textures, broken geometry).
Be harsh: a person must not find any view disturbing. Set gross to true if any of the four views would look disturbing or gross to a typical person.
List the off-putting things, most severe first, each saying which view and where; write them in Japanese."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["score", "gross", "issues"],
          "properties": {"score": {"type": "integer"}, "gross": {"type": "boolean"}, "issues": {"type": "array", "items": {"type": "string"}}}}

async def shots(html):
    async with async_playwright() as pw:
        b = await pw.chromium.launch(args=["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
        pg = await b.new_page(viewport={"width": 700, "height": 700}); errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.route("http://mona.local/index.html", lambda r: r.fulfill(body=html, content_type="text/html"))
        await pg.route("http://mona.local/model/*", lambda r: r.fulfill(path=str(HERE.parents[1] / "model" / r.request.url.rsplit("/", 1)[1])))
        await pg.goto("http://mona.local/index.html")
        await pg.wait_for_function("()=>getComputedStyle(document.getElementById('msg')).display==='none'", timeout=60000)
        await pg.uncheck("#idle"); await pg.wait_for_timeout(1500)
        ims = [Image.open(io.BytesIO(await pg.locator("#stage").screenshot())).convert("RGB")]
        # cameras around the head (its bounding box with beak, eyes and feathers) and the whole bird
        for d, part, k in (((0, 0.08, 1), "head", 1.2), ((0.75, 0.1, 0.7), "head", 1.2), ((-0.6, 0.15, 0.8), "bird", 1.5)):
            await pg.evaluate("""([d,part,k])=>{const T=window.__THREE, box=new T.Box3().setFromObject(part==='head'?window.__fn.headG:window.__fn.bird), c=box.getCenter(new T.Vector3()), r=box.getSize(new T.Vector3()).length()/2;
                const cam=window.__cam, v=new T.Vector3(...d).normalize(); cam.fov=30; cam.updateProjectionMatrix(); cam.up.set(0,1,0);
                cam.position.copy(c).addScaledVector(v, r*k/Math.tan(15*Math.PI/180)/1.6); window.__ctl.target.copy(c); cam.lookAt(c); window.__ctl.update();}""", [d, part, k])
            await pg.wait_for_timeout(500)
            ims.append(Image.open(io.BytesIO(await pg.locator("#stage").screenshot())).convert("RGB"))
        await b.close()
    if errs: raise SystemExit("page errors: " + "; ".join(errs))
    w, h = ims[0].size; m = Image.new("RGB", (2 * w, 2 * h)); [m.paste(x, ((i % 2) * w, (i // 2) * h)) for i, x in enumerate(ims)]
    return m

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--html", default=str(HERE.parents[1] / "index.html")); ap.add_argument("--out", default=str(HERE / "out")); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    html = score.prep(Path(a.html).read_text(encoding="utf-8")).replace("window.__fn={", "window.__THREE=THREE;window.__fn={headG,bird,", 1)
    asyncio.run(shots(html)).save(out / "appeal.png")
    (out / "appeal-schema.json").write_text(json.dumps(SCHEMA))
    subprocess.run(["codex", "exec", "-s", "read-only", "--skip-git-repo-check", "--output-schema", str(out / "appeal-schema.json"),
                    "-o", str(out / "appeal-last.txt"), "-i", f"{HERE / 'target/front.png'},{out / 'appeal.png'}", "-"],
                   input=PROMPT, text=True, check=True, capture_output=True, cwd=out)
    res = json.loads((out / "appeal-last.txt").read_text())
    (out / "appeal.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"appeal {res['score']}  gross {res['gross']}")
    for s in res["issues"][:5]: print("  " + s)
