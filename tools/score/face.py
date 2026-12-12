"""Asks a vision-language model (Codex CLI) how closely the model's face matches the owner's photos of the real bird, view by view.
The photos are the owner's private ones in ref/ (not in the repo); only the head is cropped out of each (CROPS). The model's head is rendered
up close from the same directions in the page's lighting, and each view is sent as one image: the photo crops on the left, the render on the right.
Writes out/face-<view>.png and out/face.json: per view a likeness score 0-100, gross (the face would look off-putting to a person) and issues;
score is the mean over the views.
usage: python3 face.py [--html ../../index.html] [--out out]"""
import asyncio, argparse, io, json, subprocess
from pathlib import Path
from PIL import Image
from playwright.async_api import async_playwright
import score

HERE = Path(__file__).resolve().parent
REF = HERE.parents[1] / "ref"
# view: camera direction from the head (x = bird's left, y = up, z = forward) and head crops (file in ref/, box) seen from about that direction
CROPS = {
    "front": ((0, 0.05, 1), [("video-30.png", (375, 625, 545, 795)), ("mona-front2.png", (95, 55, 305, 265))]),
    "right": ((-1, 0.08, 0.05), [("right-side.png", (440, 60, 680, 300))]),
    "right-front": ((-0.7, 0.1, 0.7), [("video-9.png", (375, 655, 595, 875))]),
    "left-front": ((0.7, 0.35, 0.6), [("mona-keyboard.png", (130, 460, 410, 740))]),
}
PROMPT = """The attached image shows the head of a real pet Java sparrow (photos on the left; if there are two, both show the same bird from about the same direction)
and a 3D model of the same bird rendered from about the same direction (the rightmost picture). The photos may be blurry or slightly distorted by the lens; the bird's pose may differ a little.
Judge how closely the model's face matches this real bird, as someone who knows her would: the shape and size of the beak (length, depth at the base, curve of the top edge,
the lower mandible, how it joins the face), the eyes (size, how far they sit in the head, the eye ring), the head shape, and the face pattern (black cap, white cheek and its edges).
100 = indistinguishable in shape and proportions; 80 = clearly her with small differences; 60 = a Java sparrow but not quite her; 40 = noticeably wrong features; 20 = a different-looking or deformed face.
Set gross to true if the model's face would look creepy or off-putting to a typical person. List the differences that matter most, most important first, in Japanese, each naming the feature and how it should change."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["score", "gross", "issues"],
          "properties": {"score": {"type": "integer"}, "gross": {"type": "boolean"}, "issues": {"type": "array", "items": {"type": "string"}}}}

async def renders(html):
    async with async_playwright() as pw:
        b = await pw.chromium.launch(args=score.GL_ARGS)
        pg = await b.new_page(viewport={"width": 600, "height": 600}); errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.route("http://mona.local/index.html", lambda r: r.fulfill(body=html, content_type="text/html"))
        await pg.route("http://mona.local/model/*", lambda r: r.fulfill(path=str(HERE.parents[1] / "model" / r.request.url.rsplit("/", 1)[1])))
        await pg.goto("http://mona.local/index.html")
        await pg.wait_for_function("()=>getComputedStyle(document.getElementById('msg')).display==='none'", timeout=60000)
        await pg.uncheck("#idle"); await pg.wait_for_timeout(1500)
        await pg.evaluate("()=>{ document.getElementById('hint').style.display='none'; window.__scene.children.forEach(o=>{ if(o.geometry&&o.geometry.type==='CylinderGeometry') o.visible=false; }); }")
        ims = {}
        for name, (d, _) in CROPS.items():
            await pg.evaluate("""(d)=>{const T=window.__THREE, box=new T.Box3().setFromObject(window.__fn.headG), c=box.getCenter(new T.Vector3()), r=box.getSize(new T.Vector3()).length()/2;
                const cam=window.__cam, v=new T.Vector3(...d).normalize(); window.__ctl.minDistance=0; cam.fov=30; cam.updateProjectionMatrix(); cam.up.set(0,1,0);
                cam.position.copy(c).addScaledVector(v, r*1.15/Math.tan(15*Math.PI/180)/1.6); window.__ctl.target.copy(c); cam.lookAt(c); window.__ctl.update();}""", list(d))
            await pg.wait_for_timeout(500)
            ims[name] = Image.open(io.BytesIO(await pg.locator("#stage").screenshot())).convert("RGB")
        await b.close()
    if errs: raise SystemExit("page errors: " + "; ".join(errs))
    return ims

def sheet(name, render, S=480):
    photos = [Image.open(REF / f).convert("RGB").crop(box).resize((S, S), Image.LANCZOS) for f, box in CROPS[name][1]]
    tiles = photos + [render.resize((S, S), Image.LANCZOS)]
    m = Image.new("RGB", (S * len(tiles), S), "white"); [m.paste(t, (i * S, 0)) for i, t in enumerate(tiles)]
    return m

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--html", default=str(HERE.parents[1] / "index.html")); ap.add_argument("--out", default=str(HERE / "out")); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    html = score.prep(Path(a.html).read_text(encoding="utf-8")).replace("window.__fn={", "window.__THREE=THREE;window.__fn={headG,bird,", 1)
    ims = asyncio.run(renders(html)); (out / "face-schema.json").write_text(json.dumps(SCHEMA)); res = {"views": {}}
    for name, im in ims.items():
        p = out / f"face-{name}.png"; sheet(name, im).save(p)
        subprocess.run(["codex", "exec", "-s", "read-only", "--skip-git-repo-check", "--output-schema", str(out / "face-schema.json"),
                        "-o", str(out / f"face-{name}.txt"), "-i", str(p), "-"], input=PROMPT, text=True, check=True, capture_output=True, cwd=out)
        res["views"][name] = json.loads((out / f"face-{name}.txt").read_text())
    res["score"] = round(sum(v["score"] for v in res["views"].values()) / len(res["views"]), 1)
    res["gross"] = any(v["gross"] for v in res["views"].values())
    (out / "face.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"face {res['score']}  gross {res['gross']}")
    for n, v in res["views"].items(): print(f"  {n:12s} {v['score']:3d}  " + (v["issues"][0] if v["issues"] else ""))
