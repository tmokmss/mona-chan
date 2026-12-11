"""Asks a vision-language model (Codex CLI) to grade the model against the six-view reference, as a second opinion beside score.py.
Run score.py first: this reads its renders in out/, pairs each with its reference view (reference left, model right),
and has Codex return per view a 0-100 score and the visible differences, most noticeable first. Writes out/vlm.json.
usage: python3 vlm_score.py [--out out]"""
import argparse, json, subprocess
from pathlib import Path
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
VIEWS = ["front", "left", "back", "right", "top", "bottom"]
PROMPT = """Each attached image is one view of a pet Java sparrow: on the LEFT the reference drawing of the real bird, on the RIGHT a render of a 3D model of it, same viewpoint and scale.
Images in order: {views}. Ignore the background, the perch grip of the model's toes, and lighting/shading differences (the reference is evenly lit, the model is lit from above).
Judge only how much the model looks like this individual bird: body and head shape and proportions, posture, colour pattern (black cap and its white streaks, white cheeks, breast, belly, back, wings, tail), beak and eye.
Be strict and consistent: 100 = indistinguishable, 80 = same bird with small differences, 60 = clearly the same kind of bird but several visible differences, 40 = major differences in shape or pattern, 20 = barely resembles it.
For each view give the score and the visible differences, most noticeable first, each saying where on the bird and what the reference shows versus the model. Write the differences in Japanese."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["views"], "properties": {"views": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["view", "score", "differences"],
    "properties": {"view": {"type": "string", "enum": VIEWS}, "score": {"type": "integer"}, "differences": {"type": "array", "items": {"type": "string"}}}}}}}

def pair(out, name):
    im = Image.open(out / f"{name}.png"); w = im.width // 4
    p = Image.new("RGB", (2 * w, im.height + 28), "white"); p.paste(im.crop((0, 0, 2 * w, im.height)), (0, 28))
    d = ImageDraw.Draw(p); d.text((8, 6), f"{name.upper()}  reference", fill=(0, 0, 0)); d.text((w + 8, 6), "model", fill=(0, 0, 0))
    path = out / f"vlm-{name}.png"; p.save(path); return path

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(HERE / "out")); a = ap.parse_args(); out = Path(a.out)
    imgs = [pair(out, n) for n in VIEWS]
    (out / "vlm-schema.json").write_text(json.dumps(SCHEMA))
    subprocess.run(["codex", "exec", "-s", "read-only", "--skip-git-repo-check", "--output-schema", str(out / "vlm-schema.json"),
                    "-o", str(out / "vlm-last.txt"), "-i", ",".join(map(str, imgs)), "-"],
                   input=PROMPT.format(views=", ".join(VIEWS)), text=True, check=True, capture_output=True, cwd=out)
    res = json.loads((out / "vlm-last.txt").read_text())
    res["total"] = round(sum(v["score"] for v in res["views"]) / len(res["views"]), 1)
    (out / "vlm.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"total {res['total']}")
    for v in res["views"]:
        print(f"  {v['view']:7s} {v['score']:3d}  " + " / ".join(v["differences"][:3]))
