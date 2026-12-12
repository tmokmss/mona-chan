"""Side-by-side crops of the head and the feet from score.py's comparison images (reference | model | silhouettes), enlarged.
usage: python3 tools/cmpcrop.py <score out dir> [<dest dir>]"""
import sys
from pathlib import Path
from PIL import Image
out = Path(sys.argv[1]); dest = Path(sys.argv[2]) if len(sys.argv) > 2 else out
BOX = {"left": {"head": (60, 90, 260, 240), "feet": (100, 280, 320, 420)}, "right": {"head": (220, 90, 420, 240), "feet": (160, 280, 380, 420)},
       "front": {"head": (140, 20, 340, 170), "feet": (110, 320, 370, 480)}, "back": {"feet": (110, 320, 370, 480)}, "top": {"head": (140, 0, 340, 150)}, "bottom": {"head": (140, 0, 340, 150), "feet": (130, 200, 350, 365)}}
for part in ("head", "feet"):
    rows = []
    for v, b in BOX.items():
        if part not in b: continue
        im = Image.open(out / f"{v}.png").convert("RGB"); x0, y0, x1, y1 = b[part]
        row = Image.new("RGB", (3 * (x1 - x0), y1 - y0))
        for k in range(3): row.paste(im.crop((480 * k + x0, y0, 480 * k + x1, y1)), (k * (x1 - x0), 0))
        rows.append(row.resize((1320, round(1320 * row.height / row.width)), Image.LANCZOS))
    m = Image.new("RGB", (1320, sum(r.height for r in rows)), "white"); y = 0
    for r in rows: m.paste(r, (0, y)); y += r.height
    m.save(dest / f"cmp-{part}.png")
