"""Review the twelve scratch silhouettes after a trial is locked.

Pass the incumbent and candidate pairs.png files, then a private output
directory. The two registered sheets must have identical video exposures.
No individual centering, rescaling, pose fitting or phase alignment. This
diagnostic never feeds training or acceptance. It includes the wing, bill
and foot, so it is sensitive to segmentation and blur during the flare.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from motion_review import INK, MAT, MODEL, MUTED, PAPER, REAL, text
from PIL import Image, ImageColor, ImageDraw
from scipy import ndimage as ndi
from tune import DEFAULT_FRACTIONS, ROOT

SIZE = 288
# Exclude the perch, which is absent in the cutouts.
BOTTOM = round(SIZE * (0.785 - 0.05))
HEIGHT = SIZE / 1.52
OLD = "#9b668f"


def panels(path):
    with Image.open(path) as img:
        data = np.asarray(img.convert("RGB"))
    if data.shape != (4 * 321, 3 * 584, 3):
        raise ValueError("Expected a full resolution twelve-pair sheet")
    grid = data.reshape(4, 321, 3, 584, 3).transpose(0, 2, 1, 3, 4)
    tiles = grid.reshape(12, 321, 584, 3)
    return tiles[:, 31 : 31 + BOTTOM, : 2 * SIZE].reshape(12, BOTTOM, 2, SIZE, 3)


def mask(img):
    # Ignore Lanczos halos around the antialiased cutouts.
    diff = np.abs(img.astype(float) - ImageColor.getrgb(MAT))
    binary = ndi.binary_closing(diff.max(axis=-1) > 15, iterations=2)
    labels, _ = ndi.label(binary)
    keep = np.bincount(labels.ravel()) >= 20
    keep[0] = False
    return ndi.binary_fill_holes(keep[labels])


def measure(real, rig):
    def top(m):
        return np.where(m.sum(axis=1) >= 6)[0][0]

    return {
        "iou": float((real & rig).sum() / (real | rig).sum()),
        "top_above_video_H": float((top(real) - top(rig)) / HEIGHT),
        "area_ratio": float(rig.sum() / real.sum()),
    }


def review(before, after, output):
    if output.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Write review material outside the checkout")
    old, new = panels(before), panels(after)
    if not np.array_equal(old[:, :, 0], new[:, :, 0]):
        raise ValueError("Mismatched source frames or registration")
    output.mkdir(parents=True, exist_ok=True)
    width, height = 326, BOTTOM + 70
    sheet = Image.new("RGB", (width * 4, height * 3 + 150), PAPER)
    draw = ImageDraw.Draw(sheet)
    text(draw, 19, 30, "Chin scratch    /    Matched outlines", 24, INK, True)
    text(draw, 19, 67, "Video", 18, REAL, True)
    text(draw, 116, 67, "Incumbent", 18, OLD, True)
    text(draw, 252, 67, "Candidate", 18, MODEL, True)
    text(
        draw, 440, 67, "Shared camera and scale    /    Area above the perch", 17, MUTED
    )
    rows = []
    for i, fraction in enumerate(DEFAULT_FRACTIONS):
        t = round(300 * fraction) / 60
        real, a, b = (mask(tile) for tile in (old[i, :, 0], old[i, :, 1], new[i, :, 1]))
        left, right = measure(real, a), measure(real, b)
        rows.append({"time_s": t, "before": left, "after": right})
        rgb = np.full((BOTTOM, SIZE, 3), 255, np.uint8)
        rgb[real] = (218, 236, 231)
        for m, color in ((real, REAL), (a, OLD), (b, MODEL)):
            rgb[m ^ ndi.binary_erosion(m, iterations=2)] = ImageColor.getrgb(color)
        x, y = i % 4 * width + 19, i // 4 * height + 90
        sheet.paste(Image.fromarray(rgb), (x, y))
        text(draw, x + 6, y + 16, f"{i + 1:02}   {t:.2f} s", 14, INK, True)
        for j, (item, color) in enumerate(((left, OLD), (right, MODEL))):
            label = f"{item['iou']:.2f}   {item['top_above_video_H']:+.2f} H"
            text(draw, x + 4 + j * 148, y + BOTTOM + 23, label, 16, color, True)
    text(
        draw,
        19,
        sheet.height - 39,
        "Per frame    /    Overlap (IoU) and top height relative to video. Positive is higher. The beak or a blurred wing can be highest.",
        17,
        MUTED,
    )
    sheet.save(output / "silhouettes.png")
    (output / "silhouettes.json").write_text(json.dumps(rows, indent=2) + "\n")
    for k in ("before", "after"):
        print(k, {m: round(np.mean([r[k][m] for r in rows]), 4) for m in left})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("before", "after", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    review(args.before, args.after, args.output)
