"""Runs score.py, then prepares the inputs for a vision judge without calling codex:
out/vlm-<view>.png pairs (vlm_score.pair) and out/appeal.png (appeal.shots).
usage: python3 judge_prep.py --out out/<run> [--html ../../index.html]"""
import asyncio, argparse, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score, vlm_score, appeal
ap = argparse.ArgumentParser(); ap.add_argument("--html", default=str(HERE.parents[1] / "index.html")); ap.add_argument("--out", required=True)
ap.add_argument("--skip-score", action="store_true"); ap.add_argument("--appeal-only", action="store_true"); a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
if not (a.skip_score or a.appeal_only):
    subprocess.run([sys.executable, str(HERE / "score.py"), "--html", a.html, "--out", str(out)], check=True)
if not a.appeal_only:
    for n in vlm_score.VIEWS: vlm_score.pair(out, n)
html = score.prep(Path(a.html).read_text(encoding="utf-8")).replace("window.__fn={", "window.__THREE=THREE;window.__fn={headG,bird,", 1)
asyncio.run(appeal.shots(html)).save(out / "appeal.png")
print("ready", out)
