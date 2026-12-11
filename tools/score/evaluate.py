"""Runs the three judges on the page and combines them: score.py (likeness by pixels), vlm_score.py (likeness by a VLM), appeal.py (does a person find it natural or gross).
combined = 0.4 pixels + 0.3 VLM likeness + 0.3 appeal; a result with gross = true is not acceptable whatever its combined score.
Writes <out>/eval.json. usage: python3 evaluate.py [--html ../../index.html] [--out out]"""
import argparse, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--html", default=str(HERE.parents[1] / "index.html")); ap.add_argument("--out", default=str(HERE / "out")); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for s, args in (("score.py", ["--html", a.html]), ("vlm_score.py", []), ("appeal.py", ["--html", a.html])):
        subprocess.run([sys.executable, str(HERE / s), *args, "--out", str(out)], check=True)
    px = json.loads((out / "score.json").read_text())["total"]; vl = json.loads((out / "vlm.json").read_text())["total"]; ap_ = json.loads((out / "appeal.json").read_text())
    res = {"combined": round(0.4 * px + 0.3 * vl + 0.3 * ap_["score"], 1), "pixels": px, "vlm": vl, "appeal": ap_["score"], "gross": ap_["gross"]}
    (out / "eval.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res))
