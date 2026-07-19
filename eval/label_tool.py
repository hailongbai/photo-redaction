#!/usr/bin/env python3
"""Interactive ground-truth labeler for the redaction eval harness — USER-RUN.

╔══════════════════════════════════════════════════════════════════════════════╗
║ THIS TOOL OPENS PATIENT IMAGES. RUN IT YOURSELF, LOCALLY. The agent (Claude)  ║
║ must NEVER run it — image pixels in model context = PHI sent to a cloud API.  ║
╚══════════════════════════════════════════════════════════════════════════════╝

Opens each image and lets you click the eye landmarks the pipeline is scored
against, writing eval/gt/<stem>.json in the schema eval/metrics.py expects.
Coordinates are stored in EXIF-oriented space to match redact_eyes.py (which
applies EXIF orientation before detection).

Per face, left-click in this order, then press ENTER in the image window:
    1) box top-left      2) box bottom-right
    then, per visible eye (frontal = 2 eyes, profile = 1):
    3) outer canthus   4) upper-lid apex   5) inner canthus   6) lower-lid apex
After ENTER you'll be asked in the terminal whether the image has another face.
(Backspace/right-click undoes the last click; the counts must be box=2 + 4*eyes.)

Usage:  python eval/label_tool.py data/01/*.png [--outdir eval/gt] [--force]
"""
from __future__ import annotations

import argparse
import glob as globmod
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

SKILL = Path(__file__).resolve().parent.parent


def label_image(path: Path) -> dict:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    arr = np.asarray(im)
    faces: list = []
    while True:
        fig, ax = plt.subplots(figsize=(11, 11 * h / max(w, 1)))
        ax.imshow(arr)
        ax.set_title(f"{path.name} — face {len(faces) + 1}: box TL, box BR, then "
                     f"4 pts/eye (outer, upper, inner, lower). ENTER when done.")
        pts = plt.ginput(n=-1, timeout=0, show_clicks=True)
        plt.close(fig)
        if len(pts) < 6 or (len(pts) - 2) % 4 != 0:
            print(f"  got {len(pts)} points; need box(2) + 4*eyes — retrying this face")
            continue
        (bx1, by1), (bx2, by2) = pts[0], pts[1]
        box = [min(bx1, bx2), min(by1, by2), max(bx1, bx2), max(by1, by2)]
        eyes = []
        for i in range(2, len(pts), 4):
            o, u, inn, lo = pts[i:i + 4]
            eyes.append({"outer": list(o), "upper": list(u), "inner": list(inn), "lower": list(lo)})
        faces.append({
            "box": [round(v, 1) for v in box],
            "eyes": [{k: [round(c, 1) for c in v] for k, v in e.items()} for e in eyes],
        })
        if input("  another face in this image? [y/N] ").strip().lower() != "y":
            break
    return {"image": str(path), "width": w, "height": h, "faces": faces}


def collect(patterns: list) -> list:
    out: list = []
    for pat in patterns:
        out += [Path(p) for p in globmod.glob(pat)]
    return sorted(set(out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Label eye ground truth for eval (USER-RUN — opens images).")
    ap.add_argument("images", nargs="+", help="image files, dirs, or globs")
    ap.add_argument("--outdir", type=Path, default=SKILL / "eval" / "gt")
    ap.add_argument("--force", action="store_true", help="re-label images that already have GT")
    args = ap.parse_args(argv)

    args.outdir.mkdir(parents=True, exist_ok=True)
    paths = collect(args.images)
    if not paths:
        print("no images matched", file=sys.stderr)
        return 1
    print(f"Labeling {len(paths)} image(s) -> {args.outdir}")
    print("Press ENTER in the image window when a face's points are complete.\n")
    for path in paths:
        gt_path = args.outdir / f"{path.stem}.json"
        if gt_path.exists() and not args.force:
            print(f"skip {path.name} (already labeled; --force to redo)")
            continue
        gt = label_image(path)
        gt_path.write_text(json.dumps(gt, indent=2) + "\n")
        print(f"saved {gt_path.name}  ({len(gt['faces'])} face(s), "
              f"{sum(len(f['eyes']) for f in gt['faces'])} eye(s))\n")
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
