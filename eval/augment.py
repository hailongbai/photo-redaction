#!/usr/bin/env python3
"""Augment the labeled corpus to stress-test the pipeline (Phase 2, Lever 6).

For every GT image, emit geometric + photometric variants with the ground-truth
landmarks transformed in lockstep, so run_eval can score hard cases (rotation,
scale, JPEG loss, brightness, gamma) where detector configs actually differ.

Outputs land under eval/tmp/ (gitignored, mode 0700) — **augmented copies of
patient photos are PHI**; delete eval/tmp/ after an eval session. This script
processes images in its own process; it never prints pixels. The agent may drive
it via the CLI (like redact_eyes.py) and read only its text summary.

Usage:  python eval/augment.py                 # augment eval/gt/*.json
        python eval/run_eval.py --gt-dir eval/tmp/aug_gt   # then score the variants
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

SKILL = Path(__file__).resolve().parent.parent
REPO_ROOT = SKILL  # skill files sit at the repo root in this standalone package

# (kind, param) — param is the angle / scale / quality / factor; None for hflip.
AUGS = (
    [("rotate", a) for a in (-45, -30, -15, -5, 5, 15, 30, 45)]
    + [("scale", s) for s in (0.5, 0.75, 2.0)]
    + [("hflip", None)]
    + [("jpeg", q) for q in (95, 75, 50)]
    + [("brightness", b) for b in (0.7, 1.3)]
    + [("gamma", g) for g in (0.6, 1.6)]
)


def _resolve(img: str) -> str:
    if Path(img).exists():
        return img
    alt = REPO_ROOT / img
    return str(alt) if alt.exists() else img


def _rot_matrix(w: int, h: int, angle: float):
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += (nw - w) / 2.0
    M[1, 2] += (nh - h) / 2.0
    return M, nw, nh


def out_size(aug: tuple, w: int, h: int) -> tuple:
    kind, p = aug
    if kind == "rotate":
        _, nw, nh = _rot_matrix(w, h, p)
        return (nw, nh)
    if kind == "scale":
        return (round(w * p), round(h * p))
    return (w, h)  # hflip / photometric keep the canvas


def coord_transform(aug: tuple, w: int, h: int):
    """Return f([x, y]) -> [x', y'] matching this augmentation's image warp."""
    kind, p = aug
    if kind == "rotate":
        M, _, _ = _rot_matrix(w, h, p)
        return lambda pt: [M[0, 0] * pt[0] + M[0, 1] * pt[1] + M[0, 2],
                           M[1, 0] * pt[0] + M[1, 1] * pt[1] + M[1, 2]]
    if kind == "scale":
        return lambda pt: [pt[0] * p, pt[1] * p]
    if kind == "hflip":
        return lambda pt: [w - 1 - pt[0], pt[1]]  # matches img[:, ::-1]
    return lambda pt: [pt[0], pt[1]]  # jpeg / brightness / gamma: coords unchanged


def apply_image(arr: np.ndarray, aug: tuple) -> np.ndarray:
    kind, p = aug
    h, w = arr.shape[:2]
    if kind == "rotate":
        M, nw, nh = _rot_matrix(w, h, p)
        return cv2.warpAffine(arr, M, (nw, nh), borderValue=(128, 128, 128))
    if kind == "scale":
        interp = cv2.INTER_AREA if p < 1 else cv2.INTER_LINEAR
        return cv2.resize(arr, (round(w * p), round(h * p)), interpolation=interp)
    if kind == "hflip":
        return arr[:, ::-1].copy()
    if kind == "brightness":
        return np.clip(arr.astype(np.float32) * p, 0, 255).astype(np.uint8)
    if kind == "gamma":
        return np.clip(((arr / 255.0) ** p) * 255.0, 0, 255).astype(np.uint8)
    return arr  # jpeg: pixels unchanged; loss happens at save time


def _round_pt(pt):
    return [round(pt[0], 1), round(pt[1], 1)]


def transform_gt(gt: dict, aug: tuple) -> dict:
    w, h = gt["width"], gt["height"]
    tf = coord_transform(aug, w, h)
    nw, nh = out_size(aug, w, h)
    faces = []
    for f in gt["faces"]:
        x1, y1, x2, y2 = f["box"]
        corners = [tf([x1, y1]), tf([x2, y1]), tf([x2, y2]), tf([x1, y2])]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        eyes = [{k: _round_pt(tf(v)) for k, v in e.items()} for e in f["eyes"]]
        faces.append({"box": [round(min(xs), 1), round(min(ys), 1),
                              round(max(xs), 1), round(max(ys), 1)], "eyes": eyes})
    return {"width": nw, "height": nh, "faces": faces}


def _aug_name(aug: tuple) -> str:
    kind, p = aug
    return kind if p is None else f"{kind}{p}"


def augment_all(gt_files: list, img_dir: Path, gt_dir: Path) -> int:
    for d in (img_dir, gt_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        os.chmod(d, 0o700)
    n = 0
    for gtf in gt_files:
        gt = json.loads(gtf.read_text())
        im = ImageOps.exif_transpose(Image.open(_resolve(gt["image"]))).convert("RGB")
        arr = np.asarray(im)
        stem = Path(gt["image"]).stem
        for aug in AUGS:
            name = f"{stem}__{_aug_name(aug)}"
            ext = "jpg" if aug[0] == "jpeg" else "png"
            ipath = img_dir / f"{name}.{ext}"
            out = Image.fromarray(apply_image(arr, aug))
            if aug[0] == "jpeg":
                out.save(ipath, "JPEG", quality=aug[1])
            else:
                out.save(ipath, "PNG")
            ngt = transform_gt(gt, aug)
            ngt["image"] = str(ipath.resolve())
            (gt_dir / f"{name}.json").write_text(json.dumps(ngt) + "\n")
            n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Augment labeled corpus for eval stress-testing.")
    ap.add_argument("--gt-dir", type=Path, default=SKILL / "eval" / "gt")
    ap.add_argument("--out", type=Path, default=SKILL / "eval" / "tmp")
    args = ap.parse_args(argv)

    gt_files = sorted(args.gt_dir.glob("*.json"))
    if not gt_files:
        print(f"no GT in {args.gt_dir} — run label_tool.py first", file=sys.stderr)
        return 1
    n = augment_all(gt_files, args.out / "aug", args.out / "aug_gt")
    print(f"wrote {n} augmented variants of {len(gt_files)} images -> {args.out}/aug "
          f"(+ GT -> {args.out}/aug_gt).  PHI — delete {args.out} after scoring.")
    print(f"score them: python {Path(__file__).parent.name}/run_eval.py --gt-dir {args.out}/aug_gt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
