"""Pure-geometry metric helpers for the redaction eval harness.

Everything here operates on COORDINATE polygons/boxes — ground-truth eye quads
(from labeling) and mask polygons (from the pipeline audit) — rasterized only as
geometry. No image pixels are read, so the agent never touches PHI while scoring.

Ground-truth (`eval/gt/<stem>.json`, written by label_tool.py):
    {
      "image": "data/01/Photo01.png", "width": W, "height": H,
      "faces": [
        {"box": [x1,y1,x2,y2],
         "eyes": [{"outer":[x,y], "upper":[x,y], "inner":[x,y], "lower":[x,y]}, ...]}
      ]
    }
An eye quad is [outer, upper, inner, lower] — a 4-gon approximating the palpebral
fissure. Coverage = fraction of that quad's area covered by the union of masks.
"""
from __future__ import annotations

import cv2
import numpy as np

COVERAGE_MIN = 0.995  # per-eye coverage gate on auto-passed faces
# Under-mask == an auto-passed eye that fails the coverage gate. Aligned with
# COVERAGE_MIN (not 1.0) so sub-pixel rasterization noise on an essentially-covered
# eye isn't miscounted as a breach; real misses (profile band on one eye) sit far below.
UNDER_MASK_MIN = COVERAGE_MIN


def eye_quad(eye: dict) -> list:
    """The palpebral quad for a labeled eye, in click order."""
    return [eye["outer"], eye["upper"], eye["inner"], eye["lower"]]


def _raster(polys: list, shape: tuple[int, int]) -> np.ndarray:
    """Boolean HxW mask of the union of integer-rounded polygons."""
    m = np.zeros(shape, np.uint8)
    for p in polys:
        pts = np.round(np.asarray(p, dtype=np.float64)).astype(np.int32)
        cv2.fillPoly(m, [pts], 255)
    return m > 0


def coverage(eye_poly: list, mask_polys: list, shape: tuple[int, int]) -> float:
    """Fraction of the GT eye polygon covered by the union of mask polygons."""
    eye = _raster([eye_poly], shape)
    area = int(eye.sum())
    if area == 0:
        return 0.0  # degenerate label — cannot be considered covered
    if not mask_polys:
        return 0.0
    return float((eye & _raster(mask_polys, shape)).sum()) / area


def is_under_masked(eye_polys: list, mask_polys: list, shape: tuple[int, int],
                    thresh: float = UNDER_MASK_MIN) -> bool:
    """True if ANY GT eye is less than `thresh` covered — the headline safety
    check on auto-passed images (a genuinely uncovered palpebral pixel)."""
    return any(coverage(e, mask_polys, shape) < thresh for e in eye_polys)


def iou(a: list, b: list) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(inter / (area_a + area_b - inter))


def match_faces(gt_boxes: list, det_boxes: list, thr: float = 0.3) -> dict:
    """Greedy GT→detection matching by IoU (highest first). Returns
    {gt_index: det_index or None}; None means the GT face was not detected."""
    pairs = sorted(
        ((iou(g, d), gi, di) for gi, g in enumerate(gt_boxes) for di, d in enumerate(det_boxes)),
        reverse=True,
    )
    out: dict = {gi: None for gi in range(len(gt_boxes))}
    used_det: set = set()
    for score, gi, di in pairs:
        if score < thr:
            break
        if out[gi] is None and di not in used_det:
            out[gi] = di
            used_det.add(di)
    return out
