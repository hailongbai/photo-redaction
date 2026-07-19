#!/usr/bin/env python3
"""redact_eyes.py — mask the eye region of every face in patient photos.

Writes NEW files with the redaction burned into the pixels and all metadata
stripped; originals are never modified. Fails closed: if no face is found, or
detection confidence is low, or any check fails, the image is routed to human
review and NO output is written — an unredacted image is never silently
returned.

COMPLIANCE SCOPE (demo/PoC — read this): eye masking REDUCES casual
identifiability. It does NOT de-identify. Full-face photographic images and
any comparable images are themselves a HIPAA Safe Harbor identifier
(45 CFR 164.514(b)(2)(i)(Q)); masking eyes removes none of that status, and
journals following ICMJE guidance do not accept eye bars as sufficient
anonymization. Outputs remain PHI. The 'blur' and 'pixelate' modes are WEAKER
than the default opaque 'bar': Gaussian blur is partially invertible by
deconvolution and pixelation by learned super-resolution, so both can leak
periocular identity. The 'bar' is the only mode recommended for sharing;
'blur'/'pixelate' exist for demo comparison only.

Runs fully locally on CPU. The only network I/O in this skill lives in
setup_models.py (one-time, weights-inbound only).
"""

from __future__ import annotations

import argparse
import glob as globmod
import hashlib
import io
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_clean  # noqa: E402  (stdlib-only sibling module)

__version__ = "0.2.0"

SKILL_DIR = Path(__file__).resolve().parent
MODELS_DIR = SKILL_DIR / "models"
MANIFEST_PATH = MODELS_DIR / "MANIFEST.json"

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"

# Per-detector score gates (scales are NOT comparable across detectors).
#   suspicion: anything at/above is recorded; below candidate it forces review
#   candidate: at/above gets a mask computed
#   auto:      every face must reach this for the image to auto-pass
STRICTNESS = {
    "standard": {"scrfd": (0.15, 0.30, 0.62), "yunet": (0.40, 0.55, 0.80)},
    "high": {"scrfd": (0.15, 0.30, 0.70), "yunet": (0.40, 0.55, 0.85)},
}

BURNIN_MIN_MEAN_DIFF = 5.0  # uint8 mean |out-in| inside each mask, per face
MIN_FACE_PX = 40            # smaller face boxes get band-mask + review
MAX_ROLL_DEG = 40.0         # frontal faces rolled past this -> review (fail closed)
NMS_IOU = 0.4
MERGE_IOU = 0.45

# Large-frame tiled detection: a native face that shrinks below the detector
# floor at the 640/1280 letterbox passes is recovered by sweeping the frame with
# native-resolution 640-crops (the model's native input size — no rescale).
TILE_TRIGGER = 1536        # only frames with a long side above this are tiled
TILE_SIZE = 640            # == det_10g native input; tiles run at scale 1.0
TILE_OVERLAP = 256         # faces up to this size land whole in >=1 tile

EXIT_OK, EXIT_REVIEW, EXIT_INPUT, EXIT_ENV, EXIT_VERIFY = 0, 2, 3, 4, 5
SEVERITY = {EXIT_VERIFY: 4, EXIT_ENV: 3, EXIT_INPUT: 2, EXIT_REVIEW: 1, EXIT_OK: 0}


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------

@dataclass
class Detection:
    detector: str
    score: float
    bbox: np.ndarray          # (4,) x1 y1 x2 y2, full-res px
    kps: np.ndarray           # (5, 2) eye, eye, nose, mouth, mouth
    via_clahe: bool = False    # found only via the CLAHE retry -> forces review

    @property
    def w(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def h(self) -> float:
        return float(self.bbox[3] - self.bbox[1])


class SCRFDDetector:
    """SCRFD det_10g via onnxruntime, in-house decode (no insightface pkg).

    Anchor-free head: strides 8/16/32, two anchors per cell, distance-to-bbox
    plus 5-keypoint offsets, all in input-scale pixels.
    """

    name = "scrfd"
    STRIDES = (8, 16, 32)

    def __init__(self, model_path: Path):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        # det_10g.onnx bakes 640-input output shapes into its graph metadata;
        # larger letterboxes are functionally fine but trip ORT shape warnings.
        so.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(model_path), so, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, rgb: np.ndarray, input_size: int, min_score: float) -> list[Detection]:
        h, w = rgb.shape[:2]
        scale = input_size / max(h, w)
        nw, nh = round(w * scale), round(h * scale)
        canvas = np.zeros((input_size, input_size, 3), dtype=np.float32)
        canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = ((canvas - 127.5) / 128.0).transpose(2, 0, 1)[None]

        outputs = self.session.run(None, {self.input_name: blob})
        by_shape = {(o.shape[0], o.shape[1]): o for o in outputs}

        dets: list[Detection] = []
        for stride in self.STRIDES:
            side = input_size // stride
            n = side * side * 2
            scores = by_shape[(n, 1)].reshape(-1)
            bbox_d = by_shape[(n, 4)]
            kps_d = by_shape[(n, 10)]

            keep = scores >= min_score
            if not keep.any():
                continue
            idx = np.flatnonzero(keep)

            xv, yv = np.meshgrid(np.arange(side), np.arange(side))
            centers = np.stack([xv, yv], -1).astype(np.float32).reshape(-1, 2) * stride
            centers = np.repeat(centers, 2, axis=0)[idx]

            bd, kd = bbox_d[idx], kps_d[idx]
            x1 = centers[:, 0] - bd[:, 0] * stride
            y1 = centers[:, 1] - bd[:, 1] * stride
            x2 = centers[:, 0] + bd[:, 2] * stride
            y2 = centers[:, 1] + bd[:, 3] * stride
            kx = centers[:, 0:1] + kd[:, 0::2] * stride
            ky = centers[:, 1:2] + kd[:, 1::2] * stride

            for i in range(len(idx)):
                dets.append(
                    Detection(
                        detector=self.name,
                        score=float(scores[idx[i]]),
                        bbox=np.array([x1[i], y1[i], x2[i], y2[i]]) / scale,
                        kps=np.stack([kx[i], ky[i]], axis=1) / scale,
                    )
                )
        return _nms(dets, NMS_IOU)

    def run(self, rgb: np.ndarray, min_score: float, tiling: bool = False) -> list[Detection]:
        """SCRFD multi-scale strategy: 640, then 1280 when the frame is large or
        the first pass found nothing, plus an optional native-640 tile sweep."""
        dets = self.detect(rgb, 640, min_score)
        if max(rgb.shape[:2]) > 1000 or not dets:
            dets = _nms(dets + self.detect(rgb, 1280, min_score), MERGE_IOU)
        if tiling and max(rgb.shape[:2]) > TILE_TRIGGER:
            dets = _nms(dets + _tiled_detection(self, rgb, min_score), MERGE_IOU)
        return dets


class YuNetDetector:
    """YuNet (opencv_zoo, MIT) via cv2.FaceDetectorYN — the union partner and the
    sole detector in the permissive-license `--detectors yunet` mode. Full-frame
    single pass, long side capped at 1280; emits a box + 5 landmarks in the same
    (eye, eye, nose, mouth, mouth) order as SCRFD. Does not tile."""

    name = "yunet"
    CAP = 1280

    def __init__(self, model_path: Path):
        # input size is a placeholder; setInputSize() fixes it per frame.
        self._det = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), 0.4, 0.3, 5000)

    def run(self, rgb: np.ndarray, min_score: float, tiling: bool = False) -> list[Detection]:
        h, w = rgb.shape[:2]
        scale = min(1.0, self.CAP / max(h, w))
        rw, rh = round(w * scale), round(h * scale)
        img = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else rgb
        bgr = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR)
        self._det.setInputSize((rw, rh))
        self._det.setScoreThreshold(float(min_score))
        _retval, faces = self._det.detect(bgr)
        dets: list[Detection] = []
        if faces is None:
            return dets
        for f in faces:
            score = float(f[14])
            if score < min_score:
                continue
            x, y, bw, bh = (float(v) / scale for v in f[0:4])
            kps = np.asarray(f[4:14], dtype=np.float64).reshape(5, 2) / scale
            dets.append(Detection(self.name, score, np.array([x, y, x + bw, y + bh]), kps))
        return dets


class MeshRefiner:
    """MediaPipe Face Landmarker (Apache-2.0) — canthus/lid refinement on
    frontal/oblique faces only. Never a recall gate: it only sharpens the mask on
    a face SCRFD already found, and every use is cross-checked against SCRFD's eye
    keypoints (drift ⇒ 5-point fallback). Never consulted on profiles."""

    OUTER = (33, 263)                 # outer canthi (right, left)
    INNER = (133, 362)                # inner canthi
    LIDS = (159, 145, 386, 374)       # R upper/lower, L upper/lower lid apex
    EYE_IDX = OUTER + INNER + LIDS

    def __init__(self, task_path: Path):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._lm = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mpp.BaseOptions(model_asset_path=str(task_path)),
                num_faces=1, running_mode=vision.RunningMode.IMAGE))

    def landmarks(self, rgb: np.ndarray, det: Detection) -> dict | None:
        """Eye landmarks in FULL-RES px from an upscaled (+35%) crop of det's box,
        or None if the landmarker finds no face in the crop."""
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = det.bbox
        bw, bh = det.w, det.h
        cx1, cy1 = max(0, int(x1 - 0.35 * bw)), max(0, int(y1 - 0.35 * bh))
        cx2, cy2 = min(w, int(x2 + 0.35 * bw)), min(h, int(y2 + 0.35 * bh))
        crop = rgb[cy1:cy2, cx1:cx2]
        ch, cw = crop.shape[:2]
        if ch < 16 or cw < 16:
            return None
        up = 256.0 / max(ch, cw)
        if up > 1.0:
            crop = cv2.resize(crop, (round(cw * up), round(ch * up)),
                              interpolation=cv2.INTER_LINEAR)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(crop))
        res = self._lm.detect(image)
        if not res.face_landmarks:
            return None
        lm = res.face_landmarks[0]
        # landmark coords are normalized [0,1] over the crop -> map with crop dims
        return {i: np.array([cx1 + lm[i].x * cw, cy1 + lm[i].y * ch]) for i in self.EYE_IDX}


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(inter / (area_a + area_b - inter))


def _nms(dets: list[Detection], iou_thr: float) -> list[Detection]:
    dets = sorted(dets, key=lambda d: d.score, reverse=True)
    kept: list[Detection] = []
    for d in dets:
        if all(_iou(d.bbox, k.bbox) < iou_thr for k in kept):
            kept.append(d)
    return kept


def _tile_origins(extent: int, tile: int, stride: int) -> list[int]:
    """Tile start offsets covering [0, extent]; the last tile is clamped flush to
    the far edge so every interior tile is exactly `tile` px wide/tall."""
    if extent <= tile:
        return [0]
    origins = list(range(0, extent - tile + 1, stride))
    if origins[-1] != extent - tile:
        origins.append(extent - tile)
    return origins


def _tiled_detection(detector: SCRFDDetector, rgb: np.ndarray, min_score: float) -> list[Detection]:
    """Sweep a large frame with native-resolution 640 tiles; map each tile's
    detections back to full-frame pixels by adding the tile origin."""
    h, w = rgb.shape[:2]
    stride = TILE_SIZE - TILE_OVERLAP
    dets: list[Detection] = []
    for y0 in _tile_origins(h, TILE_SIZE, stride):
        for x0 in _tile_origins(w, TILE_SIZE, stride):
            tile = np.ascontiguousarray(rgb[y0:y0 + TILE_SIZE, x0:x0 + TILE_SIZE])
            off_box = np.array([x0, y0, x0, y0], dtype=np.float64)
            off_kp = np.array([x0, y0], dtype=np.float64)
            for d in detector.detect(tile, TILE_SIZE, min_score):
                d.bbox = d.bbox + off_box
                d.kps = d.kps + off_kp
                dets.append(d)
    return dets


def _unflip(d: Detection, width: int) -> None:
    """Map a detection found in a horizontally-flipped image back to the original
    (x -> width - x on the box and every keypoint; y unchanged). In-place."""
    x1, y1, x2, y2 = d.bbox
    d.bbox = np.array([width - x2, y1, width - x1, y2])
    kps = d.kps.copy()
    kps[:, 0] = width - kps[:, 0]
    d.kps = kps


def _clahe(rgb: np.ndarray) -> np.ndarray:
    """Contrast-limited adaptive histogram equalization on the L channel — a
    detection-only enhancement for low-light frames (output pixels never use it)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def run_detection(detectors: list, rgb: np.ndarray, thresholds: dict,
                  tiling: bool = False, tta: bool = False) -> list[Detection]:
    """Run every requested detector's own multi-scale strategy and merge the
    union at MERGE_IOU. Each detector filters at its own suspicion threshold;
    scores are NOT comparable across detectors (gate() re-keys per detector).
    On a cross-detector overlap the higher-scoring detection's box+keypoints are
    kept (NMS by score).

    With `tta` (opt-in): also detect on a horizontally-flipped copy and merge
    (recovers orientation-biased misses; the flipped pass never tiles). If that
    still yields nothing, retry once on a CLAHE-enhanced copy as a low-light
    fallback — any face found only that way is marked `via_clahe` (forces
    review, since the mask rests on enhanced detection over unenhanced pixels)."""
    def union(image: np.ndarray, tile: bool) -> list[Detection]:
        out: list[Detection] = []
        for det in detectors:
            out += det.run(image, thresholds[det.name][0], tile)
        return out

    dets = union(rgb, tiling)
    if tta:
        width = rgb.shape[1]
        for d in union(np.ascontiguousarray(rgb[:, ::-1]), False):
            _unflip(d, width)
            dets.append(d)
    dets = _nms(dets, MERGE_IOU)
    if tta and not dets:  # low-light zero-candidate fallback
        for d in union(_clahe(rgb), False):
            d.via_clahe = True
            dets.append(d)
        dets = _nms(dets, MERGE_IOU)
    return dets


# --------------------------------------------------------------------------
# Mask geometry
# --------------------------------------------------------------------------

@dataclass
class MaskGeom:
    kind: str                  # "fivept" | "profile" | "band"
    polygon: np.ndarray        # (4, 2) float, full-res px (pre-clip)
    clip: tuple[float, float, float, float]  # x1 y1 x2 y2 raster clip rect
    angle_deg: float
    height: float              # bar height in px (drives blur/pixelate params)
    flags: list[str] = field(default_factory=list)


def _rect_polygon(center: np.ndarray, u: np.ndarray, length: float, height: float) -> np.ndarray:
    n = np.array([-u[1], u[0]])
    hl, hh = u * (length / 2.0), n * (height / 2.0)
    return np.array([center - hl - hh, center + hl - hh, center + hl + hh, center - hl + hh])


def classify_pose(det: Detection) -> str:
    # A *true* profile collapses the occluded eye's keypoint toward the nose
    # bridge, so the two eye points sit close together (small IPD vs box width).
    # That is the ONLY profile signal: it cleanly separates real profiles
    # (measured IPD/box ≈ 0.05) from oblique/three-quarter faces where BOTH eyes
    # are visible (≈ 0.3–0.5). An earlier nose-offset test mis-fired on rolled
    # obliques → the one-eye band → an auto-pass under-mask of the second eye;
    # when both eyes are distinct we mask both (over-mask, fail closed).
    ipd = float(np.linalg.norm(det.kps[1] - det.kps[0]))
    return "profile" if ipd < max(1.0, 0.18 * det.w) else "frontal"


def mask_for_face(det: Detection, img_w: int, img_h: int, padding: float,
                  refiner=None, rgb: np.ndarray | None = None) -> tuple[MaskGeom, list[str]]:
    """Returns (geometry, sanity_failures). Sanity failure ⇒ band + review.
    When `refiner` and `rgb` are given, frontal faces try mesh refinement first,
    falling back to the 5-point geometry on no-face-in-crop or SCRFD disagreement."""
    x1, y1, x2, y2 = det.bbox
    bw, bh = det.w, det.h
    sanity: list[str] = []

    if min(bw, bh) < MIN_FACE_PX:
        return _band(det, img_w, img_h, ["tiny_face"]), ["tiny_face"]

    for i in (0, 1):
        ex, ey = det.kps[i]
        if not (x1 - 0.10 * bw <= ex <= x2 + 0.10 * bw):
            sanity.append(f"eye{i}_outside_box_x")
        if not (y1 + 0.10 * bh <= ey <= y1 + 0.60 * bh):
            sanity.append(f"eye{i}_outside_band_y")
    if sanity:
        return _band(det, img_w, img_h, sanity), sanity

    pose = classify_pose(det)
    if pose == "frontal":
        geom = None
        if refiner is not None and rgb is not None:
            geom = _frontal_mesh(det, refiner, rgb, padding)  # None ⇒ 5-pt fallback
        if geom is None:
            geom = _frontal_fivept(det, padding)
            ipd = float(np.linalg.norm(det.kps[1] - det.kps[0]))
            if ipd > 0.65 * bw:
                sanity.append("ipd_implausibly_wide")
                return _band(det, img_w, img_h, sanity), sanity
    else:
        geom = _profile_band(det)
        if geom is None:
            sanity.append("steep_profile_angle")
            return _band(det, img_w, img_h, sanity), sanity

    # Extreme head roll on a frontal/oblique face: the rotated-rect mask can clip an
    # eye edge (the fivept geometry degrades past ~40°). Fail closed -> review.
    if pose == "frontal" and abs(geom.angle_deg) > MAX_ROLL_DEG:
        geom.flags.append("high_roll")

    clip = (x1 - 0.25 * bw, y1 - 0.25 * bh, x2 + 0.25 * bw, y2 + 0.25 * bh)
    geom.clip = (
        max(0.0, clip[0]), max(0.0, clip[1]),
        min(float(img_w), clip[2]), min(float(img_h), clip[3]),
    )
    return geom, []


def _frontal_fivept(det: Detection, padding: float) -> MaskGeom:
    e0, e1 = det.kps[0], det.kps[1]
    if e0[0] > e1[0]:
        e0, e1 = e1, e0
    ipd = float(np.linalg.norm(e1 - e0))
    theta = math.atan2(e1[1] - e0[1], e1[0] - e0[0])
    u = np.array([math.cos(theta), math.sin(theta)])
    center = (e0 + e1) / 2.0

    length = 1.45 * ipd * (1.0 + 2.0 * padding)   # canthal span ≈ 1.45×IPD
    height = float(np.clip(0.50 * ipd, 0.14 * det.h, 0.30 * det.h))

    flags = []
    floor_len = 0.65 * det.w
    if length < floor_len:
        if floor_len / length > 1.6:
            flags.append("floor_growth")
        length = floor_len

    poly = _rect_polygon(center, u, length, height)
    return MaskGeom("fivept", poly, (0, 0, 0, 0), math.degrees(theta), height, flags)


def _mesh_crosscheck(centers: list, scrfd_eyes: list, box_w: float) -> bool:
    """True iff both mesh eye centers sit within 0.12*box_w of an SCRFD eye
    keypoint (matched by x-order). Guards against mesh drift on hard faces."""
    tol = 0.12 * box_w
    m = sorted(centers, key=lambda p: p[0])
    s = sorted(scrfd_eyes, key=lambda p: p[0])
    return all(float(np.linalg.norm(mi - si)) <= tol for mi, si in zip(m, s))


def _frontal_mesh(det: Detection, refiner, rgb: np.ndarray, padding: float) -> MaskGeom | None:
    """Refined frontal mask from MediaPipe outer canthi + lid apexes. Returns None
    (⇒ 5-point fallback) when no face is found in the crop or the mesh eye centers
    disagree with SCRFD's."""
    lm = refiner.landmarks(rgb, det)
    if lm is None:
        return None
    r_out, l_out, r_in, l_in = lm[33], lm[263], lm[133], lm[362]
    r_center, l_center = (r_out + r_in) / 2.0, (l_out + l_in) / 2.0
    if not _mesh_crosscheck([r_center, l_center], [det.kps[0], det.kps[1]], det.w):
        return None

    e0, e1 = (r_out, l_out) if r_out[0] <= l_out[0] else (l_out, r_out)
    span = float(np.linalg.norm(e1 - e0))
    theta = math.atan2(e1[1] - e0[1], e1[0] - e0[0])
    u = np.array([math.cos(theta), math.sin(theta)])
    center = (e0 + e1) / 2.0
    ipd = float(np.linalg.norm(l_center - r_center))
    palpebral = max(float(np.linalg.norm(lm[159] - lm[145])),
                    float(np.linalg.norm(lm[386] - lm[374])))

    length = span * (1.0 + 2.0 * padding)
    height = float(np.clip(max(3.2 * palpebral, 0.50 * ipd), 0.14 * det.h, 0.30 * det.h))
    flags = []
    floor_len = 0.65 * det.w
    if length < floor_len:
        if floor_len / max(length, 1e-6) > 1.6:
            flags.append("floor_growth")
        length = floor_len

    poly = _rect_polygon(center, u, length, height)
    return MaskGeom("mesh", poly, (0, 0, 0, 0), math.degrees(theta), height, flags)


def _profile_band(det: Detection) -> MaskGeom | None:
    x1, y1, x2, y2 = det.bbox
    bw, bh = det.w, det.h
    e0, e1, nose = det.kps[0], det.kps[1], det.kps[2]
    mouth = (det.kps[3] + det.kps[4]) / 2.0

    box_cx = (x1 + x2) / 2.0
    s = 1.0 if nose[0] >= box_cx else -1.0

    # visible-eye anchor: temporal-side keypoint, or the mean when collapsed
    if abs(e0[0] - e1[0]) < 0.10 * bw:
        e_v = (e0 + e1) / 2.0
    else:
        e_v = e0 if (e0[0] - box_cx) * s < (e1[0] - box_cx) * s else e1

    v = mouth - e_v
    theta = math.atan2(v[1], v[0]) - math.pi / 2.0
    u = np.array([math.cos(theta), math.sin(theta)])
    if u[0] * s < 0:
        u, theta = -u, theta + math.pi
    if abs(u[0]) < 0.3:  # implausible roll estimate on a profile — give up to band
        return None

    lead_x = (x2 + 0.06 * bw) if s > 0 else (x1 - 0.06 * bw)
    t_lead = float(np.clip((lead_x - e_v[0]) / u[0], 0.2 * bw, 1.6 * bw))
    t_trail = -0.45 * bw
    # union both detector eye estimates into the extent
    for kp in (e0, e1):
        t = float(np.dot(kp - e_v, u))
        t_lead = max(t_lead, t + 0.05 * bw)
        t_trail = min(t_trail, t - 0.05 * bw)

    p_lead, p_trail = e_v + u * t_lead, e_v + u * t_trail
    center = (p_lead + p_trail) / 2.0
    length = float(np.linalg.norm(p_lead - p_trail))
    flags = []
    if length < 0.55 * bw:
        length = 0.55 * bw
    height = float(min(max(0.22 * bh, 16.0), 0.30 * bh))

    theta_deg = math.degrees(math.atan2(u[1], u[0]))
    poly = _rect_polygon(center, u, length, height)
    return MaskGeom("profile", poly, (0, 0, 0, 0), theta_deg, height, flags)


def _band(det: Detection, img_w: int, img_h: int, flags: list[str]) -> MaskGeom:
    """When in doubt, paint the whole upper-face band (always ⇒ review)."""
    x1, y1, _, _ = det.bbox
    bw, bh = det.w, det.h
    poly = np.array(
        [
            [x1 - 0.08 * bw, y1 + 0.15 * bh],
            [x1 + 1.08 * bw, y1 + 0.15 * bh],
            [x1 + 1.08 * bw, y1 + 0.60 * bh],
            [x1 - 0.08 * bw, y1 + 0.60 * bh],
        ]
    )
    geom = MaskGeom("band", poly, (0, 0, float(img_w), float(img_h)), 0.0, 0.45 * bh, list(flags))
    return geom


def rasterize(geom: MaskGeom, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(geom.polygon).astype(np.int32)], 255)
    cx1, cy1, cx2, cy2 = geom.clip
    clipmask = np.zeros(shape, dtype=np.uint8)
    clipmask[
        int(max(0, math.floor(cy1))) : int(math.ceil(cy2)),
        int(max(0, math.floor(cx1))) : int(math.ceil(cx2)),
    ] = 255
    return cv2.bitwise_and(mask, clipmask)


# --------------------------------------------------------------------------
# Burn-in
# --------------------------------------------------------------------------

def burn(arr: np.ndarray, mask: np.ndarray, mode: str, geom: MaskGeom) -> None:
    """In-place. arr is HxWx3 or HxWx4 uint8; mask HxW (255 inside)."""
    inside = mask > 0
    if mode == "bar":
        arr[inside, :3] = 0
    elif mode == "blur":
        sigma = max(8.0, 0.35 * geom.height)
        k = 2 * math.ceil(3 * sigma) + 1
        blurred = cv2.GaussianBlur(arr[:, :, :3], (k, k), sigma)
        arr[inside, :3] = blurred[inside]
    elif mode == "pixelate":
        block = max(8, round(0.30 * geom.height))
        ys, xs = np.where(inside)
        y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        roi = arr[y1:y2, x1:x2, :3]
        small = cv2.resize(
            roi,
            (max(1, (x2 - x1) // block), max(1, (y2 - y1) // block)),
            interpolation=cv2.INTER_AREA,
        )
        big = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        sub = inside[y1:y2, x1:x2]
        arr[y1:y2, x1:x2, :3][sub] = big[sub]
    else:
        raise ValueError(f"unknown mode {mode!r}")
    if arr.shape[2] == 4:
        arr[inside, 3] = 255  # mask must be opaque in the alpha channel too


# --------------------------------------------------------------------------
# Per-image pipeline
# --------------------------------------------------------------------------

@dataclass
class Config:
    mode: str = "bar"
    padding: float = 0.20
    strictness: str = "standard"
    expected_faces: int | None = None
    detectors: str = "scrfd"
    tiling: str = "off"
    tta: str = "off"
    refine: str = "off"
    outdir: Path = Path("output")
    anon_names: bool = False
    out_format: str = "keep"
    force: bool = False
    dry_run: bool = False
    verbose: bool = False

    def thresholds(self) -> dict[str, tuple[float, float, float]]:
        return STRICTNESS[self.strictness]

    def sha256(self) -> str:
        payload = {
            "version": __version__,
            "mode": self.mode,
            "padding": self.padding,
            "strictness": self.strictness,
            "thresholds": self.thresholds(),
            "expected_faces": self.expected_faces,
            "detectors": self.detectors,
            "tiling": self.tiling,
            "tta": self.tta,
            "refine": self.refine,
            "format": self.out_format,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass
class ImageResult:
    input: str
    status: str                      # redacted | review | skipped | error
    output: str | None = None
    faces: int = 0
    reasons: list[str] = field(default_factory=list)
    detections: list[dict] = field(default_factory=list)
    exit_class: int = EXIT_OK


def load_image(path: Path) -> tuple[np.ndarray, dict]:
    """Returns (uint8 RGB/RGBA array oriented per EXIF, info dict).

    Raises ValueError for unsupported/corrupt input (exit-3 class).
    Sets info['multi_frame'] for APNG/MPO — caller must route to review.
    """
    data = path.read_bytes()
    if not (data[:8] == PNG_MAGIC or data[:3] == JPEG_MAGIC):
        raise ValueError("not a PNG or JPEG (magic bytes)")
    info: dict = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

    im = Image.open(io.BytesIO(data))
    info["format"] = im.format
    if im.format not in ("PNG", "JPEG", "MPO"):
        raise ValueError(f"unsupported container {im.format!r}")
    info["multi_frame"] = im.format == "MPO" or getattr(im, "n_frames", 1) > 1

    orientation = im.getexif().get(0x0112, 1)
    info["orientation_applied"] = orientation != 1
    im = ImageOps.exif_transpose(im)

    info["original_mode"] = im.mode
    if im.mode == "P":
        im = im.convert("RGBA" if "transparency" in im.info else "RGB")
    elif im.mode == "LA":
        im = im.convert("RGBA")
    elif im.mode not in ("RGB", "RGBA"):
        im = im.convert("RGB")  # covers L, CMYK, I;16 (depth reduced, logged)
    info["mode"] = im.mode
    im.load()

    arr = np.asarray(im).copy()
    info["width"], info["height"] = im.width, im.height
    return arr, info


def detection_view(arr: np.ndarray) -> np.ndarray:
    """RGB uint8 view for detectors; composites RGBA over white if needed."""
    if arr.shape[2] == 3:
        return arr
    alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
    rgb = arr[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
    return rgb.astype(np.uint8)


def gate(dets: list[Detection], cfg: Config) -> tuple[list[Detection], list[str]]:
    """Returns (masked_faces, review_reasons). Empty reasons ⇒ auto-pass."""
    thr = cfg.thresholds()
    reasons: list[str] = []
    candidates, weak = [], []
    for d in dets:
        susp, cand, _auto = thr[d.detector]
        if d.score >= cand:
            candidates.append(d)
        elif d.score >= susp:
            weak.append(d)

    if not candidates and not weak:
        return [], ["no_faces"]
    if weak:
        reasons.append("weak_detection")
    for d in candidates:
        if d.score < thr[d.detector][2]:
            reasons.append("face_below_auto")
            break
    if cfg.expected_faces is not None and len(candidates) != cfg.expected_faces:
        reasons.append("count_mismatch")
    return candidates, reasons


def encode_output(arr: np.ndarray, out_format: str) -> bytes:
    im = Image.fromarray(arr, "RGBA" if arr.shape[2] == 4 else "RGB")
    if out_format == "jpeg" and im.mode == "RGBA":
        im = im.convert("RGB")
    buf = io.BytesIO()
    if out_format == "png":
        im.save(buf, "PNG", compress_level=6)
    else:
        im.save(buf, "JPEG", quality=95)
    return buf.getvalue()


def burnin_ok(out_bytes: bytes, original: np.ndarray, masks: list[np.ndarray]) -> bool:
    """Re-decode the exact output bytes; every mask region must differ from
    the original by >= BURNIN_MIN_MEAN_DIFF on average (no-op guard)."""
    out_arr = np.asarray(Image.open(io.BytesIO(out_bytes)).convert("RGB")).astype(np.int16)
    orig_rgb = original[:, :, :3].astype(np.int16)
    for mask in masks:
        inside = mask > 0
        if not inside.any():
            return False
        diff = float(np.abs(out_arr[inside] - orig_rgb[inside]).mean())
        if diff < BURNIN_MIN_MEAN_DIFF:
            return False
    return True


def output_path_for(path: Path, info: dict, cfg: Config, used: set[Path]) -> Path:
    ext = ".png" if (cfg.out_format == "png" or (cfg.out_format == "keep" and info["format"] == "PNG")) else ".jpg"
    stem = info["sha256"][:16] if cfg.anon_names else path.stem + "_redacted"
    redacted_dir = cfg.outdir / "redacted"
    candidate = redacted_dir / f"{stem}{ext}"
    n = 2
    while candidate in used:
        candidate = redacted_dir / f"{stem}_{n}{ext}"
        n += 1
    used.add(candidate)
    return candidate


def process_image(
    path: Path,
    cfg: Config,
    detectors: list,
    refiner,
    audit_meta: dict,
    audit_fh,
    prior_audit: dict,
    used_names: set[Path],
) -> ImageResult:
    t0 = time.monotonic()
    res = ImageResult(input=str(path), status="error")
    record: dict = {
        "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **audit_meta,
        "input": {"path": str(path)},
    }

    try:
        arr, info = load_image(path)
    except (ValueError, OSError) as e:
        res.reasons = [f"input_error: {e}"]
        res.exit_class = EXIT_INPUT
        record["input"]["error"] = str(e)
        record["image_decision"] = "error"
        _write_audit(audit_fh, record, cfg)
        return res

    record["input"].update(
        sha256=info["sha256"], bytes=info["bytes"], format=info["format"],
        width=info["width"], height=info["height"],
        orientation_applied=info["orientation_applied"], mode=info["original_mode"],
    )

    # idempotency: identical input + config + version already redacted?
    if not cfg.force:
        prior = prior_audit.get((info["sha256"], cfg.sha256()))
        if prior:
            out = Path(prior["path"])
            if out.exists() and hashlib.sha256(out.read_bytes()).hexdigest() == prior["sha256"]:
                res.status, res.output, res.exit_class = "skipped", str(out), EXIT_OK
                res.reasons = ["already_redacted"]
                return res

    review: list[str] = []
    if info["multi_frame"]:
        review.append("multi_frame")

    dview = detection_view(arr)
    faces, gate_reasons = gate(run_detection(detectors, dview, cfg.thresholds(),
                                             cfg.tiling == "on", cfg.tta == "on"), cfg)
    review.extend(gate_reasons)
    res.faces = len(faces)
    if any(d.via_clahe for d in faces):
        review.append("clahe_only")  # detected only after contrast enhancement

    geoms: list[MaskGeom] = []
    face_records: list[dict] = []
    for det in faces:
        geom, sanity = mask_for_face(det, info["width"], info["height"], cfg.padding,
                                     refiner, dview)
        if sanity or geom.kind == "band":
            review.append("landmark_sanity")
        if "floor_growth" in geom.flags:
            review.append("floor_growth")
        if "high_roll" in geom.flags:
            review.append("high_roll")
        geoms.append(geom)
        face_records.append(
            {
                "detector": det.detector,
                "score": round(det.score, 4),
                "bbox": [round(float(v), 1) for v in det.bbox],
                "kps": [[round(float(x), 1), round(float(y), 1)] for x, y in det.kps],
                "pose": classify_pose(det),
                "mask": {
                    "kind": geom.kind,
                    "polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in geom.polygon],
                    "clip": [round(float(v), 1) for v in geom.clip],
                    "angle_deg": round(geom.angle_deg, 2),
                    "mode": cfg.mode,
                },
                "sanity_failures": sanity,
            }
        )
        res.detections.append(
            {"score": round(det.score, 3), "pose": classify_pose(det), "mask_kind": geom.kind}
        )

    record["faces"] = face_records
    review = sorted(set(review))

    if review:
        res.status, res.reasons, res.exit_class = "review", review, EXIT_REVIEW
        record["image_decision"] = "review"
        record["review_reasons"] = review
        if not cfg.dry_run:
            _write_audit(audit_fh, record, cfg)
        return res

    if cfg.dry_run:
        res.status, res.exit_class = "redacted", EXIT_OK
        res.reasons = ["dry_run_no_output"]
        return res

    # burn every mask, encode fresh, verify, write atomically
    masks = [rasterize(g, arr.shape[:2]) for g in geoms]
    original = arr.copy()
    for geom, mask in zip(geoms, masks):
        burn(arr, mask, cfg.mode, geom)

    out_fmt = "png" if (cfg.out_format == "png" or (cfg.out_format == "keep" and info["format"] == "PNG")) else "jpeg"
    out_bytes = encode_output(arr, out_fmt)

    violations = verify_clean.verify_bytes(out_bytes, out_fmt)
    if not burnin_ok(out_bytes, original, masks):
        violations.append("burn-in assertion failed (masked region matches original)")
    if violations:
        res.status, res.exit_class = "review", EXIT_VERIFY
        res.reasons = ["verify_failed"] + violations
        record["image_decision"] = "verify_failed"
        record["verify_violations"] = violations
        _write_audit(audit_fh, record, cfg)
        return res

    out_path = output_path_for(path, info, cfg, used_names)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_bytes(out_bytes)
    os.replace(tmp, out_path)

    res.status, res.output, res.exit_class = "redacted", str(out_path), EXIT_OK
    record["image_decision"] = "auto"
    record["output"] = {
        "path": str(out_path),
        "sha256": hashlib.sha256(out_bytes).hexdigest(),
        "format": out_fmt,
        "verify": "clean",
        "burnin": "ok",
    }
    record["timing_ms"] = round((time.monotonic() - t0) * 1000, 1)
    _write_audit(audit_fh, record, cfg)
    return res


def _write_audit(audit_fh, record: dict, cfg: Config) -> None:
    if audit_fh is not None and not cfg.dry_run:
        audit_fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        audit_fh.flush()


# --------------------------------------------------------------------------
# Environment / models
# --------------------------------------------------------------------------

MANIFEST_KEY = {"scrfd": "scrfd_det_10g", "yunet": "yunet_2023mar"}


def _load_spec(manifest: dict, key: str) -> tuple[Path, dict]:
    """Verify a manifest entry's file exists and its sha256 matches; return
    (path, audit-record). Any problem is a fatal environment error."""
    spec = manifest.get(key)
    if not spec:
        raise EnvironmentError(f"{key} not in manifest — run setup_models.py")
    model_path = MODELS_DIR / spec["file"]
    if not model_path.exists():
        raise EnvironmentError(f"model file missing: {model_path}")
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != spec["sha256"]:
        raise EnvironmentError(f"model hash mismatch for {spec['file']} — refusing to run")
    return model_path, {"name": key, "file": spec["file"], "sha256": spec["sha256"],
                        "license": spec["license"]}


def load_models(cfg: Config) -> tuple[list, "MeshRefiner | None", list[dict]]:
    """Load + hash-verify every detector in `cfg.detectors` (order kept), plus the
    mesh refiner when `--refine on`. Returns (detectors, refiner, models_used).
    Any missing/mismatched model is fatal."""
    if not MANIFEST_PATH.exists():
        raise EnvironmentError("models/MANIFEST.json missing — run setup_models.py first")
    manifest = json.loads(MANIFEST_PATH.read_text())
    cv2.setNumThreads(1)  # deterministic YuNet / cv2 ops (SCRFD is ORT single-thread)

    detectors: list = []
    used: list[dict] = []
    for name in cfg.detectors.split(","):
        model_path, record = _load_spec(manifest, MANIFEST_KEY[name])
        detectors.append(SCRFDDetector(model_path) if name == "scrfd" else YuNetDetector(model_path))
        used.append(record)

    refiner = None
    if cfg.refine == "on":
        model_path, record = _load_spec(manifest, "mediapipe_face_landmarker")
        refiner = MeshRefiner(model_path)
        used.append(record)

    return detectors, refiner, used


def package_versions() -> dict:
    from importlib.metadata import version

    out = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "opencv-contrib-python", "onnxruntime", "pillow", "mediapipe"):
        try:
            out[pkg] = version(pkg)
        except Exception:
            out[pkg] = "absent"
    return out


def load_prior_audit(audit_path: Path) -> dict:
    """Map (input_sha256, config_sha256) -> latest auto-pass output record."""
    prior: dict = {}
    if not audit_path.exists():
        return prior
    for line in audit_path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("image_decision") == "auto" and rec.get("tool_version") == __version__:
            key = (rec["input"].get("sha256"), rec.get("config_sha256"))
            out = rec.get("output", {})
            if key[0] and out.get("path"):
                prior[key] = {"path": out["path"], "sha256": out.get("sha256", "")}
    return prior


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def collect_inputs(patterns: list[str]) -> list[Path]:
    seen: list[Path] = []
    for pat in patterns:
        p = Path(pat)
        if p.is_dir():
            entries = sorted(
                q for q in p.iterdir() if q.suffix.lower() in (".png", ".jpg", ".jpeg")
            )
        elif any(ch in pat for ch in "*?["):
            entries = sorted(Path(m) for m in globmod.glob(pat))
        else:
            entries = [p]
        for e in entries:
            if e not in seen:
                seen.append(e)
    return seen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="redact_eyes.py",
        description="Mask the eye region of every face in patient photos (fail-closed).",
        epilog=(
            "COMPLIANCE: output is NOT de-identified under HIPAA Safe Harbor — a "
            "full-face photo is itself an identifier (45 CFR 164.514(b)(2)(i)(Q)); "
            "ICMJE-following journals do not accept eye bars as anonymization. "
            "Outputs remain PHI. 'blur' (invertible by deconvolution) and 'pixelate' "
            "(by learned super-resolution) are partially reconstructable and weaker "
            "than 'bar' — use 'bar' for sharing; blur/pixelate are demo comparison only."
        ),
    )
    ap.add_argument("inputs", nargs="+", help="image files, directories, or globs (PNG/JPEG)")
    ap.add_argument("--outdir", type=Path, default=Path("output"))
    ap.add_argument("--mode", choices=("bar", "blur", "pixelate"), default="bar")
    ap.add_argument("--padding", type=float, default=0.20)
    ap.add_argument("--strictness", choices=tuple(STRICTNESS), default="standard")
    ap.add_argument("--expected-faces", type=int, default=None)
    ap.add_argument("--detectors", choices=("scrfd", "yunet", "scrfd,yunet"), default="scrfd",
                    help="detector(s): scrfd (default), scrfd,yunet (union, best recall), "
                         "or yunet (permissive-license MIT-only mode)")
    ap.add_argument("--tiling", choices=("on", "off"), default="off",
                    help="opt-in: sweep large frames (long side > %d px) with native-"
                         "resolution 640 tiles to recover small faces; slow (~0.4 s/tile)"
                         % TILE_TRIGGER)
    ap.add_argument("--tta", choices=("on", "off"), default="off",
                    help="opt-in test-time augmentation: horizontal-flip detection pass "
                         "(~2x detection cost) + CLAHE low-light retry; recovers faces the "
                         "single pass misses (CLAHE-only faces are routed to review)")
    ap.add_argument("--refine", choices=("on", "off"), default="off",
                    help="opt-in: refine frontal/oblique eye masks with MediaPipe Face "
                         "Landmarker canthi/lids (cross-checked vs SCRFD; profiles unaffected)")
    ap.add_argument("--anon-names", action="store_true")
    ap.add_argument("--format", dest="out_format", choices=("keep", "png", "jpeg"), default="keep")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--json", dest="json_out", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    cfg = Config(
        mode=args.mode, padding=args.padding, strictness=args.strictness,
        expected_faces=args.expected_faces, detectors=args.detectors,
        tiling=args.tiling, tta=args.tta, refine=args.refine, outdir=args.outdir,
        anon_names=args.anon_names, out_format=args.out_format,
        force=args.force, dry_run=args.dry_run, verbose=args.verbose,
    )

    try:
        detectors, refiner, models_used = load_models(cfg)
    except EnvironmentError as e:
        print(f"environment error: {e}", file=sys.stderr)
        return EXIT_ENV

    paths = collect_inputs(args.inputs)
    if not paths:
        print("no input files matched", file=sys.stderr)
        return EXIT_INPUT

    audit_fh = None
    prior: dict = {}
    if not cfg.dry_run:
        cfg.outdir.mkdir(parents=True, exist_ok=True)
        os.chmod(cfg.outdir, 0o700)
        audit_dir = cfg.outdir / "audit"
        audit_dir.mkdir(exist_ok=True)
        prior = load_prior_audit(audit_dir / "audit.jsonl")
        audit_fh = (audit_dir / "audit.jsonl").open("a")

    audit_meta = {
        "tool_version": __version__,
        "config": {
            "mode": cfg.mode, "padding": cfg.padding, "strictness": cfg.strictness,
            "thresholds": cfg.thresholds(), "expected_faces": cfg.expected_faces,
            "detectors": cfg.detectors, "tiling": cfg.tiling, "tta": cfg.tta,
            "refine": cfg.refine, "format": cfg.out_format,
        },
        "config_sha256": cfg.sha256(),
        "models": models_used,
        "packages": package_versions(),
    }

    results: list[ImageResult] = []
    used_names: set[Path] = set()
    for path in paths:
        try:
            results.append(
                process_image(path, cfg, detectors, refiner, audit_meta, audit_fh, prior, used_names)
            )
        except Exception as e:  # per-file isolation: one failure never halts the batch
            results.append(
                ImageResult(
                    input=str(path), status="error",
                    reasons=[f"unexpected: {type(e).__name__}: {e}"], exit_class=EXIT_ENV,
                )
            )
    if audit_fh:
        audit_fh.close()

    review_entries = [
        {"input": r.input, "reasons": r.reasons, "detections": r.detections}
        for r in results
        if r.status == "review"
    ]
    queue_path = None
    if not cfg.dry_run:
        queue_path = cfg.outdir / "review_queue.json"
        queue_path.write_text(json.dumps(
            {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "note": "originals referenced in place — no copies made; outputs for these "
                     "images were deliberately NOT written (fail closed)",
             "items": review_entries}, indent=2) + "\n")

    exit_code = EXIT_OK
    for r in results:
        if SEVERITY[r.exit_class] > SEVERITY[exit_code]:
            exit_code = r.exit_class

    if args.json_out:
        print(json.dumps(
            {"tool_version": __version__, "config_sha256": cfg.sha256(),
             "results": [r.__dict__ for r in results],
             "review_queue": str(queue_path) if review_entries and queue_path else None,
             "exit_code": exit_code}, indent=2, default=str))
    else:
        for r in results:
            extra = f" -> {r.output}" if r.output else ""
            reason = f"  [{', '.join(r.reasons)}]" if r.reasons else ""
            print(f"{r.status:9s} {r.input}{extra}{reason}")
        n = {s: sum(1 for r in results if r.status == s) for s in
             ("redacted", "review", "skipped", "error")}
        print(f"\n{n['redacted']} redacted, {n['review']} for review, "
              f"{n['skipped']} skipped, {n['error']} errors (exit {exit_code})")
        if review_entries:
            print(f"review queue: {queue_path} — NO output was written for flagged images")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
