"""Eval-metric geometry tests (Phase 2, Lever 6).

The eval harness computes every metric from COORDINATES only — ground-truth eye
quads (from the user's labeling) vs mask polygons (from the pipeline audit),
rasterized purely as geometry. No image pixels are ever read, so these run fully
synthetic and the agent stays PHI-clean end to end."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from eval.metrics import coverage, iou, is_under_masked, match_faces
from eval.run_eval import audit_by_input, evaluate, run_pipeline

SKILL = Path(__file__).resolve().parents[1]
SMOKE = SKILL / "models" / "smoke_frontal.jpg"

SHAPE = (120, 160)  # h, w
EYE = [[60, 55], [70, 48], [80, 55], [70, 62]]  # outer, upper, inner, lower quad


def test_coverage_full_partial_none():
    covering = [[[40, 40], [100, 40], [100, 75], [40, 75]]]  # encloses the eye
    assert coverage(EYE, covering, SHAPE) > 0.999

    right_half = [[[70, 40], [100, 40], [100, 75], [70, 75]]]  # ~half the eye
    assert 0.3 < coverage(EYE, right_half, SHAPE) < 0.7

    elsewhere = [[[0, 0], [10, 0], [10, 10], [0, 10]]]
    assert coverage(EYE, elsewhere, SHAPE) == 0.0

    assert coverage(EYE, [], SHAPE) == 0.0  # no mask at all


def test_under_masked_flags_any_uncovered_eye():
    covering = [[[40, 40], [100, 40], [100, 75], [40, 75]]]
    second_eye = [[100, 55], [110, 48], [120, 55], [110, 62]]
    # both eyes covered by one wide mask
    wide = [[[40, 40], [140, 40], [140, 75], [40, 75]]]
    assert is_under_masked([EYE, second_eye], wide, SHAPE) is False
    # only the first eye covered -> second is under-masked
    assert is_under_masked([EYE, second_eye], covering, SHAPE) is True


def test_iou_and_face_matching():
    a = [0, 0, 100, 100]
    assert iou(a, a) == 1.0
    assert iou(a, [200, 200, 300, 300]) == 0.0
    assert 0.1 < iou(a, [50, 50, 150, 150]) < 0.2

    gt = [[0, 0, 100, 100], [200, 0, 300, 100]]
    det = [[205, 5, 305, 105], [5, 5, 95, 95]]  # order swapped vs gt
    m = match_faces(gt, det, thr=0.3)
    assert m == {0: 1, 1: 0}

    # a GT face with no detected overlap maps to None (a recall miss)
    assert match_faces([[0, 0, 100, 100]], [[500, 500, 600, 600]], thr=0.3) == {0: None}


def test_run_eval_recall_via_review_on_missed_face(tmp_path):
    """Plumbing: evaluate() drives the pipeline, and a labeled image the pipeline
    review-routes still counts as recalled (review-inclusive) with no under-mask."""
    img = tmp_path / "blank.png"
    Image.new("RGB", (300, 300), (128, 128, 128)).save(img)  # no face -> review
    gt = {"image": str(img), "width": 300, "height": 300,
          "faces": [{"box": [100, 100, 200, 200],
                     "eyes": [{"outer": [120, 150], "upper": [135, 140],
                               "inner": [150, 150], "lower": [135, 160]}]}]}
    rep = evaluate([gt], tmp_path / "out", [])
    assert rep["under_mask_images"] == []
    assert rep["review_inclusive_recall"] == 1.0
    assert rep["false_review_rate"] == 1.0  # the labeled image was review-routed


@pytest.mark.skipif(not SMOKE.exists(), reason="smoke image not fetched")
def test_run_eval_coverage_and_under_mask_on_smoke(tmp_path):
    """Plumbing (self-consistent): synthesize a GT eye INSIDE the pipeline's own
    mask (covered → no under-mask) and one FAR from it (auto-passed but uncovered
    → under-mask fires)."""
    data, _ = run_pipeline([str(SMOKE)], tmp_path / "probe", [])
    res = data["results"][0]
    if res["status"] != "redacted":
        pytest.skip("smoke review-routed under current thresholds")
    rec = audit_by_input(tmp_path / "probe")[str(SMOKE)]
    poly = np.array(rec["faces"][0]["mask"]["polygon"])
    cx, cy = poly.mean(axis=0)
    W, H = rec["input"]["width"], rec["input"]["height"]
    box = rec["faces"][0]["bbox"]

    inside = {"outer": [cx - 12, cy], "upper": [cx, cy - 6],
              "inner": [cx + 12, cy], "lower": [cx, cy + 6]}
    gt_in = {"image": str(SMOKE), "width": W, "height": H,
             "faces": [{"box": box, "eyes": [inside]}]}
    rep = evaluate([gt_in], tmp_path / "in", [])
    assert rep["under_mask_images"] == []
    assert rep["coverage_min"] >= 0.995
    assert rep["review_inclusive_recall"] == 1.0

    far = {"outer": [5, 5], "upper": [15, 3], "inner": [25, 5], "lower": [15, 10]}
    gt_far = {"image": str(SMOKE), "width": W, "height": H,
              "faces": [{"box": box, "eyes": [far]}]}
    rep2 = evaluate([gt_far], tmp_path / "far", [])
    assert rep2["under_mask_images"] == [str(SMOKE)]  # auto-passed but eye uncovered
