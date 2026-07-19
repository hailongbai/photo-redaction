"""Mask geometry tests on synthetic detections — no images involved."""
import math

import numpy as np

from redact_eyes import Detection, classify_pose, mask_for_face, rasterize


def det(bbox, kps, score=0.9):
    return Detection("scrfd", score, np.array(bbox, float), np.array(kps, float))


def frontal_det(cx=200.0, cy=200.0, ipd=60.0, roll_deg=0.0, box=160.0):
    th = math.radians(roll_deg)
    u = np.array([math.cos(th), math.sin(th)])
    n = np.array([-math.sin(th), math.cos(th)])
    e0 = np.array([cx, cy]) - u * ipd / 2
    e1 = np.array([cx, cy]) + u * ipd / 2
    nose = np.array([cx, cy]) + n * ipd * 0.55
    m0 = np.array([cx, cy]) + n * ipd * 1.0 - u * ipd * 0.35
    m1 = np.array([cx, cy]) + n * ipd * 1.0 + u * ipd * 0.35
    bbox = [cx - box / 2, cy - box * 0.4, cx + box / 2, cy + box * 0.6]
    return det(bbox, [e0, e1, nose, m0, m1])


def poly_contains(polygon, pt, shape=(400, 400)):
    import cv2

    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 255)
    x, y = int(round(pt[0])), int(round(pt[1]))
    return mask[y, x] > 0


def rolled_frontal(roll_deg, nose_depth=1.0, ipd=60.0, cx=200.0, cy=200.0):
    """A frontal face (nose perpendicular to the eye line) at a given head roll,
    with a realistically deep nose. box = inflated AABB of the rolled landmarks."""
    th = math.radians(roll_deg)
    u = np.array([math.cos(th), math.sin(th)])
    n = np.array([-math.sin(th), math.cos(th)])
    c = np.array([cx, cy])
    e0, e1 = c - u * ipd / 2, c + u * ipd / 2
    nose = c + n * ipd * nose_depth
    m0, m1 = c + n * ipd * 1.4 - u * ipd * 0.35, c + n * ipd * 1.4 + u * ipd * 0.35
    kps = np.array([e0, e1, nose, m0, m1])
    xs, ys = kps[:, 0], kps[:, 1]
    box = [xs.min() - 20, ys.min() - 20, xs.max() + 20, ys.max() + 20]
    return det(box, kps)


def test_classify_pose_is_roll_invariant():
    """A frontal face must stay 'frontal' at every head roll — the profile test
    must key on the nose offset ALONG the eye line (yaw), not its horizontal X
    (which rotates with roll). Regression for the augmentation-eval finding: a
    rolled frontal was misclassified profile → one-eye band → auto-pass under-mask."""
    for roll in (0, 15, 30, 40, -35, -45):
        assert classify_pose(rolled_frontal(roll)) == "frontal", f"roll {roll}° misclassified"
    # an oblique / three-quarter frontal (both eyes distinct, off-centre nose) must
    # stay frontal so BOTH eyes get masked — this is the case the old nose test broke
    obl = rolled_frontal(30, nose_depth=1.3)  # deep, off-axis nose but normal IPD
    assert classify_pose(obl) == "frontal"
    # a TRUE profile collapses the far eye toward the nose (tiny IPD vs box) -> profile
    d = det([100, 100, 300, 300], [[196, 150], [204, 150], [235, 175], [212, 235], [248, 235]])
    assert classify_pose(d) == "profile"  # IPD=8, box_w=200 -> 0.04 << 0.18


def test_high_roll_frontal_routes_to_review():
    """A frontal face rolled past MAX_ROLL_DEG is flagged 'high_roll' so the
    pipeline routes it to review (fail-closed) rather than risk an edge under-mask
    at extreme roll; a mildly-tilted face is not flagged."""
    from redact_eyes import MAX_ROLL_DEG

    assert MAX_ROLL_DEG >= 30
    g_ok, _ = mask_for_face(rolled_frontal(15), 400, 400, 0.20)
    assert "high_roll" not in g_ok.flags
    g_hi, _ = mask_for_face(rolled_frontal(45), 400, 400, 0.20)
    assert "high_roll" in g_hi.flags


def test_frontal_pose_and_containment():
    d = frontal_det()
    assert classify_pose(d) == "frontal"
    geom, sanity = mask_for_face(d, 400, 400, 0.20)
    assert sanity == [] and geom.kind == "fivept"
    assert abs(geom.angle_deg) < 1.0
    for kp in (d.kps[0], d.kps[1]):
        assert poly_contains(geom.polygon, kp)
    # canthus estimate (0.72×IPD from centre along the eye line) is covered
    for s in (-1, 1):
        canthus = np.array([200.0 + s * 0.72 * 60.0, 200.0])
        assert poly_contains(geom.polygon, canthus)


def test_rolled_face_angle_tracks_roll():
    for roll in (-30.0, 30.0, 45.0):
        d = frontal_det(roll_deg=roll)
        geom, sanity = mask_for_face(d, 400, 400, 0.20)
        assert sanity == []
        assert abs(((geom.angle_deg - roll + 90) % 180) - 90) < 2.0, (roll, geom.angle_deg)
        for kp in (d.kps[0], d.kps[1]):
            assert poly_contains(geom.polygon, kp)


def test_eyebrows_spared_on_frontal():
    d = frontal_det()
    geom, _ = mask_for_face(d, 400, 400, 0.20)
    brow = np.array([200.0, 200.0 - 0.45 * 60.0])  # ~0.45×IPD above the eye line
    assert not poly_contains(geom.polygon, brow)


def test_profile_reaches_leading_edge():
    # right-facing profile: nose near right box edge, eye kps collapsed together
    bbox = [100.0, 80.0, 260.0, 300.0]
    e = [150.0, 150.0]
    kps = [e, [158.0, 151.0], [250.0, 190.0], [180.0, 240.0], [200.0, 238.0]]
    d = det(bbox, kps)
    assert classify_pose(d) == "profile"
    geom, sanity = mask_for_face(d, 400, 400, 0.20)
    assert sanity == [] and geom.kind == "profile"
    assert geom.polygon[:, 0].max() >= 260.0  # crosses the leading (nose-side) box edge
    assert poly_contains(geom.polygon, np.array(e))
    assert poly_contains(geom.polygon, np.array(kps[1]))


def test_left_facing_profile_mirrors():
    bbox = [100.0, 80.0, 260.0, 300.0]
    e = [210.0, 150.0]
    kps = [[202.0, 151.0], e, [110.0, 190.0], [160.0, 240.0], [180.0, 238.0]]
    d = det(bbox, kps)
    assert classify_pose(d) == "profile"
    geom, sanity = mask_for_face(d, 400, 400, 0.20)
    assert sanity == []
    assert geom.polygon[:, 0].min() <= 100.0  # crosses the left box edge


def test_tiny_face_gets_band_and_flag():
    d = det([10, 10, 45, 48], [[20, 22], [35, 22], [27, 30], [22, 40], [33, 40]])
    geom, sanity = mask_for_face(d, 400, 400, 0.20)
    assert geom.kind == "band" and "tiny_face" in sanity


def test_bad_eye_keypoints_get_band():
    d = det([100, 100, 260, 300], [[150, 290], [210, 292], [180, 190], [160, 240], [200, 240]])
    geom, sanity = mask_for_face(d, 400, 400, 0.20)
    assert geom.kind == "band" and sanity


def test_rasterize_clips_to_face_region():
    d = frontal_det()
    geom, _ = mask_for_face(d, 400, 400, 0.20)
    mask = rasterize(geom, (400, 400))
    ys, xs = np.where(mask > 0)
    assert xs.min() >= geom.clip[0] - 1 and xs.max() <= geom.clip[2] + 1
    assert ys.min() >= geom.clip[1] - 1 and ys.max() <= geom.clip[3] + 1
