"""Augmentation coordinate-transform tests (Phase 2, Lever 6 follow-up).

The augmenter must move GT landmark coordinates in lockstep with the image
transform, or every augmented metric is garbage. These check the pure coord math
(the bug-prone part) synthetically — no images, no PHI."""
from eval.augment import coord_transform, out_size


def test_hflip_and_scale_are_exact():
    tf = coord_transform(("hflip", None), 120, 80)
    assert tf([90, 30]) == [29, 30]      # column x -> W-1-x (matches img[:, ::-1])
    assert out_size(("hflip", None), 120, 80) == (120, 80)

    tf = coord_transform(("scale", 0.5), 120, 80)
    assert tf([90, 30]) == [45, 15]
    assert out_size(("scale", 0.5), 120, 80) == (60, 40)


def test_rotate_center_invariant_and_180():
    # the image centre maps to the new-canvas centre for any rotation angle
    for angle in (30, -45, 15):
        nw, nh = out_size(("rotate", angle), 120, 80)
        cx, cy = coord_transform(("rotate", angle), 120, 80)([60, 40])
        assert abs(cx - nw / 2) < 1.0 and abs(cy - nh / 2) < 1.0

    # 180° keeps the canvas size and reflects through the centre
    assert out_size(("rotate", 180), 120, 80) == (120, 80)
    x, y = coord_transform(("rotate", 180), 120, 80)([10, 20])
    assert abs(x - 110) < 1.0 and abs(y - 60) < 1.0


def test_photometric_augs_leave_coords_and_size_unchanged():
    for aug in (("jpeg", 50), ("brightness", 1.3), ("gamma", 0.6)):
        assert out_size(aug, 120, 80) == (120, 80)
        assert coord_transform(aug, 120, 80)([37, 41]) == [37, 41]
