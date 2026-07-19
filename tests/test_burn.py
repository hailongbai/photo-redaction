"""Mask-mode tests (Phase 2, Lever 5): the three burn-in modes and their
strength floors. These are INFORMATIONAL guards (no-op detection), not security
claims — blur and pixelate stay partially reconstructable by design. Synthetic
arrays only; no image files."""
import cv2
import numpy as np

from redact_eyes import MaskGeom, burn


def _high_freq_energy(arr, inside):
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap[inside].var())


def test_all_modes_reduce_high_frequency_in_mask_region():
    """bar/blur/pixelate must each cut high-frequency detail inside the mask; the
    bar (opaque black) removes it entirely. Uses a small geom.height so the σ/block
    floors (8 px) are what actually drive the blur — proving the floors bite.
    Measured on the eroded interior so the mask's own boundary edge (which the bar
    creates) doesn't dominate the Laplacian."""
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (120, 120, 3)).astype("uint8")  # high-frequency noise
    mask = np.zeros((120, 120), np.uint8)
    mask[30:90, 30:90] = 255
    inside = cv2.erode(mask, np.ones((25, 25), np.uint8)) > 0  # interior, no rim
    poly = np.array([[30, 30], [90, 30], [90, 90], [30, 90]], float)
    geom = MaskGeom("bar", poly, (0, 0, 120, 120), 0.0, 5.0)  # tiny height -> floors apply

    before = _high_freq_energy(base, inside)
    energies = {}
    for mode in ("bar", "blur", "pixelate"):
        arr = base.copy()
        burn(arr, mask, mode, geom)
        energies[mode] = _high_freq_energy(arr, inside)
        assert energies[mode] < before, f"{mode} did not reduce high-frequency detail"

    # the opaque bar is strongest: it flattens the region to black (near-zero energy)
    assert energies["bar"] <= energies["blur"]
    assert energies["bar"] <= energies["pixelate"]
    # and the bar truly zeroes the pixels
    arr = base.copy()
    burn(arr, mask, "bar", geom)
    assert (arr[inside, :3] == 0).all()
