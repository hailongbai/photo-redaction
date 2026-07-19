"""TTA tests (Phase 2, Lever 3): opt-in hflip-TTA + CLAHE zero-candidate retry
(`--tta on|off`, default off). Non-PHI — smoke image + synthetic arrays only.
Detection-only: output pixels always come from the original image."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image  # noqa: F401 (kept parallel to sibling test modules)

SKILL = Path(__file__).resolve().parents[1]
SMOKE = SKILL / "models" / "smoke_frontal.jpg"
PY = sys.executable


def run_cli(args, cwd):
    return subprocess.run(
        [PY, str(SKILL / "redact_eyes.py"), *args, "--json"],
        capture_output=True, text=True, cwd=cwd,
    )


def load_json(proc):
    return json.loads(proc.stdout)


@pytest.fixture()
def outdir(tmp_path):
    return tmp_path / "output"


def test_unflip_reflects_coordinates():
    """A detection found in the horizontally-flipped image maps back by x -> W-x
    on the box and every keypoint; y is unchanged."""
    from redact_eyes import Detection, _unflip

    d = Detection("scrfd", 0.9, np.array([10.0, 20, 30, 60]),
                  np.array([[12.0, 25], [28, 25], [20, 35], [14, 50], [26, 50]]))
    _unflip(d, 100)
    assert list(d.bbox) == [70, 20, 90, 60]          # x1'=100-30, x2'=100-10
    assert list(d.kps[:, 0]) == [88, 72, 80, 86, 74]  # 100 - x
    assert list(d.kps[:, 1]) == [25, 25, 35, 50, 50]  # y unchanged


def test_clahe_increases_contrast_on_low_contrast_image():
    from redact_eyes import _clahe

    rng = np.random.default_rng(0)
    low = (40 + rng.integers(0, 25, (128, 128, 3))).astype("uint8")  # dim, low contrast
    out = _clahe(low)
    assert out.shape == low.shape and out.dtype == np.uint8
    assert out.std() > low.std()  # contrast enhanced


@pytest.mark.skipif(not SMOKE.exists(), reason="smoke image not fetched")
def test_tta_off_by_default_still_redacts(tmp_path, outdir):
    """Default (no --tta) leaves the pipeline behavior unchanged."""
    proc = run_cli([str(SMOKE), "--outdir", str(outdir)], tmp_path)
    assert proc.returncode in (0, 2), proc.stderr
    assert load_json(proc)["results"][0]["faces"] >= 1


@pytest.mark.skipif(not SMOKE.exists(), reason="smoke image not fetched")
def test_tta_on_detects_and_is_deterministic(tmp_path, outdir):
    a = load_json(run_cli([str(SMOKE), "--outdir", str(outdir), "--tta", "on"], tmp_path))["results"][0]
    assert a["faces"] >= 1, a
    if a["status"] != "redacted":
        pytest.skip("smoke review-routed under --tta")
    first = Path(a["output"]).read_bytes()
    b = load_json(
        run_cli([str(SMOKE), "--outdir", str(outdir), "--tta", "on", "--force"], tmp_path)
    )["results"][0]
    assert Path(b["output"]).read_bytes() == first  # byte-identical re-run
