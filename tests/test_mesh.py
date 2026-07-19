"""Face Landmarker refinement tests (Phase 2, Lever 4): opt-in `--refine on|off`
(default off). Mesh refines mask geometry on frontal/oblique faces only; it is
never a recall gate and never runs on profiles. Non-PHI — smoke + synthetic."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image  # noqa: F401

SKILL = Path(__file__).resolve().parents[1]
SMOKE = SKILL / "models" / "smoke_frontal.jpg"
TASK = SKILL / "models" / "face_landmarker.task"
PY = sys.executable


def run_cli(args, cwd):
    return subprocess.run(
        [PY, str(SKILL / "redact_eyes.py"), *args, "--json"],
        capture_output=True, text=True, cwd=cwd,
    )


def load_json(proc):
    return json.loads(proc.stdout)


def last_audit(outdir):
    lines = (outdir / "audit" / "audit.jsonl").read_text().strip().splitlines()
    return json.loads(lines[-1])


@pytest.fixture()
def outdir(tmp_path):
    return tmp_path / "output"


def test_mesh_crosscheck_accepts_agreement_rejects_drift():
    """Mesh is accepted only when both mesh eye centers sit within 0.12*box_w of
    an SCRFD eye keypoint (matched by x-order)."""
    from redact_eyes import _mesh_crosscheck

    box_w = 100.0  # tolerance = 12 px
    scrfd = [np.array([30.0, 40]), np.array([70.0, 40])]
    close = [np.array([33.0, 42]), np.array([68.0, 41])]  # both within 12
    drift = [np.array([30.0, 40]), np.array([90.0, 40])]  # right eye off by 20
    assert _mesh_crosscheck(close, scrfd, box_w) is True
    assert _mesh_crosscheck(drift, scrfd, box_w) is False


def test_profile_never_uses_mesh():
    """Even with a refiner available, a profile face must not invoke the mesh."""
    from redact_eyes import Detection, mask_for_face

    class Boom:
        def landmarks(self, rgb, det):
            raise AssertionError("mesh must never run on a profile")

    # collapsed eyes (small IPD) -> classify_pose returns 'profile'
    det = Detection("scrfd", 0.9, np.array([0.0, 0, 100, 120]),
                    np.array([[40.0, 30], [48, 30], [44, 55], [38, 80], [50, 80]]))
    geom, _sanity = mask_for_face(det, 200, 200, 0.2, refiner=Boom(),
                                  rgb=np.zeros((200, 200, 3), np.uint8))
    assert geom.kind != "mesh"


@pytest.mark.skipif(not SMOKE.exists(), reason="smoke image not fetched")
def test_refine_off_by_default_uses_fivept(tmp_path, outdir):
    """Default (no --refine) keeps the accepted 5-point geometry."""
    proc = run_cli([str(SMOKE), "--outdir", str(outdir)], tmp_path)
    assert proc.returncode in (0, 2), proc.stderr
    if load_json(proc)["results"][0]["status"] != "redacted":
        pytest.skip("smoke review-routed")
    assert last_audit(outdir)["faces"][0]["mask"]["kind"] == "fivept"


@pytest.mark.skipif(not (SMOKE.exists() and TASK.exists()), reason="models not fetched")
def test_refine_on_uses_mesh_and_is_deterministic(tmp_path, outdir):
    a = load_json(run_cli([str(SMOKE), "--outdir", str(outdir), "--refine", "on"], tmp_path))["results"][0]
    assert a["status"] == "redacted", a
    rec = last_audit(outdir)
    assert rec["faces"][0]["mask"]["kind"] == "mesh"
    assert any(m["name"] == "mediapipe_face_landmarker" for m in rec["models"])
    first = Path(a["output"]).read_bytes()
    b = load_json(
        run_cli([str(SMOKE), "--outdir", str(outdir), "--refine", "on", "--force"], tmp_path)
    )["results"][0]
    assert Path(b["output"]).read_bytes() == first  # byte-identical re-run
