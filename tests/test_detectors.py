"""Detector-union tests (Phase 2, Lever 2): YuNet as a second detector, per-
detector thresholds, and the permissive-license `--detectors yunet` mode.

Uses ONLY the public-domain smoke image and synthetic detections — never patient
data. CLI assertions read JSON/audit; unit assertions call functions directly."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SKILL = Path(__file__).resolve().parents[1]
SMOKE = SKILL / "models" / "smoke_frontal.jpg"
YUNET = SKILL / "models" / "face_detection_yunet_2023mar.onnx"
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


@pytest.mark.skipif(not (YUNET.exists() and SMOKE.exists()), reason="models not fetched")
def test_yunet_detector_finds_face_on_smoke():
    """YuNetDetector.run returns a well-formed Detection for the smoke face."""
    from redact_eyes import YuNetDetector

    rgb = np.asarray(Image.open(SMOKE).convert("RGB"))
    dets = YuNetDetector(YUNET).run(rgb, 0.4)
    assert dets, "YuNet should detect the prominent smoke face"
    d = max(dets, key=lambda x: x.score)
    assert d.detector == "yunet"
    assert d.score > 0.4
    assert d.kps.shape == (5, 2)
    h, w = rgb.shape[:2]
    assert 0 <= d.bbox[0] < d.bbox[2] <= w and 0 <= d.bbox[1] < d.bbox[3] <= h
    assert d.w > 50 and d.h > 50


def test_gate_yunet_below_auto_routes_to_review():
    """A YuNet detection between its candidate and auto thresholds is masked but
    forces review — proving the per-detector 'yunet' triple exists and is used."""
    from redact_eyes import STRICTNESS, Config, Detection, gate

    assert "yunet" in STRICTNESS["standard"] and "yunet" in STRICTNESS["high"]
    _susp, cand, auto = STRICTNESS["standard"]["yunet"]
    d = Detection("yunet", (cand + auto) / 2, np.array([10.0, 10, 60, 60]), np.zeros((5, 2)))
    faces, reasons = gate([d], Config())
    assert len(faces) == 1
    assert "face_below_auto" in reasons


def test_detectors_invalid_rejected(tmp_path, outdir):
    proc = run_cli([str(SMOKE if SMOKE.exists() else tmp_path / "x.png"),
                    "--outdir", str(outdir), "--detectors", "foo"], tmp_path)
    assert proc.returncode == 2  # argparse usage error
    assert "invalid choice" in proc.stderr


@pytest.mark.skipif(not (YUNET.exists() and SMOKE.exists()), reason="models not fetched")
def test_detectors_yunet_only_uses_only_yunet(tmp_path, outdir):
    """--detectors yunet (permissive-license mode) loads YuNet and NOT SCRFD."""
    proc = run_cli([str(SMOKE), "--outdir", str(outdir), "--detectors", "yunet"], tmp_path)
    assert proc.returncode in (0, 2), proc.stderr
    names = {m["name"] for m in last_audit(outdir)["models"]}
    assert "yunet_2023mar" in names
    assert "scrfd_det_10g" not in names


@pytest.mark.skipif(not (YUNET.exists() and SMOKE.exists()), reason="models not fetched")
def test_detectors_union_merges_shared_face(tmp_path, outdir):
    """--detectors scrfd,yunet: both find the one smoke face; the union merges it
    to a single face (not two), and both models are recorded in the audit."""
    proc = run_cli([str(SMOKE), "--outdir", str(outdir),
                    "--detectors", "scrfd,yunet", "--expected-faces", "1"], tmp_path)
    assert proc.returncode in (0, 2), proc.stderr
    assert load_json(proc)["results"][0]["faces"] == 1
    names = {m["name"] for m in last_audit(outdir)["models"]}
    assert names == {"scrfd_det_10g", "yunet_2023mar"}
