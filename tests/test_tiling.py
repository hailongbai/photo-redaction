"""Tiled/multi-scale detection tests (Phase 2, Lever 1).

Tiling is an OPT-IN recall aid (`--tiling on`, default off) for large frames: a
small face that the 640/1280 letterbox passes shrink below the detector floor is
recovered by a native-resolution 640-tile sweep. The safety floor does not
depend on it — with tiling off, a missed small face still fail-closes to review.

Uses ONLY the public-domain smoke image composited onto a synthetic gray canvas
— never patient data. Every assertion reads JSON/audit coordinates and status."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from redact_eyes import TILE_OVERLAP, TILE_SIZE, _tile_origins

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


def make_large_frame(tmp_path, canvas=(4200, 760), face_px=80, center=(2100, 380),
                     name="large.png"):
    """Composite the smoke face (resized to `face_px` on its long side) onto a
    neutral gray canvas at `center`. Wide-short canvas keeps the tile count (and
    test time) modest while its 4200px long side still shrinks the face below the
    letterbox floor. Returns (path, (face_cx, face_cy)). Non-PHI."""
    face = Image.open(SMOKE).convert("RGB")
    scale = face_px / max(face.size)
    face = face.resize(
        (max(1, round(face.width * scale)), max(1, round(face.height * scale))),
        Image.LANCZOS,
    )
    img = Image.new("RGB", canvas, (128, 128, 128))
    cx, cy = center
    top_left = (cx - face.width // 2, cy - face.height // 2)
    img.paste(face, top_left)
    src = tmp_path / name
    img.save(src, "PNG")
    return src, (top_left[0] + face.width / 2, top_left[1] + face.height / 2)


def last_audit(outdir):
    lines = (outdir / "audit" / "audit.jsonl").read_text().strip().splitlines()
    return json.loads(lines[-1])


def test_tile_origins_cover_and_flush():
    """Grid origins start at 0, step by stride, and the last tile is clamped
    flush to the far edge so the whole extent is covered with no gaps."""
    stride = TILE_SIZE - TILE_OVERLAP
    assert _tile_origins(500, TILE_SIZE, stride) == [0]          # smaller than a tile
    assert _tile_origins(TILE_SIZE, TILE_SIZE, stride) == [0]    # exactly one tile
    for extent in (1700, 2000, 4200):
        og = _tile_origins(extent, TILE_SIZE, stride)
        assert og[0] == 0
        assert og[-1] == extent - TILE_SIZE                      # flush to far edge
        for a, b in zip(og, og[1:]):
            assert 0 < b - a <= TILE_SIZE                        # advances, no gap
        assert og[-1] + TILE_SIZE >= extent                     # reaches the end


@pytest.mark.skipif(not SMOKE.exists(), reason="smoke image not fetched")
def test_tiling_default_off_but_on_recovers_missed_face(tmp_path, outdir):
    """A ~80px face in a 4200px-wide frame is missed by the letterbox passes
    (faces=0 -> review). Tiling is off by default, so the default run reproduces
    that miss; `--tiling on` recovers the face at its true location."""
    src, (fx, fy) = make_large_frame(tmp_path)

    # default: tiling OFF -> letterbox passes miss the tiny face, fail closed
    base = load_json(run_cli([str(src), "--outdir", str(outdir / "a")], tmp_path))["results"][0]
    assert base["faces"] == 0, base
    assert base["status"] == "review"

    # --tiling on: native 640-tile sweep recovers the face near where we pasted it
    on = load_json(
        run_cli([str(src), "--outdir", str(outdir / "b"), "--tiling", "on"], tmp_path)
    )["results"][0]
    assert on["faces"] >= 1, on
    x1, y1, x2, y2 = last_audit(outdir / "b")["faces"][0]["bbox"]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    assert abs(cx - fx) < 80 and abs(cy - fy) < 80, (cx, cy, fx, fy)


def test_small_image_not_tiled_even_when_on(tmp_path, outdir):
    """`--tiling on` must be a no-op for frames below the trigger: a small
    faceless image still fails closed the same way, with no error."""
    import numpy as np

    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (400, 500, 3)).astype("uint8")
    src = tmp_path / "small.png"
    Image.fromarray(arr, "RGB").save(src, "PNG")

    proc = run_cli([str(src), "--outdir", str(outdir), "--tiling", "on"], tmp_path)
    assert proc.returncode == 2
    data = load_json(proc)
    assert data["results"][0]["status"] == "review"
    assert "no_faces" in data["results"][0]["reasons"]
