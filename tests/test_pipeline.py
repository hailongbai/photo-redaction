"""End-to-end pipeline tests. Uses only the public-domain smoke image and
synthetic images — never patient data."""
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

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


def test_no_face_image_fails_closed(tmp_path, outdir):
    """A faceless image must produce NO output file and exit 2."""
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (400, 500, 3)).astype("uint8")
    src = tmp_path / "wall.png"
    Image.fromarray(arr, "RGB").save(src, "PNG")

    proc = run_cli([str(src), "--outdir", str(outdir)], tmp_path)
    assert proc.returncode == 2
    data = load_json(proc)
    assert data["results"][0]["status"] == "review"
    assert "no_faces" in data["results"][0]["reasons"]
    assert not list((outdir / "redacted").glob("*")) if (outdir / "redacted").exists() else True
    queue = json.loads((outdir / "review_queue.json").read_text())
    assert queue["items"][0]["input"] == str(src)


@pytest.mark.skipif(not SMOKE.exists(), reason="smoke image not fetched")
def test_smoke_image_end_to_end(tmp_path, outdir):
    proc = run_cli([str(SMOKE), "--outdir", str(outdir), "--expected-faces", "1"], tmp_path)
    assert proc.returncode in (0, 2), proc.stderr
    data = load_json(proc)
    result = data["results"][0]
    assert result["faces"] >= 1

    if result["status"] == "redacted":
        out = Path(result["output"])
        assert out.exists()
        # output must be metadata-clean
        sys.path.insert(0, str(SKILL))
        import verify_clean

        assert verify_clean.verify_file(out) == []
        # audit record exists and carries mask coordinates
        audit = (outdir / "audit" / "audit.jsonl").read_text().strip().splitlines()
        rec = json.loads(audit[-1])
        assert rec["image_decision"] == "auto"
        assert rec["faces"][0]["mask"]["polygon"]
        assert rec["models"][0]["sha256"]
    else:
        # fail-closed path: no output file may exist
        assert result["output"] is None
        assert not (outdir / "redacted").exists() or not list((outdir / "redacted").glob("*"))


@pytest.mark.skipif(not SMOKE.exists(), reason="smoke image not fetched")
def test_determinism_and_idempotency(tmp_path, outdir):
    a = run_cli([str(SMOKE), "--outdir", str(outdir)], tmp_path)
    data_a = load_json(a)
    if data_a["results"][0]["status"] != "redacted":
        pytest.skip("smoke image review-routed under current thresholds")
    out = Path(data_a["results"][0]["output"])
    first = out.read_bytes()

    b = run_cli([str(SMOKE), "--outdir", str(outdir)], tmp_path)
    data_b = load_json(b)
    assert data_b["results"][0]["status"] == "skipped"  # idempotent re-run
    assert out.read_bytes() == first

    c = run_cli([str(SMOKE), "--outdir", str(outdir), "--force"], tmp_path)
    data_c = load_json(c)
    assert data_c["results"][0]["status"] == "redacted"
    assert out.read_bytes() == first  # byte-identical re-encode (determinism)


@pytest.mark.skipif(not SMOKE.exists(), reason="smoke image not fetched")
def test_exif_orientation_applied_before_detection(tmp_path, outdir):
    """Rotate the smoke image 90° and tag orientation=6: a correct pipeline
    orients first, so detection succeeds the same way as the upright image."""
    im = Image.open(SMOKE).convert("RGB")
    im = im.resize((im.width // 4, im.height // 4))
    rotated = im.transpose(Image.Transpose.ROTATE_270)  # raw pixels sideways
    exif = Image.Exif()
    exif[0x0112] = 6  # viewer must rotate 90 CW -> upright
    src = tmp_path / "oriented.jpg"
    rotated.save(src, "JPEG", quality=95, exif=exif.tobytes())

    proc = run_cli([str(src), "--outdir", str(outdir)], tmp_path)
    data = load_json(proc)
    result = data["results"][0]
    assert result["faces"] >= 1, "face must be found after EXIF orientation"
    if result["status"] == "redacted":
        out_im = Image.open(result["output"])
        assert (out_im.width, out_im.height) == (im.width, im.height)  # oriented dims
        assert out_im.getexif() == {}  # and no EXIF survives


def test_apng_routed_to_review(tmp_path, outdir):
    frames = [Image.new("RGB", (64, 64), c) for c in ("red", "blue")]
    src = tmp_path / "anim.png"
    frames[0].save(src, "PNG", save_all=True, append_images=frames[1:])

    proc = run_cli([str(src), "--outdir", str(outdir)], tmp_path)
    assert proc.returncode == 2
    data = load_json(proc)
    assert "multi_frame" in data["results"][0]["reasons"]


def test_corrupt_input_is_input_error(tmp_path, outdir):
    src = tmp_path / "junk.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage")
    proc = run_cli([str(src), "--outdir", str(outdir)], tmp_path)
    assert proc.returncode == 3
    data = load_json(proc)
    assert data["results"][0]["status"] == "error"


def test_unsupported_format_rejected(tmp_path, outdir):
    src = tmp_path / "img.gif"
    Image.new("RGB", (32, 32)).save(src, "GIF")
    proc = run_cli([str(src), "--outdir", str(outdir)], tmp_path)
    assert proc.returncode == 3


@pytest.mark.skipif(not SMOKE.exists(), reason="smoke image not fetched")
def test_dry_run_writes_nothing(tmp_path, outdir):
    proc = run_cli([str(SMOKE), "--outdir", str(outdir), "--dry-run"], tmp_path)
    assert proc.returncode in (0, 2)
    assert not outdir.exists()
