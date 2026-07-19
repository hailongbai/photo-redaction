#!/usr/bin/env python3
"""One-time model fetcher for the photo-redaction skill.

Downloads the detector/landmark models, verifies or records sha256 pins in
models/MANIFEST.json, and leaves the runtime fully offline afterwards.

Trust model: first successful fetch records the sha256 (trust-on-first-use);
every later run verifies the cached file against the manifest and re-downloads
only on explicit --refresh. A hash mismatch is always a hard error.

No patient data is involved at any point; the only network I/O in the entire
skill lives in this script, and it moves model weights *inbound* only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent
MODELS_DIR = SKILL_DIR / "models"
MANIFEST_PATH = MODELS_DIR / "MANIFEST.json"

USER_AGENT = "photo-redaction-skill-setup/0.1 (local demo; one-time model fetch)"

# zip_member: fetch the archive, extract exactly this member, discard the rest.
# The buffalo_l pack also ships face-RECOGNITION weights (w600k_r50) — we
# deliberately never write those to disk; this tool must not become a
# re-identification toolkit.
MODELS = [
    {
        "name": "scrfd_det_10g",
        "file": "det_10g.onnx",
        "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
        "zip_member": "det_10g.onnx",
        "license": "InsightFace model zoo — non-commercial research use only (demo-approved; NOT for clinic use)",
        "role": "primary face detector + 5-point landmarks (profile-robust)",
    },
    {
        "name": "yunet_2023mar",
        "file": "face_detection_yunet_2023mar.onnx",
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "zip_member": None,
        "license": "MIT (opencv_zoo)",
        "role": "union-partner face detector; sole detector in permissive-license mode",
    },
    {
        "name": "mediapipe_face_landmarker",
        "file": "face_landmarker.task",
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "zip_member": None,
        "license": "Apache-2.0 (MediaPipe)",
        "role": "dense landmarks for canthus refinement on frontal/oblique faces",
    },
    {
        # Public-domain smoke-test portrait (official U.S. government work).
        # NOT patient data — safe for automated tests and for visual debugging.
        "name": "smoke_portrait_frontal",
        "file": "smoke_frontal.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/8/8d/President_Barack_Obama.jpg",
        "zip_member": None,
        "license": "Public domain (US federal government work)",
        "role": "non-PHI smoke-test image",
    },
]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)


def fetch_model(spec: dict, refresh: bool) -> dict:
    target = MODELS_DIR / spec["file"]
    if target.exists() and not refresh:
        return {"status": "cached", "path": target}

    with tempfile.TemporaryDirectory(dir=MODELS_DIR) as tmp:
        tmp_dl = Path(tmp) / "download.bin"
        print(f"  fetching {spec['url']}", flush=True)
        download(spec["url"], tmp_dl)

        if spec["zip_member"]:
            with zipfile.ZipFile(tmp_dl) as zf:
                member = next(
                    (n for n in zf.namelist() if n.endswith(spec["zip_member"])), None
                )
                if member is None:
                    raise RuntimeError(
                        f"{spec['name']}: member {spec['zip_member']} not in archive"
                    )
                tmp_extract = Path(tmp) / "member.bin"
                with zf.open(member) as src, tmp_extract.open("wb") as out:
                    shutil.copyfileobj(src, out, length=1 << 20)
            tmp_dl.unlink()  # drop the archive (and the unwanted models in it) ASAP
            tmp_final = tmp_extract
        else:
            tmp_final = tmp_dl

        tmp_final.replace(target)
    return {"status": "downloaded", "path": target}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh", action="store_true", help="re-download even if cached")
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="no network: verify cached files against MANIFEST.json and exit",
    )
    args = ap.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text())

    failures = []
    for spec in MODELS:
        name = spec["name"]
        target = MODELS_DIR / spec["file"]
        pinned = manifest.get(name, {}).get("sha256")

        if args.verify_only:
            if not target.exists():
                failures.append(f"{name}: missing file {target.name}")
            elif pinned is None:
                failures.append(f"{name}: no pin in MANIFEST.json")
            elif sha256_of(target) != pinned:
                failures.append(f"{name}: sha256 MISMATCH vs manifest pin")
            else:
                print(f"  ok       {name} ({target.name})")
            continue

        print(f"{name}:")
        result = fetch_model(spec, args.refresh)
        digest = sha256_of(target)
        if pinned and digest != pinned:
            target.unlink(missing_ok=True)
            failures.append(
                f"{name}: downloaded file sha256 {digest[:16]}… does not match "
                f"manifest pin {pinned[:16]}… — file deleted, refusing to proceed"
            )
            continue
        manifest[name] = {
            "file": spec["file"],
            "sha256": digest,
            "bytes": target.stat().st_size,
            "url": spec["url"],
            "zip_member": spec["zip_member"],
            "license": spec["license"],
            "role": spec["role"],
            "fetched_at": manifest.get(name, {}).get("fetched_at")
            if result["status"] == "cached"
            else datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        print(f"  {result['status']:10s} sha256={digest[:16]}…  {target.stat().st_size:,} B")

    if not args.verify_only:
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"\nmanifest written: {MANIFEST_PATH}")

    if failures:
        print("\nFAILURES:", file=sys.stderr)
        for f in failures:
            print(f"  {f}", file=sys.stderr)
        return 4
    print("all models present and pinned" if args.verify_only else "setup complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
