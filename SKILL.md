---
name: photo-redaction
description: >-
  Redact, mask, de-identify, or anonymize the eyes of every face in extraoral
  patient photos (PNG/JPEG) before storage or sharing. Use when the user asks to
  "mask the eyes", "redact this patient photo", "de-identify these clinical/dental
  images", "black out faces", or similar. Detects every face fully locally on CPU,
  burns an eye mask into NEW copies, strips all metadata, and fails closed to human
  review on any uncertainty. Demo/PoC: reduces identifiability but does NOT achieve
  HIPAA de-identification. CRITICAL: the agent must never open a patient image —
  drive the CLI and read only its JSON.
---

# Photo Redaction — eye masking for extraoral patient photos

Masks the eye region (outer canthus to outer canthus, angled to head tilt, eyebrows
left visible) of every detected face in a photo, writing new metadata-stripped copies.
Recall-first and **fail-closed**: anything uncertain is routed to a human, never
silently returned unredacted.

## ⚠️ CRITICAL — agent conduct (read first; non-negotiable)

**Every image under `data/` and `output/` is real PHI.** Pixels placed in your context
are transmitted to a cloud API — that is a PHI breach. Therefore:

- **NEVER** open, `Read`, preview, screenshot, `cat`, base64, or otherwise load any
  patient image (an original **or** a redacted output) into your context — not to
  "check the result", not to "verify the mask", not for any reason. **Visual QA is the
  human's job, never yours.**
- **Drive `redact_eyes.py` from the CLI and consume ONLY its text/JSON output.** Use
  `--json` and read that. Report results **by file path and numbers** (faces, scores,
  exit codes) — never by describing what an image looks like.
- **Never pass an image path to a rendering, preview, vision, or "view file" tool**, and
  never embed one in a response.
- The one image you *may* run the tool on freely is the non-PHI smoke image
  (`models/smoke_frontal.jpg`, public domain) — for exercising the pipeline. Even then,
  read only the JSON; do not open the file.
- Recommend a hard backstop in the consuming project's `.claude/settings.json` — deny
  `Read` on the patient-image dirs (e.g. `data/`, `output/`) and this skill's `eval/tmp/`
  + `eval/datasets/`, so an agent physically cannot load a patient image even by mistake
  (see README → Security).

If you ever find yourself about to open an image to "make sure", stop — run
`verify_clean.py` (byte-level, prints a verdict) or read the audit JSON instead.

## What it does

Per image: load → apply EXIF orientation → detect every face (SCRFD, optionally +YuNet)
→ classify pose → build eye-mask geometry (frontal 5-point / mesh-refined / profile band
/ fallback band) → burn in (opaque bar by default) → re-encode with **all** metadata
stripped → byte-level whitelist verify + burn-in assertion → atomic write → append an
audit record. No face / low confidence / any failed check ⇒ **review, no output written**.

## Setup (one-time; zero runtime network)

```bash
/opt/homebrew/bin/python3.12 -m venv .venv        # Homebrew 3.12 — system 3.14 is too new
source .venv/bin/activate
pip install --require-hashes -r requirements.txt
python setup_models.py   # fetches + sha256-verifies weights
```

`setup_models.py` is the **only** network I/O in the skill (weights inbound only, one time,
sha256-pinned into `models/MANIFEST.json`). Inference is fully local, CPU-only (Apple
Silicon M1). Model binaries are not committed.

## Usage

```bash
python redact_eyes.py INPUTS... [options]
# INPUTS = files, directories, or globs; PNG and JPEG only (validated by magic bytes)
```

Read results with `--json` (below). Add `--dry-run` to detect and plan **without writing
any file**.

### Options (defaults are the safe/accepted path)

| Flag | Values (default) | Effect |
|---|---|---|
| `--outdir` | path (`output`) | output root: `redacted/`, `audit/`, `review_queue.json` |
| `--mode` | `bar`\|`blur`\|`pixelate` (`bar`) | mask style; **only `bar` is safe to share** (see compliance) |
| `--padding` | float (`0.20`) | mask padding as a fraction of eye span |
| `--strictness` | `standard`\|`high` (`standard`) | `high` raises auto-pass thresholds |
| `--expected-faces` | int (unset) | if set, any image whose face count ≠ N → review |
| `--detectors` | `scrfd`\|`yunet`\|`scrfd,yunet` (`scrfd`) | `yunet` = fully permissive-license mode |
| `--tiling` | `on`\|`off` (`off`) | opt-in native-res tile sweep for small faces in large frames |
| `--tta` | `on`\|`off` (`off`) | opt-in hflip + CLAHE detection-time augmentation |
| `--refine` | `on`\|`off` (`off`) | opt-in MediaPipe mesh canthus refinement (frontal/oblique) |
| `--anon-names` | flag | output stems become sha256-derived (mapping only in audit) |
| `--format` | `keep`\|`png`\|`jpeg` (`keep`) | output format; JPEG re-encodes at q95 |
| `--force` | flag | ignore the idempotency cache and reprocess |
| `--json` | flag | machine-readable result to stdout (**the only thing the agent reads**) |
| `--dry-run` | flag | detect + plan, write nothing |
| `--verbose` | flag | extra human-readable logging |

`--tiling`/`--tta`/`--refine`/`--detectors yunet` are **opt-in and default-off**; the
default path is byte-stable and measured neutral on the eval corpora. Turn them on only
for a known hard case (e.g. `--tiling on` for a real small face in a large frame).

### Exit codes (batch = worst-of, 5 > 4 > 3 > 2 > 0)

| Code | Meaning |
|---|---|
| `0` | all images auto-passed **and** produced a verified clean output |
| `2` | ≥1 image routed to review (fail-closed) — see `review_queue.json` |
| `3` | input error (unreadable / not PNG-or-JPEG / corrupt) |
| `4` | environment/model error (missing or hash-mismatched weights) |
| `5` | output verification failed — that output was **deleted**, image → review |

**Exit 0 is impossible unless every image produced a verified, metadata-clean output.**

### `--json` output (agent reads this)

```json
{
  "tool_version": "0.2.0",
  "config_sha256": "6e465b97…",
  "results": [
    {
      "input": "/abs/path/Photo01.png",
      "status": "redacted",          // redacted | review | skipped | error
      "output": "/abs/…/Photo01_redacted.png",  // null if review/dry-run/error
      "faces": 1,
      "reasons": [],                 // review/skip reason codes (below)
      "detections": [
        { "score": 0.903, "pose": "frontal", "mask_kind": "fivept" }
      ],                             // pose: frontal|profile · mask_kind: fivept|mesh|band|profile
      "exit_class": 0
    }
  ],
  "review_queue": "/abs/…/review_queue.json",  // null if nothing was routed to review
  "exit_code": 2
}
```

**Reason codes** (in `reasons`): `no_faces`, `weak_detection`, `face_below_auto`,
`count_mismatch`, `landmark_sanity`, `high_roll`, `clahe_only`, `verify_failed`,
`input_error: <detail>`. The full per-face detail (bbox, 5 keypoints, mask polygon,
scores, sanity results, model versions) lives in `<outdir>/audit/audit.jsonl` — also
coordinates and hashes only, never pixels.

## Review workflow (exit 2)

A review routing writes **no output image** — `review_queue.json` references the original
in place with reason codes and a detection summary. **The human** (never the agent) opens
the queued originals, inspects them, and re-runs with adjusted flags (e.g. `--tiling on`,
`--expected-faces`, `--strictness high`) or handles them manually. There are no
best-effort-masked "pending" copies anywhere — that would create extra PHI.

## Limitations & compliance (demo/PoC — honest scope)

**This is a demo.** Eye masking **reduces casual identifiability**. It does **NOT**
de-identify. Full-face photographic images and any comparable images are themselves a
HIPAA Safe Harbor identifier (45 CFR 164.514(b)(2)(i)(Q)); masking eyes removes none of
that status, and journals following ICMJE guidance do not accept eye bars as sufficient
anonymization (identifiable-image consent is still required). **Outputs remain PHI.**

The `blur` and `pixelate` modes are **weaker** than the default opaque `bar`: Gaussian
blur is partially invertible by deconvolution and pixelation by learned super-resolution,
so both can leak periocular identity. **`bar` is the only mode recommended for sharing;**
`blur`/`pixelate` exist for demo comparison only. Even a perfect bar leaves
periocular/brow/face-shape identity — re-identification risk is inherent to eyes-only
masking. Never claim HIPAA de-identification for these outputs.

Residual gaps (documented, not solved here): faces below the suspicion floor (strong
reflections, sub-16px background faces) can be missed — the `--expected-faces` guard and
human QA sampling mitigate but do not eliminate this; small-source landmark precision;
demographic performance is measured on a tiny corpus, not proven.

## Models & licenses

| Model | File | Role | License |
|---|---|---|---|
| SCRFD `det_10g` | `det_10g.onnx` | primary detector + 5-pt landmarks (profile-robust) | InsightFace zoo — **non-commercial research only** (demo-approved, **NOT** for clinic use) |
| YuNet 2023mar | `face_detection_yunet_2023mar.onnx` | union partner; sole detector in permissive mode | **MIT** (opencv_zoo) |
| MediaPipe Face Landmarker | `face_landmarker.task` | canthus refinement, frontal/oblique (opt-in `--refine`) | Apache-2.0 |

**Permissive-license mode:** `--detectors yunet` runs YuNet alone (MIT weights + Apache/MIT
code) — the clinic-preview path with no research-only weights. Lower profile/small-face
recall than the default SCRFD union; stated here honestly. A commercially-licensed detector
or a full-face/synthetic-replacement approach is required before any real clinical use.

## Related

- `README.md` — human operator guide (setup, security posture, eval harness).
- `verify_clean.py FILE…` — standalone byte-level metadata verifier (prints `clean`/violations).
- `eval/` — PHI-safe measurement harness; `eval/label_tool.py` is **user-run only** (it opens images).
