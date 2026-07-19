# photo-redaction

Mask the eyes of every face in extraoral patient photos (PNG/JPEG), fully locally on CPU,
before storage or sharing. Packaged as a Claude Code Agent Skill (`SKILL.md` + CLI script)
that also runs standalone from the terminal.

> **Honest scope (read first).** This is a **demo / proof-of-concept.** Eye masking
> **reduces casual identifiability** — it does **not** de-identify. A facial photograph
> remains a HIPAA Safe Harbor identifier (45 CFR 164.514(b)(2)(i)(Q)) after the eyes are
> masked, and journals following ICMJE guidance do not accept eye bars as sufficient
> anonymization. **Outputs remain PHI.** Do not treat these files as safe to release.

- **Recall-first, fail-closed:** no face found or low confidence ⇒ the image is routed to
  a human, never silently returned unredacted.
- **Every face, every view:** frontal, oblique, and lateral profiles; a single visible
  profile eye is still masked. Detects and masks bystanders, not just the patient.
- **Leak-proof outputs:** originals never modified; new copies are re-encoded from raw
  pixels with **all** metadata stripped (EXIF/IPTC/XMP/GPS + embedded thumbnails) and
  gated by a byte-level whitelist verifier before they are written.

## Agent / PHI rule (the whole point)

**Neither an AI agent nor any tool may open a patient image** — an original or a redacted
output. Pixels in a model's context are transmitted to a cloud API, which is a PHI breach.
The agent drives this script and reads only its JSON/audit text; **visual QA is a human
job.** See `SKILL.md` for the full agent-conduct contract, and **Security** below for the
recommended `Read` deny rules that enforce it.

## Setup (one-time; zero runtime network)

Homebrew Python 3.12 is required — the system Python (3.14) is too new for the pinned
computer-vision wheels.

```bash
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install --require-hashes -r requirements.txt
python setup_models.py     # one-time, sha256-verified
```

`setup_models.py` is the only network call in the skill (model weights, inbound only,
hash-pinned in `models/MANIFEST.json`). After that, inference is fully offline. Pinned
runtime: onnxruntime 1.27.0 · opencv-contrib-python 4.11.0.86 · mediapipe 0.10.35 ·
pillow 12.3.0 · numpy 2.5.1.

## Quickstart

```bash
source .venv/bin/activate

# Dry run — detect + plan, write nothing:
python redact_eyes.py /path/to/photo.png --dry-run --json

# Redact one image (opaque bar, default):
python redact_eyes.py /path/to/photo.png

# Redact a whole folder, expect exactly one face per photo, machine-readable output:
python redact_eyes.py /path/to/folder/ --expected-faces 1 --json

# Permissive-license mode (YuNet only — no research-only weights):
python redact_eyes.py /path/to/folder/ --detectors yunet

# Opt-in recall aid for a known small face in a large frame:
python redact_eyes.py /path/to/big_frame.jpg --tiling on
```

Outputs land under `--outdir` (default `output/`):

```
output/
  redacted/<stem>_redacted.<ext>   # the masked copies (still PHI)
  audit/audit.jsonl                # one record per image: coords, scores, hashes — never pixels
  review_queue.json                # images that failed closed (no output written for them)
```

`--json` is what you (or an agent) should parse; without it you get a human summary line
per image. See `SKILL.md` for the full flag list, the `--json` schema, and reason codes.

### Exit codes (batch = worst-of)

`0` all clean & verified · `2` ≥1 routed to review · `3` input error · `4` env/model error
· `5` output verification failed (that output deleted). **Exit 0 ⇒ every image produced a
verified, metadata-clean output.**

## Review workflow

An image routed to review produces **no masked file** — `review_queue.json` lists the
original path, reason codes, and a detection summary. Open those originals yourself,
inspect them, and either re-run with adjusted flags (`--tiling on`, `--strictness high`,
`--expected-faces N`) or handle them manually. No best-effort "pending" copies are ever
created.

## Security & PHI handling

- **`Read` deny rules** — when you install this skill into a Claude Code project, add deny
  rules to that project's `.claude/settings.json` so an agent physically cannot read patient
  pixels — cover wherever you keep originals/outputs, plus this skill's eval PHI dirs.
  Example (paths relative to your project root):
  ```json
  { "permissions": { "deny": [
      "Read(./data/**)",
      "Read(./output/**)",
      "Read(**/photo-redaction/eval/tmp/**)",
      "Read(**/photo-redaction/eval/datasets/**)"
  ] } }
  ```
- `data/` and `output/` are PHI. `chmod 700 output/`, `chmod 600` the originals, keep
  FileVault on, and **do not place either under a cloud-synced directory** (macOS
  `Downloads` sometimes is).
- The audit log and `review_queue.json` embed original file paths → treat them as PHI too.
- `--anon-names` replaces output stems with sha256-derived names (the mapping lives only in
  the audit) when the input filenames themselves contain patient identifiers.
- Re-verify any output's metadata at any time: `python verify_clean.py output/redacted/*.<ext>`
  (byte-level parser; prints `clean` or the offending markers).

## Evaluation harness (`eval/`)

PHI-safe measurement: every metric is geometry over coordinates (ground-truth eye quads vs
audit mask polygons), so the pipeline is scored **without opening any image**.

- `eval/label_tool.py` — **USER-RUN ONLY.** It opens images to collect ground truth; an
  agent must never run it. Writes `eval/gt/<stem>.json`.
- `eval/run_eval.py` — drives the pipeline over the labeled corpus and reports against the
  acceptance gates (0 auto-pass under-masks, review-inclusive recall, coverage,
  false-review rate, determinism, metadata sweep). Agent-runnable — reads only JSON.
- `eval/augment.py` — builds rotated/scaled/re-encoded variants (with ground truth
  transformed in lockstep) into `eval/tmp/` for stress testing. **`eval/gt/`, `eval/tmp/`,
  and `eval/datasets/` are gitignored PHI.**

## Models & licenses

| Model | Role | License |
|---|---|---|
| SCRFD `det_10g` | primary detector + 5-pt landmarks (profile-robust) | InsightFace zoo — **non-commercial research only** (demo-approved, **NOT** clinic) |
| YuNet 2023mar | union partner; sole detector in `--detectors yunet` | **MIT** (opencv_zoo) |
| MediaPipe Face Landmarker | canthus refinement (opt-in `--refine`) | Apache-2.0 |

The default path uses SCRFD's research-only weights (demo-approved). `--detectors yunet` is
the fully permissive clinic-preview path (lower recall). A commercially-licensed model and,
realistically, full-face redaction are prerequisites for any real clinical deployment.

## Limitations

Eyes-only masking leaves periocular, brow, and face-shape identity; `blur`/`pixelate` are
partially reconstructable (use `bar` for anything shared). Faces below the detector's
suspicion floor (strong reflections, sub-16px background faces) can be missed — mitigated
by the `--expected-faces` guard and human QA sampling, not eliminated. Demographic
performance is measured on a tiny corpus, not proven. This tool does not, and is not
claimed to, achieve HIPAA de-identification.

## Development

```bash
source .venv/bin/activate
python -m pytest tests/ -q     # 54 tests
```

Determinism is byte-exact on a fixed machine (single-threaded ORT, pinned wheels).
