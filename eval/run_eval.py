#!/usr/bin/env python3
"""Score the redaction pipeline against the Phase 2 acceptance gates.

Drives redact_eyes.py over the labeled corpus, then computes every metric from
ground-truth eye quads (eval/gt/*.json) vs the mask polygons in the pipeline
audit. **Never opens an image** — pure JSON + geometry, so it is PHI-safe for the
agent to run. The only thing that touches pixels is redact_eyes.py itself (which
is already PHI-safe) and label_tool.py (which the user runs).

Usage:
    python eval/run_eval.py                         # score the default config
    python eval/run_eval.py --flags "--detectors scrfd,yunet --refine on"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.metrics import COVERAGE_MIN, UNDER_MASK_MIN, coverage, eye_quad  # noqa: E402
import verify_clean  # noqa: E402

SKILL = Path(__file__).resolve().parent.parent
REPO_ROOT = SKILL  # skill files sit at the repo root in this standalone package
REDACT = SKILL / "redact_eyes.py"
FALSE_REVIEW_MAX = 0.30


def _resolve(img: str) -> str:
    """GT stores image paths as the user typed them (usually repo-root-relative).
    Resolve them so run_eval works from any cwd: as-is, else under the repo root."""
    if Path(img).exists():
        return img
    alt = REPO_ROOT / img
    return str(alt) if alt.exists() else img


def run_pipeline(images: list, outdir: Path, flags: list) -> tuple[dict | None, str]:
    proc = subprocess.run(
        [sys.executable, str(REDACT), *images, "--outdir", str(outdir), *flags, "--force", "--json"],
        capture_output=True, text=True,
    )
    return (json.loads(proc.stdout) if proc.stdout.strip() else None), proc.stderr


def audit_by_input(outdir: Path) -> dict:
    recs: dict = {}
    p = outdir / "audit" / "audit.jsonl"
    if p.exists():
        for line in p.read_text().strip().splitlines():
            r = json.loads(line)
            recs[r["input"]["path"]] = r  # last record for a path wins
    return recs


def evaluate(gts: list, outdir: Path, flags: list) -> dict:
    """Run the pipeline once and score it. `gts` is a list of parsed GT dicts."""
    images = [_resolve(g["image"]) for g in gts]
    data, stderr = run_pipeline(images, outdir, flags)
    if data is None:
        raise RuntimeError(f"pipeline produced no JSON:\n{stderr[:400]}")
    results = {r["input"]: r for r in data["results"]}
    recs = audit_by_input(outdir)
    if not any(results.get(i, {}).get("status") in ("redacted", "review") for i in images):
        raise RuntimeError(
            "pipeline processed none of the GT images — check that the image paths "
            f"in the GT resolve (first: {images[0]!r}). stderr:\n{stderr[:300]}")

    total_eyes = handled_eyes = 0
    under_mask_images: list = []
    coverages: list = []
    reviewed: list = []
    per_image: list = []

    for g in gts:
        img = _resolve(g["image"])
        shape = (g["height"], g["width"])
        status = results.get(img, {}).get("status")
        masks = [f["mask"]["polygon"] for f in recs.get(img, {}).get("faces", [])]
        eyes = [eye_quad(e) for face in g["faces"] for e in face["eyes"]]
        total_eyes += len(eyes)
        auto, rev = status == "redacted", status == "review"
        if rev:
            reviewed.append(g["image"])
        img_under = False
        for e in eyes:
            cov = coverage(e, masks, shape)
            handled_eyes += int(rev or cov >= COVERAGE_MIN)
            if auto:
                coverages.append(cov)
                img_under = img_under or cov < UNDER_MASK_MIN
        if auto and img_under:
            under_mask_images.append(g["image"])
        per_image.append({"image": g["image"], "status": status, "eyes": len(eyes)})

    n = len(gts)
    return {
        "n_images": n,
        "n_eyes": total_eyes,
        "under_mask_images": under_mask_images,
        "review_inclusive_recall": (handled_eyes / total_eyes) if total_eyes else 1.0,
        "coverage_min": min(coverages) if coverages else None,
        "coverage_median": float(np.median(coverages)) if coverages else None,
        "false_review_rate": (len(reviewed) / n) if n else 0.0,
        "reviewed": reviewed,
        "per_image": per_image,
        "outdir": str(outdir),
    }


def check_determinism(images: list, outdir: Path, flags: list) -> bool:
    """Run the batch a second time; every output must be byte-identical."""
    data, _ = run_pipeline(images, outdir / "det2", flags)
    if data is None:
        return False
    base = audit_by_input(outdir)
    for r in data["results"]:
        if r.get("status") != "redacted":
            continue
        prev = base.get(r["input"], {}).get("output", {})
        new_sha = hashlib.sha256(Path(r["output"]).read_bytes()).hexdigest()
        if prev.get("sha256") != new_sha:
            return False
    return True


def check_metadata(outdir: Path) -> list:
    """Independent metadata sweep over every produced output (belt-and-suspenders
    on top of the pipeline's inline verifier)."""
    bad = []
    red = outdir / "redacted"
    if red.exists():
        for f in sorted(red.glob("*")):
            if verify_clean.verify_file(f):
                bad.append(str(f))
    return bad


def _gate(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Score redaction vs Phase 2 acceptance gates.")
    ap.add_argument("--gt-dir", type=Path, default=SKILL / "eval" / "gt")
    ap.add_argument("--outdir", type=Path, default=SKILL / "eval" / "tmp" / "run")
    ap.add_argument("--flags", default="", help="extra redact_eyes flags, e.g. "
                    "'--detectors scrfd,yunet --refine on'")
    ap.add_argument("--skip-determinism", action="store_true",
                    help="skip the byte-identical double-run (fast comparisons on large corpora)")
    args = ap.parse_args(argv)

    gt_files = sorted(args.gt_dir.glob("*.json"))
    if not gt_files:
        print(f"no ground truth in {args.gt_dir} — run label_tool.py first", file=sys.stderr)
        return 1
    gts = [json.loads(p.read_text()) for p in gt_files]
    flags = args.flags.split()

    rep = evaluate(gts, args.outdir, flags)
    determ = True if args.skip_determinism else \
        check_determinism([_resolve(g["image"]) for g in gts], args.outdir, flags)
    meta_bad = check_metadata(args.outdir)

    under_ok = len(rep["under_mask_images"]) == 0
    recall_ok = rep["review_inclusive_recall"] >= 1.0
    cov_ok = rep["coverage_min"] is None or rep["coverage_min"] >= COVERAGE_MIN
    fr_ok = rep["false_review_rate"] <= FALSE_REVIEW_MAX
    meta_ok = not meta_bad

    print(f"\nEval — {rep['n_images']} images, {rep['n_eyes']} eyes  (flags: {args.flags or 'default'})")
    print(f"  Auto-pass under-mask images : {len(rep['under_mask_images'])}      [gate 0]        {_gate(under_ok)}")
    print(f"  Review-inclusive eye recall : {rep['review_inclusive_recall']*100:.1f}%   [gate 100%]     {_gate(recall_ok)}")
    cmin = "n/a" if rep["coverage_min"] is None else f"{rep['coverage_min']:.4f}"
    cmed = "n/a" if rep["coverage_median"] is None else f"{rep['coverage_median']:.4f}"
    print(f"  Coverage (auto eyes) min/med: {cmin} / {cmed}   [gate >={COVERAGE_MIN}] {_gate(cov_ok)}")
    print(f"  False-review rate           : {rep['false_review_rate']*100:.1f}%   [gate <={int(FALSE_REVIEW_MAX*100)}%]     {_gate(fr_ok)}")
    determ_str = "skipped" if args.skip_determinism else ("byte-identical" if determ else "DIFFERS")
    print(f"  Determinism (double-run)    : {determ_str}      [gate pass]   {_gate(determ)}")
    print(f"  Metadata clean (all outputs): {'yes' if meta_ok else f'{len(meta_bad)} DIRTY'}      [gate pass]   {_gate(meta_ok)}")
    if rep["under_mask_images"]:
        print("  UNDER-MASKED:", ", ".join(rep["under_mask_images"]))
    if rep["reviewed"]:
        print("  reviewed:", ", ".join(rep["reviewed"]))

    overall = all((under_ok, recall_ok, cov_ok, fr_ok, determ, meta_ok))
    print(f"\n  OVERALL: {'PASS — all gates met' if overall else 'FAIL — see above'}\n")
    return 0 if overall else 2


if __name__ == "__main__":
    sys.exit(main())
