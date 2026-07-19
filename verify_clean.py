#!/usr/bin/env python3
"""Byte-level metadata verifier for redacted photo outputs (stdlib only).

Whitelist philosophy: instead of hunting known-bad metadata (EXIF, XMP, IPTC,
GPS, thumbnails, text chunks), this parser enumerates every container segment
and fails on anything not on a short allowlist of purely structural segments.
Novel, private, or malformed segments therefore fail closed.

Allowed PNG chunks:  IHDR, IDAT, IEND               (8-bit RGB/RGBA only)
Allowed JPEG marks:  SOI DQT SOF0 SOF2 DHT DRI RSTn SOS EOI,
                     plus APP0 only as a bare JFIF header (<= 18 bytes)

Anything after IEND / EOI is a violation (classic hidden-data channel).

Exit codes (CLI): 0 all files clean, 1 violations found, 3 unreadable input.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
PNG_ALLOWED = {b"IHDR", b"IDAT", b"IEND"}
# colour type 2 = truecolour (RGB), 6 = truecolour + alpha (RGBA)
PNG_ALLOWED_COLOUR_TYPES = {2, 6}

JPEG_STANDALONE = {0xD8, 0xD9} | set(range(0xD0, 0xD8))  # SOI, EOI, RST0-7
# structural segments that may appear between SOI and SOS
JPEG_ALLOWED_SEGMENTS = {0xDB, 0xC0, 0xC2, 0xC4, 0xDD}  # DQT, SOF0, SOF2, DHT, DRI
# segments that may follow an entropy-coded scan (progressive JPEG re-tables)
JPEG_ALLOWED_AFTER_SCAN = {0xDA, 0xC4, 0xDB, 0xDD, 0xD9}
JFIF_APP0_MAX_LEN = 18  # length field value for a bare JFIF header (16) + slack


def verify_png(data: bytes) -> list[str]:
    """Return a list of violations (empty = clean)."""
    v: list[str] = []
    if len(data) < 8 or data[:8] != PNG_MAGIC:
        return ["not a PNG (bad magic)"]
    pos = 8
    seen_ihdr = seen_iend = False
    while pos + 8 <= len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        ctype = data[pos + 4 : pos + 8]
        chunk_end = pos + 8 + length + 4  # data + CRC
        if chunk_end > len(data):
            v.append(f"truncated chunk {ctype!r} at offset {pos}")
            return v
        if not seen_ihdr:
            if ctype != b"IHDR":
                v.append(f"first chunk is {ctype!r}, not IHDR")
            else:
                seen_ihdr = True
                bit_depth = data[pos + 16]
                colour_type = data[pos + 17]
                if bit_depth != 8:
                    v.append(f"bit depth {bit_depth} (only 8 allowed)")
                if colour_type not in PNG_ALLOWED_COLOUR_TYPES:
                    v.append(
                        f"colour type {colour_type} (only RGB/RGBA allowed — "
                        "palette or grayscale outputs are unexpected)"
                    )
        if ctype not in PNG_ALLOWED:
            v.append(f"disallowed chunk {ctype.decode('latin1')!r}")
        if ctype == b"IEND":
            seen_iend = True
            trailing = len(data) - chunk_end
            if trailing:
                v.append(f"{trailing} bytes of data after IEND")
            return v
        pos = chunk_end
    if not seen_iend:
        v.append("no IEND chunk (truncated file)")
    return v


def verify_jpeg(data: bytes) -> list[str]:
    """Return a list of violations (empty = clean)."""
    v: list[str] = []
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return ["not a JPEG (bad magic)"]
    pos = 2
    while pos + 2 <= len(data):
        if data[pos] != 0xFF:
            v.append(f"expected marker at offset {pos}, found 0x{data[pos]:02X}")
            return v
        marker = data[pos + 1]
        if marker == 0xD9:  # EOI
            trailing = len(data) - (pos + 2)
            if trailing:
                v.append(f"{trailing} bytes of data after EOI")
            return v
        if marker in JPEG_STANDALONE:
            pos += 2
            continue
        if pos + 4 > len(data):
            v.append("truncated segment header")
            return v
        (seg_len,) = struct.unpack(">H", data[pos + 2 : pos + 4])
        if seg_len < 2 or pos + 2 + seg_len > len(data):
            v.append(f"bad segment length {seg_len} at offset {pos}")
            return v
        payload = data[pos + 4 : pos + 2 + seg_len]

        if marker == 0xE0:
            if not payload.startswith(b"JFIF\x00") or seg_len > JFIF_APP0_MAX_LEN:
                v.append(
                    f"APP0 is not a bare JFIF header (len={seg_len}, "
                    f"payload starts {payload[:5]!r})"
                )
        elif marker == 0xDA:  # SOS — walk entropy-coded data to the next marker
            pos = _skip_entropy(data, pos + 2 + seg_len, v)
            if pos is None:
                return v
            continue
        elif marker not in JPEG_ALLOWED_SEGMENTS:
            name = {0xE1: "APP1/EXIF-XMP", 0xE2: "APP2/ICC", 0xED: "APP13/IPTC", 0xFE: "COM"}.get(
                marker, f"0x{marker:02X}"
            )
            v.append(f"disallowed segment {name}")
        pos += 2 + seg_len
    v.append("no EOI marker (truncated file)")
    return v


def _skip_entropy(data: bytes, pos: int, v: list[str]):
    """Advance past entropy-coded bytes; return offset of the next marker's 0xFF.

    Inside a scan, 0xFF is either stuffed (0xFF00) or a restart marker
    (0xFFD0-D7). The first other marker ends the scan and must be one of
    JPEG_ALLOWED_AFTER_SCAN (progressive files interleave DHT/DQT/SOS).
    """
    while pos < len(data) - 1:
        if data[pos] != 0xFF:
            pos += 1
            continue
        nxt = data[pos + 1]
        if nxt == 0x00 or 0xD0 <= nxt <= 0xD7:
            pos += 2
            continue
        if nxt not in JPEG_ALLOWED_AFTER_SCAN:
            v.append(f"disallowed marker 0x{nxt:02X} after scan data")
            return None
        return pos
    v.append("scan data ran off end of file (no EOI)")
    return None


def verify_bytes(data: bytes, expected_format: str) -> list[str]:
    """expected_format: 'png' or 'jpeg'. Returns violations (empty = clean)."""
    fmt = expected_format.lower()
    if fmt == "png":
        return verify_png(data)
    if fmt in ("jpeg", "jpg"):
        return verify_jpeg(data)
    return [f"unsupported format {expected_format!r}"]


def verify_file(path: Path) -> list[str]:
    data = path.read_bytes()
    if data[:8] == PNG_MAGIC:
        return verify_png(data)
    if data[:2] == b"\xff\xd8":
        return verify_jpeg(data)
    return ["unrecognized file type (neither PNG nor JPEG)"]


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: verify_clean.py FILE [FILE...]", file=sys.stderr)
        return 3
    any_violation = False
    for name in argv:
        path = Path(name)
        try:
            violations = verify_file(path)
        except OSError as e:
            print(f"{name}: UNREADABLE ({e})")
            return 3
        if violations:
            any_violation = True
            print(f"{name}: FAIL")
            for item in violations:
                print(f"    {item}")
        else:
            print(f"{name}: clean")
    return 1 if any_violation else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
