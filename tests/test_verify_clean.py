"""Whitelist verifier tests — synthetic bytes only, no patient data."""
import io
import struct

import numpy as np
from PIL import Image

import verify_clean


def fresh_png(mode="RGB", size=(40, 30)) -> bytes:
    arr = np.random.default_rng(1).integers(0, 255, (size[1], size[0], len(mode))).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, "PNG", compress_level=6)
    return buf.getvalue()


def fresh_jpeg(size=(40, 30)) -> bytes:
    arr = np.random.default_rng(1).integers(0, 255, (size[1], size[0], 3)).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, "JPEG", quality=95)
    return buf.getvalue()


def png_insert_chunk(data: bytes, ctype: bytes, payload: bytes) -> bytes:
    """Insert a chunk right after IHDR (offset 8 + 25-byte IHDR chunk)."""
    import zlib

    insert_at = 8 + 12 + 13
    chunk = struct.pack(">I", len(payload)) + ctype + payload
    chunk += struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)
    return data[:insert_at] + chunk + data[insert_at:]


def test_fresh_rgb_png_is_clean():
    assert verify_clean.verify_png(fresh_png("RGB")) == []


def test_fresh_rgba_png_is_clean():
    assert verify_clean.verify_png(fresh_png("RGBA")) == []


def test_png_text_chunk_fails():
    tainted = png_insert_chunk(fresh_png(), b"tEXt", b"Author\x00Mallory")
    assert any("tEXt" in v for v in verify_clean.verify_png(tainted))


def test_png_exif_chunk_fails():
    tainted = png_insert_chunk(fresh_png(), b"eXIf", b"\x00" * 8)
    assert any("eXIf" in v for v in verify_clean.verify_png(tainted))


def test_png_trailing_data_fails():
    assert any("after IEND" in v for v in verify_clean.verify_png(fresh_png() + b"hidden"))


def test_png_palette_output_fails():
    buf = io.BytesIO()
    Image.new("P", (10, 10)).save(buf, "PNG")
    assert verify_clean.verify_png(buf.getvalue())  # palette outputs unexpected


def test_fresh_jpeg_is_clean():
    assert verify_clean.verify_jpeg(fresh_jpeg()) == []


def test_jpeg_with_exif_fails():
    arr = np.zeros((30, 40, 3), dtype="uint8")
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, "JPEG", exif=exif.tobytes())
    violations = verify_clean.verify_jpeg(buf.getvalue())
    assert any("APP1" in v for v in violations)


def test_jpeg_with_comment_fails():
    data = fresh_jpeg()
    com = b"\xff\xfe" + struct.pack(">H", 2 + 6) + b"secret"
    tainted = data[:2] + com + data[2:]
    assert any("COM" in v for v in verify_clean.verify_jpeg(tainted))


def test_jpeg_trailing_data_fails():
    assert any("after EOI" in v for v in verify_clean.verify_jpeg(fresh_jpeg() + b"hidden"))


def test_progressive_jpeg_from_pillow_is_clean():
    arr = np.random.default_rng(2).integers(0, 255, (60, 80, 3)).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, "JPEG", quality=90, progressive=True)
    assert verify_clean.verify_jpeg(buf.getvalue()) == []
