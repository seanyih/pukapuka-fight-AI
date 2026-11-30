#!/usr/bin/env python3
"""Unpack (and, for split tables, re-join) exact tables stored in this folder.

    python tables/unpack.py tables/4x4_W2D4.pktb.xz            -> 4x4_W2D4.pktb (next to it)
    python tables/unpack.py tables/4x4_W2D2T2.pktb.xz.part000   -> joins .part000, .part001, ... first
    python tables/unpack.py <file> --out /path/to/4x4_W2D4.pktb

Uses only the Python standard library (lzma, hashlib), so it works on Windows, macOS and
Linux.  If a <name>.sha256 file is present, the unpacked table is verified against it.

Splitting a large table for GitHub's 100 MB file limit (what was done for the parts):
    python tables/unpack.py --split tables/4x4_W2D2T2.pktb.xz --part-mb 95
"""
from __future__ import annotations

import argparse
import hashlib
import lzma
import re
import sys
from pathlib import Path

CHUNK = 1 << 24


def parts_of(path: Path) -> list[Path]:
    m = re.match(r"(.*)\.part\d+$", path.name)
    if not m:
        return [path]
    base = m.group(1)
    parts = sorted(path.parent.glob(base + ".part*"), key=lambda p: int(p.name.rsplit("part", 1)[1]))
    nums = [int(p.name.rsplit("part", 1)[1]) for p in parts]
    if nums != list(range(len(nums))):
        sys.exit(f"missing parts of {base}: found {nums}")
    return parts


class Joined:
    """Read several files as one stream."""

    def __init__(self, files: list[Path]):
        self.files = [open(f, "rb") for f in files]
        self.i = 0

    def read(self, n: int = -1) -> bytes:
        out = b""
        while self.i < len(self.files) and (n < 0 or len(out) < n):
            chunk = self.files[self.i].read(-1 if n < 0 else n - len(out))
            if not chunk:
                self.files[self.i].close()
                self.i += 1
                continue
            out += chunk
        return out


def unpack(src: Path, out: Path | None) -> Path:
    files = parts_of(src)
    name = re.sub(r"\.part\d+$", "", files[0].name)
    if out is None:
        out = files[0].parent / re.sub(r"\.xz$", "", name)
    sha_file = files[0].parent / (re.sub(r"\.xz$", "", name) + ".sha256")
    h = hashlib.sha256()
    dec = lzma.LZMADecompressor()
    stream = Joined(files)
    total = 0
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "wb") as f:
        while True:
            data = stream.read(CHUNK)
            if not data:
                break
            raw = dec.decompress(data)
            h.update(raw)
            f.write(raw)
            total += len(raw)
    if not dec.eof:
        sys.exit("the compressed data is incomplete (a part is missing or truncated)")
    if sha_file.exists():
        want = sha_file.read_text().split()[0]
        if h.hexdigest() != want:
            tmp.unlink()
            sys.exit(f"checksum mismatch: got {h.hexdigest()}, expected {want}")
        print("sha256 OK")
    tmp.replace(out)
    print(f"wrote {out} ({total:,} bytes)")
    return out


def split(src: Path, part_mb: int) -> None:
    size = part_mb << 20
    with open(src, "rb") as f:
        i = 0
        while True:
            data = f.read(size)
            if not data:
                break
            (src.parent / f"{src.name}.part{i:03d}").write_bytes(data)
            i += 1
    print(f"split {src} into {i} parts of at most {part_mb} MiB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--split", action="store_true", help="split FILE into parts instead of unpacking")
    ap.add_argument("--part-mb", type=int, default=95)
    a = ap.parse_args()
    if a.split:
        split(a.file, a.part_mb)
    else:
        unpack(a.file, a.out)


if __name__ == "__main__":
    main()
