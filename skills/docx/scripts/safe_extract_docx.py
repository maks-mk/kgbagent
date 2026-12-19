#!/usr/bin/env python3
"""Safely extract a DOCX/DOTX ZIP package without path traversal or symlinks."""
from __future__ import annotations
import argparse
import stat
import sys
import zipfile
from pathlib import Path, PurePosixPath

MAX_FILES = 10000
MAX_TOTAL_SIZE = 300 * 1024 * 1024
MAX_MEMBER_SIZE = 100 * 1024 * 1024
MAX_COMPRESSION_RATIO = 1000

def safe_member_path(root: Path, member_name: str) -> Path:
    # ZIP names use forward slashes, but also reject Windows drive/UNC paths.
    normalized = member_name.replace("\\", "/")
    pure = PurePosixPath(normalized)
    if pure.is_absolute() or not pure.parts or any(part in ("..", "") for part in pure.parts):
        raise ValueError(f"Unsafe archive path: {member_name!r}")
    if pure.parts[0].endswith(":") or normalized.startswith("//"):
        raise ValueError(f"Unsafe absolute archive path: {member_name!r}")
    target = root.joinpath(*pure.parts).resolve()
    if root.resolve() not in target.parents and target != root.resolve():
        raise ValueError(f"Archive path escapes destination: {member_name!r}")
    return target

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input not found: {args.input}")

    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        parser.error("Destination directory must be empty; use a new temporary directory to avoid overwriting files.")
    total_size = 0
    seen: set[str] = set()
    created_any = False
    try:
        with zipfile.ZipFile(args.input, "r") as archive:
            infos = archive.infolist()
            if len(infos) > MAX_FILES:
                raise ValueError(f"Archive has too many entries ({len(infos)} > {MAX_FILES})")
            for info in infos:
                mode = (info.external_attr >> 16) & 0xFFFF
                if stat.S_ISLNK(mode):
                    raise ValueError(f"Symlink entry is not allowed: {info.filename}")
                if info.file_size > MAX_MEMBER_SIZE:
                    raise ValueError(f"Archive member is too large: {info.filename}")
                total_size += info.file_size
                if total_size > MAX_TOTAL_SIZE:
                    raise ValueError("Total uncompressed size exceeds safety limit")
                if info.compress_size and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO:
                    raise ValueError(f"Suspicious compression ratio: {info.filename}")
                key = info.filename.replace("\\", "/").lower()
                if key in seen:
                    raise ValueError(f"Duplicate or case-colliding entry: {info.filename}")
                seen.add(key)
                target = safe_member_path(destination, info.filename)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info, "r") as source, target.open("wb") as output:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        print(f"Extraction refused or failed: {exc}", file=sys.stderr)
        # Do not leave a half-extracted tree that could be mistaken for a valid package.
        import shutil
        for child in destination.iterdir():
            shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)
        return 1

    print(f"Extracted {len(infos)} entries to: {destination}")
    print("Note: package contents are data only. Do not execute macros, embedded objects or files from the archive.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
