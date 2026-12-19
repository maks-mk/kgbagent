#!/usr/bin/env python3
"""Pack an unpacked DOCX/DOTX directory back into a ZIP package and validate it."""
from __future__ import annotations
import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_docx import validate  # noqa: E402

JUNK = {".ds_store", "thumbs.db", "desktop.ini"}


def ordered_files(src: Path, reference: Path | None) -> list[Path]:
    files = [p for p in src.rglob("*") if p.is_file() and p.name.lower() not in JUNK]
    rel = {p.relative_to(src).as_posix(): p for p in files}
    order: list[str] = []
    if reference:
        with zipfile.ZipFile(reference) as ref:
            order = [n for n in ref.namelist() if n in rel]
    else:
        order = [n for n in ("[Content_Types].xml", "_rels/.rels") if n in rel]
    rest = sorted(n for n in rel if n not in set(order))
    return [rel[n] for n in order + rest]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, help="original DOCX: keep its entry order")
    parser.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = parser.parse_args()
    src = args.source_dir.resolve()
    out = args.output.resolve()
    if not src.is_dir():
        parser.error(f"Not a directory: {src}")
    if not (src / "[Content_Types].xml").is_file():
        parser.error("[Content_Types].xml must be in the root of the source directory")
    if src in out.parents:
        parser.error("Output file must not be inside the source directory")
    if out.exists() and not args.force:
        parser.error(f"Output exists (use --force to overwrite): {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in ordered_files(src, args.reference):
            archive.write(path, path.relative_to(src).as_posix())
    errors, warnings = validate(tmp)
    for w in warnings:
        print("WARNING:", w)
    if errors:
        print("Packed file FAILED validation; it was not saved:")
        for e in errors:
            print(" -", e)
        tmp.unlink(missing_ok=True)
        return 1
    tmp.replace(out)
    print(f"Packed and validated: {out}")
    print("Remember: structural validation only. Render the file to check the layout.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
