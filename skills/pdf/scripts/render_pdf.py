#!/usr/bin/env python3
"""Render PDF pages to PNG with pypdfium2 (no Poppler needed)."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

try:
    import pypdfium2 as pdfium
    import PIL  # noqa: F401  (bitmap.to_pil needs Pillow)
except ImportError as exc:
    print(f"Missing Python package: {exc.name}. Run: python install_dependencies.py --task render", file=sys.stderr)
    raise SystemExit(2)


def parse_pages(spec: str, total: int) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return [p for p in out if 1 <= p <= total]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("--outdir", type=Path, default=Path("rendered"))
    ap.add_argument("--pages", default="1-10", help="e.g. 1-3,7 (default: first 10; large PDFs use a lot of memory)")
    ap.add_argument("--scale", type=float, default=1.5, help="1.0 = 72 DPI; 1.5-2.0 is normal for review")
    ap.add_argument("--password", default=None)
    args = ap.parse_args()
    if not args.input.is_file():
        ap.error(f"File not found: {args.input}")
    try:
        pdf = pdfium.PdfDocument(str(args.input), password=args.password)
    except Exception as exc:
        print(f"Cannot open PDF: {exc}", file=sys.stderr)
        return 1
    pages = parse_pages(args.pages, len(pdf))
    args.outdir.mkdir(parents=True, exist_ok=True)
    for number in pages:
        target = args.outdir / f"{args.input.stem}-page-{number:03}.png"
        pdf[number - 1].render(scale=args.scale).to_pil().save(target)
        print(target)
    print(f"Pages in PDF: {len(pdf)}; rendered: {len(pages)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
