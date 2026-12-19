#!/usr/bin/env python3
"""Render a DOCX to PDF with LibreOffice (isolated profile, timeout) and then to PNG pages."""
from __future__ import annotations
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_dependencies import find_executable  # noqa: E402


def parse_pages(spec: str, total: int) -> list[int]:
    pages: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            pages.extend(range(int(a), int(b) + 1))
        else:
            pages.append(int(part))
    return [p for p in pages if 1 <= p <= total]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("--outdir", type=Path, default=Path("rendered"))
    ap.add_argument("--pages", default="1-10", help="e.g. 1-3,5 (default: first 10 pages)")
    ap.add_argument("--scale", type=float, default=1.5)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--pdf-only", action="store_true", help="convert to PDF but skip PNG pages")
    args = ap.parse_args()
    if not args.input.is_file():
        ap.error(f"File not found: {args.input}")

    soffice = find_executable("soffice")
    if not soffice:
        print("LibreOffice (soffice) was not found, so the document was NOT rendered or visually checked.\n"
              "Install LibreOffice or set SOFFICE_PATH to soffice(.exe).", file=sys.stderr)
        return 2
    args.outdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        profile = Path(tmp, "profile").resolve().as_uri()  # isolated profile: no lock clashes with a running LibreOffice
        out_tmp = Path(tmp, "out")
        out_tmp.mkdir()
        cmd = [soffice, f"-env:UserInstallation={profile}", "--headless", "--convert-to", "pdf",
               "--outdir", str(out_tmp), str(args.input.resolve())]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, check=False)
        except subprocess.TimeoutExpired:
            print(f"LibreOffice did not finish within {args.timeout}s.", file=sys.stderr)
            return 1
        produced = out_tmp / (args.input.stem + ".pdf")
        if proc.returncode != 0 or not produced.is_file():
            print("LibreOffice conversion failed:", (proc.stderr or proc.stdout).strip(), file=sys.stderr)
            return 1
        pdf_path = args.outdir / produced.name
        shutil.copyfile(produced, pdf_path)
    print(f"PDF: {pdf_path}")
    if args.pdf_only:
        return 0

    try:
        import pypdfium2 as pdfium
        import PIL  # noqa: F401  (needed by bitmap.to_pil)
    except ImportError as exc:
        print(f"Cannot make PNG pages ({exc.name} missing). Run: python install_dependencies.py --task render", file=sys.stderr)
        return 2
    pdf = pdfium.PdfDocument(str(pdf_path))
    total = len(pdf)
    wanted = parse_pages(args.pages, total)
    for number in wanted:
        target = args.outdir / f"{args.input.stem}-page-{number:03}.png"
        pdf[number - 1].render(scale=args.scale).to_pil().save(target)
        print(f"PNG: {target}")
    print(f"Pages in document: {total}; rendered: {len(wanted)}")
    print("This is LibreOffice's rendering, not Word's: fonts and pagination may differ slightly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
