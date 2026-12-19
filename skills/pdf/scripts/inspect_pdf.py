#!/usr/bin/env python3
"""Quick PDF triage: pages, encryption, text vs scan, forms (AcroForm/XFA), signatures, attachments, scripts."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:
    print("pypdf is missing. Run: python install_dependencies.py --task read", file=sys.stderr)
    raise SystemExit(2)


def resolve(obj):
    return obj.get_object() if hasattr(obj, "get_object") else obj


def count_images(page) -> int:
    """Count image XObjects without decoding them (works without Pillow)."""
    total = 0
    try:
        xobjects = resolve(resolve(page.get("/Resources", {})).get("/XObject", {}))
        for item in xobjects.values():
            item = resolve(item)
            if item.get("/Subtype") == "/Image":
                total += 1
            elif item.get("/Subtype") == "/Form":
                inner = resolve(resolve(item.get("/Resources", {})).get("/XObject", {}))
                total += sum(1 for v in inner.values() if resolve(v).get("/Subtype") == "/Image")
    except Exception:
        pass
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("--password", default=None, help="password supplied by the user (never guess one)")
    ap.add_argument("--max-pages", type=int, default=30, help="how many pages to sample for text/image stats")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    if not args.input.is_file():
        ap.error(f"File not found: {args.input}")

    info: dict = {"file": str(args.input), "size_bytes": args.input.stat().st_size}
    try:
        reader = PdfReader(str(args.input))
    except Exception as exc:
        print(f"Cannot open PDF: {exc}", file=sys.stderr)
        return 1
    info["encrypted"] = reader.is_encrypted
    if reader.is_encrypted:
        ok = reader.decrypt(args.password or "")
        info["decrypted"] = bool(ok)
        if not ok:
            info["note"] = "Password required; ask the user for it. Do not try to guess or bypass."
            print(json.dumps(info, ensure_ascii=False, indent=2) if args.json else
                  "Encrypted PDF: a password is required (use --password). Do not guess or bypass it.")
            return 3
    try:
        info["pages"] = len(reader.pages)
    except Exception as exc:
        print(f"Cannot read the page tree (damaged file?): {exc}", file=sys.stderr)
        return 1
    meta = reader.metadata
    info["metadata"] = {k.lstrip("/"): str(v) for k, v in (meta or {}).items()} if meta else {}

    sample = list(range(min(info["pages"], args.max_pages)))
    text_pages = scan_like = 0
    per_page = []
    for i in sample:
        page = reader.pages[i]
        try:
            chars = len((page.extract_text() or "").strip())
        except Exception:
            chars = -1
        images = count_images(page)
        per_page.append({"page": i + 1, "chars": chars, "images": images})
        if chars >= 20:
            text_pages += 1
        elif images:
            scan_like += 1
    info["sampled_pages"] = len(sample)
    info["pages_with_text"] = text_pages
    info["scan_like_pages"] = scan_like
    info["per_page"] = per_page

    root = resolve(reader.trailer["/Root"])
    acro = resolve(root.get("/AcroForm")) if root.get("/AcroForm") else None
    form = {"acroform": acro is not None}
    if acro is not None:
        fields = reader.get_fields() or {}
        form["fields"] = len(fields)
        form["xfa"] = "/XFA" in acro
        form["need_appearances"] = bool(acro.get("/NeedAppearances", False))
        sigs = [n for n, f in fields.items() if f.get("/FT") == "/Sig"]
        form["signature_fields"] = len(sigs)
        form["signed"] = sum(1 for n in sigs if fields[n].get("/V"))
    info["form"] = form
    try:
        info["attachments"] = sorted(reader.attachments.keys())
    except Exception:
        info["attachments"] = []
    names = resolve(root.get("/Names", {})) if root.get("/Names") else {}
    info["javascript_or_autoaction"] = bool("/JavaScript" in names or "/OpenAction" in root or "/AA" in root)

    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    print(f"File: {args.input.name} ({info['size_bytes']:,} bytes) | pages: {info['pages']} | encrypted: {info['encrypted']}")
    for k in ("Title", "Author", "Producer", "CreationDate"):
        if k in info["metadata"]:
            print(f"  {k}: {info['metadata'][k]}")
    print(f"Text check (first {info['sampled_pages']} page(s)): {text_pages} with extractable text, {scan_like} look scanned (image, no text)")
    if scan_like and scan_like >= max(1, info["sampled_pages"] // 2):
        print("  -> Mostly scanned: use OCR (task 'ocr') or render pages and read them visually.")
    elif text_pages == 0:
        print("  -> No extractable text and no images found: render pages to see what is drawn (could be vector text/outlines).")
    if any(p["chars"] == -1 for p in per_page):
        print("  -> Text extraction failed on some pages; render them to check.")
    if form["acroform"]:
        print(f"Form: AcroForm with {form['fields']} field(s)" + (" | XFA present: standard tools cannot fill it" if form["xfa"] else ""))
        if form["signature_fields"]:
            print(f"  Signature fields: {form['signature_fields']} ({form['signed']} signed). Editing a signed PDF invalidates signatures.")
    else:
        print("Form: no AcroForm (a visible form may be flat/scanned)")
    if info["attachments"]:
        print("Attachments (do not open/execute):", ", ".join(info["attachments"][:10]))
    if info["javascript_or_autoaction"]:
        print("WARNING: PDF has JavaScript or an automatic action. Do not execute anything from it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
