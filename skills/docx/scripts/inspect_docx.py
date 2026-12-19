#!/usr/bin/env python3
"""Dump a DOCX in reading order and report what a plain-text dump would miss."""
from __future__ import annotations
import argparse
import re
import sys
import zipfile
from pathlib import Path

try:
    from docx import Document
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph
except ImportError:
    print("python-docx is missing. Run: python install_dependencies.py --task read", file=sys.stderr)
    raise SystemExit(2)
from lxml import etree

PARSER = etree.XMLParser(resolve_entities=False, no_network=True)


def table_lines(table: Table, indent: str = "") -> list[str]:
    lines = []
    for row in table.rows:
        cells, last = [], None
        for cell in row.cells:
            if cell._tc is last:  # merged cells repeat the same <w:tc>
                continue
            last = cell._tc
            cells.append(cell.text.replace("\n", " / "))
        lines.append(indent + " | ".join(cells))
    return lines


def package_report(path: Path) -> list[str]:
    notes: list[str] = []
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())

        def root(name: str):
            return etree.fromstring(z.read(name), PARSER) if name in names else None

        doc = root("word/document.xml")
        if doc is not None:
            ins = len(doc.findall(".//" + qn("w:ins")))
            dele = len(doc.findall(".//" + qn("w:del")))
            if ins or dele:
                notes.append(f"Tracked changes: {ins} insertion(s), {dele} deletion(s). Deleted text is NOT shown above.")
            boxes = len(doc.findall(".//" + qn("w:txbxContent")))
            if boxes:
                notes.append(f"Text boxes: {boxes} (their text is not in the dump above).")
            sdt = len(doc.findall(".//" + qn("w:sdt")))
            if sdt:
                notes.append(f"Content controls: {sdt}.")
            instr = [re.sub(r"\s+", " ", (e.text or "").strip()) for e in doc.iter(qn("w:instrText"))]
            instr += [(e.get(qn("w:instr")) or "").strip() for e in doc.iter(qn("w:fldSimple"))]
            instr = [i for i in instr if i]
            if instr:
                kinds = sorted({i.split()[0].upper() for i in instr})
                notes.append(f"Fields: {len(instr)} ({', '.join(kinds)}). Field results may be stale until Word updates them.")
            if doc.findall(".//" + qn("w:footnoteReference")) or "word/footnotes.xml" in names:
                n = len([f for f in (root("word/footnotes.xml") or []) if f.get(qn("w:type")) is None])
                if n:
                    notes.append(f"Footnotes: {n}.")
            if "word/endnotes.xml" in names:
                n = len([f for f in root("word/endnotes.xml") if f.get(qn("w:type")) is None])
                if n:
                    notes.append(f"Endnotes: {n}.")
        comments = root("word/comments.xml")
        if comments is not None:
            items = comments.findall(qn("w:comment"))
            notes.append(f"Comments: {len(items)}")
            for c in items[:10]:
                text = " ".join("".join(t.text or "" for t in p.iter(qn("w:t"))) for p in c.iter(qn("w:p"))).strip()
                notes.append(f"  - {c.get(qn('w:author'))}: {text[:120]}")
        media = [n for n in names if n.startswith("word/media/")]
        if media:
            notes.append(f"Images/media files: {len(media)}.")
        if any(n.lower().endswith("vbaproject.bin") for n in names):
            notes.append("WARNING: VBA macros present (never run them).")
        if any(n.startswith("word/embeddings/") for n in names):
            notes.append("WARNING: embedded OLE objects present.")
        ext = 0
        for n in names:
            if n.endswith(".rels"):
                ext += len(re.findall(rb'TargetMode="External"', z.read(n)))
        if ext:
            notes.append(f"External links/targets: {ext}.")
    return notes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    args = ap.parse_args()
    if not args.input.is_file():
        ap.error(f"File not found: {args.input}")
    try:
        doc = Document(str(args.input))
    except Exception as exc:
        print(f"Cannot read DOCX: {exc}", file=sys.stderr)
        return 1

    p_count = t_count = 0
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            p_count += 1
            para = Paragraph(child, doc)
            if para.text.strip():
                print(f"[P{p_count} | {para.style.name}] {para.text}")
        elif child.tag == qn("w:tbl"):
            t_count += 1
            print(f"[TABLE {t_count}]")
            for line in table_lines(Table(child, doc)):
                print("  " + line)
    seen = set()
    for i, section in enumerate(doc.sections, 1):
        for kind, part in (("header", section.header), ("first-page header", section.first_page_header),
                           ("even header", section.even_page_header), ("footer", section.footer),
                           ("first-page footer", section.first_page_footer), ("even footer", section.even_page_footer)):
            if part.is_linked_to_previous or str(part.part.partname) in seen:
                continue
            seen.add(str(part.part.partname))
            text = " / ".join(p.text for p in part.paragraphs if p.text.strip())
            if text:
                print(f"[{kind.upper()} section {i}] {text}")
    print(f"\nSections: {len(doc.sections)} | Body paragraphs: {p_count} | Tables: {t_count}")
    notes = package_report(args.input)
    if notes:
        print("\nNot visible in the text dump / worth knowing:")
        for n in notes:
            print(" *", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
