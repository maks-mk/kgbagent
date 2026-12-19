#!/usr/bin/env python3
"""Package-level checks for DOCX/DOTX: ZIP, XML, content types, relationships,
comments and tracked-change consistency. This is NOT full XSD validation and
NOT a visual check."""
from __future__ import annotations
import argparse
import posixpath
import sys
import zipfile
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
MAIN_CT_SUFFIXES = ("wordprocessingml.document.main+xml", "wordprocessingml.template.main+xml",
                    "wordprocessingml.document.macroEnabled.main+xml",
                    "wordprocessingml.template.macroEnabledTemplate.main+xml")
MAX_PART = 100 * 1024 * 1024
MAX_TOTAL = 300 * 1024 * 1024


def q(tag: str) -> str:
    return f"{{{W}}}{tag}"


def parse_xml(data: bytes) -> ET.Element:
    # Word never needs DTDs/entities; refusing them blocks entity-expansion tricks.
    head = data[:4096].lower()
    if b"<!doctype" in head or b"<!entity" in data.lower():
        raise ValueError("DTD/entity declaration found (refused)")
    return ET.fromstring(data)


def resolve_target(source_part: str, target: str) -> str:
    if target.startswith("/"):
        return target.lstrip("/")
    base = posixpath.dirname(source_part)
    return posixpath.normpath(posixpath.join(base, target))


def source_of_rels(rels_name: str) -> str:
    # word/_rels/document.xml.rels -> word/document.xml ; _rels/.rels -> "" (package root)
    folder, fname = posixpath.split(rels_name)
    parent = posixpath.dirname(folder)  # strip the _rels folder
    return posixpath.join(parent, fname[:-len(".rels")]) if fname != ".rels" else ""


def validate(path: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    try:
        archive = zipfile.ZipFile(path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        return [f"Not a valid ZIP package: {exc}"], warnings
    with archive:
        infos = archive.infolist()
        names = [i.filename for i in infos]
        total = sum(i.file_size for i in infos)
        if total > MAX_TOTAL or any(i.file_size > MAX_PART for i in infos):
            return ["Package is too large to validate safely (size limits exceeded)"], warnings
        try:
            bad = archive.testzip()
        except Exception as exc:  # corrupt compressed data
            bad = f"{exc}"
        if bad:
            errors.append(f"CRC/decompression error in ZIP member: {bad}")
        for name, count in Counter(names).items():
            if count > 1:
                errors.append(f"Duplicate ZIP entry: {name}")
        lowered = Counter(n.lower() for n in set(names))
        for name, count in lowered.items():
            if count > 1:
                errors.append(f"Entries differ only by letter case (breaks on Windows/macOS): {name}")
        for name in names:
            if name.startswith("/") or "\\" in name or ".." in name.split("/"):
                errors.append(f"Unsafe or non-standard entry name: {name!r}")
        parts = {n for n in names if not n.endswith("/")}

        for required in ("[Content_Types].xml", "_rels/.rels"):
            if required not in parts:
                errors.append(f"Required package part missing: {required}")
        if errors and "[Content_Types].xml" not in parts:
            return errors, warnings

        xml_cache: dict[str, ET.Element] = {}
        for name in sorted(parts):
            if name.lower().endswith((".xml", ".rels")):
                try:
                    xml_cache[name] = parse_xml(archive.read(name))
                except Exception as exc:
                    errors.append(f"Malformed XML in {name}: {exc}")

        # --- content types ---
        defaults: set[str] = set()
        overrides: dict[str, str] = {}
        ct = xml_cache.get("[Content_Types].xml")
        if ct is not None:
            for el in ct:
                tag = el.tag.split("}")[-1]
                if tag == "Default" and el.get("Extension"):
                    defaults.add(el.get("Extension").lower())
                elif tag == "Override" and el.get("PartName"):
                    overrides[el.get("PartName").lstrip("/")] = el.get("ContentType", "")
            for part in sorted(parts):
                if part == "[Content_Types].xml":
                    continue
                ext = part.rsplit(".", 1)[-1].lower() if "." in part else ""
                if part not in overrides and ext not in defaults:
                    errors.append(f"No content type declared for part: {part}")
            for part in overrides:
                if part not in parts:
                    warnings.append(f"Content-type override for a missing part: {part}")

        # --- relationships ---
        main_part = None
        external_other: list[str] = []
        for rels_name in sorted(n for n in parts if n.endswith(".rels")):
            root = xml_cache.get(rels_name)
            if root is None:
                continue
            source = source_of_rels(rels_name)
            ids: Counter = Counter()
            for rel in root:
                if rel.tag.split("}")[-1] != "Relationship":
                    continue
                rid, rtype, target = rel.get("Id"), rel.get("Type", ""), rel.get("Target", "")
                ids[rid] += 1
                if rel.get("TargetMode") == "External":
                    if not rtype.endswith("/hyperlink"):
                        external_other.append(f"{rels_name}: {rtype.rsplit('/', 1)[-1]} -> {target}")
                    continue
                resolved = resolve_target(source, target)
                if resolved not in parts:
                    errors.append(f"{rels_name}: relationship {rid} points to a missing part: {target}")
                if rels_name == "_rels/.rels" and rtype.endswith("/officeDocument"):
                    main_part = resolved
            for rid, count in ids.items():
                if count > 1:
                    errors.append(f"{rels_name}: duplicate relationship Id {rid}")
        if external_other:
            warnings.append("External non-hyperlink relationships (remote template/image/OLE?): "
                            + "; ".join(external_other[:5]) + (" ..." if len(external_other) > 5 else ""))
        if main_part is None:
            errors.append("_rels/.rels has no officeDocument relationship (no main document part)")
        elif main_part in parts:
            ctype = overrides.get(main_part, "")
            if not ctype.endswith(MAIN_CT_SUFFIXES):
                errors.append(f"Main part {main_part} has unexpected content type: {ctype or 'none'}")

        # --- risky content ---
        if any(n.lower().endswith("vbaproject.bin") for n in parts):
            warnings.append("Package contains VBA macros (vbaProject.bin). Never run them.")
        if any(n.startswith("word/embeddings/") or n.startswith("word/activeX/") for n in parts):
            warnings.append("Package contains embedded OLE/ActiveX objects. Treat as untrusted data.")

        # --- WordprocessingML semantics ---
        wml_parts = [n for n in xml_cache if n.startswith("word/") and n.endswith(".xml")
                     and posixpath.basename(n).split(".")[0].rstrip("0123456789") in
                     ("document", "header", "footer", "footnotes", "endnotes", "comments")]
        for name in sorted(wml_parts):
            root = xml_cache[name]
            parent = {child: par for par in root.iter() for child in par}

            def has_ancestor(el: ET.Element, tags: tuple[str, ...]) -> bool:
                while el in parent:
                    el = parent[el]
                    if el.tag in tags:
                        return True
                return False

            for t in root.iter(q("t")):
                if has_ancestor(t, (q("del"), q("moveFrom"))):
                    errors.append(f"{name}: <w:t> inside a deletion; deleted text must use <w:delText>")
                    break
            for dt in root.iter(q("delText")):
                if not has_ancestor(dt, (q("del"), q("moveFrom"))):
                    errors.append(f"{name}: <w:delText> outside <w:del>")
                    break
            ws = [t for t in root.iter(q("t")) if t.text and (t.text != t.text.strip())
                  and t.get("{http://www.w3.org/XML/1998/namespace}space") != "preserve"]
            if ws:
                warnings.append(f"{name}: {len(ws)} <w:t> element(s) with leading/trailing spaces lack "
                                'xml:space="preserve" (Word will strip the spaces)')
            for tc in root.iter(q("tc")):
                if tc.find(q("p")) is None:
                    errors.append(f"{name}: table cell without a paragraph (Word reports corruption)")
                    break
            rev_ids = Counter(el.get(q("id")) for tag in ("ins", "del", "moveFrom", "moveTo")
                              for el in root.iter(q(tag)) if el.get(q("id")) is not None)
            dup = [i for i, c in rev_ids.items() if c > 1]
            if dup:
                warnings.append(f"{name}: duplicate tracked-change ids: {', '.join(dup[:5])}")
            bm = Counter(el.get(q("id")) for el in root.iter(q("bookmarkStart")))
            if any(c > 1 for c in bm.values()):
                warnings.append(f"{name}: duplicate bookmark ids")

        # --- comments consistency ---
        doc_root = xml_cache.get(main_part) if main_part else None
        comments_root = xml_cache.get("word/comments.xml")
        if doc_root is not None:
            refs = {k: {el.get(q("id")) for el in doc_root.iter(q(k))}
                    for k in ("commentRangeStart", "commentRangeEnd", "commentReference")}
            used = set().union(*refs.values())
            if used and comments_root is None:
                errors.append("document.xml references comments but word/comments.xml is missing")
            if comments_root is not None:
                defined = [el.get(q("id")) for el in comments_root.iter(q("comment"))]
                for cid, count in Counter(defined).items():
                    if count > 1:
                        errors.append(f"comments.xml: duplicate comment id {cid}")
                missing = used - set(defined)
                if missing:
                    errors.append(f"Comment ids used in document.xml but not defined: {sorted(missing)[:5]}")
                for cid in set(defined) - used:
                    warnings.append(f"Comment {cid} is defined but never anchored in document.xml")
                for k, ids in refs.items():
                    if used and ids != used:
                        warnings.append(f"Comment markers are incomplete: {k} differs from the other markers")
                        break
    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--strict", action="store_true", help="treat warnings as failures")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"File not found: {args.input}")
    errors, warnings = validate(args.input)
    for w in warnings:
        print("WARNING:", w)
    if errors:
        print("DOCX package check FAILED:")
        for e in errors:
            print(" -", e)
        return 1
    if warnings and args.strict:
        print("DOCX package check FAILED (strict mode: warnings present)")
        return 1
    print(f"DOCX package check OK: {args.input}")
    print("Checked: ZIP/CRC, XML well-formedness, content types, relationships, comments and "
          "tracked-change consistency. Not checked: full WordprocessingML schema, visual layout.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
