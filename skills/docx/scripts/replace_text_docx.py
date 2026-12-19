#!/usr/bin/env python3
"""Run-aware text replacement in a DOCX (body, tables, text boxes, headers, footers).

Word splits phrases across several <w:r>/<w:t> elements, so a naive string replace misses
them. This script matches on the paragraph's concatenated text and keeps the formatting of
the first run of each match. Fields, tabs and line breaks inside a phrase are not matched.
"""
from __future__ import annotations
import argparse
import sys
import zipfile
from pathlib import Path

try:
    from docx import Document
    from docx.oxml.ns import qn
except ImportError:
    print("python-docx is missing. Run: python install_dependencies.py --task edit", file=sys.stderr)
    raise SystemExit(2)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_docx import validate  # noqa: E402

XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"


def own_text_nodes(p) -> list:
    """<w:t> elements that belong to this paragraph (not to a nested paragraph, e.g. a text box)."""
    return [t for t in p.iter(qn("w:t")) if t.getparent() is not None
            and next(t.iterancestors(qn("w:p")), None) is p]


def find_matches(text: str, old: str) -> list[tuple[int, int]]:
    out, pos = [], 0
    while (idx := text.find(old, pos)) != -1:
        out.append((idx, idx + len(old)))
        pos = idx + len(old)
    return out


def apply_match(nodes: list, spans: list[tuple[int, int]], start: int, end: int, new: str) -> None:
    first = last = None
    for i, (a, b) in enumerate(spans):
        if a <= start < b and first is None:
            first = i
        if a < end <= b:
            last = i
            break
    if first is None or last is None:
        return
    a_first = spans[first][0]
    a_last = spans[last][0]
    if first == last:
        t = nodes[first]
        t.text = t.text[:start - a_first] + new + t.text[end - a_first:]
        t.set(XML_SPACE, "preserve")
        return
    nodes[first].text = nodes[first].text[:start - a_first] + new
    nodes[first].set(XML_SPACE, "preserve")
    for i in range(first + 1, last):
        nodes[i].text = ""
    nodes[last].text = nodes[last].text[end - a_last:]
    nodes[last].set(XML_SPACE, "preserve")


def paragraphs_of(root) -> list:
    return list(root.iter(qn("w:p")))


def collect_roots(doc, scopes: set[str]) -> list[tuple[str, object]]:
    roots = []
    if "body" in scopes:
        roots.append(("body", doc.element.body))
    seen = set()
    for section in doc.sections:
        for kind, getters in (("headers", (lambda s: s.header, lambda s: s.first_page_header, lambda s: s.even_page_header)),
                              ("footers", (lambda s: s.footer, lambda s: s.first_page_footer, lambda s: s.even_page_footer))):
            if kind not in scopes:
                continue
            for get in getters:
                part = get(section)
                if part.is_linked_to_previous:
                    continue
                key = str(part.part.partname)
                if key in seen:
                    continue
                seen.add(key)
                roots.append((f"{kind}:{key}", part._element))
    return roots


def unsupported_hits(path: Path, old: str) -> dict[str, int]:
    """Count occurrences in parts this script does not edit (footnotes, endnotes, comments)."""
    hits = {}
    with zipfile.ZipFile(path) as z:
        for name in ("word/footnotes.xml", "word/endnotes.xml", "word/comments.xml"):
            if name in z.namelist():
                from lxml import etree
                root = etree.fromstring(z.read(name), etree.XMLParser(resolve_entities=False, no_network=True))
                n = sum("".join(t.text or "" for t in p.iter(qn("w:t"))).count(old) for p in root.iter(qn("w:p")))
                if n:
                    hits[name] = n
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path, help="new file (the input is never modified)")
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="replace every match")
    mode.add_argument("--count", type=int, help="replace only the first N matches, in document order")
    ap.add_argument("--scope", default="body,headers,footers", help="comma list: body,headers,footers")
    ap.add_argument("--dry-run", action="store_true", help="only report matches")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = ap.parse_args()

    if not args.old:
        ap.error("--old must not be empty")
    if not args.input.is_file():
        ap.error(f"File not found: {args.input}")
    if args.output.resolve() == args.input.resolve():
        ap.error("Output must differ from input; the original is kept intact")
    if args.output.exists() and not args.force and not args.dry_run:
        ap.error(f"Output exists (use --force): {args.output}")
    scopes = {s.strip() for s in args.scope.split(",") if s.strip()}
    if not scopes <= {"body", "headers", "footers"}:
        ap.error("--scope accepts only: body, headers, footers")

    doc = Document(str(args.input))
    plan = []  # (label, paragraph, nodes, spans, matches)
    for label, root in collect_roots(doc, scopes):
        for p in paragraphs_of(root):
            nodes = own_text_nodes(p)
            if not nodes:
                continue
            texts = [t.text or "" for t in nodes]
            full = "".join(texts)
            matches = find_matches(full, args.old)
            if matches:
                spans, pos = [], 0
                for s in texts:
                    spans.append((pos, pos + len(s)))
                    pos += len(s)
                plan.append((label, p, nodes, spans, matches, full))

    total = sum(len(item[4]) for item in plan)
    print(f"Matches for {args.old!r}: {total} in {len(plan)} paragraph(s)")
    for label, _, _, _, matches, full in plan[:8]:
        i = matches[0][0]
        print(f"  [{label}] ...{full[max(0, i - 30): i + len(args.old) + 30]!r}")
    extra = unsupported_hits(args.input, args.old)
    if extra:
        print("NOTE: also found in parts this script does not edit:", extra)

    if total == 0:
        print("Nothing to replace. The text may be split by fields/tabs, live in a text-less "
              "object, or differ in spelling/case.")
        return 3
    if args.dry_run:
        return 0
    if total > 1 and not args.all and args.count is None:
        print(f"AMBIGUOUS: {total} matches. Re-run with --all, --count N, or a longer --old to select one.")
        return 2

    limit = total if args.all or args.count is None else max(0, args.count)
    remaining, done = limit, 0
    for label, p, nodes, spans, matches, full in plan:
        if remaining <= 0:
            break
        chosen = matches[:remaining]
        for start, end in reversed(chosen):  # right to left keeps earlier offsets valid
            apply_match(nodes, spans, start, end, args.new)
        remaining -= len(chosen)
        done += len(chosen)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(args.output))
    errors, warnings = validate(args.output)
    for w in warnings:
        print("WARNING:", w)
    if errors:
        print("Saved, but the package check FAILED:")
        for e in errors:
            print(" -", e)
        return 1
    print(f"Replaced {done} occurrence(s). Saved: {args.output}")
    print("Formatting of the first run of each match was kept. Check the result visually if it matters.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
