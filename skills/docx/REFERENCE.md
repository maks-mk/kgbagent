> Derived from Anthropic Skills (`anthropics/skills`, Apache License 2.0) and modified; see `UPSTREAM_ATTRIBUTION.md`.

# DOCX Reference

All code blocks marked as complete were executed against python-docx 1.2 during review. Blocks marked `# (fragment)` need surrounding code.

## 1. Read text and tables

```python
from docx import Document

doc = Document("input.docx")
for paragraph in doc.paragraphs:
    if paragraph.text:
        print(paragraph.style.name, paragraph.text)

for table_index, table in enumerate(doc.tables, 1):
    print(f"Table {table_index}")
    for row in table.rows:
        print([cell.text for cell in row.cells])
```

`python-docx` handles common paragraphs, tables, styles, images and sections. It does not expose text boxes, footnotes, revision history or field results. Use `scripts/inspect_docx.py`, which reports those, or read the OOXML parts. Merged cells repeat in `row.cells`.

## 2. Create a DOCX (Russian-ready)

```python
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

out = Document()
section = out.sections[0]
section.top_margin = section.bottom_margin = Cm(2)
section.left_margin, section.right_margin = Cm(2.5), Cm(2)

# Body font and size
normal = out.styles["Normal"]
normal.font.name = "Arial"
normal.font.size = Pt(11)

# Heading styles carry their own font and colour in the default template
for name, size in (("Heading 1", 18), ("Heading 2", 14)):
    style = out.styles[name]
    style.font.name = "Arial"
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor(0x1F, 0x2A, 0x44)

# Document language: the default template is en-US, which makes Russian text "misspelled"
rpr = out.styles.element.xpath("w:docDefaults/w:rPrDefault/w:rPr")[0]
lang = rpr.find(qn("w:lang"))
if lang is None:
    lang = OxmlElement("w:lang")
    rpr.append(lang)
lang.set(qn("w:val"), "ru-RU")
lang.set(qn("w:eastAsia"), "ru-RU")

out.add_heading("Заголовок отчёта", level=1).alignment = WD_ALIGN_PARAGRAPH.LEFT
out.add_paragraph("Основной текст документа.")
out.add_paragraph("Маркированный пункт", style="List Bullet")
out.add_paragraph("Нумерованный пункт", style="List Number")

table = out.add_table(rows=1, cols=2)
table.style = "Table Grid"
table.rows[0].cells[0].text = "Колонка 1"
table.rows[0].cells[1].text = "Колонка 2"
out.save("report.docx")
```

Set page size/orientation per section when layout matters. For long documents, numbered lists that must restart need separate numbering definitions; verify by rendering.

## 3. Fields: page numbers and table of contents

```python
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def add_field(paragraph, instruction, placeholder="1"):
    """Insert a Word field (PAGE, NUMPAGES, TOC ...). The result is refreshed when Word updates fields."""
    def run_with(element):
        run = paragraph.add_run()
        run._r.append(element)

    begin = OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = f" {instruction} "
    sep = OxmlElement("w:fldChar"); sep.set(qn("w:fldCharType"), "separate")
    end = OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"), "end")
    run_with(begin); run_with(instr); run_with(sep)
    paragraph.add_run(placeholder)
    run_with(end)


doc = Document()
footer = doc.sections[0].footer.paragraphs[0]
footer.add_run("Стр. ")
add_field(footer, "PAGE")
add_field(doc.add_paragraph(), 'TOC \\o "1-3" \\h \\z \\u', "Обновите поле, чтобы построить оглавление")
doc.add_heading("Раздел", level=1)
doc.save("fields.docx")
```

A TOC field shows its placeholder in Word until the user presses F9 / "Update field"; LibreOffice rendering fills it in. Tell the user.

## 4. Replace text safely

Prefer `scripts/replace_text_docx.py` (handles phrases split across runs, tables, text boxes, headers, footers):

```powershell
python scripts\replace_text_docx.py in.docx out.docx --old "ООО «Ромашка»" --new "АО «Лютик»" --dry-run
python scripts\replace_text_docx.py in.docx out.docx --old "ООО «Ромашка»" --new "АО «Лютик»" --all
```

Plain `paragraph.text = ...` rebuilds the paragraph and drops character formatting, hyperlinks and fields. A phrase can span several runs, so `run.text` may not contain the full visible phrase.

## 5. Comments (python-docx 1.2+)

```python
from docx import Document

doc = Document("input.docx")
if not hasattr(doc, "add_comment"):
    raise SystemExit("python-docx >= 1.2 is required; otherwise edit OOXML directly")
paragraph = next(p for p in doc.paragraphs if p.runs)
doc.add_comment(runs=paragraph.runs[0], text="Проверьте формулировку", author="Claude", initials="C")
doc.save("commented.docx")
```

Check with `scripts/validate_docx.py`: it verifies that comment ids in `document.xml` match `comments.xml`.

## 6. Tracked changes (direct OOXML)

```python
from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

doc = Document("input.docx")
paragraph = doc.add_paragraph("Текст до. ")
deleted = parse_xml(
    f'<w:del {nsdecls("w")} w:id="9001" w:author="Claude" w:date="2026-12-18T10:00:00Z">'
    '<w:r><w:delText xml:space="preserve">удалённый текст </w:delText></w:r></w:del>'
)
inserted = parse_xml(
    f'<w:ins {nsdecls("w")} w:id="9002" w:author="Claude" w:date="2026-12-18T10:00:00Z">'
    '<w:r><w:t xml:space="preserve">вставленный текст </w:t></w:r></w:ins>'
)
paragraph._p.append(deleted)
paragraph._p.append(inserted)
doc.save("tracked.docx")
```

Rules: unique `w:id` for every revision; `w:delText` (never `w:t`) inside `w:del`; keep run properties (`w:rPr`) of the original run when you replace part of a formatted run, which means splitting that run into before / deleted / inserted / after. Do not claim tracked changes unless real `w:ins`/`w:del` exist and `validate_docx.py` passes. Deleting a whole paragraph also needs `<w:rPr><w:del .../></w:rPr>` in the paragraph properties so the paragraph mark is tracked.

## 7. Images and tables

Use `document.add_picture(path, width=Cm(10))` and `add_table()`. Set column widths and cell formatting deliberately and render. Merged cells and nested tables need extra care.

## 8. Direct OOXML editing

A DOCX is a ZIP package. Common parts: `[Content_Types].xml`, `_rels/.rels`, `word/document.xml`, `word/styles.xml`, `word/numbering.xml`, `word/_rels/document.xml.rels`, `word/header*.xml`, `word/footer*.xml`, `word/comments.xml`, `word/media/*`.

```powershell
python scripts\safe_extract_docx.py input.docx work
# edit only the parts you need, keep all others byte-identical
python scripts\pack_docx.py work output.docx --reference input.docx
```

If you add or remove a relationship, update the matching `.rels`; if you add a part, update `[Content_Types].xml`. Every `<w:tc>` needs at least one `<w:p>`. Text with leading/trailing spaces needs `xml:space="preserve"`. `pack_docx.py` validates before saving and refuses to write a broken package.

## 9. JavaScript `docx` package (optional)

Only when Node.js/npm already exist:

```powershell
node --version
npm --version
npm install --prefix "<skill-dir>" --no-audit --no-fund docx
```

Use separate `Paragraph` objects instead of `\n`, real numbering definitions for lists, explicit image `type`, table widths on both table and cells, built-in heading levels for TOC support. The API differs between major versions of the package, so check the installed version's documentation.

## 10. Conversion and rendering

```powershell
soffice --headless --convert-to docx legacy.doc --outdir converted
python scripts\render_docx.py report.docx --outdir rendered --pages 1-3
```

`render_docx.py` uses an isolated LibreOffice profile (a running LibreOffice does not block it), a timeout, and renders pages with `pypdfium2`. Conversion fidelity varies for complex layouts, embedded fonts, fields and legacy files; LibreOffice is not Word.
