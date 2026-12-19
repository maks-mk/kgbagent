> Derived from Anthropic Skills (`anthropics/skills`, Apache License 2.0) and modified; see `UPSTREAM_ATTRIBUTION.md`.

# PDF Reference

Complete code blocks were executed during review (pypdf 6, pdfplumber 0.11, reportlab 5, pypdfium2 5). Blocks marked `# (fragment)` need surrounding code. The blocks use the sample names `input.pdf`, `a.pdf`, `b.pdf`, `scan.pdf`.

## 1. Read text and metadata — `pypdf`

```python
from pypdf import PdfReader

reader = PdfReader("input.pdf")
metadata = reader.metadata
print("Pages:", len(reader.pages))
print("Title:", getattr(metadata, "title", None))
for number, page in enumerate(reader.pages, 1):
    print(f"--- {number} ---")
    print(page.extract_text() or "")
```

`pypdf` is not an OCR engine and does not reconstruct complex layouts reliably. `page.extract_text(extraction_mode="layout")` keeps columns closer to the visual order. For a first look at an unknown file run `scripts/inspect_pdf.py`.

## 2. Tables and layout — `pdfplumber`

```python
import pdfplumber

with pdfplumber.open("input.pdf") as pdf:
    for page_number, page in enumerate(pdf.pages, 1):
        print(page_number, page.extract_text(layout=True))
        for table in page.extract_tables():
            for row in table:
                print(row)
```

Borderless tables need tuning, for example `page.extract_tables({"vertical_strategy": "text", "horizontal_strategy": "text"})`. Always inspect extracted rows: merged cells, rotated text and multi-line cells are easily misread. Do not present guessed column boundaries as exact.

## 3. Create PDF with Cyrillic — `reportlab`

Built-in fonts (Helvetica, Times, Courier) have no Cyrillic. Register a TTF first:

```python
import sys
sys.path.insert(0, "scripts")  # use "<skill-dir>/scripts"
from fonts_ru import register_cyrillic_family
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from xml.sax.saxutils import escape

family = register_cyrillic_family()  # e.g. Arial-RU on Windows; <b>, <i> map to real faces
styles = getSampleStyleSheet()
body = styles["Normal"]
body.fontName = family
title = styles["Title"]
title.fontName = family

user_text = "Прибыль & убытки: a < b"  # user data: escape before putting it in Paragraph markup
doc = SimpleDocTemplate("report.pdf", pagesize=A4, title="Отчёт", author="Claude")
doc.build([
    Paragraph("Отчёт", title),
    Spacer(1, 12),
    Paragraph("Обычный текст, <b>жирный</b> и <i>курсив</i>.", body),
    Paragraph(escape(user_text), body),
])
```

Low-level canvas: `c.setFont(family, 12); c.drawString(50, 780, "Привет")`. Check the result: re-open, extract text, render. For multi-page documents use `platypus` (`Paragraph`, `Table`, `PageBreak`). `fonts_ru.py` searches the Windows, macOS and Linux font folders and verifies Cyrillic coverage; set `PDF_FONT_DIR` to add a folder.

## 4. Render pages — `pypdfium2`

```python
import pypdfium2 as pdfium

pdf = pdfium.PdfDocument("input.pdf")
for index in range(len(pdf)):
    image = pdf[index].render(scale=1.5).to_pil()  # needs Pillow
    image.save(f"page-{index + 1:03}.png")
```

Or `python scripts/render_pdf.py input.pdf --pages 1-3`. Render only the needed range; scale 1.5–2.0 is enough for review.

## 5. OCR — `pytesseract` + Tesseract

Python packages are not enough: the Tesseract executable and language data must also be installed (`tesseract --list-langs`).

```python
import pypdfium2 as pdfium
import pytesseract

# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"  # if not on PATH
pdf = pdfium.PdfDocument("scan.pdf")
for index in range(len(pdf)):
    image = pdf[index].render(scale=2).to_pil()
    text = pytesseract.image_to_string(image, lang="rus+eng")
    print(f"--- Page {index + 1} ---\n{text}")
```

If `rus` is missing, install the Russian trained data; never silently use English OCR on Russian text. Check with `check_dependencies.py --task ocr --languages rus+eng` (use `--languages eng` for English-only documents). OCR output is a guess: say so, and re-check numbers, names and tables against the rendered page. For poor scans try scale 3 or `config="--psm 6"` (uniform text block).

## 6. Page operations — `pypdf`

```python
from pypdf import PdfReader, PdfWriter

# merge whole files, or a page range from one of them
writer = PdfWriter()
writer.append("a.pdf")
writer.append("b.pdf", pages=(0, 1))   # first page only (end is exclusive)
writer.write("merged.pdf")

# split: one output per page
reader = PdfReader("merged.pdf")
for number, page in enumerate(reader.pages, 1):
    part = PdfWriter()
    part.add_page(page)
    part.write(f"page-{number}.pdf")

# rotate the first page by 90 degrees clockwise
rotated = PdfWriter(clone_from="merged.pdf")
rotated.pages[0].rotate(90)
rotated.write("rotated.pdf")

print(len(PdfReader("merged.pdf").pages), "pages after merge")
```

Always verify page order and count after writing. `append` keeps outlines/bookmarks of the appended files.

## 7. Watermark / overlay

```python
from pypdf import PdfReader, PdfWriter

stamp = PdfReader("a.pdf").pages[0]            # a one-page PDF used as the stamp
writer = PdfWriter(clone_from="b.pdf")
for page in writer.pages:
    page.merge_page(stamp)                      # stamp goes on top of the page content
writer.write("stamped.pdf")
```

Create the stamp with ReportLab (use a Cyrillic font for Russian text). Render and look at the result.

## 8. Images

Recent `pypdf` exposes embedded images as `page.images` (decoding needs Pillow). If extraction fails on unusual encodings, `pdfimages` from Poppler is an optional fallback. A render of a page is not the same as the original embedded image.

```python
from pypdf import PdfReader

reader = PdfReader("input.pdf")
for number, page in enumerate(reader.pages, 1):
    for image in page.images:
        with open(f"p{number}-{image.name}", "wb") as handle:
            handle.write(image.data)
```

## 9. Passwords and encryption

```python
from pypdf import PdfReader, PdfWriter

reader = PdfReader("input.pdf")
writer = PdfWriter(clone_from=reader)
writer.encrypt("user-password", algorithm="AES-256")   # needs the 'cryptography' package
writer.write("protected.pdf")

check = PdfReader("protected.pdf")
assert check.is_encrypted and check.decrypt("user-password")
print(check.pages[0].extract_text())
```

Use only passwords the user supplied; never guess. Permission flags are not strong copy protection. Always verify the output opens with the password.

## 10. External tools

- `qpdf`: structural operations, repair, linearization, encryption.
- Poppler (`pdftotext`, `pdfinfo`, `pdfimages`, `pdftoppm`): optional CLI alternatives.
- Tesseract: required for real OCR.

`check_dependencies.py --task advanced` / `--task ocr` reports the external tools; pip cannot install them.
