> Derived from Anthropic Skills (`anthropics/skills`, Apache License 2.0) and modified; see `UPSTREAM_ATTRIBUTION.md`.

# PDF Forms Guide

## Identify the form type first

Run `scripts/inspect_pdf.py form.pdf`: it reports AcroForm fields, XFA and signature fields. Or by hand:

1. `PdfReader.get_fields()` returns fields → a standard AcroForm.
2. No fields but visible boxes/lines → a flattened or scanned form: render the page and use the overlay method below.
3. An `/XFA` entry in the AcroForm → XFA form; `pypdf` and most viewers cannot fill it.

## Inspect fields before filling

```python
from pypdf import PdfReader

reader = PdfReader("form.pdf")
for name, field in (reader.get_fields() or {}).items():
    print(name, "|", field.get("/FT"), "| value:", field.get("/V"), "| states:", field.get("/_States_"))
```

`/Tx` is text; `/Btn` is a checkbox or radio group (use one of the listed `/_States_`, for example `/Yes`, not a guessed label); `/Ch` is a choice list; `/Sig` is a signature field (leave it to the signer).

## Fill standard AcroForm fields

```python
from pypdf import PdfReader, PdfWriter

reader = PdfReader("form.pdf")
writer = PdfWriter(clone_from=reader)
values = {
    "full_name": "Иванов Иван",   # replace with the real field names printed above
    "agree": "/Yes",
}
for page in writer.pages:
    writer.update_page_form_field_values(page, values, auto_regenerate=True)
writer.write("form-filled.pdf")

filled = PdfReader("form-filled.pdf").get_fields()
print({name: field.get("/V") for name, field in filled.items()})
```

Field names above are examples. Read the values back as shown, then render the output and look at it: viewers draw field appearances differently. Cyrillic in a field needs a font that has the glyphs; if the text shows as squares or is missing in some viewer, fall back to the overlay method with a Cyrillic TTF (`scripts/fonts_ru.py`) or tell the user about the limitation. Never invent form data: ask for missing values.

## Flattened or scanned forms: overlay

1. Render the page (`scripts/render_pdf.py form.pdf --pages 1 --scale 2`).
2. Determine page size and exact coordinates of each field. ReportLab coordinates start at the bottom-left; image coordinates start at the top-left. At scale 2 one image pixel is 0.5 PDF point.
3. Ask the user for any missing or ambiguous value.
4. Build an overlay PDF with ReportLab of the same page size (register a Cyrillic font), then merge it:

```python
from pypdf import PdfReader, PdfWriter

base = PdfReader("form.pdf")
overlay = PdfReader("overlay.pdf").pages[0]   # created with ReportLab, same page size
writer = PdfWriter(clone_from=base)
writer.pages[0].merge_page(overlay)
writer.write("form-overlay.pdf")
```

5. Render the result and check placement, clipping, font size and checkbox marks.

An overlay does not make the original scan editable. Keep a copy of the unfilled original.

## Limitations

- XFA and signature workflows may need a compatible desktop PDF application.
- A digital signature becomes invalid when the signed document is modified. Say so before editing a signed PDF.
- Do not create, copy or imitate a person's signature. Leave signature fields for the authorized signer unless the user provides a valid digital-signature workflow.
