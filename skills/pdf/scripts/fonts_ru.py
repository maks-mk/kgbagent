#!/usr/bin/env python3
"""Find and register a Unicode TrueType font family with Cyrillic glyphs for ReportLab.

ReportLab's built-in fonts (Helvetica, Times, Courier) have no Cyrillic: text shows as black squares.

    import sys; sys.path.insert(0, "<skill-dir>/scripts")
    from fonts_ru import register_cyrillic_family
    family = register_cyrillic_family()          # e.g. "Arial-RU"; <b>/<i> work in Paragraph
    c.setFont(family, 12)                        # canvas
    style.fontName = family                      # platypus
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# family -> (regular, bold, italic, bold-italic) file names, matched case-insensitively
FAMILIES = [
    ("Arial", ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf")),
    ("TimesNewRoman", ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf")),
    ("Calibri", ("calibri.ttf", "calibrib.ttf", "calibrii.ttf", "calibriz.ttf")),
    ("SegoeUI", ("segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "segoeuiz.ttf")),
    ("LiberationSans", ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSans-Italic.ttf", "LiberationSans-BoldItalic.ttf")),
    ("DejaVuSans", ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf", "DejaVuSans-BoldOblique.ttf")),
    ("NotoSans", ("NotoSans-Regular.ttf", "NotoSans-Bold.ttf", "NotoSans-Italic.ttf", "NotoSans-BoldItalic.ttf")),
]


def font_dirs() -> list[Path]:
    dirs = [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
    home = Path.home()
    dirs += [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), home / ".fonts", home / ".local/share/fonts",
             Path("/System/Library/Fonts"), Path("/System/Library/Fonts/Supplemental"), Path("/Library/Fonts"), home / "Library/Fonts"]
    extra = os.environ.get("PDF_FONT_DIR")
    if extra:
        dirs.insert(0, Path(extra))
    return [d for d in dirs if d.is_dir()]


def index_fonts(dirs: list[Path]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for base in dirs:
        for root, _, files in os.walk(base):
            for name in files:
                if name.lower().endswith(".ttf"):  # ReportLab cannot use CFF-based .otf or .ttc here
                    found.setdefault(name.lower(), Path(root, name))
    return found


def has_cyrillic(path: Path) -> bool:
    try:
        glyphs = TTFont("probe", str(path)).face.charToGlyph
        return all(ord(ch) in glyphs for ch in "Жщёя")
    except Exception:
        return False


def register_cyrillic_family(preferred: str | None = None, extra_dirs: list[str] | None = None) -> str:
    dirs = font_dirs() + [Path(d) for d in (extra_dirs or [])]
    index = index_fonts(dirs)
    candidates = [f for f in FAMILIES if not preferred or f[0].lower() == preferred.lower()] or FAMILIES
    for family, files in candidates:
        regular = index.get(files[0].lower())
        if not regular or not has_cyrillic(regular):
            continue
        name = f"{family}-RU"
        faces = []
        for suffix, fname in zip(("", "-Bold", "-Italic", "-BoldItalic"), files):
            path = index.get(fname.lower()) or regular  # missing style falls back to regular
            face = name + suffix
            if face not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(face, str(path)))
            faces.append(face)
        pdfmetrics.registerFontFamily(name, normal=faces[0], bold=faces[1], italic=faces[2], boldItalic=faces[3])
        return name
    raise RuntimeError("No TrueType font with Cyrillic glyphs found. Searched: " + ", ".join(str(d) for d in dirs)
                       + ". Install Arial/DejaVu Sans or set PDF_FONT_DIR to a folder with a .ttf font.")


if __name__ == "__main__":
    try:
        print("Registered family:", register_cyrillic_family(sys.argv[1] if len(sys.argv) > 1 else None))
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1)
