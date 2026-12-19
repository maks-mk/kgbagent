#!/usr/bin/env python3
"""Check only the dependencies needed for a requested PDF task."""
from __future__ import annotations
import argparse
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

TASKS = ("read", "tables", "create", "render", "ocr", "forms", "images", "secure", "advanced", "all")
PY_MODULES = {
    "pypdf": ("pypdf", "reading, forms, embedded images, page operations, encryption"),
    "pdfplumber": ("pdfplumber", "tables and layout-aware extraction"),
    "reportlab": ("reportlab", "PDF creation and form overlays"),
    "pypdfium2": ("pypdfium2", "rendering pages to images"),
    "PIL": ("pillow", "saving rendered pages / decoding embedded images"),
    "cryptography": ("cryptography", "AES-encrypted PDFs (read or write)"),
    "pytesseract": ("pytesseract", "Python interface to Tesseract OCR"),
}
TASK_MODULES = {
    "read": ["pypdf"],
    "tables": ["pdfplumber"],
    "create": ["reportlab"],
    "render": ["pypdfium2", "PIL"],
    "ocr": ["pypdfium2", "PIL", "pytesseract"],
    "forms": ["pypdf", "reportlab"],
    "images": ["pypdf", "PIL"],
    "secure": ["pypdf", "cryptography"],
    "advanced": ["pypdf"],
    "all": list(PY_MODULES),
}
TASK_TOOLS = {
    "ocr": ["tesseract"],
    "advanced": ["qpdf"],
    "all": ["tesseract", "qpdf"],
}
WINDOWS_FALLBACKS = {
    "tesseract": [r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                  "/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract"],
    "qpdf": [r"C:\Program Files\qpdf\bin\qpdf.exe", "/opt/homebrew/bin/qpdf", "/usr/local/bin/qpdf"],
}


def find_executable(name: str) -> str | None:
    configured = os.environ.get("TESSERACT_CMD") if name == "tesseract" else os.environ.get("QPDF_PATH") if name == "qpdf" else None
    if configured and Path(configured).is_file():
        return configured
    found = shutil.which(name)
    if found:
        return found
    for candidate in WINDOWS_FALLBACKS.get(name, []):
        if Path(candidate).is_file():
            return candidate
    return None

def check(task: str, languages: str = "rus+eng") -> dict:
    modules = {}
    for module in TASK_MODULES[task]:
        package, purpose = PY_MODULES[module]
        present = importlib.util.find_spec(module) is not None
        version = None
        if present:
            try:
                version = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                version = "installed (version unknown)"
        modules[module] = {"installed": present, "version": version, "purpose": purpose, "package": package}

    tools = {}
    for name in TASK_TOOLS.get(task, []):
        path = find_executable(name)
        item = {"installed": bool(path), "path": path, "required_for_task": name == "tesseract" and task in ("ocr", "all")}
        if name == "tesseract" and path:
            try:
                proc = subprocess.run([path, "--list-langs"], text=True, capture_output=True, timeout=20, check=False)
                available = {line.strip() for line in (proc.stdout + "\n" + proc.stderr).splitlines() if re.fullmatch(r"[A-Za-z0-9_+-]+", line.strip())}
                wanted = [part.strip() for part in languages.split("+") if part.strip()]
                item["available_languages"] = sorted(available)
                item["requested_languages"] = wanted
                item["missing_languages"] = [lang for lang in wanted if lang not in available]
            except (OSError, subprocess.TimeoutExpired):
                item["missing_languages"] = [part.strip() for part in languages.split("+") if part.strip()]
        tools[name] = item

    missing_python = [name for name, item in modules.items() if not item["installed"]]
    missing_tools = []
    for name, item in tools.items():
        if item["required_for_task"] and not item["installed"]:
            missing_tools.append(name)
        elif item["required_for_task"] and item.get("missing_languages"):
            missing_tools.extend([f"{name} language data: {lang}" for lang in item["missing_languages"]])
    return {
        "skill": "pdf",
        "task": task,
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "virtual_environment": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
        "modules": modules,
        "external_tools": tools,
        "missing_python_packages": missing_python,
        "requested_ocr_languages": languages if task in ("ocr", "all") else None,
        "missing_required_external_tools": missing_tools,
        "ready_for_python_work": not missing_python,
        "ready_for_full_task": not missing_python and not missing_tools,
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="read")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    parser.add_argument("--languages", default="rus+eng", help="Tesseract language codes for OCR checks, e.g. rus+eng or eng")
    args = parser.parse_args()
    result = check(args.task, args.languages)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"PDF dependency check — task: {args.task}")
        print(f"Python: {result['python']} ({result['python_version']})")
        for name, item in result["modules"].items():
            status = f"OK {item['version']}" if item["installed"] else "MISSING"
            print(f"  {name}: {status} — {item['purpose']}")
        for name, item in result["external_tools"].items():
            print(f"  {name}: {item['path'] or 'MISSING'}")
        if result["missing_python_packages"]:
            print("Missing Python packages:", ", ".join(result["missing_python_packages"]))
            print(f"Install with: python install_dependencies.py --task {args.task}")
        if result["missing_required_external_tools"]:
            print("Missing external OCR requirement(s):", ", ".join(result["missing_required_external_tools"]))
            print("Install Tesseract separately and ensure the requested .traineddata language files are available.")
        if result["ready_for_full_task"]:
            print("Status: READY")
        elif result["ready_for_python_work"]:
            print("Status: PYTHON PART READY; external tool is still required")
        else:
            print("Status: NOT READY")
    return 0 if result["ready_for_full_task"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
