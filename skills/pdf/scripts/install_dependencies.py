#!/usr/bin/env python3
"""Install missing Python packages for one PDF task; external apps stay separate."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

PACKAGES = {
    "read": {"pypdf": "pypdf"},
    "tables": {"pdfplumber": "pdfplumber"},
    "create": {"reportlab": "reportlab"},
    "render": {"pypdfium2": "pypdfium2", "PIL": "pillow"},
    "ocr": {"pypdfium2": "pypdfium2", "PIL": "pillow", "pytesseract": "pytesseract"},
    "forms": {"pypdf": "pypdf", "reportlab": "reportlab"},
    "images": {"pypdf": "pypdf", "PIL": "pillow"},
    "secure": {"pypdf": "pypdf", "cryptography": "cryptography"},
    "advanced": {"pypdf": "pypdf"},
    "all": {"pypdf": "pypdf", "pdfplumber": "pdfplumber", "reportlab": "reportlab", "pypdfium2": "pypdfium2", "PIL": "pillow", "pytesseract": "pytesseract", "cryptography": "cryptography"},
}

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=PACKAGES, default="read")
    parser.add_argument("--dry-run", action="store_true", help="Only print the pip command")
    parser.add_argument("--languages", default="rus+eng", help="Tesseract language codes required for OCR, e.g. rus+eng or eng")
    args = parser.parse_args()

    missing = [(module, package) for module, package in PACKAGES[args.task].items() if importlib.util.find_spec(module) is None]
    if not missing:
        print(f"All Python dependencies for PDF task '{args.task}' are already installed.")
        print("No installation was performed.")
        return 0

    packages = [package for _, package in missing]
    cmd = [sys.executable, "-m", "pip", "install"]
    # Keep system Python untouched where a user-level install is appropriate.
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    if not in_venv:
        cmd.append("--user")
    cmd.extend(packages)
    print("Missing:", ", ".join(packages))
    print("Command:", subprocess.list2cmdline(cmd) if os.name == "nt" else " ".join(cmd))
    if args.dry_run:
        return 0

    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print("Installation failed. Check network access, pip availability, and whether this Python environment permits package installation.")
        print("If pip says 'externally-managed-environment', create a virtual environment (python -m venv .venv) and run the agent with that interpreter.")
        print("Do not switch to a different Python interpreter; the agent must use the same interpreter for the skill.")
        return result.returncode or 1

    print("Installation command completed. Rechecking dependencies...")
    checker = Path(__file__).with_name("check_dependencies.py")
    verify = subprocess.run([sys.executable, str(checker), "--task", args.task, "--languages", args.languages, "--json"], text=True, capture_output=True, check=False)
    try:
        status = json.loads(verify.stdout)
    except Exception:
        print(verify.stdout)
        print(verify.stderr)
        return verify.returncode or 1
    if status.get("missing_python_packages"):
        print("Some Python dependencies are still missing.")
        return 1
    if status.get("missing_required_external_tools"):
        print("Python packages are ready. Tesseract or requested language data is still missing; install/configure it separately.")
    else:
        print("Dependency verification passed.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
