#!/usr/bin/env python3
"""Check dependencies for a particular DOCX operation."""
from __future__ import annotations
import argparse
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

TASKS = ("read", "create", "edit", "render", "comments", "track-changes", "legacy", "create-js", "all")
PY_MODULES = {
    "docx": ("python-docx", "reading/creating and ordinary Word edits"),
    "defusedxml": ("defusedxml", "safer XML parsing for untrusted files (optional hardening)"),
    "pypdfium2": ("pypdfium2", "rendering PDF pages after DOCX-to-PDF conversion"),
    "PIL": ("pillow", "saving rendered pages as PNG"),
}
TASK_MODULES = {
    "read": ["docx"],
    "create": ["docx"],
    "edit": ["docx"],
    "render": ["pypdfium2", "PIL"],
    "comments": ["docx"],          # python-docx >= 1.2 has a comments API; raw OOXML needs no package
    "track-changes": ["docx"],     # helper scripts and python-docx object model; XML is edited directly
    "legacy": [],
    "create-js": [],
    "all": list(PY_MODULES),
}
OPTIONAL_MODULES = {"edit": ["defusedxml"], "track-changes": ["defusedxml"], "comments": ["defusedxml"]}
TASK_TOOLS = {
    "render": ["soffice"],
    "legacy": ["soffice"],
    "all": ["soffice"],
}
ALIASES = {"soffice": ["soffice", "libreoffice"]}
ENV_OVERRIDES = {"soffice": "SOFFICE_PATH"}
FALLBACKS = {
    "soffice": [
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    ],
}


def find_executable(name: str) -> str | None:
    configured = os.environ.get(ENV_OVERRIDES.get(name, ""))
    if configured and Path(configured).is_file():
        return configured
    for alias in ALIASES.get(name, [name]):
        path = shutil.which(alias)
        if path:
            return path
    for candidate in FALLBACKS.get(name, []):
        if Path(candidate).is_file():
            return candidate
    return None


def node_check(skill_root: Path) -> dict:
    node = find_executable("node")
    npm = find_executable("npm") or find_executable("npm.cmd")
    resolved = False
    package_path = None
    if node:
        try:
            proc = subprocess.run(
                [node, "-e", "try { console.log(require.resolve('docx', {paths: [process.argv[1]]})); } catch(e) { process.exit(2); }", str(skill_root)],
                text=True, capture_output=True, timeout=15, check=False,
            )
            if proc.returncode == 0:
                resolved = True
                package_path = proc.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {"node": node, "npm": npm, "docx_npm_package_installed": resolved, "docx_npm_package_path": package_path}


def module_info(module: str) -> dict:
    package, purpose = PY_MODULES[module]
    present = importlib.util.find_spec(module) is not None
    version = None
    if present:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "installed (version unknown)"
    return {"installed": present, "version": version, "purpose": purpose, "package": package}


def comments_api_available() -> bool:
    try:
        from docx.document import Document as _Doc
        return hasattr(_Doc, "add_comment")
    except Exception:
        return False


def check(task: str) -> dict:
    modules = {m: module_info(m) for m in TASK_MODULES[task]}
    optional = {m: module_info(m) for m in OPTIONAL_MODULES.get(task, [])}
    tools = {}
    for name in TASK_TOOLS.get(task, []):
        path = find_executable(name)
        tools[name] = {"installed": bool(path), "path": path, "required_for_task": True}

    node = node_check(Path(__file__).resolve().parents[1]) if task == "create-js" else None
    missing_python = [name for name, item in modules.items() if not item["installed"]]
    missing_tools = [name for name, item in tools.items() if not item["installed"]]
    node_ready = True
    if node is not None:
        node_ready = bool(node["node"] and node["npm"] and node["docx_npm_package_installed"])

    return {
        "skill": "docx",
        "task": task,
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "virtual_environment": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
        "modules": modules,
        "optional_modules": optional,
        "python_docx_comments_api": comments_api_available() if task in ("comments", "all") else None,
        "external_tools": tools,
        "node_docx": node,
        "missing_python_packages": missing_python,
        "missing_external_tools": missing_tools,
        "ready_for_task": not missing_python and not missing_tools and node_ready,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="read")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = check(args.task)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["ready_for_task"] else 1

    print(f"DOCX dependency check — task: {args.task}")
    print(f"Python: {result['python']} ({result['python_version']})")
    for name, item in result["modules"].items():
        status = f"OK {item['version']}" if item["installed"] else "MISSING"
        print(f"  {name}: {status} — {item['purpose']}")
    for name, item in result["optional_modules"].items():
        status = f"OK {item['version']}" if item["installed"] else "not installed (optional)"
        print(f"  {name}: {status} — {item['purpose']}")
    for name, item in result["external_tools"].items():
        print(f"  {name}: {item['path'] or 'MISSING'}")
    if result["python_docx_comments_api"] is not None:
        if result["python_docx_comments_api"]:
            print("  python-docx comments API: available (Document.add_comment)")
        else:
            print("  python-docx comments API: NOT available (needs python-docx >= 1.2); use direct OOXML for comments")
    node = result["node_docx"]
    if node is not None:
        print(f"  node: {node['node'] or 'MISSING'}")
        print(f"  npm: {node['npm'] or 'MISSING'}")
        print(f"  npm docx package: {node['docx_npm_package_path'] or 'MISSING'}")
    if result["missing_python_packages"]:
        print("Missing Python packages:", ", ".join(result["missing_python_packages"]))
        print(f"Install with: python install_dependencies.py --task {args.task}")
    if result["missing_external_tools"]:
        print("Missing external program(s):", ", ".join(result["missing_external_tools"]))
        print("Install LibreOffice separately; then put soffice on PATH or set SOFFICE_PATH to its full path.")
    if node is not None:
        if not node["node"] or not node["npm"]:
            print("For the optional JS workflow, install Node.js/npm first; then run install_dependencies.py --task create-js.")
        elif not node["docx_npm_package_installed"]:
            print("Node.js/npm are available. Run install_dependencies.py --task create-js to install the local npm package.")
    print("Status:", "READY" if result["ready_for_task"] else "NOT READY / FALLBACK AVAILABLE")
    return 0 if result["ready_for_task"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
