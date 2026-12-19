#!/usr/bin/env python3
"""Install missing DOCX Python dependencies; optionally install npm docx locally."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGES = {
    "read": {"docx": "python-docx"},
    "create": {"docx": "python-docx"},
    "edit": {"docx": "python-docx"},
    "render": {"pypdfium2": "pypdfium2", "PIL": "pillow"},
    "comments": {"docx": "python-docx"},
    "track-changes": {"docx": "python-docx"},
    "legacy": {},
    "create-js": {},
    "all": {"docx": "python-docx", "defusedxml": "defusedxml", "pypdfium2": "pypdfium2", "PIL": "pillow"},
}

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=PACKAGES, default="read")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--install-node-docx", action="store_true", help="Install npm package docx locally inside this skill folder")
    args = parser.parse_args()

    missing = [(module, package) for module, package in PACKAGES[args.task].items() if importlib.util.find_spec(module) is None]
    if missing:
        packages = [package for _, package in missing]
        cmd = [sys.executable, "-m", "pip", "install"]
        in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
        if not in_venv:
            cmd.append("--user")
        cmd.extend(packages)
        print("Missing Python packages:", ", ".join(packages))
        print("Command:", subprocess.list2cmdline(cmd) if os.name == "nt" else " ".join(cmd))
        if not args.dry_run:
            result = subprocess.run(cmd, check=False)
            if result.returncode != 0:
                print("Python package installation failed. Check pip, network access and environment permissions.")
                print("If pip says 'externally-managed-environment', create a virtual environment "
                      "(python -m venv .venv) and run the agent with that interpreter.")
                return result.returncode or 1
    else:
        print(f"Python dependencies for DOCX task '{args.task}' are already installed.")

    if args.task == "create-js" or args.install_node_docx:
        node = shutil.which("node")
        npm = shutil.which("npm") or shutil.which("npm.cmd")
        if not node or not npm:
            print("Node.js and npm are not both available. Install Node.js separately, then rerun with --install-node-docx.")
            return 1
        skill_root = Path(__file__).resolve().parents[1]
        npm_args = ["install", "--prefix", str(skill_root), "--no-audit", "--no-fund", "docx"]
        cmd = [npm, *npm_args]  # npm is the full path found by shutil.which (npm.cmd on Windows)
        print("Local npm install command:", subprocess.list2cmdline(cmd) if os.name == "nt" else " ".join(cmd))
        if not args.dry_run:
            result = subprocess.run(cmd, check=False)
            if result.returncode != 0:
                print("Local npm package installation failed.")
                return result.returncode or 1
    elif args.task in ("render", "legacy"):
        print("Note: LibreOffice is an external program and is not installed by pip. Install it separately if this task requires rendering/conversion.")

    if not args.dry_run:
        checker = Path(__file__).with_name("check_dependencies.py")
        verify = subprocess.run([sys.executable, str(checker), "--task", args.task, "--json"], text=True, capture_output=True, check=False)
        try:
            status = json.loads(verify.stdout)
        except Exception:
            print(verify.stdout)
            print(verify.stderr)
            return verify.returncode or 1
        if status.get("missing_python_packages"):
            print("Some Python dependencies are still missing.")
            return 1
        if status.get("missing_external_tools"):
            print("Python dependencies are ready, but the required external program is still missing.")
        if status.get("node_docx") is not None and not status["ready_for_task"]:
            print("Optional JS setup is incomplete. Check that Node.js/npm are installed and that the local npm docx package was installed.")
            return 1
        print("Dependency verification completed.")
        return 0
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
