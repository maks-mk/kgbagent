"""Validate and zip a skill. Usage: package.py <skill-dir> [--out DIR]"""
import argparse
import sys
import zipfile
from pathlib import Path

from common import setup_console, skill_files
from validate import validate


def main():
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skill_dir")
    parser.add_argument("--out", default=".")
    args = parser.parse_args()
    root = Path(args.skill_dir).resolve()
    out = Path(args.out).resolve()
    errors, _ = validate(root)
    if errors:
        sys.exit("error: not packaged:\n" + "\n".join(errors))
    if out.is_relative_to(root):
        sys.exit("error: --out must be outside the skill folder")
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{root.name}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        count = 0
        for path, rel in skill_files(root):
            archive.write(path, f"{root.name}/{rel.as_posix()}")
            count += 1
    print(f"packaged {count} files: {target}")


if __name__ == "__main__":
    main()
