"""Validate a skill folder. Usage: validate.py <skill-dir> [--read-limit CHARS]"""
import argparse
import re
import sys
from pathlib import Path

from common import parse_frontmatter, read_text, setup_console, skill_files

KNOWN = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}


def references_in(text):
    text = re.sub(r"^(```|~~~).*?^\1", "", text, flags=re.DOTALL | re.MULTILINE)
    found = set(re.findall(r"`((?:references|scripts|assets)/[\w./-]+)`", text))
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        target = target.split("#")[0]
        if target and not re.match(r"[a-z][a-z0-9+.-]*:", target, re.I):
            found.add(target)
    return found


def validate(skill_dir, read_limit=None):
    root = Path(skill_dir).resolve()
    errors, warnings = [], []
    main = root / "SKILL.md"
    if not main.is_file():
        return [f"SKILL.md not found in {root}"], warnings
    try:
        fields, body, errors = parse_frontmatter(read_text(main))
    except UnicodeDecodeError:
        return ["SKILL.md is not UTF-8"], warnings

    name = fields.get("name", "")
    if not (1 <= len(name) <= 64 and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name)):
        errors.append(f"invalid name: {name!r}")
    elif name != root.name:
        errors.append(f"name {name!r} differs from folder name {root.name!r}")
    description = fields.get("description", "")
    if not 1 <= len(description) <= 1024:
        errors.append(f"description must be 1-1024 characters, got {len(description)}")
    if len(fields.get("compatibility", "")) > 500:
        errors.append("compatibility is over 500 characters")
    for key in sorted(set(fields) - KNOWN):
        warnings.append(f"non-standard frontmatter key: {key}")
    if not body.strip():
        errors.append("SKILL.md body is empty")
    if len(body.splitlines()) > 500:
        warnings.append("SKILL.md body is over 500 lines; move detail to references/")

    for path, rel in skill_files(root):
        if rel.name == "SKILL.md" and len(rel.parts) > 1:
            errors.append(f"nested SKILL.md: {rel.as_posix()}")
        if rel.suffix.lower() != ".md":
            continue
        try:
            text = read_text(path)
        except UnicodeDecodeError:
            errors.append(f"{rel.as_posix()} is not UTF-8")
            continue
        if read_limit and len(text) > read_limit:
            warnings.append(f"{rel.as_posix()}: {len(text)} characters, over read limit {read_limit}")
        for target in sorted(references_in(text)):
            candidates = [(root / target).resolve(), (path.parent / target).resolve()]
            if not any(c.exists() and c.is_relative_to(root) for c in candidates):
                errors.append(f"{rel.as_posix()}: missing or outside the skill: {target}")
    return errors, warnings


def main():
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skill_dir")
    parser.add_argument("--read-limit", type=int)
    args = parser.parse_args()
    errors, warnings = validate(args.skill_dir, args.read_limit)
    for message in errors:
        print("error:", message)
    for message in warnings:
        print("warning:", message)
    print("FAILED" if errors else "OK")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
