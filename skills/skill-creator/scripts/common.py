"""Shared helpers. Standard library only."""
import json
import re
import sys
from pathlib import Path

SKIP_DIRS = {"__pycache__", "node_modules", ".git"}
SKIP_FILES = {".DS_Store", "Thumbs.db"}


def setup_console():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def read_text(path):
    return Path(path).read_text(encoding="utf-8-sig")


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_json(path):
    try:
        return json.loads(read_text(path))
    except (OSError, ValueError) as error:
        sys.exit(f"error: cannot read JSON {path}: {error}")


def write_json(path, data):
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def skill_files(root, skip_evals=True):
    """Files that belong to the skill, without caches, links and root evals/."""
    root = Path(root)
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.is_symlink() or not path.is_file():
            continue
        if SKIP_DIRS & set(rel.parts) or rel.name in SKIP_FILES or rel.suffix == ".pyc":
            continue
        if skip_evals and rel.parts[0] == "evals":
            continue
        yield path, rel


def parse_frontmatter(text):
    """Parse the simple YAML used in SKILL.md. Returns (fields, body, errors)."""
    match = re.match(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", text, re.DOTALL)
    if not match:
        return {}, text, ["SKILL.md must start with a frontmatter block between --- lines"]
    fields, errors = {}, []
    lines = match.group(1).split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        item = re.match(r"([A-Za-z0-9_-]+):(?:[ \t]+(.*))?$", line)
        if not item:
            errors.append(f"cannot parse frontmatter line: {line!r}")
            continue
        key, value = item.group(1), (item.group(2) or "").strip()
        block = []
        while i < len(lines) and (not lines[i].strip() or lines[i][0] in " \t"):
            block.append(lines[i].strip())
            i += 1
        if key in fields:
            errors.append(f"duplicate key: {key}")
        if re.fullmatch(r"[|>][+-]?", value):
            joiner = "\n" if value[0] == "|" else " "
            value = joiner.join(block).strip()
        elif value[:1] in ("'", '"'):
            value = " ".join([value, *block]).strip()
            if len(value) < 2 or value[-1] != value[0]:
                errors.append(f"unclosed quote in {key}")
            else:
                quote = value[0]
                value = value[1:-1]
                value = value.replace("''", "'") if quote == "'" else value.replace('\\"', '"')
        else:
            value = " ".join([value, *block]).strip()
            if key != "metadata" and (": " in value or " #" in value or value[:1] in "[{&*!%@`"):
                errors.append(f"{key}: put the value in quotes, YAML would misread it")
        fields[key] = value
    return fields, text[match.end():], errors
