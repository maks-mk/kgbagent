"""
tools/skills.py — Agent Skills support (Anthropic Claude Skills style).

Wiring into the existing architecture:
- ``SkillsIndex`` scans ``SKILLS_DIR`` for ``*/SKILL.md``, parses the YAML
  frontmatter (``name`` + ``description`` + optional ``when_to_use``) and renders
  the ``<available_skills>`` block that ``core/context_builder.py`` injects into
  the system prompt as a dedicated layer (after Runtime, before Safety).
- ``read_skills`` is a read-only tool registered in ``tools/tool_registry.py``
  next to ``read_file``/``write_file``. It only loads full ``SKILL.md`` content;
  files a skill references (``REFERENCE.md``, ``scripts/``) are read afterwards
  through ``read_file(skill=..., path=...)`` relative to the skill's folder.

Config is read from ``core.config.AgentConfig`` (never raw ``os.environ`` when a
config is wired), with an ``os.environ`` fallback for direct/tool-only use:
  SKILLS_DIR         default "skills"  (relative → resolved against the agent root)
  ENABLE_SKILLS_TOOL default "true"

Metadata (registered in ``tool_registry.py`` via ``ToolMetadata``):
read_only=True, mutating=False, destructive=False, requires_approval=False —
no approval, eligible for parallel read-only batching under
``MAX_PARALLEL_TOOL_CALLS``. The result is excluded from the tool output
compressor's deterministic truncation (see
``core/tool_output_compressor.py``) so full ``SKILL.md`` content is never cut.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from threading import Lock
from typing import Any, List, Optional

from langchain_core.tools import tool

from core.constants import BASE_DIR

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)

_DEFAULT_SKILLS_DIR = "skills"
_REFERENCE_GUIDANCE = (
    'For a linked local text file, call read_file(skill=<skill name>, path=<file path '
    'relative to SKILL.md>), e.g. path="docs/guide.md". To run a script from a skill, '
    'use its absolute path under the skill folder shown below with cli_exec; cli_exec '
    'keeps the user project as its working directory. For HTTP(S) pages, use '
    'fetch_content if available. Open references only when the task needs them.'
)
# Soft cap for a single description inside the prompt block. Full text always
# stays available through read_skills; this only protects the system prompt
# from one verbose skill.
_DESCRIPTION_PROMPT_LIMIT = 500
# Fallback budget used only when no AgentConfig is wired (mirrors
# AgentConfig.max_tool_output_length default).
_DEFAULT_MAX_TOOL_OUTPUT = 4000


# --------------------------------------------------------------------------
# 1. Frontmatter parsing
# --------------------------------------------------------------------------

@dataclass
class SkillMeta:
    name: str
    description: str
    path: Path  # absolute path to the SKILL.md file
    when_to_use: str = ""


def _parse_frontmatter(text: str) -> dict:
    """Minimal parser for flat ``key: value`` frontmatter pairs.

    Sufficient for Skill frontmatter (name/description/when_to_use). Kept
    dependency-free on purpose; the project does not require PyYAML for tools.
    """
    # Strip a UTF-8 BOM and leading blank lines so a SKILL.md authored on
    # Windows (saved as UTF-8 with BOM) or with a leading empty line is not
    # silently skipped by the ``^---`` anchor.
    text = text.lstrip("\ufeff \t\r\n")
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}

    raw = match.group(1)
    data: dict[str, str] = {}
    current_key: Optional[str] = None

    for line in raw.splitlines():
        if not line.strip():
            continue
        if line.startswith((" ", "\t")) and current_key:
            data[current_key] += " " + line.strip()
            continue
        if ":" in line:
            key, _, value = line.partition(":")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if value in (">", "|", ">-", "|-"):
                data[key] = ""
                current_key = key
            else:
                data[key] = value
                current_key = key
    return data


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


# --------------------------------------------------------------------------
# 2. Index
# --------------------------------------------------------------------------

class SkillsIndex:
    """Scans ``SKILLS_DIR`` once (lazily). Call :meth:`reload` to rescan after
    the folder or configuration changes."""

    def __init__(self, skills_dir: str | Path):
        self.skills_dir = Path(skills_dir).resolve()
        self._skills: dict[str, SkillMeta] = {}
        self._scanned = False
        self._scan_lock = Lock()

    def ensure_scanned(self) -> None:
        with self._scan_lock:
            if not self._scanned:
                self._scan()

    def reload(self) -> None:
        with self._scan_lock:
            self._scan()

    def read_manifest(self, path: Path) -> str:
        source = path.resolve()
        if not source.is_relative_to(self.skills_dir):
            raise PermissionError("Skill manifest is outside the configured skills directory.")
        return source.read_text(encoding="utf-8-sig")

    def _scan(self) -> None:
        skills: dict[str, SkillMeta] = {}
        if not self.skills_dir.exists():
            logger.info("Skills: directory %s does not exist; 0 skills loaded.", self.skills_dir)
            self._skills = skills
            self._scanned = True
            return

        loaded = 0
        skipped: list[str] = []
        # sorted() keeps a deterministic order; on duplicate names the last one
        # in alphabetical order wins (a warning is logged).
        for skill_md in sorted(self.skills_dir.glob("*/SKILL.md")):
            try:
                text = self.read_manifest(skill_md)
            except (OSError, UnicodeError):
                skipped.append(f"{skill_md.parent.name} (unreadable)")
                continue
            meta = _parse_frontmatter(text)
            if not meta:
                skipped.append(f"{skill_md.parent.name} (no frontmatter)")
                continue
            name = str(meta.get("name") or skill_md.parent.name).strip()
            description = str(meta.get("description") or "").strip()
            if not description:
                skipped.append(f"{skill_md.parent.name} (no description)")
                continue
            if name in skills:
                logger.warning(
                    "Skills: duplicate name '%s' in %s overrides %s.",
                    name,
                    skill_md.parent,
                    skills[name].path.parent,
                )
            skills[name] = SkillMeta(
                name=name,
                description=description,
                path=skill_md,
                when_to_use=str(meta.get("when_to_use") or "").strip(),
            )
            loaded += 1

        self._skills = skills
        self._scanned = True
        if skipped:
            logger.info(
                "Skills: loaded %d skill(s) from %s; skipped %d (%s).",
                loaded,
                self.skills_dir,
                len(skipped),
                "; ".join(skipped),
            )
        else:
            logger.info("Skills: loaded %d skill(s) from %s.", loaded, self.skills_dir)

    def get(self, name: str) -> Optional[SkillMeta]:
        self.ensure_scanned()
        return self._skills.get(name)

    def names(self) -> list[str]:
        self.ensure_scanned()
        return sorted(self._skills)

    def as_prompt_block(self, disabled_names: set[str] | None = None) -> str:
        """Rendered for injection into the system prompt. Only name+description
        (with optional ``when_to_use``) live here — full instructions load lazily
        through the ``read_skills`` tool."""
        self.ensure_scanned()
        skills = {
            name: meta for name, meta in self._skills.items()
            if name not in (disabled_names or set())
        }
        if not skills:
            return ""

        lines = ["<available_skills>"]
        for name, skill in sorted(skills.items()):
            description = _clip(skill.description, _DESCRIPTION_PROMPT_LIMIT)
            if skill.when_to_use:
                description = f"{description} — {skill.when_to_use}"
                description = _clip(description, _DESCRIPTION_PROMPT_LIMIT)
            lines.append(
                "  <skill>\n"
                f"    <name>{skill.name}</name>\n"
                f"    <description>{description}</description>\n"
                "  </skill>"
            )
        lines.append("</available_skills>")
        lines.append(
            "\nBefore writing code or producing output for a task that plausibly "
            "matches one or more of the descriptions above, call read_skills with "
            "ALL plausibly relevant skill names in a single call, and follow their "
            "instructions before starting the task. " + _REFERENCE_GUIDANCE
        )
        return "\n".join(lines)


# --------------------------------------------------------------------------
# 3. Process-wide runtime (config + workspace root + lazy index)
# --------------------------------------------------------------------------
# The prompt block builder and the tool below must see the same scan. The index
# is built lazily on first use, so the file system is never touched at startup.

class _SkillsRuntime:
    # Agent installation root. Uses core.constants.BASE_DIR, which is
    # frozen-aware: next to the executable in a PyInstaller build, or the
    # project root when running from source. Bundled skills ship with the
    # agent, so a relative SKILLS_DIR must anchor here and NOT to the runtime
    # cwd, which follows the user's project workspace.
    _AGENT_ROOT: Path = Path(BASE_DIR).resolve()

    def __init__(self) -> None:
        self.config: Any = None
        self.workspace_root: Path = Path.cwd().resolve()
        self._index: Optional[SkillsIndex] = None

    def reset_index(self) -> None:
        self._index = None

    def resolve_skills_dir(self) -> Path:
        raw: Any = None
        if self.config is not None:
            raw = getattr(self.config, "skills_dir", None)
        if raw in (None, ""):
            raw = os.environ.get("SKILLS_DIR", _DEFAULT_SKILLS_DIR)
        path = Path(raw)
        if path.is_absolute():
            return path.resolve()
        # Relative SKILLS_DIR is resolved against the agent root so bundled
        # skills are found regardless of the user's working directory.
        return (self._AGENT_ROOT / path).resolve()

    def get_index(self) -> SkillsIndex:
        if self._index is None:
            self._index = SkillsIndex(self.resolve_skills_dir())
        return self._index

    def max_tool_output(self) -> int:
        config = self.config
        if config is not None:
            safety = getattr(config, "safety", None)
            limit = getattr(safety, "max_tool_output", None)
            if isinstance(limit, int) and limit > 0:
                return limit
            limit = getattr(config, "max_tool_output_length", None)
            if isinstance(limit, int) and limit > 0:
                return limit
        return _DEFAULT_MAX_TOOL_OUTPUT


_RUNTIME = _SkillsRuntime()


def set_runtime_config(config: Any) -> None:
    """Wire the AgentConfig (called from tool_registry configure)."""
    _RUNTIME.config = config
    _RUNTIME.reset_index()


def set_working_directory(cwd: str | Path) -> None:
    """Propagate the workspace root so skill folder paths and SKILLS_DIR resolve
    against the same root as read_file/write_file."""
    _RUNTIME.workspace_root = Path(cwd).resolve()
    _RUNTIME.reset_index()


def get_skills_index() -> SkillsIndex:
    return _RUNTIME.get_index()


def get_skills_dir() -> Path:
    """Absolute path of the resolved skills directory (agent root by default).
    Used to register the folder as a read-only root for read_file/list_files so a
    skill's auxiliary files stay readable when the workspace is a different
    project."""
    return _RUNTIME.resolve_skills_dir()


def resolve_skill_file(skill: str, path: str) -> Path:
    """Resolve a local reference using the indexed name, including frontmatter aliases."""
    if not skills_tool_enabled():
        raise PermissionError("Skill file access is disabled.")
    if not isinstance(skill, str) or not skill.strip():
        raise ValueError("Provide a skill name from read_skills.")
    if not skill_enabled(skill.strip()):
        raise PermissionError(f"Skill {skill.strip()!r} is disabled.")
    index = get_skills_index()
    meta = index.get(skill.strip())
    if meta is None:
        raise FileNotFoundError(f"Unknown skill {skill!r}. Use a name from read_skills.")
    relative = path.strip().replace("\\", "/")
    if not relative or PureWindowsPath(relative).anchor or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", relative):
        raise ValueError("A skill reference must be a local path relative to SKILL.md.")
    folder = meta.path.parent.resolve()
    target = (folder / relative).resolve()
    if not folder.is_relative_to(index.skills_dir) or not target.is_relative_to(folder):
        raise PermissionError(f"Reference {path!r} is outside the folder of skill {skill!r}.")
    return target


def skills_tool_enabled() -> bool:
    if _RUNTIME.config is not None:
        return bool(getattr(_RUNTIME.config, "enable_skills_tool", True))
    return os.environ.get("ENABLE_SKILLS_TOOL", "true").strip().lower() not in {"false", "0", "no", "off"}


def get_disabled_skills() -> set[str]:
    """Names disabled in the effective runtime configuration."""
    return set(getattr(_RUNTIME.config, "disabled_skills", ()) or ())


def skill_enabled(name: str) -> bool:
    return skills_tool_enabled() and name not in get_disabled_skills()


def build_skills_prompt_block() -> str:
    """Build the ``<available_skills>`` prompt layer.

    Returns ``""`` when the feature flag is off or no valid skills exist, so the
    caller can append it unconditionally.
    """
    if not skills_tool_enabled():
        return ""
    return get_skills_index().as_prompt_block(get_disabled_skills())


# --------------------------------------------------------------------------
# 4. The tool
# --------------------------------------------------------------------------

def _relative_folder(path: Path) -> str:
    """Folder of a SKILL.md as a portable relative path (fewer tokens, no local
    absolute paths leaked into context). Prefers a path relative to the workspace
    root; for skills bundled outside the workspace (e.g. next to the executable)
    it falls back to a path relative to the skills directory (``<skills_dir_name>/
    <skill>``). Only when the skill lives outside both does it return the absolute
    path."""
    try:
        return path.parent.relative_to(_RUNTIME.workspace_root).as_posix()
    except ValueError:
        pass
    try:
        skills_dir = _RUNTIME.resolve_skills_dir()
        return (Path(skills_dir.name) / path.parent.relative_to(skills_dir)).as_posix()
    except (ValueError, OSError):
        return path.parent.as_posix()


def _coerce_names(names: Any) -> List[str]:
    if names is None:
        return []
    if isinstance(names, str):
        names = [names]
    result: List[str] = []
    for name in names:
        text = str(name).strip()
        if text:
            result.append(text)
    return result


@tool
def read_skills(names: list[str]) -> str:
    """Read the full SKILL.md instructions for one or more skills.

    Pass every plausibly relevant skill name from <available_skills> in one call
    (e.g. names=["pdf", "design"]) so they load together. Returns each skill's
    complete SKILL.md content, labeled with its name and folder. Pass that name
    as skill and the local reference as path to read_file when needed.
    """
    if not skills_tool_enabled():
        return "Skill access is disabled."
    index = get_skills_index()
    requested = _coerce_names(names)
    parts: list[str] = []
    missing: list[str] = []
    loaded = False

    for name in requested:
        # Names are resolved through the index only; an arbitrary path in the
        # argument (e.g. "../../etc/passwd") cannot be opened — path traversal is
        # impossible by design, such a name simply falls into "Not found".
        if not skill_enabled(name):
            parts.append(f"[Skill {name!r} is disabled.]")
            continue
        meta = index.get(name)
        if meta is None:
            missing.append(name)
            continue
        try:
            content = index.read_manifest(meta.path)
        except (OSError, UnicodeError) as exc:
            parts.append(
                f"=== Skill: {name} (folder: {_relative_folder(meta.path)}; "
                f"absolute folder: {meta.path.parent.resolve()}) ===\n[Unreadable: {exc}]"
            )
            continue
        parts.append(
            f"=== Skill: {name} (folder: {_relative_folder(meta.path)}; "
            f"absolute folder: {meta.path.parent.resolve()}) ===\n{content}"
        )
        loaded = True

    if missing:
        available = ", ".join(name for name in index.names() if skill_enabled(name)) or "(none)"
        parts.append(
            f"[Not found: {', '.join(missing)}. Available skills: {available}]"
        )

    if not parts:
        return "No skills found."

    if loaded:
        parts.append(_REFERENCE_GUIDANCE)
    result = "\n\n".join(parts)

    # Skill instructions must never be silently truncated. read_skills is
    # excluded from the tool output compressor, so the full text is delivered;
    # when it exceeds the output budget we say so explicitly instead of cutting
    # the middle of a SKILL.md.
    budget = _RUNTIME.max_tool_output()
    if len(result) > budget:
        result += (
            f"\n\n[NOTE: combined skills output is {len(result)} chars, above the "
            f"MAX_TOOL_OUTPUT budget of {budget}. Returned in full to preserve "
            f"complete instructions. If this crowds the context, request fewer "
            f"skills per call.]"
        )
    return result
