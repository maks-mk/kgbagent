"""Bounded output capture for cli_exec with full-output persistence.

Inline text keeps the head+tail shape cli_exec always returned, while the
complete stream is mirrored into ``<workspace>/.agent_state/cli_exec`` as soon
as it outgrows ``max_tool_output``. The model then receives a
``<persisted-output>`` envelope pointing at the artifact, so oversized output is
no longer silently lost.  Persistence policy and envelope wording follow ZCode's
Bash tool (``.bash_tool/bash_tool/streams.py``, ``model_content.py``).

Artifacts live inside the workspace on purpose: the filesystem tools can only
read paths inside the workspace jail, so a state directory next to the
application would produce a path the model cannot open.
"""

from __future__ import annotations

import os
import re
import time
import uuid
from pathlib import Path
from typing import Optional

__all__ = [
    "ARTIFACT_DIR_ENV",
    "DEFAULT_KEEP_ARTIFACTS",
    "DEFAULT_MAX_PERSISTED_CHARS",
    "MAX_PERSISTED_CHARS_ENV",
    "PERSISTED_OUTPUT_CLOSE_TAG",
    "PERSISTED_OUTPUT_OPEN_TAG",
    "ShellOutputCapture",
    "build_persisted_output_envelope",
    "format_character_size",
    "format_persisted_output_pointer",
    "is_persisted_output",
    "new_background_log_path",
    "prune_artifacts",
    "prune_background_logs",
    "resolve_artifact_directory",
    "resolve_max_persisted_chars",
]

PERSISTED_OUTPUT_OPEN_TAG = "<persisted-output>"
PERSISTED_OUTPUT_CLOSE_TAG = "</persisted-output>"
ARTIFACT_DIR_ENV = "CLI_EXEC_RESULTS_DIR"
MAX_PERSISTED_CHARS_ENV = "CLI_EXEC_MAX_PERSISTED_CHARS"
DEFAULT_MAX_PERSISTED_CHARS = 5_000_000
DEFAULT_KEEP_ARTIFACTS = 20
ARTIFACT_SUBDIRECTORY = (".agent_state", "cli_exec")
_ARTIFACT_NAME_PREFIX = "cli-exec-"
_ARTIFACT_NAME_RE = re.compile(r"^cli-exec-\d{8}-\d{6}-[0-9a-f]{8}\.log$")
# Background processes write to their own log for their whole lifetime, so these
# files are pruned separately from one-shot artifacts and never while fresh.
BACKGROUND_LOG_PREFIX = "cli-exec-bg-"
_BACKGROUND_LOG_RE = re.compile(r"^cli-exec-bg-\d{8}-\d{6}-[0-9a-f]{8}\.log$")
DEFAULT_KEEP_BACKGROUND_LOGS = 20
BACKGROUND_LOG_MIN_AGE_SECONDS = 24 * 60 * 60
_TRUNCATION_MARKER = "\n[ARTIFACT TRUNCATED: output exceeded {limit} characters]\n"
_READ_HINT = "Use read_file with offset/limit on that path to inspect the rest."


def resolve_artifact_directory(working_directory: str) -> Path:
    """Directory for persisted cli_exec output, inside the workspace by default."""

    base = Path(working_directory or os.getcwd()).resolve()
    override = os.environ.get(ARTIFACT_DIR_ENV, "").strip()
    if override:
        candidate = Path(override).expanduser()
        resolved = (candidate if candidate.is_absolute() else base / candidate).resolve()
        try:
            resolved.relative_to(base)
        except ValueError:
            # The model can only read inside the workspace, so a pointer to an
            # outside path would be useless; keep the workspace default.
            return base.joinpath(*ARTIFACT_SUBDIRECTORY)
        return resolved
    return base.joinpath(*ARTIFACT_SUBDIRECTORY)


def resolve_max_persisted_chars() -> int:
    """Upper bound for one persisted artifact (characters)."""

    return _parse_positive_int(os.environ.get(MAX_PERSISTED_CHARS_ENV)) or DEFAULT_MAX_PERSISTED_CHARS


def prune_artifacts(directory: Path, keep: int) -> None:
    """Delete the oldest persisted output files, keeping ``keep`` of them."""

    if keep < 1:
        return
    try:
        candidates = sorted(
            (
                entry
                for entry in directory.iterdir()
                if entry.is_file() and _ARTIFACT_NAME_RE.match(entry.name)
            ),
            key=lambda entry: (entry.stat().st_mtime, entry.name),
        )
    except OSError:
        # Pruning is housekeeping; never fail a tool call because of it.
        return
    for entry in candidates[: max(0, len(candidates) - keep)]:
        try:
            entry.unlink()
        except OSError:
            continue


def new_background_log_path(directory: Path) -> Path:
    """Unique log file for one detached ``cli_exec`` process."""

    return directory / (
        f"{BACKGROUND_LOG_PREFIX}{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}.log"
    )


def prune_background_logs(
    directory: Path,
    *,
    keep: int = DEFAULT_KEEP_BACKGROUND_LOGS,
    min_age_seconds: float = BACKGROUND_LOG_MIN_AGE_SECONDS,
) -> None:
    """Drop old background logs, never touching files a live process may use.

    Only logs older than ``min_age_seconds`` are candidates: a fresh file can
    still belong to a running process and is left alone.
    """

    if keep < 1:
        return
    now = time.time()
    try:
        candidates = sorted(
            (
                entry
                for entry in directory.iterdir()
                if entry.is_file() and _BACKGROUND_LOG_RE.match(entry.name)
            ),
            key=lambda entry: (entry.stat().st_mtime, entry.name),
        )
    except OSError:
        return
    for entry in candidates[: max(0, len(candidates) - keep)]:
        try:
            if now - entry.stat().st_mtime < min_age_seconds:
                continue
            entry.unlink()
        except OSError:
            continue


def format_character_size(char_count: int) -> str:
    """Human-readable size for character counts (decimal units)."""

    count = max(0, int(char_count))
    if count < 1_000:
        return f"{count} chars"
    if count < 1_000_000:
        return f"{count / 1_000:.1f}K chars"
    if count < 1_000_000_000:
        return f"{count / 1_000_000:.1f}M chars"
    return f"{count / 1_000_000_000:.1f}G chars"


def build_persisted_output_envelope(
    *,
    body: str,
    original_chars: int,
    persisted_path: str,
    artifact_truncated: bool = False,
) -> str:
    """Wrap an already-truncated preview into a pointer to the full artifact."""

    lines = [
        PERSISTED_OUTPUT_OPEN_TAG,
        f"Output too large ({format_character_size(original_chars)}). "
        f"Full output saved to: {persisted_path}",
    ]
    if artifact_truncated:
        lines.append("The saved file is capped as well; narrow the command output if you need the rest.")
    lines.append(_READ_HINT)
    lines.append("")
    lines.append(body)
    lines.append(PERSISTED_OUTPUT_CLOSE_TAG)
    return "\n".join(lines)


def is_persisted_output(content: str) -> bool:
    """True when ``content`` is a persisted-output envelope."""

    text = str(content or "")
    return text.startswith(PERSISTED_OUTPUT_OPEN_TAG) and PERSISTED_OUTPUT_CLOSE_TAG in text


def split_persisted_output(content: str) -> tuple[str, str, str]:
    """Keep the artifact reference outside compression of the command output."""
    end = "\n" + PERSISTED_OUTPUT_CLOSE_TAG
    if content.startswith(PERSISTED_OUTPUT_OPEN_TAG + "\n") and content.endswith(end):
        header, separator, body = content[:-len(end)].partition("\n\n")
        if separator and header.endswith(_READ_HINT):
            return header + separator, body, end
    if content.startswith("ERROR[") and content.endswith(_READ_HINT):
        body, separator, pointer = content.rpartition("\nFull output saved to: ")
        if separator:
            return "", body, separator + pointer
    return "", content, ""


def format_persisted_output_pointer(
    *,
    original_chars: int,
    persisted_path: str,
    artifact_truncated: bool = False,
) -> str:
    """Trailing pointer for results that must keep their first line intact.

    Error results start with ``ERROR[TYPE]:`` and are parsed by that prefix
    (``core/tool_results.py``), so they cannot be wrapped in the envelope.
    """

    pointer = (
        f"Full output saved to: {persisted_path} "
        f"({format_character_size(original_chars)})."
    )
    if artifact_truncated:
        pointer += " The saved file is capped as well."
    return f"{pointer} {_READ_HINT}"


class _InlineBuffer:
    """Retains the head and the diagnostic tail of one stream."""

    def __init__(self, head_limit: int, tail_limit: int):
        self.head_limit = max(0, int(head_limit))
        self.tail_limit = max(0, int(tail_limit))
        self.head = ""
        self.tail = ""
        self.total = 0

    def append(self, text: str) -> None:
        self.total += len(text)
        needed = self.head_limit - len(self.head)
        if needed > 0:
            self.head += text[:needed]
            text = text[needed:]
        if self.tail_limit:
            self.tail = (self.tail + text)[-self.tail_limit:]

    def raw_view(self) -> str:
        return self.head + self.tail

    def render(self) -> str:
        omitted = self.total - len(self.head) - len(self.tail)
        if omitted > 0:
            return self.head + f"\n[TRUNCATED: {omitted} characters omitted]\n" + self.tail
        return self.head + self.tail


class PersistedOutputWriter:
    """Bound decoded output using the same cap and marker for every shell log."""

    def __init__(self, handle, limit: int) -> None:
        self.handle = handle
        self.limit = max(0, int(limit))
        self.written = 0
        self.truncated = False

    def append(self, text: str) -> None:
        if not text or self.truncated:
            return
        remaining = max(0, self.limit - self.written)
        payload = text[:remaining]
        self.handle.write(payload)
        self.written += len(payload)
        if len(payload) < len(text):
            self.truncated = True
            self.handle.write(_TRUNCATION_MARKER.format(limit=self.limit))


class ShellOutputCapture:
    """Bound inline memory per stream while mirroring everything to an artifact.

    The artifact is opened lazily on the first chunk that pushes the combined
    output above ``persist_after`` (defaults to ``inline_limit``). Earlier chunks are replayed
    from a bounded history, so the file always starts at the beginning of the
    command output while tiny outputs never create a file at all.
    """

    def __init__(
        self,
        *,
        inline_limit: int,
        persist_after: Optional[int] = None,
        artifact_directory: Optional[Path] = None,
        max_persisted_chars: int = DEFAULT_MAX_PERSISTED_CHARS,
        keep_artifacts: int = DEFAULT_KEEP_ARTIFACTS,
    ) -> None:
        self.inline_limit = max(0, int(inline_limit))
        self.persist_after = self.inline_limit if persist_after is None else min(self.inline_limit, max(0, persist_after))
        self.artifact_directory = artifact_directory
        self.max_persisted_chars = max(0, int(max_persisted_chars))
        self.keep_artifacts = max(1, int(keep_artifacts))
        self.total_chars = 0
        self.persisted_path: Optional[str] = None
        self.artifact_truncated = False
        self._buffers = {
            "stdout": _InlineBuffer(self.inline_limit, self.inline_limit),
            "stderr": _InlineBuffer(self.inline_limit, self.inline_limit),
        }
        self._handle = None
        self._writer: Optional[PersistedOutputWriter] = None
        self._history: Optional[list[str]] = [] if self.artifact_directory else None

    @property
    def stdout(self) -> str:
        return self._buffers["stdout"].render()

    @property
    def stderr(self) -> str:
        return self._buffers["stderr"].render()

    def append(self, stream: str, text: str) -> None:
        """Record one decoded chunk of ``stdout`` or ``stderr``."""

        if not text:
            return
        buffer = self._buffers.get(str(stream))
        if buffer is None:
            return
        buffer.append(text)
        self.total_chars += len(text)
        if self._history is None:
            self._write(text)
            return
        if self.total_chars <= self.persist_after:
            self._history.append(text)
            return
        self._replay_history()
        self._write(text)

    def close(self) -> None:
        """Flush and close the artifact, if one was opened."""

        handle = self._handle
        self._handle = None
        self._history = None
        if handle is None:
            return
        try:
            handle.flush()
            handle.close()
        except OSError:
            return

    def _replay_history(self) -> None:
        history = self._history
        self._history = None
        for chunk in history or ():
            self._write(chunk)

    def _write(self, text: str) -> None:
        if self.artifact_directory is None or self.max_persisted_chars <= 0:
            return
        if self._handle is None and not self._open_artifact():
            return
        try:
            self._writer.append(text)
        except OSError:
            self._disable_persistence()
            return
        self.artifact_truncated = self._writer.truncated

    def _open_artifact(self) -> bool:
        directory = self.artifact_directory
        if directory is None:
            return False
        try:
            directory.mkdir(parents=True, exist_ok=True)
            prune_artifacts(directory, self.keep_artifacts)
            path = directory / (
                f"{_ARTIFACT_NAME_PREFIX}{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}.log"
            )
            self._handle = path.open("w", encoding="utf-8", errors="replace", newline="")
            self._writer = PersistedOutputWriter(self._handle, self.max_persisted_chars)
        except OSError:
            self._disable_persistence()
            return False
        self.persisted_path = str(path)
        return True

    def _disable_persistence(self) -> None:
        """Fall back to plain inline truncation when the artifact cannot be used."""

        handle = self._handle
        self._handle = None
        self._history = None
        self.artifact_directory = None
        self.persisted_path = None
        if handle is None:
            return
        try:
            handle.close()
        except OSError:
            return


def _parse_positive_int(value: Optional[str]) -> Optional[int]:
    if value is None or not str(value).strip():
        return None
    try:
        parsed = int(str(value).strip(), 10)
    except ValueError:
        return None
    return parsed if parsed > 0 else None
