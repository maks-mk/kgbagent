import difflib
import json
import re
from io import StringIO
from pathlib import Path

from core.diff_utils import count_diff_lines
from core.errors import ErrorType, format_error
from core.utils import tool_output_truncation_marker, truncate_output

from .pathing import atomic_write_text

_READ_FILE_LINE_NUMBER_RE = re.compile(r"^( *[1-9][0-9]*) {2}(.*)$")


class _EditMismatch(ValueError):
    """A well-formed edit could not be matched or realigned unambiguously."""


def _strip_read_file_line_numbers(text: str) -> tuple[str, bool]:
    """Accept only complete, consecutive prefixes in read_file's exact format."""
    lines = text.split("\n")
    previous_number = None
    stripped_lines: list[str] = []
    for index, line in enumerate(lines):
        if not line and index == len(lines) - 1:
            stripped_lines.append(line)
            continue
        match = _READ_FILE_LINE_NUMBER_RE.fullmatch(line)
        if not match:
            return text, False
        number = int(match.group(1))
        if match.group(1) != f"{number:6d}" or (previous_number is not None and number != previous_number + 1):
            return text, False
        previous_number = number
        stripped_lines.append(match.group(2))
    return "\n".join(stripped_lines), previous_number is not None


def _exact_text_pattern(text: str) -> re.Pattern[str]:
    return re.compile(r"(?:\r\n|(?<!\r)\n)".join(re.escape(line) for line in text.split("\n")))


def _match_failure_hint(content: str, old_text: str, *, batch_original: str | None = None) -> str:
    """Locate a possible block for diagnostics only; never use it to edit text."""
    guidance = "If more context is needed, use read_file(show_line_numbers=false)."
    compact = batch_original is not None
    file_lines = content.replace("\r\n", "\n").split("\n")
    search_lines = old_text.split("\n")
    # Index all non-blank search anchors in one file pass. The longest line may
    # itself be stale; another unchanged line can still locate useful context.
    # Whitespace is ignored for diagnostics only, never for applying an edit.
    whitespace = str.maketrans("", "", " \t")
    anchors: dict[str, tuple[int, list[int]]] = {}
    for index, line in enumerate(search_lines):
        anchor = line.translate(whitespace)
        if anchor:
            anchors.setdefault(anchor, (index, []))
    for index, line in enumerate(file_lines):
        candidate = anchors.get(line.translate(whitespace))
        if candidate is not None:
            anchor_index, locations = candidate
            if index >= anchor_index and len(locations) < 3:
                locations.append(index - anchor_index)
    available = [candidate for anchor, candidate in anchors.items() if candidate[1]]
    if not available:
        if batch_original is None:
            return guidance
        if content is not batch_original and _exact_text_pattern(old_text).search(batch_original):
            return "An earlier edit changed the original match."
        return ""
    _, starts = max(available, key=lambda candidate: len(search_lines[candidate[0]].strip()))
    if len(starts) > 1:
        locations = ", ".join(str(start + 1) for start in starts)
        if compact:
            return f"Possible starts at lines {locations}."
        return f"Possible target blocks start at lines {locations} (up to 3 shown); no block was selected. {guidance}"

    start = starts[0]
    hint = f"Possible target starts at line {start + 1}. "
    for index, expected in enumerate(search_lines):
        actual = file_lines[start + index] if start + index < len(file_lines) else None
        if expected != actual:
            column = 0
            if actual is not None:
                while column < min(len(expected), len(actual)) and expected[column] == actual[column]:
                    column += 1
            preview_start = max(0, column - (16 if compact else 60))
            preview_end = preview_start + (48 if compact else 160)

            def preview(line: str | None) -> str:
                if line is None:
                    return "<EOF>"
                return (
                    ("..." if preview_start else "") + repr(line[preview_start:preview_end])
                    + ("..." if len(line) > preview_end else "")
                )

            if compact:
                return (
                    f"Near line {start + index + 1}, column {column + 1} in this step: "
                    f"expected {preview(expected)}, found {preview(actual)}."
                )

            def character(line: str | None) -> str:
                if line is None:
                    return "<EOF>"
                if column >= len(line):
                    return "<end of line>"
                return f"{ascii(line[column])} (U+{ord(line[column]):04X})"

            hint += (
                f"First differing line {start + index + 1}: old_string={preview(expected)}; file={preview(actual)}. "
                f"First differing column {column + 1}: old_string={character(expected)}; file={character(actual)}. "
            )
            if actual is None:
                hint += "The requested block extends beyond EOF (possibly a missing final newline). "
            elif expected.translate(whitespace) == actual.translate(whitespace):
                hint += "Spaces/tabs differ. "
            break
    # Only show complete, short candidates. A trailing LF in old_text denotes
    # a terminator, not an additional line of unrelated file content.
    length = len(search_lines) - int(old_text.endswith("\n"))
    if length <= 10 and start + length <= len(file_lines):
        block = file_lines[start:start + length]
        if sum(map(len, block)) <= 420:
            current = "\n".join(block)
            if old_text.endswith("\n") and start + length < len(file_lines):
                current += "\n"
            encoded = json.dumps(current, ensure_ascii=False)
            if current.strip() and len(encoded) <= 500:
                hint += f"Current block (JSON, verify before retrying): {encoded}. "
    return hint + guidance


def _ambiguous_match_hint(
    content: str, spans: list[tuple[int, int]], count: int, *, exact: bool,
) -> str:
    """Show bounded context from the current edit step without choosing a match."""
    lines = []
    examples = []
    for start, end in spans:
        line = content.count("\n", 0, start) + 1
        column = start - content.rfind("\n", 0, start)
        lines.append(str(line))
        before = content[max(0, start - 48):start].replace("\r\n", "\n")
        after = content[end:end + 48].replace("\r\n", "\n")
        examples.append(
            f"{line}:{column} before={json.dumps(before, ensure_ascii=False)} "
            f"after={json.dumps(after, ensure_ascii=False)}"
        )
    kind = "identical" if exact else "indentation-adjusted"
    return (
        f"Found {count} {kind} occurrences. Match lines (up to 3): {', '.join(lines)}. "
        "Add unique neighboring text to old_string and preserve it in new_string. "
        "Use replace_all=true only if every match should change.\n"
        + "\n".join(examples)
    )


def _realign_indentation(
    file_lines: list[str],
    match_idx: int,
    search_len: int,
    new_lines: list[str],
) -> list[str]:
    """Shift a replacement's base indentation to the matched block's base.

    Used only in explicitly requested indentation mode. Relative indentation,
    internal whitespace, and trailing whitespace are not normalized.
    """
    # Base indentation = indentation of the first non-empty line in the matched file block.
    file_base = ""
    for line in file_lines[match_idx : match_idx + search_len]:
        if line.strip():
            file_base = line[: len(line) - len(line.lstrip(" \t"))]
            break

    # Base indentation = indentation of the first non-empty line in new_lines.
    new_base = ""
    for line in new_lines:
        if line.strip():
            new_base = line[: len(line) - len(line.lstrip(" \t"))]
            break

    # Nothing to adjust.
    if file_base == new_base:
        return new_lines

    result: list[str] = []
    for line in new_lines:
        if not line.strip():
            # Preserve blank / whitespace-only lines as-is.
            result.append(line)
            continue

        current_indent = line[: len(line) - len(line.lstrip(" \t"))]
        content = line.lstrip(" \t")

        if current_indent.startswith(new_base):
            # Strip the model's base indent and prepend the file's base indent,
            # keeping any extra indentation (e.g. nested blocks) intact.
            extra = current_indent[len(new_base):]
            result.append(file_base + extra + content)
        elif new_base.startswith(current_indent):
            # A dedent must remove the same whitespace suffix from the file base.
            removed_indent = new_base[len(current_indent):]
            if not file_base.endswith(removed_indent):
                raise _EditMismatch("Cannot preserve relative indentation in this block.")
            result.append(file_base[:-len(removed_indent)] + content)
        else:
            raise _EditMismatch("Mixed indentation cannot be realigned safely.")

    return result


def _apply_text_edit(
    content: str, old_string: str, new_string: str, *, replace_all: bool, match_mode: str,
    batch_original: str | None = None,
) -> tuple[str, int, list[str]]:
    if not isinstance(old_string, str) or not old_string.strip():
        raise ValueError("old_string must be a non-empty string.")
    if not isinstance(new_string, str):
        raise ValueError("new_string must be a string (use an empty string to delete text).")
    if not isinstance(replace_all, bool):
        raise ValueError("replace_all must be a boolean.")
    if match_mode not in ("exact", "indentation"):
        raise ValueError("match_mode must be 'exact' or 'indentation'.")

    old_text = old_string.replace("\r\n", "\n")
    new_text = new_string.replace("\r\n", "\n")
    warnings = []

    # Treat LF/CRLF as equivalent in the search, but preserve untouched bytes,
    # including mixed line endings and a UTF-8 BOM. Literal text takes priority:
    # numeric data must never be mistaken for read_file's presentation prefixes.
    pattern = _exact_text_pattern(old_text)
    if not pattern.search(content):
        stripped_text, stripped_old = _strip_read_file_line_numbers(old_text)
        if stripped_old:
            if not stripped_text.strip():
                raise ValueError("old_string is empty after removing line-number prefixes.")
            old_text = stripped_text
            # Only a numbered old_string gives us grounds to strip new_string.
            new_text, _ = _strip_read_file_line_numbers(new_text)
            pattern = _exact_text_pattern(old_text)
            warnings.append("read_file line-number prefixes were removed before applying the edit. Verify the diff carefully.")
    count = 0
    spans = []
    previous_end = 0
    for candidate in re.finditer(f"(?=({pattern.pattern}))", content):
        if candidate.start() < previous_end:
            raise _EditMismatch("Exact matches overlap; provide a non-overlapping target block.")
        previous_end = candidate.end(1)
        if not replace_all and len(spans) < 3:
            spans.append(candidate.span(1))
        count += 1
    if count:
        if count > 1 and not replace_all:
            raise _EditMismatch(_ambiguous_match_hint(content, spans, count, exact=True))

        def replacement(match):
            newline = "\r\n" if "\r\n" in match.group() else ("\r\n" if "\r\n" in content else "\n")
            return new_text.replace("\n", newline)

        return pattern.sub(replacement, content, count=0 if replace_all else 1), count, warnings

    if match_mode == "exact":
        hint = _match_failure_hint(content, old_text, batch_original=batch_original)
        raise _EditMismatch(f"No exact match for old_string. {hint}".rstrip())

    file_lines = content.replace("\r\n", "\n").split("\n")
    search_lines = old_text.split("\n")
    trailing_newline = old_text.endswith("\n")
    if trailing_newline:
        search_lines.pop()
    search_len = len(search_lines)
    matches = []
    for index in range(len(file_lines) - search_len + 1):
        block = file_lines[index:index + search_len]
        # No trimming of trailing or internal whitespace, and no independent
        # re-indentation of nested lines: only one base-indent shift is allowed.
        if [line.lstrip(" \t") for line in block] != [line.lstrip(" \t") for line in search_lines]:
            continue
        try:
            aligned_search = _realign_indentation(file_lines, index, search_len, search_lines)
        except _EditMismatch:
            continue
        if aligned_search != block:
            continue
        if trailing_newline and index + search_len >= len(file_lines):
            continue
        matches.append(index)
    if not matches:
        hint = _match_failure_hint(content, old_text, batch_original=batch_original)
        raise _EditMismatch(f"No leading-indentation match for old_string. {hint}".rstrip())
    if any(right < left + search_len for left, right in zip(matches, matches[1:])):
        raise _EditMismatch("Indentation matches overlap; provide a non-overlapping target block.")

    raw_lines = content.split("\n")
    starts = []
    cursor = 0
    for line in raw_lines:
        starts.append(cursor)
        cursor += len(line) + 1

    def match_span(index: int) -> tuple[int, int]:
        end_line = index + search_len - 1
        end = starts[end_line] + len(raw_lines[end_line])
        if trailing_newline:
            end += 1
        elif end_line + 1 < len(raw_lines) and raw_lines[end_line].endswith("\r"):
            end -= 1
        return starts[index], end

    if len(matches) > 1 and not replace_all:
        spans = [match_span(index) for index in matches[:3]]
        raise _EditMismatch(_ambiguous_match_hint(content, spans, len(matches), exact=False))

    updated = content
    for index in reversed(matches):
        begin, end = match_span(index)
        matched = content[begin:end]
        newline = "\r\n" if "\r\n" in matched else ("\r\n" if "\r\n" in content else "\n")
        replacement_lines = _realign_indentation(file_lines, index, search_len, new_text.split("\n"))
        updated = updated[:begin] + "\n".join(replacement_lines).replace("\n", newline) + updated[end:]
    warnings.append("Explicit indentation match used; replacement indentation was realigned. Verify the diff carefully.")
    return updated, len(matches), warnings


def _skipped_edits_result(skipped: dict[int, str], total: int, *, written: bool) -> str:
    outcome = "File updated." if written else "No changes were written."
    retry = ", ".join(f"#{index}" for index in skipped)
    details = "\n".join(f"Edit {index}: {reason}" for index, reason in skipped.items())
    return format_error(
        ErrorType.PARTIAL if written else ErrorType.VALIDATION,
        f"{outcome} {total - len(skipped)}/{total} edits matched. Fix and retry only {retry}.\n{details}",
    )


def _edit_diff(before: str, after: str, path_label: str) -> str:
    diff = difflib.unified_diff(
        StringIO(before, newline="").readlines(), StringIO(after, newline="").readlines(),
        fromfile=f"a/{path_label}", tofile=f"b/{path_label}",
    )
    lines = []
    for line in diff:
        lines.append(line.rstrip("\r\n"))
        if not line.endswith(("\r", "\n")):
            lines.append(r"\ No newline at end of file")
    return "\n".join(lines)


_EDIT_DIFF_SEPARATOR = "\n\nDiff:\n```diff\n"
_DIFF_END = "\n```"


def truncate_edit_result(report: str, limit: int) -> str:
    """Fit an edit report while keeping its full counts and closing diff fence."""
    if len(report) <= limit:
        return report
    summary, separator, diff = report.rpartition(_EDIT_DIFF_SEPARATOR)
    if separator and diff.endswith(_DIFF_END):
        diff = diff.removesuffix(_DIFF_END)
        added, removed = count_diff_lines(diff)
        heading = f"{summary}\n\nDiff: +{added} -{removed}\n```diff\n"
        footer = f"{_DIFF_END}\n{tool_output_truncation_marker(len(report), 'filesystem')}"
        budget = limit - len(heading) - len(footer)
        if budget > 0:
            preview = diff[:budget].rstrip("\n")
            return heading + preview + footer
    return truncate_output(report, limit, source="filesystem")


def edit_text_file(
    target: Path, path_label: str, old_string: str | None = None, new_string: str | None = None,
    *, replace_all: bool = False, match_mode: str = "exact", edits: list[dict] | None = None,
    on_mismatch: str = "abort",
) -> str:
    """Apply ordered edits in memory, validate the final result, then write once."""
    try:
        if not target.exists():
            return format_error(ErrorType.NOT_FOUND, f"File '{path_label}' not found.")
        if not target.is_file():
            return format_error(ErrorType.VALIDATION, f"'{path_label}' is not a file.")
        if on_mismatch not in ("abort", "skip"):
            raise ValueError("on_mismatch must be 'abort' or 'skip'.")
        if edits is not None:
            if old_string is not None or new_string is not None or replace_all or match_mode != "exact":
                raise ValueError("Do not mix edits with top-level old_string/new_string/replace_all/match_mode.")
            if not isinstance(edits, list) or not 1 <= len(edits) <= 20:
                raise ValueError("edits must contain 1-20 replacements for the same file.")
            operations = edits
        else:
            if on_mismatch != "abort":
                raise ValueError("on_mismatch='skip' requires an edits batch.")
            operations = [{"old_string": old_string, "new_string": new_string,
                           "replace_all": replace_all, "match_mode": match_mode}]

        original_bytes = target.read_bytes()
        try:
            content = original_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            return format_error(ErrorType.VALIDATION, f"File '{path_label}' is not valid UTF-8 (byte {exc.start}). No changes were written.")
        new_content = content
        replacements = 0
        warnings = []
        skipped: dict[int, str] = {}
        for index, operation in enumerate(operations, 1):
            try:
                if not isinstance(operation, dict) or set(operation) - {"old_string", "new_string", "replace_all", "match_mode"}:
                    raise ValueError("Only old_string, new_string, replace_all and match_mode are allowed.")
                new_content, count, edit_warnings = _apply_text_edit(
                    new_content, operation.get("old_string"), operation.get("new_string"),
                    replace_all=operation.get("replace_all", False), match_mode=operation.get("match_mode", "exact"),
                    batch_original=content if edits is not None else None,
                )
            except ValueError as exc:
                if on_mismatch == "skip" and isinstance(exc, _EditMismatch):
                    skipped[index] = str(exc)
                    continue
                if edits is None:
                    raise ValueError(f"{exc} No changes were written.") from exc
                context = " after preceding edits in memory" if index > 1 else ""
                raise ValueError(
                    f"Edit {index}/{len(edits)} failed{context}. No changes were written. Retry the full batch.\n{exc}"
                ) from exc
            replacements += count
            warnings.extend(warning for warning in edit_warnings if warning not in warnings)
        if new_content == content:
            if skipped:
                return _skipped_edits_result(skipped, len(operations), written=False)
            return "No changes: replacement is identical to the existing text."
        if target.suffix.lower() == ".json":
            try:
                json.loads(new_content.removeprefix("\ufeff"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Edit would produce invalid JSON in '{path_label}' (line {exc.lineno}, column {exc.colno}): {exc.msg}. No changes were written.") from exc

        warning_text = "".join(f"\n\nWarning: {warning}" for warning in warnings)
        diff_text = _edit_diff(content, new_content, path_label)
        status = f"Success: File edited. ({replacements} replacement(s))"
        if skipped:
            status = _skipped_edits_result(skipped, len(operations), written=True)
        report = f"{status}{warning_text}{_EDIT_DIFF_SEPARATOR}{diff_text}{_DIFF_END}"
        atomic_write_text(target, new_content, expected_content=original_bytes)
        return report
    except ValueError as exc:
        return format_error(ErrorType.VALIDATION, str(exc))
    except Exception as exc:
        return format_error(ErrorType.EXECUTION, f"Error editing file: {exc}")
