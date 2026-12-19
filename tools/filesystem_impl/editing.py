import difflib
import json
import re
from io import StringIO
from pathlib import Path

from core.diff_utils import count_diff_lines
from core.errors import ErrorType, format_error
from core.utils import tool_output_truncation_marker, truncate_output

from .pathing import atomic_write_text

# One character in, one out: match offsets also index the original string.
_TYPOGRAPHY = str.maketrans({
    **dict.fromkeys("‘’‚‛", "'"), **dict.fromkeys('“”„‟', '"'),
    **dict.fromkeys("‐‑‒–—―−", "-"),
    **dict.fromkeys("\u00a0\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000", " "),
})
_IGNORE_SPACES = str.maketrans("", "", " \t")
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


def _dominant_ending(text: str, fallback: str = "\n") -> str:
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    if crlf == lf:
        return fallback
    return "\r\n" if crlf > lf else "\n"


def _with_region_endings(region: str, replacement: str, file_ending: str) -> str:
    """Reuse endings of aligned lines, falling back to the local style for insertions."""
    if "\n" not in replacement:
        return replacement
    fallback = _dominant_ending(region, file_ending)
    if "\r\n" not in region or region.count("\n") == region.count("\r\n"):
        return replacement.replace("\n", fallback)

    endings = re.findall(r"\r?\n", region)
    before = re.split(r"\r?\n", region)
    after = replacement.split("\n")
    output = [fallback] * (len(after) - 1)
    for _, i, end_i, j, end_j in difflib.SequenceMatcher(None, before, after).get_opcodes():
        # Equal and changed lines pair in order. Inserts and deletes have no pairs.
        for src, dst in zip(range(i, min(end_i, len(endings))), range(j, min(end_j, len(output)))):
            output[dst] = endings[src]
    return "".join(line + ending for line, ending in zip(after, output)) + after[-1]


def _typographic_pattern(text: str, view: str) -> re.Pattern[str]:
    search = text.translate(_TYPOGRAPHY)
    pattern = _exact_text_pattern(search)
    if pattern.search(view):
        return pattern
    # Ignore trailing spaces only for complete lines. Never relax indentation
    # or allow a partial last line to consume an unrelated suffix.
    lines = search.removesuffix("\n").split("\n")
    body = r"\r?\n".join(re.escape(line.rstrip(" \t")) + r"[ \t]*" for line in lines)
    end = r"\r?\n" if search.endswith("\n") else r"(?=\r?$)"
    return re.compile("^" + body + end, re.MULTILINE)


def _match_failure_hint(content: str, old_text: str, new_text: str, *, batch_original: str | None = None) -> str:
    """Locate a possible block for diagnostics only; never use it to edit text."""
    guidance = "If more context is needed, use read_file(show_line_numbers=false)."
    compact = batch_original is not None
    if batch_original is not None and content is not batch_original and _exact_text_pattern(old_text).search(batch_original):
        return "An earlier edit changed the original match. Merge the edits or use the text left by that edit."
    if len(new_text.strip()) >= 20 and _exact_text_pattern(new_text).search(content):
        return "new_string is already present. The edit may have been already applied. Verify before retrying."
    file_lines = content.replace("\r\n", "\n").split("\n")
    search_lines = old_text.split("\n")
    # Index all non-blank search anchors in one file pass. The longest line may
    # itself be stale; another unchanged line can still locate useful context.
    # Whitespace is ignored for diagnostics only, never for applying an edit.
    anchors: dict[str, tuple[int, list[int]]] = {}
    for index, line in enumerate(search_lines):
        anchor = line.translate(_IGNORE_SPACES)
        if anchor:
            anchors.setdefault(anchor, (index, []))
    for index, line in enumerate(file_lines):
        candidate = anchors.get(line.translate(_IGNORE_SPACES))
        if candidate is not None:
            anchor_index, locations = candidate
            if index >= anchor_index and len(locations) < 3:
                locations.append(index - anchor_index)
    available = [candidate for anchor, candidate in anchors.items() if candidate[1]]
    if not available:
        return guidance
    # Prefer distinctive lines over longer boilerplate shared by several blocks.
    _, starts = min(available, key=lambda item: (len(item[1]), -len(search_lines[item[0]].strip())))
    if len(starts) > 1:
        locations = ", ".join(str(start + 1) for start in starts)
        # Listing several candidates keeps the compact form: distinctive lines
        # matter more here than per-column detail, and the reply stays bounded.
        details = "\n".join(
            _block_difference(file_lines, search_lines, start, compact=True) for start in starts
        )
        if compact:
            return f"Possible starts at lines {locations} (up to 3 shown).\n{details}"
        return (
            f"Possible target blocks start at lines {locations} (up to 3 shown); no block was selected.\n"
            f"{details}\n{guidance}"
        )

    start = starts[0]
    difference = _block_difference(file_lines, search_lines, start, compact=compact)
    if compact:
        return difference
    hint = f"Possible target starts at line {start + 1}. {difference}"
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


def _block_difference(file_lines: list[str], search_lines: list[str], start: int, *, compact: bool) -> str:
    """Describe the first differing line in one candidate from the current step."""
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

            hint = (
                f"First differing line {start + index + 1}: old_string={preview(expected)}; file={preview(actual)}. "
                f"First differing column {column + 1}: old_string={character(expected)}; file={character(actual)}. "
            )
            if actual is None:
                hint += "The requested block extends beyond EOF (possibly a missing final newline). "
            elif expected.translate(_IGNORE_SPACES) == actual.translate(_IGNORE_SPACES):
                hint += "Spaces/tabs differ. "
            return hint
    return ""


def _ambiguous_match_hint(
    content: str, spans: list[tuple[int, int]], count: int, *, kind: str,
) -> str:
    """Show bounded context from the current edit step without choosing a match."""
    def contexts(width: int) -> list[tuple[str, str]]:
        return [
            (content[max(0, start - width):start].replace("\r\n", "\n"),
             content[end:end + width].replace("\r\n", "\n"))
            for start, end in spans
        ]

    nearby = contexts(48)
    if len(set(nearby)) < len(nearby):
        wider = contexts(112)
        if len(set(wider)) > len(set(nearby)):
            nearby = wider

    lines = []
    examples = []
    for (start, _), (before, after) in zip(spans, nearby):
        line = content.count("\n", 0, start) + 1
        column = start - content.rfind("\n", 0, start)
        lines.append(str(line))
        examples.append(
            f"{line}:{column} before={json.dumps(before, ensure_ascii=False)} "
            f"after={json.dumps(after, ensure_ascii=False)}"
        )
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
    if match_mode not in ("exact", "indentation", "typographic"):
        raise ValueError("match_mode must be 'exact', 'indentation' or 'typographic'.")
    if "\x00" in new_string:
        raise ValueError("new_string cannot contain NUL bytes.")

    old_text = old_string.replace("\r\n", "\n")
    new_text = new_string.replace("\r\n", "\n")
    warnings = []

    # Treat LF/CRLF as equivalent in the search, but preserve untouched bytes,
    # including mixed line endings and a UTF-8 BOM. Literal text takes priority:
    # numeric data must never be mistaken for read_file's presentation prefixes.
    endings_only = old_string != new_string and old_text == new_text
    if endings_only:
        # A leading LF must never match the second half of an existing CRLF.
        boundary = r"(?<!\r)" if old_string.startswith("\n") else ""
        pattern = re.compile(boundary + re.escape(old_string))
    else:
        pattern = _exact_text_pattern(old_text)
    if not endings_only and not pattern.search(content):
        stripped_text, stripped_old = _strip_read_file_line_numbers(old_text)
        if stripped_old:
            if not stripped_text.strip():
                raise ValueError("old_string is empty after removing line-number prefixes.")
            old_text = stripped_text
            # Only a numbered old_string gives us grounds to strip new_string.
            new_text, _ = _strip_read_file_line_numbers(new_text)
            pattern = _exact_text_pattern(old_text)
            warnings.append("read_file line-number prefixes were removed before applying the edit. Verify the diff carefully.")
    view = content
    kind = "identical"
    if match_mode == "typographic" and not endings_only and old_text != new_text and not pattern.search(content):
        view = content.translate(_TYPOGRAPHY)
        pattern = _typographic_pattern(old_text, view)
        kind = "typographic"
        warnings.append("Explicit typographic match used. Verify the diff carefully.")

    file_ending = _dominant_ending(content) if "\n" in new_text else "\n"
    count = 0
    spans = []
    pieces = []
    previous_end = 0
    for candidate in re.finditer(f"(?=({pattern.pattern}))", view, pattern.flags):
        start, end = candidate.span(1)
        if start < previous_end:
            label = "Typographic" if kind == "typographic" else "Exact"
            raise _EditMismatch(f"{label} matches overlap; provide a non-overlapping target block.")
        if not replace_all and len(spans) < 3:
            spans.append((start, end))
        if replace_all or count == 0:
            pieces.append(content[previous_end:start])
            pieces.append(new_string if endings_only else _with_region_endings(content[start:end], new_text, file_ending))
        previous_end = end
        count += 1
    if count:
        if count > 1 and not replace_all:
            raise _EditMismatch(_ambiguous_match_hint(content, spans, count, kind=kind))
        pieces.append(content[previous_end:])
        if endings_only:
            warnings.append("Explicit line-ending change applied to literal matches only.")
        return "".join(pieces), count, warnings

    if endings_only:
        raise _EditMismatch("No literal match for old_string including its exact line endings.")
    if match_mode != "indentation":
        hint = _match_failure_hint(content, old_text, new_text, batch_original=batch_original)
        raise _EditMismatch(f"No {match_mode} match for old_string. {hint}".rstrip())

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
        hint = _match_failure_hint(content, old_text, new_text, batch_original=batch_original)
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
        raise _EditMismatch(_ambiguous_match_hint(content, spans, len(matches), kind="indentation-adjusted"))

    updated = content
    for index in reversed(matches):
        begin, end = match_span(index)
        matched = content[begin:end]
        replacement_lines = _realign_indentation(file_lines, index, search_len, new_text.split("\n"))
        replacement = _with_region_endings(matched, "\n".join(replacement_lines), file_ending)
        updated = updated[:begin] + replacement + updated[end:]
    warnings.append("Explicit indentation match used; replacement indentation was realigned. Verify the diff carefully.")
    return updated, len(matches), warnings


def _merge_independent_batch_changes(base: str, current: str, intended: str) -> str:
    """Merge line-disjoint changes against the same batch snapshot."""
    base_lines = base.splitlines(keepends=True)

    def changes(text: str) -> list[tuple[int, int, list[str]]]:
        lines = text.splitlines(keepends=True)
        matcher = difflib.SequenceMatcher(None, base_lines, lines)
        return [
            (start, end, lines[replacement_start:replacement_end])
            for tag, start, end, replacement_start, replacement_end in matcher.get_opcodes()
            if tag != "equal"
        ]

    current_changes = changes(current)
    intended_changes = changes(intended)
    combined = list(current_changes)
    for proposed in intended_changes:
        start, end, replacement = proposed
        for existing in current_changes:
            other_start, other_end, other_replacement = existing
            same_change = (start, end, replacement) == (other_start, other_end, other_replacement)
            if same_change:
                break
            overlaps = (
                max(start, other_start) < min(end, other_end)
                or (start == end and other_start <= start <= other_end)
                or (other_start == other_end and start <= other_start <= end)
            )
            if overlaps:
                raise _EditMismatch("This edit conflicts with an earlier edit; merge the overlapping changes into one edit.")
        else:
            combined.append(proposed)

    merged: list[str] = []
    cursor = 0
    for start, end, replacement in sorted(combined, key=lambda item: (item[0], item[1])):
        if start < cursor:
            raise _EditMismatch("This edit conflicts with an earlier edit; merge the overlapping changes into one edit.")
        merged.extend(base_lines[cursor:start])
        merged.extend(replacement)
        cursor = end
    merged.extend(base_lines[cursor:])
    return "".join(merged)


def _rebase_batch_edit(
    current: str, original: str, operation: dict,
) -> tuple[str, int, list[str]]:
    """Retry a stale-context batch edit against its snapshot, merging only disjoint lines."""
    intended, count, warnings = _apply_text_edit(
        original, operation.get("old_string"), operation.get("new_string"),
        replace_all=operation.get("replace_all", False), match_mode=operation.get("match_mode", "exact"),
    )
    merged = _merge_independent_batch_changes(original, current, intended)
    warnings = [*warnings, "Batch edit was safely reconciled with earlier changes."]
    return merged, count, warnings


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
        if b"\x00" in original_bytes:
            raise ValueError("File contains NUL bytes. Binary edits are not supported. No changes were written.")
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
                try:
                    new_content, count, edit_warnings = _apply_text_edit(
                        new_content, operation.get("old_string"), operation.get("new_string"),
                        replace_all=operation.get("replace_all", False), match_mode=operation.get("match_mode", "exact"),
                        batch_original=content if edits is not None else None,
                    )
                except _EditMismatch as exc:
                    if edits is None:
                        raise
                    try:
                        new_content, count, edit_warnings = _rebase_batch_edit(new_content, content, operation)
                    except _EditMismatch:
                        raise exc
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
