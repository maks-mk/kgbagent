import difflib
import errno
import itertools
import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Optional, Union

from core.config import DEFAULT_MAX_FILE_SIZE, DEFAULT_READ_LIMIT
from core.errors import ErrorType, format_error
from core.safety_policy import SafetyPolicy
from core.utils import truncate_output
from tools.skills import resolve_skill_file

from .editing import edit_text_file, truncate_edit_result
from .pathing import (
    atomic_write_text,
    count_file_lines,
    delete_directory_path,
    is_binary_path,
    resolve_existing_path,
    resolve_path,
)


def _directory_entries(target: Path, include_hidden: bool = False) -> list[str]:
    """Keep list_directory and paged reads in the same stable order."""
    with os.scandir(target) as entries:
        items = [
            (not entry.is_dir(follow_symlinks=False), entry.name)
            for entry in entries
            if (include_hidden or not entry.name.startswith(".")) and entry.name not in {".DS_Store", "__pycache__"}
        ]
    items.sort(key=lambda item: (item[0], item[1].casefold(), item[1]))
    return [("[FILE] " if is_file else "[DIR] ") + name.replace("\n", r"\n").replace("\r", r"\r")
            for is_file, name in items]


class FilesystemManager:
    __slots__ = ("cwd", "virtual_mode", "safety_policy", "read_only_roots")

    def __init__(self, root_dir: Union[str, Path] = None, virtual_mode: bool = True):
        self.cwd = Path(root_dir).resolve() if root_dir else Path.cwd()
        self.virtual_mode = virtual_mode
        self.safety_policy: Optional[SafetyPolicy] = None
        # Additional roots that read-only operations (read_file, list_files) may
        # reach even when they live outside the workspace cwd — e.g. the bundled
        # skills folder next to the executable. Never consulted for write/edit/
        # delete, which stay confined to the workspace.
        self.read_only_roots: tuple[Path, ...] = ()

    def set_policy(self, policy: SafetyPolicy):
        self.safety_policy = policy

    def set_read_only_roots(self, roots: tuple[Path, ...]):
        self.read_only_roots = tuple(Path(root).resolve() for root in roots)

    def _is_binary(self, path: Union[str, Path]) -> bool:
        return is_binary_path(str(path))

    def _count_lines(self, path: Path) -> int:
        return count_file_lines(path)

    def _resolve_path(self, path_str: str | Path, *, for_read: bool = False) -> Path:
        extra = self.read_only_roots if for_read else ()
        return resolve_path(self.cwd, self.virtual_mode, path_str, extra)

    def _resolve_existing(self, path: str, expected: str, *, follow_final_symlink: bool = True) -> Path:
        return resolve_existing_path(self.cwd, self.virtual_mode, path, expected, follow_final_symlink=follow_final_symlink)

    def _tool_limit(self) -> int:
        return self.safety_policy.max_tool_output if self.safety_policy else 5000

    def _read_limit(self) -> int:
        return self.safety_policy.read_output_limit if self.safety_policy else self._tool_limit()

    def _truncate(self, output: str, source: str = "filesystem") -> str:
        budget = self._read_limit() if source == "read_file" else self._tool_limit()
        return truncate_output(output, budget, source=source)

    def delete_file(self, path: str) -> str:
        try:
            # follow_final_symlink=False: unlink the link itself, never its target.
            target = self._resolve_existing(path, "file", follow_final_symlink=False)
            target.unlink()
            return f"Success: File {path} deleted."
        except FileNotFoundError:
            return format_error(ErrorType.NOT_FOUND, f"File not found: {path}")
        except IsADirectoryError:
            return format_error(ErrorType.VALIDATION, f"{path} is a directory. Use safe_delete_directory.")
        except Exception as exc:
            return format_error(ErrorType.EXECUTION, str(exc))

    def delete_directory(self, path: str, recursive: bool = False) -> str:
        try:
            target = self._resolve_existing(path, "dir", follow_final_symlink=False)
            if self.cwd.resolve().is_relative_to(target):
                return format_error(ErrorType.VALIDATION, "Refusing to delete the workspace root or its ancestor.")
            delete_directory_path(target, recursive)
            if recursive:
                return f"Success: Directory {path} deleted recursively."
            return f"Success: Empty directory {path} deleted."
        except FileNotFoundError:
            return format_error(ErrorType.NOT_FOUND, f"Directory not found: {path}")
        except NotADirectoryError:
            return format_error(ErrorType.VALIDATION, f"{path} is not a directory; use safe_delete_file for symlinks.")
        except OSError as exc:
            if exc.errno == errno.ENOTEMPTY:
                return format_error(ErrorType.VALIDATION, "Directory is not empty. Set recursive=True to delete it.")
            return format_error(ErrorType.EXECUTION, str(exc))
        except Exception as exc:
            return format_error(ErrorType.EXECUTION, str(exc))

    def _missing_path_hint(self, target: Path, *, skill: str | None) -> str:
        """Suggest sibling names only. Never open a suggested file or leave the permitted root."""
        try:
            missing = target
            while not missing.parent.exists():
                if skill is not None or missing.parent == missing:
                    return ""
                missing = missing.parent
            parent = self._resolve_path(missing.parent, for_read=True)
            with os.scandir(parent) as entries:
                names = (entry.name for entry in entries if not entry.name.startswith(".")
                         and entry.name != "__pycache__" and not entry.is_symlink()
                         and (missing == target or entry.is_dir(follow_symlinks=False)))
                matches = difflib.get_close_matches(missing.name, names, n=3, cutoff=0.65)
            if not matches:
                return ""
            label = f" Missing folder {missing.name!r}." if missing != target else ""
            return label + " Did you mean " + ", ".join(repr(name) for name in matches) + "?"
        except (OSError, ValueError):
            return ""

    def _read_file_page(
        self, path: str, offset: int, limit: int, show_line_numbers: bool, char_budget: int,
        *, skill: str | None = None, line_counts: dict | None = None,
    ) -> dict:
        """Read a bounded page; metadata is kept separate so truncation cannot hide it."""
        try:
            if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
                raise ValueError("offset must be a non-negative integer.")
            if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
                raise ValueError("limit must be a positive integer.")
            if not isinstance(show_line_numbers, bool):
                raise ValueError("show_line_numbers must be a boolean.")
            read_path = resolve_skill_file(skill, path) if skill is not None else path
            target = self._resolve_path(read_path, for_read=True)
            if not target.exists():
                hint = self._missing_path_hint(target, skill=skill)
                return {"error": format_error(ErrorType.NOT_FOUND, f"File '{path}' not found.{hint}")}
            if target.is_dir():
                entries = _directory_entries(target)
                total_lines = len(entries)
                size = None
            else:
                if not target.is_file():
                    raise ValueError(f"'{path}' is not a file.")
                stats = target.stat()
                size = stats.st_size
                max_size = self.safety_policy.max_file_size if self.safety_policy else DEFAULT_MAX_FILE_SIZE
                if size > max_size:
                    return {"error": format_error(ErrorType.LIMIT_EXCEEDED, f"File is too large ({size} bytes). Max: {max_size}.")}
                if self._is_binary(target):
                    raise ValueError("File binary or unknown encoding.")
                # Reuse full UTF-8 validation and line counting only within this call.
                key = (target, stats.st_ino, stats.st_mtime_ns, size)
                if line_counts is None:
                    line_counts = {}
                if key not in line_counts:
                    line_counts[key] = self._count_lines(target)
                total_lines = line_counts[key]
            if offset >= total_lines and total_lines > 0:
                if size is None:
                    raise ValueError(f"Entry offset {offset} exceeds directory length ({total_lines} entries).")
                raise ValueError(f"Line offset {offset} exceeds file length ({total_lines} lines).")
            policy_limit = self.safety_policy.max_read_lines if self.safety_policy else DEFAULT_READ_LIMIT
            limit = min(limit, policy_limit)
            result = []
            chars_used = 0
            lines_read = 0
            truncated_line = False
            first_line_chars = 0
            source = nullcontext(entries) if size is None else target.open("r", encoding="utf-8")
            with source as rows:
                for index, line in enumerate(itertools.islice(rows, offset, offset + limit)):
                    clean_line = line.rstrip("\n").rstrip("\r")
                    if index == 0:
                        first_line_chars = len(clean_line)
                    formatted = f"{offset + index + 1:6}  {clean_line}" if show_line_numbers else clean_line
                    line_chars = len(formatted) + (1 if result else 0)
                    if chars_used + line_chars > char_budget:
                        if not result and char_budget > 0:
                            result.append(formatted[:char_budget])
                            lines_read = 1
                            truncated_line = True
                        break
                    result.append(formatted)
                    chars_used += line_chars
                    lines_read += 1
            return {"content": "\n".join(result), "offset": offset, "end": offset + lines_read if total_lines else 0,
                    "total": total_lines, "size": size, "limit": limit,
                    "first_line_chars": first_line_chars, "truncated_line": truncated_line, "lines_read": lines_read}
        except UnicodeDecodeError:
            return {"error": format_error(ErrorType.VALIDATION, "File is not valid UTF-8. Convert it to UTF-8 before reading.")}
        except FileNotFoundError as exc:
            return {"error": format_error(ErrorType.NOT_FOUND, exc.strerror or str(exc))}
        except PermissionError as exc:
            return {"error": format_error(ErrorType.ACCESS_DENIED, exc.strerror or str(exc))}
        except ValueError as exc:
            return {"error": format_error(ErrorType.VALIDATION, str(exc))}
        except Exception as exc:
            return {"error": format_error(ErrorType.EXECUTION, f"Error reading file: {exc}")}


    def read_file(self, path: str, offset: int = 0, limit: int = DEFAULT_READ_LIMIT, show_line_numbers: bool = False, *, skill: str | None = None) -> str:
        budget = max(0, self._read_limit())
        page = self._read_file_page(path, offset, limit, show_line_numbers, budget, skill=skill)
        if "error" in page:
            return self._truncate(page["error"], source="read_file")
        directory = page["size"] is None
        if not page["total"]:
            message = "Empty directory (no visible entries)." if directory else "System reminder: File exists but has empty contents."
            if len(message) <= budget:
                return message
            return self._truncate(format_error(ErrorType.LIMIT_EXCEEDED, "Increase MAX_READ_CHARS."), source="read_file")

        def footer() -> str:
            metadata = ""
            unit = "Entries" if directory else "Lines"
            size = "" if directory else f" ({page['size']} bytes)"
            if page["truncated_line"]:
                metadata += (f"\n\n[TRUNCATED LINE] Line {offset + 1} ({page['first_line_chars']} chars). "
                             "Prefix only. Use cli_exec for character ranges or increase MAX_READ_CHARS.")
            end_index = page["end"]
            if page["total"] > end_index:
                scope = f", skill={skill!r}" if skill is not None else ""
                if not page["truncated_line"] and page["lines_read"] == limit:
                    next_range = f"path={path!r}{scope}, offset={end_index}" if scope else f"offset={end_index}"
                    return (f"\n\n[RANGE COMPLETE] {unit} {offset + 1}-{end_index} of {page['total']}. "
                            f"Next {next_range} if needed.")
                remaining = limit - page["lines_read"]
                next_limit = remaining if 0 < remaining and limit < DEFAULT_READ_LIMIT else page["limit"]
                total_size = "" if directory else f" ({page['size']} bytes total)"
                metadata += (f"\n\n[TRUNCATED] Showing {unit.lower()} {offset + 1}-{end_index} of {page['total']}{total_size}. "
                             f"To continue: read_file(path={path!r}{scope}, offset={end_index}, "
                             f"limit={next_limit}, show_line_numbers={show_line_numbers})")
            elif (offset or show_line_numbers) and not page["truncated_line"]:
                metadata += f"\n\n[EOF] {unit} {offset + 1}-{end_index} of {page['total']}{size}."
            return metadata

        # Trim content, never metadata, and preserve complete line boundaries first.
        content = page["content"]
        metadata = footer()
        while len(content) + len(metadata) > budget:
            if page["lines_read"] > 1:
                content = content.rsplit("\n", 1)[0]
                page["lines_read"] -= 1
                page["end"] -= 1
            else:
                page["truncated_line"] = True
                metadata = footer()
                allowance = budget - len(metadata)
                if allowance < 1:
                    return self._truncate(format_error(ErrorType.LIMIT_EXCEEDED, "Increase MAX_READ_CHARS to retain read metadata."), source="read_file")
                content = content[:allowance]
            metadata = footer()
        return content + metadata


    def read_files(self, requests: list[dict], limit: int = DEFAULT_READ_LIMIT) -> str:
        """Internal batch implementation of read_file, with one shared output/line budget."""
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            return self._truncate(format_error(ErrorType.VALIDATION, "limit must be a positive integer."), source="read_file")
        if not isinstance(requests, list) or not 1 <= len(requests) <= 8:
            return self._truncate(format_error(ErrorType.VALIDATION, "requests must contain 1-8 file ranges."), source="read_file")
        labels = []
        for index, request in enumerate(requests, 1):
            if not isinstance(request, dict) or set(request) - {"path", "skill", "offset", "limit", "show_line_numbers"}:
                return self._truncate(format_error(ErrorType.VALIDATION, f"Request {index}: invalid fields."), source="read_file")
            if not isinstance(request.get("path"), str) or not request["path"].strip():
                return self._truncate(format_error(ErrorType.VALIDATION, f"Request {index}: path is required."), source="read_file")
            label = json.dumps(request["path"], ensure_ascii=False)
            skill = request.get("skill")
            if skill is not None:
                if not isinstance(skill, str) or not skill.strip():
                    return self._truncate(format_error(ErrorType.VALIDATION, f"Request {index}: skill must be a non-empty name."), source="read_file")
                label += f", skill={json.dumps(skill, ensure_ascii=False)}"
            labels.append(label)
        # Bound candidate pages independently, then share space using actual
        # demand. A short last request can free space for the first one.
        budget = self._read_limit()
        line_budget = min(limit, self.safety_policy.max_read_lines if self.safety_policy else DEFAULT_READ_LIMIT)
        reserves = [
            280 + 2 * len(label) + sum(len(str(req.get(k, 0))) for k in ("offset", "limit") if isinstance(req.get(k, 0), int))
            for req, label in zip(requests, labels)
        ]
        remaining_chars = budget - sum(reserves) - 120 - 2 * len(requests)
        if remaining_chars < 0:
            return self._truncate(format_error(ErrorType.LIMIT_EXCEEDED, "Batch metadata exceeds MAX_READ_CHARS; use fewer requests or shorter paths."), source="read_file")

        pages = []
        failures = []
        line_counts = {}
        for request in requests:
            item_limit = request.get("limit", DEFAULT_READ_LIMIT)
            if isinstance(item_limit, int) and not isinstance(item_limit, bool) and item_limit > 0:
                item_limit = min(item_limit, line_budget)
            page = self._read_file_page(
                request["path"], request.get("offset", 0), item_limit,
                request.get("show_line_numbers", False), budget,
                skill=request.get("skill"), line_counts=line_counts,
            )
            if "error" in page:
                failures.append(page["error"].split("]: ", 1)[0].removeprefix("ERROR["))
            pages.append(page)

        remaining_lines = line_budget
        parts = []
        for i, page in enumerate(pages):
            pending = len(pages) - i
            share = reserves[i] + remaining_chars // pending
            line_share = (remaining_lines + pending - 1) // pending
            part = self._batch_part(i + 1, requests[i], labels[i], page, share, line_share)
            parts.append(part)
            remaining_chars += reserves[i] - len(part[0])
            remaining_lines -= part[1]

        # Reclaim unused shares in memory. A later item can release space
        # for an earlier one. Repeat only when the set still needing space
        # shrinks, so even the worst case is bounded by the batch size.
        pending = [i for i, (_, _, partial) in enumerate(parts) if partial]
        while pending and (remaining_chars > 0 or remaining_lines > 0):
            for position, i in enumerate(pending):
                body, count, _ = parts[i]
                left = len(pending) - position
                share = len(body) + remaining_chars // left
                lines = count + (remaining_lines + left - 1) // left
                part = self._batch_part(i + 1, requests[i], labels[i], pages[i], share, lines)
                remaining_chars += len(body) - len(part[0])
                remaining_lines += count - part[1]
                parts[i] = part
            still_partial = [i for i in pending if parts[i][2]]
            if len(still_partial) == len(pending):
                break
            pending = still_partial

        if failures:
            error_type = failures[0] if len(set(failures)) == 1 else ErrorType.EXECUTION
            summary = format_error(error_type, f"Batch read: {len(failures)} of {len(requests)} requests failed; successful pages follow.")
        else:
            incomplete = any(partial for _, _, partial in parts)
            summary = f"Batch read: {'TRUNCATED' if incomplete else 'OK'}; {len(requests)} request(s)."
        output = summary + "\n\n" + "\n\n".join(body for body, _, _ in parts)
        if len(output) > budget:
            return self._truncate(format_error(ErrorType.LIMIT_EXCEEDED, "Batch metadata exceeds MAX_READ_CHARS; retry with fewer requests."), source="read_file")
        return output

    @staticmethod
    def _batch_part(index: int, request: dict, label: str, page: dict, chars: int, lines: int) -> tuple[str, int, bool]:
        """Return the rendered item, number of lines consumed and whether it needs more space."""
        header = f"--- Request {index}: path={label} ---\n"
        footer = f"\n--- End request {index} ---"
        if "error" in page:
            prefix = header + "status=ERROR\n"
            error = page["error"]
            available = chars - len(prefix) - len(footer)
            if len(error) > available:
                marker = "... [TRUNCATED ERROR]"
                error = error[:available - len(marker)] + marker
            return prefix + error + footer, 0, False
        directory = page["size"] is None
        if directory and not page["total"]:
            return header + "status=OK; entries=0-0 of 0\nEmpty directory (no visible entries)." + footer, 0, False
        if page["size"] == 0:
            message = "status=OK; lines=0-0 of 0; bytes=0\nSystem reminder: File exists but has empty contents."
            return header + message + footer, 0, False
        offset = page["offset"]
        requested = request.get("limit", DEFAULT_READ_LIMIT)
        numbered = request.get("show_line_numbers", False)
        if lines < 1:
            message = (f"status=SKIPPED; shared budget exhausted. Retry read_file(path={label}, "
                       f"offset={offset}, limit={requested}, show_line_numbers={numbered}).")
            return header + message + footer, 0, True

        content = page["content"]
        count = min(lines, page["lines_read"])
        if count < page["lines_read"]:
            content = "\n".join(content.split("\n", count)[:count])
        clipped = page["truncated_line"]
        while True:
            end = offset + count
            more = end < page["total"]
            partial = clipped or (more and count < requested)
            status = "TRUNCATED" if partial else "OK"
            unit = "entries" if directory else "lines"
            size = "" if directory else f"; bytes={page['size']}"
            prefix = f"{header}status={status}; {unit}={offset + 1}-{end} of {page['total']}{size}\n"
            suffix = ""
            if clipped:
                suffix = f"\n[TRUNCATED LINE] Prefix only ({page['first_line_chars']} chars total)."
            if more and partial:
                next_limit = requested - count if count < requested < DEFAULT_READ_LIMIT else requested
                suffix += (f"\nTo continue: read_file(path={label}, offset={end}, "
                           f"limit={next_limit}, show_line_numbers={numbered})")
            elif more:
                next_range = f"path={label}, offset={end}" if request.get("skill") else f"offset={end}"
                suffix = f"\nRange complete. Next {next_range} if needed."
            available = chars - len(prefix) - len(suffix) - len(footer)
            if len(content) <= available:
                return prefix + content + suffix + footer, count, partial
            # Prefer whole lines. Recompute metadata after shrinking the page.
            boundary = content.rfind("\n", 0, max(0, available + 1))
            if boundary >= 0:
                content = content[:boundary]
                count = content.count("\n") + 1
            elif not clipped:
                content = content.partition("\n")[0]
                count = 1
                clipped = True
            else:
                return prefix + content[:max(0, available)] + suffix + footer, count, True

    def write_file(self, path: str, content: str) -> str:
        try:
            target = self._resolve_path(path)
            if not isinstance(content, str):
                return format_error(ErrorType.VALIDATION, "content must be a string.")
            atomic_write_text(target, content)
            return f"Success: File '{path}' saved ({len(content)} chars)."
        except Exception as exc:
            return format_error(ErrorType.EXECUTION, f"Error writing file: {exc}")

    def edit_file(
        self, path: str, old_string: str | None = None, new_string: str | None = None,
        *, replace_all: bool = False, match_mode: str = "exact", edits: list[dict] | None = None,
        on_mismatch: str = "abort",
    ) -> str:
        try:
            report = edit_text_file(
                self._resolve_path(path), path, old_string, new_string,
                replace_all=replace_all, match_mode=match_mode, edits=edits, on_mismatch=on_mismatch,
            )
            return truncate_edit_result(report, self._tool_limit())
        except ValueError as exc:
            return format_error(ErrorType.VALIDATION, str(exc))
        except Exception as exc:
            return format_error(ErrorType.EXECUTION, f"Error editing file: {exc}")

    def list_files(self, path: str, include_hidden: bool = False) -> str:
        try:
            target = self._resolve_path(path, for_read=True)
            if not target.exists():
                return format_error(ErrorType.NOT_FOUND, f"Path '{path}' not found.")
            if target.is_file():
                return f"[FILE] {target.name} ({target.stat().st_size} bytes)"

            try:
                results = _directory_entries(target, include_hidden)
            except PermissionError:
                return format_error(ErrorType.EXECUTION, "Permission denied while accessing directory.")

            output = f"Directory '{path}':\n" + "\n".join(results) + f"\n\n(Total {len(results)} items)"
            return self._truncate(output)
        except Exception as exc:
            return format_error(ErrorType.EXECUTION, f"Error listing directory: {exc}")
