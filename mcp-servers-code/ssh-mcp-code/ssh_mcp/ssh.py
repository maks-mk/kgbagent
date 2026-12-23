from __future__ import annotations

import codecs
import errno
import functools
import math
import os
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .pty_backend import InteractiveProcess, InteractivePtyError, popen_process_group_kwargs, terminate_process_tree

DEFAULT_MAX_OUTPUT_CHARS = 65_536
# Hard cap on in-memory unread-output buffer per session.  The transcript on
# disk always receives the full stream; only the in-memory ring is bounded.
DEFAULT_UNREAD_BUFFER_CAP = 1_048_576  # 1 MiB
DEFAULT_SESSION_START_WAIT_SECONDS = 1.0
DEFAULT_SESSION_READ_WAIT_SECONDS = 1.0
DEFAULT_SESSION_WRITE_WAIT_SECONDS = 1.0
DEFAULT_SESSION_STOP_WAIT_SECONDS = 2.0
DEFAULT_VIEW_MAX_BYTES = 20_480  # 20 KiB, matches the local file-viewing tool's cutoff.
# Bound remote command execution so a wedged ssh child (slow network, a remote
# command waiting on input, a stuck sudo prompt) cannot block the tool result
# forever. Callers can override per call via the 'timeout' argument.
DEFAULT_EXEC_TIMEOUT_SECONDS = 60.0
DEFAULT_REMOTE_SCRIPT_TIMEOUT_SECONDS = 120.0
DEFAULT_TRANSFER_TIMEOUT_SECONDS = 600.0
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_STRICT_HOST_KEY_CHECKING = {"yes", "ask", "accept-new"}
_ALLOWED_OBSERVER_MODES = {"transcript", "tmux"}
_ALLOWED_GREP_OUTPUT_MODES = {"content", "files_with_matches", "count"}
_EXIT_SIGNAL_NAMES = {9: "killed", 13: "broken-pipe", 15: "terminated"}

# Reserved exit codes used by the small POSIX shell scripts the remote file
# tools (ssh_view/ssh_create/ssh_edit/ssh_grep/ssh_glob) run over SSH.  Chosen
# to avoid colliding with common shell/utility exit statuses (0-2, 126, 127, 130).
_EXIT_NOT_FOUND = 21
_EXIT_NOT_REGULAR_FILE = 22
_EXIT_IS_DIRECTORY = 23
_EXIT_ALREADY_EXISTS = 24
_EXIT_NO_PARENT_DIR = 25
_EXIT_NOT_DIRECTORY = 26
_EXIT_INCOMPLETE_UPLOAD = 27
_EXIT_NOT_OWNER = 28


class SshMcpError(Exception):
    """Base exception for SSH MCP failures."""


class ValidationError(SshMcpError):
    """Raised when tool arguments are invalid."""


class SessionNotFoundError(SshMcpError):
    """Raised when a session id is unknown."""


class ForwardNotFoundError(SshMcpError):
    """Raised when a forward id is unknown."""


class RemoteFileError(SshMcpError):
    """Raised when a remote file/directory operation cannot proceed as requested."""


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def format_timestamp(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_arguments(arguments: Any) -> Mapping[str, Any]:
    if not isinstance(arguments, Mapping):
        raise ValidationError("Tool arguments must be a JSON object.")
    return arguments


def _string_argument(
    arguments: Mapping[str, Any],
    name: str,
    *,
    required: bool = False,
    strip: bool = True,
) -> str | None:
    value = arguments.get(name)
    if value is None:
        if required:
            raise ValidationError(f"'{name}' is required.")
        return None
    if not isinstance(value, str):
        raise ValidationError(f"'{name}' must be a string.")
    if "\x00" in value:
        raise ValidationError(f"'{name}' cannot contain NUL bytes.")
    normalized = value.strip() if strip else value
    if not normalized.strip():
        raise ValidationError(f"'{name}' must be a non-empty string.")
    return normalized


def _bool_argument(arguments: Mapping[str, Any], name: str, *, default: bool = False) -> bool:
    value = arguments.get(name)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        mapping = {
            "true": True,
            "false": False,
            "yes": True,
            "no": False,
            "on": True,
            "off": False,
        }
        if normalized in mapping:
            return mapping[normalized]
    raise ValidationError(f"'{name}' must be a boolean.")


def _float_argument(
    arguments: Mapping[str, Any],
    name: str,
    *,
    default: float | None = None,
    minimum: float = 0.0,
    allow_zero: bool = True,
) -> float | None:
    value = arguments.get(name)
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValidationError(f"'{name}' must be a number.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"'{name}' must be a number.") from exc
    if not math.isfinite(number):
        raise ValidationError(f"'{name}' must be a finite number.")
    if number < minimum or (not allow_zero and number == 0):
        comparator = ">=" if allow_zero else ">"
        raise ValidationError(f"'{name}' must be {comparator} {minimum}.")
    return number


def _int_argument(
    arguments: Mapping[str, Any],
    name: str,
    *,
    default: int | None = None,
    minimum: int = 0,
    allow_zero: bool = True,
) -> int | None:
    value = arguments.get(name)
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValidationError(f"'{name}' must be an integer.")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"'{name}' must be an integer.") from exc
    if number < minimum or (not allow_zero and number == 0):
        comparator = ">=" if allow_zero else ">"
        raise ValidationError(f"'{name}' must be {comparator} {minimum}.")
    return number


def _path_argument(
    arguments: Mapping[str, Any],
    name: str,
    *,
    must_exist: bool = False,
) -> str | None:
    value = _string_argument(arguments, name)
    if value is None:
        return None
    path = Path(_anchor_local_path(value, label=f"'{name}'", reject_root=False))
    if must_exist and not path.exists():
        raise ValidationError(f"'{name}' does not exist: {path}")
    if not must_exist and not path.parent.exists():
        raise ValidationError(f"Parent directory for '{name}' does not exist: {path.parent}")
    return str(path)


def _string_list_argument(
    arguments: Mapping[str, Any],
    name: str,
    *,
    required: bool = False,
    strip: bool = False,
    minimum_length: int = 0,
) -> list[str]:
    value = arguments.get(name)
    if value is None:
        if required:
            raise ValidationError(f"'{name}' is required.")
        return []
    if not isinstance(value, list):
        raise ValidationError(f"'{name}' must be an array of strings.")
    if len(value) < minimum_length:
        comparator = "at least" if minimum_length > 0 else "exactly"
        raise ValidationError(f"'{name}' must contain {comparator} {minimum_length} item(s).")
    normalized: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str):
            raise ValidationError(f"'{name}[{index}]' must be a string.")
        if "\x00" in item:
            raise ValidationError(f"'{name}[{index}]' cannot contain NUL bytes.")
        candidate = item.strip() if strip else item
        if not candidate.strip():
            raise ValidationError(f"'{name}[{index}]' must be a non-empty string.")
        normalized.append(candidate)
    return normalized


def _env_argument(arguments: Mapping[str, Any], name: str = "env") -> dict[str, str]:
    value = arguments.get(name)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValidationError(f"'{name}' must be an object mapping strings to strings.")
    normalized: dict[str, str] = {}
    for raw_key, raw_value in value.items():
        if not isinstance(raw_key, str) or not _ENV_NAME_RE.fullmatch(raw_key):
            raise ValidationError(
                f"Environment variable names in '{name}' must match {_ENV_NAME_RE.pattern}."
            )
        if not isinstance(raw_value, str):
            raise ValidationError(f"Environment variable '{raw_key}' must have a string value.")
        if "\x00" in raw_value:
            raise ValidationError(f"Environment variable '{raw_key}' cannot contain NUL bytes.")
        normalized[raw_key] = raw_value
    return normalized


# Allowlists: anything not listed here is rejected.  A blocklist cannot keep up
# with OpenSSH/scp/rsync syntax (attached and clustered flags, "-o Key value").
_ALLOWED_SSH_OPTIONS = {
    "addressfamily", "compression", "connectionattempts", "connecttimeout",
    "identitiesonly", "loglevel", "preferredauthentications",
    "serveralivecountmax", "serveraliveinterval", "tcpkeepalive",
}
# -O makes modern scp use the legacy protocol.
_ALLOWED_SSH_FLAGS = {"-4", "-6", "-C", "-q", "-v", "-vv", "-vvv", "-O"}
_SSH_OPTION_RE = re.compile(r"([A-Za-z]+)=[A-Za-z0-9._,@:+-]+")
_JUMP_HOST_RE = re.compile(r"[A-Za-z0-9_\[][A-Za-z0-9._@:,\[\]-]*")

_ALLOWED_RSYNC_FLAGS = {
    "-c", "-u", "-v", "--checksum", "--update", "--verbose", "--partial",
    "--itemize-changes", "--stats", "--progress", "--human-readable",
    "--no-perms", "--ignore-existing", "--size-only",
}
_RSYNC_VALUE_RE = re.compile(r"--(bwlimit|max-size|min-size|chmod)=[A-Za-z0-9,=+.-]+")


def _check_ssh_args(args: list[str], name: str) -> None:
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if arg in _ALLOWED_SSH_FLAGS:
            continue
        flag, value = arg[:2], arg[2:]
        if flag in {"-o", "-J", "-i"}:
            if not value and index < len(args):
                value = args[index]
                index += 1
            if flag == "-o":
                match = _SSH_OPTION_RE.fullmatch(value)
                if match and match.group(1).lower() in _ALLOWED_SSH_OPTIONS:
                    continue
            elif flag == "-J" and _JUMP_HOST_RE.fullmatch(value):
                continue
            elif flag == "-i" and value and not value.startswith("-"):
                continue
        raise ValidationError(
            f"'{name}' contains a disallowed SSH argument '{arg}'. Allowed: "
            f"{', '.join(sorted(_ALLOWED_SSH_FLAGS))}, -J host, -i file, and -o Key=value "
            f"for: {', '.join(sorted(_ALLOWED_SSH_OPTIONS))}. Put anything else in ~/.ssh/config."
        )


def _extra_ssh_args_argument(arguments: Mapping[str, Any], name: str = "extra_ssh_args") -> list[str]:
    args = _string_list_argument(arguments, name, strip=False)
    _check_ssh_args(args, name)
    return args


def _exclude_argument(arguments: Mapping[str, Any], name: str = "exclude") -> list[str]:
    return _string_list_argument(arguments, name, strip=False)


def _extra_rsync_args_argument(arguments: Mapping[str, Any], name: str = "extra_rsync_args") -> list[str]:
    args = _string_list_argument(arguments, name, strip=False)
    for arg in args:
        if arg not in _ALLOWED_RSYNC_FLAGS and not _RSYNC_VALUE_RE.fullmatch(arg):
            raise ValidationError(f"'{name}' contains a disallowed rsync argument '{arg}'.")
    return args


def _strict_host_key_checking_argument(
    arguments: Mapping[str, Any],
    name: str = "strict_host_key_checking",
) -> str | None:
    value = arguments.get(name)
    if value is None:
        return None
    if isinstance(value, bool):
        if value:
                return "yes"
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _ALLOWED_STRICT_HOST_KEY_CHECKING:
            return normalized
    allowed = ", ".join(sorted(_ALLOWED_STRICT_HOST_KEY_CHECKING))
    raise ValidationError(
        f"'{name}' must be a boolean or one of: {allowed}."
    )


def _observer_mode_argument(
    arguments: Mapping[str, Any],
    name: str = "observer_mode",
    *,
    default: str | None = None,
) -> str:
    value = arguments.get(name)
    if value is None:
        return default or ("transcript" if os.name == "nt" else "tmux")
    if not isinstance(value, str):
        allowed = ", ".join(sorted(_ALLOWED_OBSERVER_MODES))
        raise ValidationError(f"'{name}' must be a string and one of: {allowed}.")
    normalized = value.strip().lower()
    if normalized not in _ALLOWED_OBSERVER_MODES:
        allowed = ", ".join(sorted(_ALLOWED_OBSERVER_MODES))
        raise ValidationError(f"'{name}' must be one of: {allowed}.")
    return normalized


def _build_export_commands(environment: Mapping[str, str]) -> list[str]:
    return [f"export {name}={shlex.quote(value)}" for name, value in environment.items()]


def build_exec_remote_command(
    command: str,
    *,
    cwd: str | None,
    environment: Mapping[str, str],
    shell: str | None,
) -> str:
    if shell is None and cwd is None and not environment:
        return command
    script_parts = _build_export_commands(environment)
    body = command
    if cwd is not None:
        body = f"cd {shlex.quote(cwd)} && {body}"
    script_parts.append(body)
    script = "; ".join(script_parts)
    wrapper_shell = shell or "sh"
    return f"exec {shlex.quote(wrapper_shell)} -c {shlex.quote(script)}"


def build_session_remote_command(
    *,
    cwd: str | None,
    environment: Mapping[str, str],
    shell: str | None,
) -> str | None:
    if shell is None and cwd is None and not environment:
        return None
    script_parts = _build_export_commands(environment)
    shell_exec = (
        f"exec {shlex.quote(shell)} -i"
        if shell is not None
        else 'exec "${SHELL:-/bin/sh}" -i'
    )
    if cwd is not None:
        shell_exec = f"cd {shlex.quote(cwd)} && {shell_exec}"
    script_parts.append(shell_exec)
    script = "; ".join(script_parts)
    return f"exec sh -c {shlex.quote(script)}"


def _split_return_code(return_code: int | None) -> tuple[int | None, int | None]:
    if return_code is None:
        return None, None
    if return_code >= 0:
        return return_code, None
    return None, -return_code


def _wait_for_exit(process: subprocess.Popen[Any], timeout_seconds: float) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return True
        time.sleep(0.05)
    return process.poll() is not None


def _signal_process_group(process: subprocess.Popen[Any], sig: signal.Signals) -> None:
    if os.name == "nt":
        # Windows has no POSIX process groups. Popen is created with
        # CREATE_NEW_PROCESS_GROUP, but TerminateProcess is the reliable
        # mechanism for an SSH child and its helper processes.
        try:
            process.terminate() if sig == signal.SIGTERM else process.kill()
        except ProcessLookupError:
            return
        return
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return


def _terminate_process_group(
    process: subprocess.Popen[Any],
    *,
    first_signal: signal.Signals = signal.SIGTERM,
    grace_period: float = 0.5,
) -> bool:
    if process.poll() is not None:
        return False
    if os.name == "nt":
        return terminate_process_tree(process, grace_period=grace_period)
    _signal_process_group(process, first_signal)
    if _wait_for_exit(process, grace_period):
        return False
    _signal_process_group(process, signal.SIGKILL)
    _wait_for_exit(process, 1.0)
    return True


def _resolve_binary(configured_binary: str, *, label: str) -> str:
    candidate = configured_binary.strip()
    if not candidate:
        raise ValidationError(f"{label} name must be a non-empty string.")
    has_path_separator = os.sep in candidate or (os.altsep is not None and os.altsep in candidate)
    if has_path_separator or candidate.startswith("."):
        expanded = str(Path(candidate).expanduser())
        if not Path(expanded).exists():
            raise ValidationError(f"{label} not found: {expanded}")
        return expanded
    resolved = shutil.which(candidate)
    if resolved is None:
        raise ValidationError(f"{label} '{candidate}' was not found on PATH.")
    return resolved


def _resolve_ssh_binary(configured_binary: str) -> str:
    return _resolve_binary(configured_binary, label="SSH client")


def _resolve_scp_binary(configured_binary: str) -> str:
    return _resolve_binary(configured_binary, label="SCP client")


def _resolve_rsync_binary(configured_binary: str) -> str:
    try:
        return _resolve_binary(configured_binary, label="rsync client")
    except ValidationError as exc:
        raise ValidationError(
            f"{exc} ssh_sync needs a local rsync client; install one (MSYS2, Git for Windows, "
            "WSL) and put it on PATH, or use ssh_scp for one-off transfers."
        ) from exc


def _default_state_dir() -> Path:
    configured = os.environ.get("SSH_MCP_STATE_DIR")
    if configured:
        return Path(configured).expanduser()
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data) / "ssh-mcp"
        return Path.home() / "AppData" / "Local" / "ssh-mcp"
    xdg_state_home = os.environ.get("XDG_STATE_HOME")
    if xdg_state_home:
        return Path(xdg_state_home).expanduser() / "ssh-mcp"
    return Path.home() / ".local" / "state" / "ssh-mcp"


def _slug(value: str, *, max_len: int = 30) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")[:max_len]


def _sanitize_tmux_session_name(
    session_id: str,
    *,
    target: str | None = None,
    session_name: str | None = None,
) -> str:
    if session_name:
        label = _slug(session_name)
        if target:
            return f"ssh-mcp-{_slug(target)}-{label}"
        return f"ssh-mcp-{label}"
    if target:
        return f"ssh-mcp-{_slug(target)}-{session_id[:8]}"
    return f"ssh-mcp-{session_id[:8]}"


def _run_without_pty(argv: list[str], *, timeout: float | None) -> dict[str, Any]:
    start = time.monotonic()
    process = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    timed_out = False
    forced_kill = False
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        forced_kill = _terminate_process_group(process)
        stdout, stderr = process.communicate()
    duration_ms = int((time.monotonic() - start) * 1000)
    exit_code, term_signal = _split_return_code(process.returncode)
    return {
        "exit_code": exit_code,
        "signal": term_signal,
        "stdout": stdout or "",
        "stderr": stderr or "",
        "timed_out": timed_out,
        "duration_ms": duration_ms,
    }


def _is_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _clip_output(text: str, limit: int) -> tuple[str, bool]:
    """Keep the head and tail of long output; errors are usually at the end."""
    if len(text) <= limit:
        return text, False
    head = limit // 3
    tail = limit - head
    omitted = len(text) - limit
    return f"{text[:head]}\n[... {omitted} characters omitted ...]\n{text[-tail:]}", True


def _run_without_pty_binary_safe(
    argv: list[str], *, timeout: float | None, input_text: str | None = None
) -> dict[str, Any]:
    """Like ``_run_without_pty``, but preserves file content byte-for-byte.

    ``subprocess.Popen(..., text=True)`` enables Python's universal-newlines
    translation, which silently rewrites ``\\r\\n`` and lone ``\\r`` to
    ``\\n`` while reading -- harmless for displaying command output, but
    silently corrupts CRLF line endings when the remote file tools read a
    file's exact content and (for ssh_edit) write it straight back. This
    variant communicates in raw bytes and decodes manually, which performs no
    newline translation, so it's used for all ssh_view/ssh_create/ssh_edit/
    ssh_grep/ssh_glob remote script execution.
    """
    start = time.monotonic()
    input_bytes = input_text.encode("utf-8") if input_text is not None else None
    process = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE if input_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    timed_out = False
    forced_kill = False
    try:
        stdout_bytes, stderr_bytes = process.communicate(input=input_bytes, timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        forced_kill = _terminate_process_group(process)
        stdout_bytes, stderr_bytes = process.communicate()
    duration_ms = int((time.monotonic() - start) * 1000)
    exit_code, term_signal = _split_return_code(process.returncode)
    return {
        "exit_code": exit_code,
        "signal": term_signal,
        "valid_utf8": _is_utf8(stdout_bytes or b""),
        "stdout": (stdout_bytes or b"").decode("utf-8", errors="replace"),
        "stderr": (stderr_bytes or b"").decode("utf-8", errors="replace"),
        "timed_out": timed_out,
        "duration_ms": duration_ms,
    }


def _run_with_pty(argv: list[str], *, timeout: float | None) -> dict[str, Any]:
    start = time.monotonic()
    pty: InteractiveProcess | None = None
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    output_chunks: list[str] = []
    timed_out = False
    forced_kill = False
    try:
        pty = InteractiveProcess.spawn(argv)
        deadline = time.monotonic() + timeout if timeout is not None else None
        while True:
            if deadline is not None and pty.poll() is None and time.monotonic() >= deadline:
                timed_out = True
                if pty.windows_pty:
                    try:
                        pty.terminate(force=True)
                    except Exception:
                        pass
                    forced_kill = True
                else:
                    process = pty.process
                    forced_kill = _terminate_process_group(process)
            wait_timeout = 0.1
            if deadline is not None and pty.poll() is None:
                wait_timeout = max(0.0, min(0.1, deadline - time.monotonic()))
            data = pty.read_available(wait_timeout, 4096)
            if data:
                output_chunks.append(decoder.decode(data))
            if pty.poll() is not None:
                # Windows ConPTY can expose EOF slightly after exit status is
                # available. Give the pipe a short drain window instead of
                # dropping trailing shell output.
                drain_deadline = time.monotonic() + (1.0 if pty.windows_pty else 0.25)
                while time.monotonic() < drain_deadline:
                    drained = pty.read_available(0.05, 4096)
                    if drained:
                        output_chunks.append(decoder.decode(drained))
                        drain_deadline = time.monotonic() + (0.15 if pty.windows_pty else 0.05)
                        continue
                    if not pty.windows_pty:
                        break
                break
        output_chunks.append(decoder.decode(b"", final=True))
        return_code = pty.poll()
    except InteractivePtyError:
        raise
    finally:
        if pty is not None:
            pty.close_io()
    duration_ms = int((time.monotonic() - start) * 1000)
    exit_code, term_signal = _split_return_code(return_code if pty is not None else None)
    return {
        "exit_code": exit_code,
        "signal": term_signal,
        "stdout": "".join(part for part in output_chunks if part),
        "stderr": "",
        "timed_out": timed_out,
        "forced_kill": forced_kill,
        "duration_ms": duration_ms,
    }


@dataclass(slots=True)
class ObserverInfo:
    transcript_path: str
    command: str
    requested_mode: str = "transcript"
    mode: str = "transcript"
    tmux_binary: str | None = None
    tmux_session_name: str | None = None
    tmux_started: bool = False
    warning: str | None = None

    def tmux_launch_command(self) -> str | None:
        if self.tmux_binary is None or self.tmux_session_name is None:
            return None
        return shlex.join(
            [self.tmux_binary, "new-session", "-d", "-s", self.tmux_session_name, self.command]
        )

    def tmux_attach_command(self) -> str | None:
        if not self.tmux_started or self.tmux_binary is None or self.tmux_session_name is None:
            return None
        return shlex.join([self.tmux_binary, "attach", "-t", self.tmux_session_name])

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "requested_mode": self.requested_mode,
            "mode": self.mode,
            "command": self.command,
            "transcript_path": self.transcript_path,
            "tmux_started": self.tmux_started,
        }
        if self.tmux_session_name is not None:
            payload["tmux_session_name"] = self.tmux_session_name
        tmux_launch_command = self.tmux_launch_command()
        if tmux_launch_command is not None:
            payload["tmux_launch_command"] = tmux_launch_command
        tmux_attach_command = self.tmux_attach_command()
        if tmux_attach_command is not None:
            payload["tmux_attach_command"] = tmux_attach_command
        if self.warning is not None:
            payload["warning"] = self.warning
        return payload


@dataclass(slots=True)
class ConnectionSettings:
    target: str
    port: int | None = None
    identity_file: str | None = None
    known_hosts_file: str | None = None
    strict_host_key_checking: str | None = None
    extra_ssh_args: list[str] = field(default_factory=list)

    @classmethod
    def from_arguments(cls, arguments: Mapping[str, Any]) -> "ConnectionSettings":
        target = _string_argument(arguments, "target", required=True)
        if target.startswith("-"):
            raise ValidationError("'target' must not start with '-'.")
        if re.search(r"""[\s'"`$;&|<>(){}]""", target):
            raise ValidationError("'target' contains whitespace or shell metacharacters.")
        port = _int_argument(arguments, "port", minimum=1, allow_zero=False)
        if port is not None and port > 65535:
            raise ValidationError("'port' must be <= 65535.")
        return cls(
            target=target,
            port=port,
            identity_file=_path_argument(arguments, "identity_file", must_exist=True),
            known_hosts_file=_path_argument(arguments, "known_hosts_file", must_exist=False),
            strict_host_key_checking=_strict_host_key_checking_argument(arguments),
            extra_ssh_args=_extra_ssh_args_argument(arguments),
        )

    def build_transport_argv(
        self,
        program: str,
        *,
        port_flag: str,
        tty: bool | None = None,
    ) -> list[str]:
        argv = [program]
        if tty is not None:
            argv.append("-tt" if tty else "-T")
        if self.port is not None:
            argv.extend([port_flag, str(self.port)])
        if self.identity_file is not None:
            argv.extend(["-i", self.identity_file])
        if self.known_hosts_file is not None:
            argv.extend(["-o", f"UserKnownHostsFile={self.known_hosts_file}"])
        if self.strict_host_key_checking is not None:
            argv.extend(["-o", f"StrictHostKeyChecking={self.strict_host_key_checking}"])
        argv.extend(self.extra_ssh_args)
        return argv

    def build_argv(
        self,
        ssh_binary: str,
        remote_command: str | None,
        *,
        tty: bool,
        keepalive: bool = False,
        stdin_payload: bool = False,
    ) -> list[str]:
        argv = self.build_transport_argv(ssh_binary, port_flag="-p", tty=tty)
        if not tty:
            # Fail fast instead of waiting for a password/passphrase prompt.
            argv.extend(["-o", "BatchMode=yes"])
        if not tty and not stdin_payload:
            # '-n' redirects the local stdin from /dev/null and closes the
            # remote stdin channel up front. Without it the Windows OpenSSH
            # client never reports its DEVNULL stdin as EOF on the remote
            # channel, so any remote command that reads stdin -- a sudo
            # password prompt being the classic case -- blocks forever and
            # wedges the single-threaded MCP server behind it.
            argv.append("-n")
        if keepalive:
            # Inject keepalive unless the caller already set them via
            # extra_ssh_args — respect explicit user overrides.
            has_interval = any("ServerAliveInterval" in a for a in self.extra_ssh_args)
            has_count = any("ServerAliveCountMax" in a for a in self.extra_ssh_args)
            if not has_interval:
                argv.extend(["-o", "ServerAliveInterval=30"])
            if not has_count:
                argv.extend(["-o", "ServerAliveCountMax=3"])
        argv.append(self.target)
        if remote_command is not None:
            argv.append(remote_command)
        return argv


def _build_remote_path(target: str, path: str) -> str:
    # rsync always runs a remote shell, so its remote paths must be quoted.
    # scp does not -- see _build_scp_remote_path.
    return f"{target}:{shlex.quote(path)}"


# scp(1) speaks the SFTP protocol by default from OpenSSH 9.0 on, and the SFTP
# protocol bypasses the remote shell entirely: the path must be passed through
# verbatim. Older clients use the legacy protocol, where the remote shell
# parses (and therefore needs quoted) paths.
_SCP_SFTP_DEFAULT_MAJOR = 9

LOCAL_ROOT_ENV = "SSH_MCP_LOCAL_ROOT"


@functools.lru_cache(maxsize=None)
def _openssh_major_version(ssh_binary: str) -> int | None:
    """Major version of the OpenSSH client at ``ssh_binary``, or None if unknown.

    The binary is resolved lazily and any failure degrades to "unknown" so that
    scp keeps working even when `ssh` itself is not on PATH.
    """
    try:
        resolved = _resolve_ssh_binary(ssh_binary)
    except ValidationError:
        return None
    try:
        completed = subprocess.run(
            [resolved, "-V"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=5,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"OpenSSH[^,\s]*?(\d+)\.", completed.stdout or "")
    if match is None:
        return None
    return int(match.group(1))


def _scp_uses_legacy_protocol(connection: "ConnectionSettings", ssh_binary: str) -> bool:
    if any(arg == "-O" for arg in connection.extra_ssh_args):
        # '-O' forces the legacy SCP protocol, which is shell-parsed remotely.
        return True
    major = _openssh_major_version(ssh_binary)
    return major is not None and major < _SCP_SFTP_DEFAULT_MAJOR


def _build_scp_remote_path(connection: "ConnectionSettings", path: str, *, ssh_binary: str) -> str:
    if _scp_uses_legacy_protocol(connection, ssh_binary):
        return f"{connection.target}:{shlex.quote(path)}"
    return f"{connection.target}:{path}"


def _local_root() -> Path:
    """Directory that relative local paths are resolved against.

    MCP clients launch the server with a working directory taken from the
    server config (typically the directory holding ``mcp.json``), which is not
    necessarily the project the user is working in, so it can be pinned
    explicitly with ``SSH_MCP_LOCAL_ROOT``.
    """
    configured = os.environ.get(LOCAL_ROOT_ENV)
    if configured is not None and configured.strip():
        root = Path(configured.strip()).expanduser()
        if not root.is_dir():
            raise ValidationError(
                f"{LOCAL_ROOT_ENV} must point to an existing directory: {root}"
            )
        return root.resolve()
    return Path.cwd().resolve()


def _reported_local_root() -> str:
    """Local root as reported in tool results -- never fails the tool call.

    Absolute local paths do not need the local root at all, so a bad
    ``SSH_MCP_LOCAL_ROOT`` must not turn an already-completed transfer into an
    error; the problem is surfaced in the field value instead.
    """
    try:
        return str(_local_root())
    except ValidationError as exc:
        return f"<invalid {LOCAL_ROOT_ENV}: {exc}>"


def _has_trailing_separator(path: str) -> bool:
    separators = [os.sep]
    if os.altsep is not None:
        separators.append(os.altsep)
    return path.endswith(tuple(separators))


def _expand_local_path(path: str) -> str:
    expanded = str(Path(path).expanduser())
    if _has_trailing_separator(path) and not expanded.endswith(os.sep):
        expanded += os.sep
    return expanded


def _anchor_local_path(value: str, *, label: str, reject_root: bool) -> str:
    """Return ``value`` as an absolute local path, anchored at the local root.

    Absolute paths are returned unchanged -- the caller was explicit. A
    relative path that resolves to the local root itself (or one of its
    parents) is rejected when ``reject_root`` is set: callers cannot see the
    server's working directory, so such a path is far more likely to be a
    mistake (e.g. ``'.'`` silently copying the directory the agent was launched
    from) than an intentional choice.
    """
    expanded = _expand_local_path(value)
    candidate = Path(expanded)
    if candidate.is_absolute():
        return expanded
    root = _local_root()
    resolved = Path(os.path.normpath(str(root / candidate)))
    if reject_root and (resolved == root or root.is_relative_to(resolved)):
        raise ValidationError(
            f"{label} '{value}' resolves to the local root '{root}' (or a parent of it). "
            f"Relative paths are resolved against the local root ({LOCAL_ROOT_ENV}, by default "
            "the server's working directory); pass a path inside it, or an explicit absolute "
            "path if you really mean that directory."
        )
    resolved_text = str(resolved)
    if _has_trailing_separator(expanded) and not resolved_text.endswith(os.sep):
        resolved_text += os.sep
    return resolved_text


def _require_inside_local_root(path: Path, label: str) -> None:
    """Confine transfers to SSH_MCP_LOCAL_ROOT when it is configured."""
    if not os.environ.get(LOCAL_ROOT_ENV, "").strip():
        return
    root = _local_root()
    if not path.resolve().is_relative_to(root):
        raise ValidationError(f"{label} is outside {LOCAL_ROOT_ENV} ({root}): {path}")


def _normalize_local_sources(paths: list[str], *, recursive: bool) -> list[str]:
    normalized: list[str] = []
    root = _local_root()
    for raw_path in paths:
        anchored = _anchor_local_path(raw_path, label="Local source path", reject_root=True)
        path = Path(anchored)
        if not path.exists():
            raise ValidationError(
                f"Local source path does not exist: {path} (relative paths are resolved against "
                f"the local root '{root}'; set {LOCAL_ROOT_ENV} or pass an absolute path)"
            )
        if path.is_dir() and not recursive:
            raise ValidationError(
                f"Local source path is a directory and requires 'recursive=true': {path}"
            )
        _require_inside_local_root(path, "Local source path")
        if path.is_dir():
            # scp -r follows symlinks, which could lead outside the root.
            for folder, dirs, files in os.walk(path):
                for entry in (Path(folder) / item for item in dirs + files):
                    if entry.is_symlink():
                        _require_inside_local_root(entry, "Symlink target")
        normalized.append(anchored)
    return normalized


def _normalize_local_destination(path: str, *, require_directory: bool = False) -> str:
    anchored = _anchor_local_path(path, label="Local destination", reject_root=False)
    destination = Path(anchored)
    _require_inside_local_root(destination, "Local destination")
    if require_directory:
        if not destination.exists() or not destination.is_dir():
            raise ValidationError(
                "Local destination must be an existing directory when copying multiple sources: "
                f"{destination}"
            )
        return anchored
    parent = destination if destination.exists() and destination.is_dir() else destination.parent
    if not parent.exists():
        raise ValidationError(f"Parent directory for local destination does not exist: {parent}")
    return anchored


# ---------------------------------------------------------------------------
# Remote file tools (ssh_view / ssh_create / ssh_edit / ssh_grep / ssh_glob).
#
# These mirror the read/edit/search tools agents already use locally (view,
# create, edit, grep, glob) but operate on files reached over SSH, so remote
# editing feels the same as local editing.
#
# All *data* (paths, patterns, file content) is passed to the remote shell as
# positional parameters ($1, $2, ...) or over stdin -- never interpolated
# into script text -- so script text is fixed and there is no remote-side
# quoting/injection risk.  The scripts use a private range of exit codes
# (_EXIT_*, see top of file) to report semantic outcomes (not found, already
# exists, is a directory, ...) distinctly from a wrapped command's own exit
# status.
# ---------------------------------------------------------------------------


def _shield_leading_dash(path: str) -> str:
    """Rewrite a relative path starting with '-' as './-...'.

    BSD tools (e.g. macOS's sed) don't reliably support '--' as an
    end-of-options marker -- it can be misparsed as a literal filename
    argument, corrupting exit codes -- so a leading '-' in a relative path is
    neutralized this way instead of relying on '--'.
    """
    if path.startswith("-") and not path.startswith("/"):
        return f"./{path}"
    return path


def _build_script_command(script: str, args: Sequence[str]) -> str:
    """Build a remote command string that runs ``script`` under ``sh -c``,
    passing ``args`` as positional parameters ($1, $2, ...) rather than
    interpolating them into the script text.
    """
    words = [shlex.quote(script), "sh", *(shlex.quote(arg) for arg in args)]
    return "exec sh -c " + " ".join(words)


def _remote_file_error_for_exit(
    exit_code: int | None, path: str, *, timed_out: bool, stderr: str
) -> RemoteFileError | None:
    """Translate a remote file-tool script's outcome into a RemoteFileError, if any."""
    if timed_out:
        return RemoteFileError(f"Remote operation on '{path}' timed out.")
    if exit_code == 0:
        return None
    if exit_code == _EXIT_NOT_FOUND:
        return RemoteFileError(f"Remote path does not exist: {path}")
    if exit_code == _EXIT_NOT_REGULAR_FILE:
        return RemoteFileError(f"Remote path exists but is not a regular file: {path}")
    if exit_code == _EXIT_IS_DIRECTORY:
        return RemoteFileError(f"Remote path is a directory, not a file: {path}")
    if exit_code == _EXIT_ALREADY_EXISTS:
        return RemoteFileError(f"Remote path already exists: {path}")
    if exit_code == _EXIT_NO_PARENT_DIR:
        return RemoteFileError(f"Parent directory does not exist remotely for: {path}")
    if exit_code == _EXIT_NOT_DIRECTORY:
        return RemoteFileError(f"Remote path exists but is not a directory: {path}")
    if exit_code == _EXIT_INCOMPLETE_UPLOAD:
        return RemoteFileError(f"Upload was incomplete; the file was left unchanged: {path}")
    if exit_code == _EXIT_NOT_OWNER:
        return RemoteFileError(
            f"Refusing to replace a file owned by another user (ownership would change): {path}"
        )
    message = stderr.strip() or f"remote command exited with code {exit_code}."
    return RemoteFileError(f"Remote operation on '{path}' failed: {message}")


def _parse_view_range(value: Any) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValidationError("'view_range' must be a two-element array, e.g. [start, end].")
    start_raw, end_raw = value
    if isinstance(start_raw, bool) or isinstance(end_raw, bool):
        raise ValidationError("'view_range' elements must be integers.")
    try:
        start = int(start_raw)
        end = int(end_raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError("'view_range' elements must be integers.") from exc
    if start < 1:
        raise ValidationError("'view_range[0]' (start line) must be >= 1.")
    if end != -1 and end < start:
        raise ValidationError("'view_range[1]' (end line) must be -1 (end of file) or >= start line.")
    return start, end


def _edits_argument(arguments: Mapping[str, Any]) -> list[tuple[str, str]]:
    value = arguments.get("edits")
    if not isinstance(value, list) or not value:
        raise ValidationError(
            "'edits' is required and must be a non-empty array of {old_str, new_str} objects."
        )
    parsed: list[tuple[str, str]] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ValidationError(f"'edits[{index}]' must be an object with 'old_str' and 'new_str'.")
        old_str = item.get("old_str")
        new_str = item.get("new_str")
        if not isinstance(old_str, str) or not old_str:
            raise ValidationError(f"'edits[{index}].old_str' is required and must be a non-empty string.")
        if "\x00" in old_str:
            raise ValidationError(f"'edits[{index}].old_str' cannot contain NUL bytes.")
        if not isinstance(new_str, str):
            raise ValidationError(f"'edits[{index}].new_str' is required and must be a string.")
        if "\x00" in new_str:
            raise ValidationError(f"'edits[{index}].new_str' cannot contain NUL bytes.")
        parsed.append((old_str, new_str))
    return parsed


def _apply_edits(content: str, edits: list[tuple[str, str]]) -> str:
    """Apply ``edits`` in order, mirroring the local edit tool's semantics:
    each ``old_str`` must match exactly one location in the content *as it
    stands after prior edits in this call have been applied*.
    """
    updated = content
    for index, (old_str, new_str) in enumerate(edits):
        count = updated.count(old_str)
        if count == 0:
            raise RemoteFileError(
                f"'edits[{index}].old_str' was not found in the file "
                "(checked after applying any earlier edits in this call)."
            )
        if count > 1:
            raise RemoteFileError(
                f"'edits[{index}].old_str' matches {count} locations in the file; "
                "it must match exactly one. Include more surrounding context to make it unique."
            )
        updated = updated.replace(old_str, new_str, 1)
    return updated


_BRACE_GROUP_RE = re.compile(r"\{([^{}]*)\}")


def _expand_braces(pattern: str) -> list[str]:
    """Expand one level of ``{a,b,c}`` alternation (non-nested) into concrete patterns."""
    match = _BRACE_GROUP_RE.search(pattern)
    if match is None:
        return [pattern]
    prefix, suffix = pattern[: match.start()], pattern[match.end() :]
    expanded: list[str] = []
    for option in match.group(1).split(","):
        expanded.extend(_expand_braces(prefix + option + suffix))
    return expanded


def _translate_glob_segment(segment: str) -> str:
    """Translate one path segment (no ``/``) of a glob pattern into a regex fragment.

    Supports ``*`` (any run of characters), ``?`` (single character), and
    ``[seq]``/``[!seq]``/``[^seq]`` character classes.
    """
    chars: list[str] = []
    i, n = 0, len(segment)
    while i < n:
        c = segment[i]
        if c == "*":
            chars.append("[^/]*")
            i += 1
        elif c == "?":
            chars.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and segment[j] in "!^":
                j += 1
            if j < n and segment[j] == "]":
                j += 1
            while j < n and segment[j] != "]":
                j += 1
            if j >= n:
                # Unterminated '[' -- treat as a literal character.
                chars.append(re.escape("["))
                i += 1
            else:
                inner = segment[i + 1 : j]
                if inner.startswith("!") or inner.startswith("^"):
                    inner = "^" + inner[1:]
                inner = inner.replace("\\", "\\\\")
                chars.append(f"[{inner}]")
                i = j + 1
        else:
            chars.append(re.escape(c))
            i += 1
    return "".join(chars)


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a shell-style glob pattern to a regex, for use with ``.fullmatch()``.

    Supports the primitives agents expect from the native glob tool: ``*``
    and ``?`` match within a single path segment, ``[seq]``/``[!seq]`` are
    character classes, ``{a,b,c}`` is (single-level) alternation, and ``**``
    matches zero or more whole path segments. A candidate path segment that
    starts with ``.`` is only matched by a pattern segment that is itself
    literally dot-prefixed (classic Unix "hidden file" glob behavior).
    """
    non_hidden_segment = "[^/.][^/]*"
    alternatives: list[str] = []
    for variant in _expand_braces(pattern):
        segments = variant.split("/")
        fragments: list[str | None] = []
        for segment in segments:
            if segment == "**":
                fragments.append(None)
            else:
                fragment = _translate_glob_segment(segment)
                if not segment.startswith("."):
                    fragment = r"(?!\.)" + fragment
                fragments.append(fragment)
        pieces: list[str] = []
        last_index = len(fragments) - 1
        for index, fragment in enumerate(fragments):
            previous_is_double_star = index > 0 and fragments[index - 1] is None
            needs_slash_join = index > 0 and not previous_is_double_star
            if fragment is None:
                if needs_slash_join:
                    pieces.append("/")
                if index == last_index:
                    pieces.append(f"(?:{non_hidden_segment}(?:/{non_hidden_segment})*)?")
                else:
                    pieces.append(f"(?:{non_hidden_segment}/)*")
            else:
                if needs_slash_join:
                    pieces.append("/")
                pieces.append(fragment)
        alternatives.append("".join(pieces))
    combined = "|".join(f"(?:{alt})" for alt in alternatives)
    return re.compile(f"(?:{combined})", re.DOTALL)


# Matches both grep match lines ("path:line:text") and context lines
# ("path-line-text"); the backreference requires the same separator on
# both sides, since a path may itself legitimately contain '-' or ':'.
_GREP_MATCH_LINE_RE = re.compile(r"\A(?P<path>.*?)(?P<sep>[:-])(?P<line>\d+)(?P=sep)(?P<text>.*)\Z", re.DOTALL)

# $1=path $2=mode('range'|'full'|<auto>) $3=start $4=end(or -1) $5=max_bytes(auto mode)
_VIEW_SCRIPT = r"""
P=$1
MODE=$2
if [ ! -e "$P" ]; then exit 21; fi
if [ -d "$P" ]; then
  printf 'DIR\0'
  find "$P" -mindepth 1 -maxdepth 2 -name ".*" -prune -o -print 2>/dev/null | sort | while IFS= read -r entry; do
    if [ -d "$entry" ]; then
      printf 'd\t%s\n' "$entry"
    else
      printf 'f\t%s\n' "$entry"
    fi
  done
  exit 0
fi
if [ ! -f "$P" ]; then exit 22; fi
SIZE=$(wc -c < "$P" | tr -d '[:space:]')
LINES=$(wc -l < "$P" | tr -d '[:space:]')
printf 'FILE\t%s\t%s\0' "$SIZE" "$LINES"
case "$MODE" in
  range)
    START=$3
    END=$4
    if [ "$END" = "-1" ]; then
      sed -n "${START},\$p" "$P"
    else
      sed -n "${START},${END}p" "$P"
    fi
    ;;
  full)
    cat "$P"
    ;;
  *)
    MAXB=$5
    if [ "$SIZE" -gt "$MAXB" ]; then
      head -c "$MAXB" "$P"
    else
      cat "$P"
    fi
    ;;
esac
"""

# $1=path.  Content is piped over stdin.  Refuses to clobber an existing path
# or create inside a missing parent directory, mirroring the local create tool.
_CREATE_SCRIPT = r"""
P=$1
if [ -e "$P" ] || [ -L "$P" ]; then exit 24; fi
D=$(dirname "$P")
if [ ! -d "$D" ]; then exit 25; fi
T="$D/.ssh-mcp.$$.tmp"
(set -C; : > "$T") || exit 1
trap 'rm -f "$T"' EXIT
trap 'exit 1' HUP INT TERM PIPE
cat > "$T" || exit 1
[ "$(wc -c < "$T" | tr -d '[:space:]')" = "$2" ] || exit 27
if ! ln "$T" "$P" 2>/dev/null; then
  if [ -e "$P" ]; then exit 24; fi
  mv "$T" "$P" || exit 1
fi
"""

# $1=path $2=mode('read'|'write') $3=expected size (write).  Used by ssh_edit;
# the path must already exist as a regular file.  Writes go to a temporary file
# in the same directory which then replaces the original atomically.
_EXISTING_FILE_SCRIPT = r"""
P=$1
MODE=$2
if [ ! -e "$P" ]; then exit 21; fi
if [ -d "$P" ]; then exit 23; fi
if [ ! -f "$P" ]; then exit 22; fi
if [ "$MODE" != "write" ]; then exec cat "$P"; fi
if [ -L "$P" ]; then P=$(readlink -f "$P") || exit 1; fi
if [ ! -O "$P" ] && [ "$(id -u)" != 0 ]; then exit 28; fi
T=$(mktemp "$(dirname "$P")/.ssh-mcp.XXXXXX") || exit 1
trap 'rm -f "$T"' EXIT
trap 'exit 1' HUP INT TERM PIPE
cp -p "$P" "$T" || exit 1
cat > "$T" || exit 1
[ "$(wc -c < "$T" | tr -d '[:space:]')" = "$3" ] || exit 27
mv -f "$T" "$P" || exit 1
"""

# args: [path <flags...> -- pattern].  Prefers GNU-compatible PCRE (-P) for
# closer parity with the regex flavor agents expect, falling back to POSIX
# ERE (-E) on remotes whose grep doesn't support -P (e.g. macOS/BSD grep).
_GREP_SCRIPT = r"""
P=$1
shift
if [ ! -e "$P" ]; then exit 21; fi
GREP=grep
if command -v ggrep >/dev/null 2>&1; then GREP=ggrep; fi
if printf 'x' | "$GREP" -P 'x' >/dev/null 2>&1; then FLAG=-P; else FLAG=-E; fi
exec "$GREP" -r -I -H "$FLAG" --exclude-dir=.git --exclude-dir=.hg --exclude-dir=.svn "$@" "$P"
"""

# $1=path (a directory).  Enumerates files for ssh_glob; pattern matching
# against the result happens locally via glob_to_regex().
_GLOB_SCRIPT = r"""
P=$1
if [ ! -e "$P" ]; then exit 21; fi
if [ ! -d "$P" ]; then exit 26; fi
cd "$P" || exit 26
find . -type d \( -name .git -o -name .hg -o -name .svn \) -prune -o -type f -print
"""


@dataclass
class ForwardEntry:
    forward_id: str
    target: str
    direction: str
    local_port: int
    remote_host: str
    remote_port: int
    bind_address: str
    process: subprocess.Popen[Any]
    argv: list[str]
    started_at: datetime

    def summary(self) -> dict[str, Any]:
        return_code = self.process.poll()
        exit_code, term_signal = _split_return_code(return_code)
        running = return_code is None
        now = utcnow()
        uptime_seconds = round(
            (now - self.started_at).total_seconds(), 1
        ) if running else None
        return {
            "forward_id": self.forward_id,
            "target": self.target,
            "direction": self.direction,
            "local_port": self.local_port,
            "remote_host": self.remote_host,
            "remote_port": self.remote_port,
            "bind_address": self.bind_address,
            "running": running,
            "exit_code": exit_code,
            "signal": term_signal,
            "uptime_seconds": uptime_seconds,
        }


DEFAULT_FORWARD_STARTUP_WAIT = 0.5


class ForwardManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._forwards: dict[str, ForwardEntry] = {}

    def _allocate_forward_id(self) -> str:
        while True:
            forward_id = uuid.uuid4().hex[:12]
            if forward_id not in self._forwards:
                return forward_id

    def start(
        self,
        *,
        target: str,
        direction: str,
        local_port: int,
        remote_host: str,
        remote_port: int,
        bind_address: str,
        argv: list[str],
    ) -> ForwardEntry:
        with self._lock:
            forward_id = self._allocate_forward_id()
            process = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **popen_process_group_kwargs(),
            )
            entry = ForwardEntry(
                forward_id=forward_id,
                target=target,
                direction=direction,
                local_port=local_port,
                remote_host=remote_host,
                remote_port=remote_port,
                bind_address=bind_address,
                process=process,
                argv=list(argv),
                started_at=utcnow(),
            )
            self._forwards[forward_id] = entry
        return entry

    def get(self, forward_id: str) -> ForwardEntry:
        if not isinstance(forward_id, str) or not forward_id.strip():
            raise ValidationError("'forward_id' must be a non-empty string.")
        with self._lock:
            entry = self._forwards.get(forward_id)
        if entry is None:
            raise ForwardNotFoundError(f"Unknown forward_id '{forward_id}'.")
        return entry

    def list_forwards(
        self,
        *,
        include_stopped: bool = False,
        target: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            entries = list(self._forwards.values())
        summaries = []
        for entry in entries:
            summary = entry.summary()
            if not include_stopped and not summary["running"]:
                continue
            if target is not None and summary["target"] != target:
                continue
            summaries.append(summary)
        return {"count": len(summaries), "forwards": summaries}

    def _close_pipes(self, entry: ForwardEntry) -> None:
        for pipe in (entry.process.stdout, entry.process.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def stop(self, forward_id: str) -> dict[str, Any]:
        entry = self.get(forward_id)
        was_running = entry.process.poll() is None
        forced_kill = False
        termination_signal = None
        if was_running:
            termination_signal = "SIGTERM"
            forced_kill = _terminate_process_group(
                entry.process, grace_period=DEFAULT_SESSION_STOP_WAIT_SECONDS,
            )
            if forced_kill:
                termination_signal = "SIGKILL"
        self._close_pipes(entry)
        summary = entry.summary()
        summary["was_running"] = was_running
        summary["termination_signal"] = termination_signal
        summary["forced_kill"] = forced_kill
        return summary

    def close(self) -> None:
        with self._lock:
            entries = list(self._forwards.values())
        for entry in entries:
            try:
                if entry.process.poll() is None:
                    _terminate_process_group(entry.process, grace_period=0.5)
                self._close_pipes(entry)
            except Exception:
                continue


def _wait_for_exit_handle(process: InteractiveProcess, timeout_seconds: float) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return True
        time.sleep(0.05)
    return process.poll() is not None


class SshSession:
    def __init__(
        self,
        *,
        session_id: str,
        session_name: str | None,
        target: str,
        argv: list[str],
        remote_command: str | None,
        process: InteractiveProcess,
        transcript_path: Path,
        observer_mode: str,
        tmux_binary: str | None,
        auto_close: bool = False,
    ) -> None:
        self.session_id = session_id
        self.session_name = session_name
        self.target = target
        self.argv = list(argv)
        self.ssh_command = shlex.join(argv)
        self.remote_command = remote_command
        self.process = process
        self._master_closed = False
        self._auto_close = auto_close
        self._condition = threading.Condition()
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._unread_output = ""
        self._unread_dropped_chars = 0
        self._total_output_chars = 0
        self._started_at = utcnow()
        self._ended_at: datetime | None = None
        self._last_output_mono: float | None = None
        self._eof = False
        self._transcript_path = transcript_path
        self._transcript_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._transcript_lock = threading.Lock()
        # Restrict transcript permissions — transcripts may contain secrets
        # (sudo passwords, API keys echoed during sessions).
        transcript_fd = os.open(
            str(self._transcript_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600,
        )
        self._transcript_file = os.fdopen(transcript_fd, "a", encoding="utf-8")
        self._configured_tmux_binary = tmux_binary
        self._observer_lock = threading.Lock()
        self._tmux_launch_lock = threading.Lock()
        self._tmux_stop_lock = threading.Lock()
        observer_script = Path(__file__).with_name("observe.py").resolve()
        observer_command = shlex.join(
            [sys.executable or "python3", str(observer_script), str(self._transcript_path)]
        )
        self._observer = ObserverInfo(
            transcript_path=str(self._transcript_path),
            command=observer_command,
            requested_mode=observer_mode,
            mode="transcript",
            tmux_session_name=_sanitize_tmux_session_name(
                session_id, target=target, session_name=session_name,
            ),
        )
        self._reader = threading.Thread(
            target=self._reader_loop,
            name=f"ssh-session-{session_id}",
            daemon=True,
        )
        self._reader.start()

    def _update_process_status_locked(self) -> None:
        return_code = self.process.poll()
        if return_code is not None and self._ended_at is None:
            self._ended_at = utcnow()

    def _append_transcript(self, text: str) -> None:
        if not text:
            return
        with self._transcript_lock:
            self._transcript_file.write(text)
            self._transcript_file.flush()

    def _close_transcript(self) -> None:
        with self._transcript_lock:
            if self._transcript_file.closed:
                return
            self._transcript_file.close()

    def _start_tmux_observer(self) -> None:
        configured_tmux = self._configured_tmux_binary or os.environ.get("SSH_MCP_TMUX_BIN", "tmux")
        try:
            tmux_binary = _resolve_binary(configured_tmux, label="tmux client")
        except ValidationError as exc:
            with self._observer_lock:
                self._observer.warning = (
                    f"Requested tmux observer, but {exc}. The transcript observer is still available."
                )
            return
        with self._observer_lock:
            self._observer.tmux_binary = tmux_binary
            tmux_session_name = self._observer.tmux_session_name
        launch_argv = [
            tmux_binary,
            "new-session",
            "-d",
            "-s",
            tmux_session_name,
            self._observer.command,
        ]
        try:
            subprocess.run(
                launch_argv,
                check=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or "").strip()
            suffix = f": {detail}" if detail else "."
            with self._observer_lock:
                self._observer.warning = (
                    "Failed to launch the tmux observer"
                    f"{suffix} The transcript observer is still available."
                )
            return
        except subprocess.TimeoutExpired:
            with self._observer_lock:
                self._observer.warning = (
                    "Timed out while launching the tmux observer. "
                    "The transcript observer is still available."
                )
            return
        except OSError as exc:
            with self._observer_lock:
                self._observer.warning = (
                    f"Failed to launch the tmux observer: {exc}. The transcript observer is still available."
                )
            return
        with self._observer_lock:
            self._observer.mode = "tmux"
            self._observer.tmux_started = True

    def ensure_observer_mode(self, observer_mode: str) -> None:
        if observer_mode != "tmux":
            return
        with self._observer_lock:
            if self._observer.tmux_started:
                return
        # Serialize launches: if another thread is launching, we block here
        # until it finishes, then the inner check sees tmux_started = True.
        with self._tmux_launch_lock:
            with self._observer_lock:
                if self._observer.tmux_started:
                    return
            self._start_tmux_observer()

    def _observer_snapshot(self) -> dict[str, Any]:
        with self._observer_lock:
            return self._observer.as_dict()

    def _reset_observer_to_transcript_locked(self) -> None:
        """Reset observer state to transcript-only. Must hold _observer_lock."""
        self._observer.mode = "transcript"
        self._observer.tmux_started = False
        self._observer.tmux_binary = None
        self._observer.tmux_session_name = None

    def _stop_tmux_observer(self) -> None:
        with self._observer_lock:
            if not self._observer.tmux_started:
                return
        # Serialize stops: _reader_loop's finally block and an explicit
        # ssh_stop_session call can race to close the same tmux session.
        # Block here until any in-flight stop finishes (mirrors
        # ensure_observer_mode's use of _tmux_launch_lock for concurrent
        # launches) so callers can rely on the observer being fully settled
        # -- not just "someone else is settling it" -- once this returns.
        with self._tmux_stop_lock:
            with self._observer_lock:
                if not self._observer.tmux_started:
                    return
                tmux_binary = self._observer.tmux_binary
                tmux_session_name = self._observer.tmux_session_name
                if tmux_binary is None or tmux_session_name is None:
                    self._reset_observer_to_transcript_locked()
                    return
            try:
                completed = subprocess.run(
                    [tmux_binary, "kill-session", "-t", tmux_session_name],
                    check=False,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=5,
                )
            except OSError as exc:
                with self._observer_lock:
                    self._observer.warning = (
                        f"Failed to close the tmux observer: {exc}. The transcript is still available at "
                        f"{self._transcript_path}."
                    )
                    self._reset_observer_to_transcript_locked()
                return
            except subprocess.TimeoutExpired:
                with self._observer_lock:
                    self._observer.warning = (
                        "Timed out while closing the tmux observer. "
                        f"The transcript is still available at {self._transcript_path}."
                    )
                    self._reset_observer_to_transcript_locked()
                return
            stderr_text = (completed.stderr or "").strip()
            lowered_stderr = stderr_text.lower()
            session_missing = "can't find session" in lowered_stderr or "no server running" in lowered_stderr
            with self._observer_lock:
                if completed.returncode not in (0,) and not session_missing:
                    suffix = f": {stderr_text}" if stderr_text else "."
                    self._observer.warning = (
                        "Failed to close the tmux observer"
                        f"{suffix} The transcript is still available at {self._transcript_path}."
                    )
                    return
                self._reset_observer_to_transcript_locked()

    def _close_master_fd(self) -> None:
        with self._condition:
            if self._master_closed:
                return
            self.process.close_io()
            self._master_closed = True

    def _reader_loop(self) -> None:
        try:
            dead_since: float | None = None
            while True:
                data = self.process.read_available(0.1, 4096)
                if data:
                    dead_since = None
                    text = self._decoder.decode(data)
                    if not text:
                        continue
                    self._append_transcript(text)
                    with self._condition:
                        self._append_unread_locked(text)
                        self._condition.notify_all()
                    continue

                if self.process.poll() is not None:
                    if dead_since is None:
                        dead_since = time.monotonic()
                    # ConPTY may expose the exit status before the final bytes
                    # arrive. Keep draining briefly on Windows.
                    grace = 1.0 if self.process.windows_pty else 0.1
                    if time.monotonic() - dead_since >= grace:
                        break
        finally:
            final_text = self._decoder.decode(b"", final=True)
            self._append_transcript(final_text)
            with self._condition:
                if final_text:
                    self._append_unread_locked(final_text)
                self._eof = True
                self._update_process_status_locked()
                self._condition.notify_all()
            self._close_transcript()
            self._close_master_fd()
            self._stop_tmux_observer()

    def _append_unread_locked(self, text: str) -> None:
        """Append *text* to the in-memory unread buffer, enforcing the cap.

        Must be called with ``self._condition`` held.  Text is always counted
        toward ``_total_output_chars``; any excess beyond the cap is dropped
        from the *front* of the combined buffer so the most-recent output is
        preserved.  Dropped character counts are accumulated in
        ``_unread_dropped_chars`` so callers can surface them to clients.
        """
        self._total_output_chars += len(text)
        self._last_output_mono = time.monotonic()
        new_len = len(self._unread_output) + len(text)
        if new_len <= DEFAULT_UNREAD_BUFFER_CAP:
            self._unread_output += text
            return
        # Drop from the front to keep the buffer at the cap size.
        combined_overflow = new_len - DEFAULT_UNREAD_BUFFER_CAP
        drop_from_existing = min(combined_overflow, len(self._unread_output))
        drop_from_text = combined_overflow - drop_from_existing
        self._unread_dropped_chars += combined_overflow
        self._unread_output = self._unread_output[drop_from_existing:] + text[drop_from_text:]

    def _pop_output_locked(self, max_output_chars: int) -> tuple[str, bool]:
        if max_output_chars <= 0:
            return "", False
        if len(self._unread_output) <= max_output_chars:
            output = self._unread_output
            self._unread_output = ""
            return output, False
        output = self._unread_output[:max_output_chars]
        self._unread_output = self._unread_output[max_output_chars:]
        return output, True

    def _snapshot_locked(self, *, output: str, truncated: bool) -> dict[str, Any]:
        return_code = self.process.poll()
        exit_code, term_signal = _split_return_code(return_code)
        running = return_code is None
        now = utcnow()
        # Derive an agent-readable exit reason.
        exit_reason: str | None = None
        if not running:
            if term_signal is not None:
                exit_reason = _EXIT_SIGNAL_NAMES.get(term_signal, f"signal-{term_signal}")
            elif exit_code == 255:
                exit_reason = "ssh-connection-failed"
            elif exit_code == 0:
                exit_reason = "clean-exit"
            elif exit_code is not None:
                exit_reason = f"exit-{exit_code}"
        end = now if running else (self._ended_at or now)
        uptime_seconds = round((end - self._started_at).total_seconds(), 1)
        mono_now = time.monotonic()
        idle_seconds = (
            round(mono_now - self._last_output_mono, 1)
            if self._last_output_mono is not None
            else None
        )
        observer = self._observer_snapshot()
        result: dict[str, Any] = {
            "session_id": self.session_id,
            "session_name": self.session_name,
            "target": self.target,
            "running": running,
            "exit_code": exit_code,
            "signal": term_signal,
            "exit_reason": exit_reason,
            "output": output,
            "truncated": truncated,
            "pending_output_chars": len(self._unread_output),
            "uptime_seconds": uptime_seconds,
            "idle_seconds": idle_seconds,
            "observer": observer,
        }
        if observer.get("tmux_session_name"):
            result["tmux_session_name"] = observer["tmux_session_name"]
        if self._auto_close:
            result["auto_close"] = True
        return result

    def read(
        self,
        *,
        wait_seconds: float,
        max_output_chars: int,
        wait_for_new: bool = False,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + wait_seconds
        with self._condition:
            self._update_process_status_locked()
            had_buffered_output = bool(self._unread_output) and not wait_for_new
            while True:
                self._update_process_status_locked()
                if had_buffered_output and self._unread_output:
                    break
                remaining = deadline - time.monotonic()
                # Break on timeout, EOF, or process exit (poll() may return
                # before the reader thread has set _eof).
                if remaining <= 0 or self._eof or self.process.poll() is not None:
                    break
                self._condition.wait(timeout=min(remaining, 0.1))
            output, truncated = self._pop_output_locked(max_output_chars)
            self._update_process_status_locked()
            return self._snapshot_locked(output=output, truncated=truncated)

    def write(self, *, input_text: str, wait_seconds: float, max_output_chars: int) -> dict[str, Any]:
        if not isinstance(input_text, str):
            raise ValidationError("'input' must be a string.")
        payload = input_text.encode("utf-8")
        # Validate session state under the lock, then snapshot the fd so we can
        # write *outside* the lock.  Holding _condition during os.write() would
        # deadlock with the reader thread when the PTY kernel buffer is full:
        # the reader needs the lock to drain output, but draining is what makes
        # space for the write to complete.
        with self._condition:
            self._update_process_status_locked()
            if self.process.poll() is not None:
                raise ValidationError(
                    f"Session '{self.session_id}' has already exited with return code {self.process.returncode}."
                )
            if self._master_closed:
                raise ValidationError(f"Session '{self.session_id}' is not writable anymore.")
        bytes_written = 0
        try:
            buffer = memoryview(payload)
            while bytes_written < len(buffer):
                written = self.process.write(buffer[bytes_written:].tobytes())
                if written <= 0:
                    raise OSError(errno.EIO, "short write to PTY")
                bytes_written += written
        except OSError as exc:
            with self._condition:
                self._update_process_status_locked()
                closed = exc.errno in {errno.EBADF, errno.EIO} or self.process.poll() is not None or self._master_closed
            if closed:
                raise ValidationError(
                    f"Session '{self.session_id}' is no longer writable because it has already closed."
                ) from exc
            raise ValidationError(
                f"Failed to write to session '{self.session_id}': {exc.strerror or exc}"
            ) from exc
        result = self.read(
            wait_seconds=wait_seconds, max_output_chars=max_output_chars, wait_for_new=True,
        )
        result["bytes_written"] = bytes_written
        return result

    def stop(self, *, force: bool, wait_seconds: float, max_output_chars: int) -> dict[str, Any]:
        with self._condition:
            self._update_process_status_locked()
            was_running = self.process.poll() is None
        forced_kill = False
        termination_signal = None
        if was_running:
            termination_signal = "SIGKILL" if force else "SIGTERM"
            if self.process.windows_pty:
                try:
                    self.process.terminate(force=force)
                except Exception:
                    pass
                if not _wait_for_exit_handle(self.process, wait_seconds):
                    try:
                        self.process.terminate(force=True)
                    except Exception:
                        pass
                    forced_kill = True
                    _wait_for_exit_handle(self.process, 1.0)
            else:
                _signal_process_group(self.process.process, signal.SIGKILL if force else signal.SIGTERM)
                if not _wait_for_exit(self.process.process, wait_seconds):
                    _signal_process_group(self.process.process, signal.SIGKILL)
                    forced_kill = True
                    _wait_for_exit(self.process.process, 1.0)
            with self._condition:
                self._update_process_status_locked()
                self._condition.notify_all()
        if self.process.poll() is not None:
            self._reader.join(timeout=0.1)
        # Settle the observer (blocking on _reader_loop's own stop attempt if
        # one is already in flight) *before* snapshotting, so the response
        # always reflects the final state instead of a pre-stop snapshot.
        self._stop_tmux_observer()
        final_output = self.read(wait_seconds=min(wait_seconds, 0.25), max_output_chars=max_output_chars)
        final_output["was_running"] = was_running
        final_output["termination_signal"] = termination_signal
        return final_output

    def summary(self) -> dict[str, Any]:
        with self._condition:
            self._update_process_status_locked()
            return self._snapshot_locked(output="", truncated=False)


class SessionManager:
    def __init__(self, *, state_dir: Path, tmux_binary: str | None = None) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, SshSession] = {}
        self._state_dir = state_dir
        self._tmux_binary = tmux_binary
        self._last_prune_mono: float = 0.0

    def _prune_exited_locked(
        self,
        max_age_seconds: float = 3600,
        auto_close_age_seconds: float = 300,
    ) -> None:
        """Remove sessions that exited more than *max_age_seconds* ago.

        Sessions created with ``auto_close=True`` are pruned after the shorter
        *auto_close_age_seconds* (default 5 minutes).
        """
        mono = time.monotonic()
        if mono - self._last_prune_mono < 60:
            return
        self._last_prune_mono = mono
        now = utcnow()
        to_remove: list[str] = []
        for sid, session in self._sessions.items():
            if session._ended_at is not None:
                age = (now - session._ended_at).total_seconds()
                threshold = auto_close_age_seconds if session._auto_close else max_age_seconds
                if age > threshold:
                    to_remove.append(sid)
        for sid in to_remove:
            del self._sessions[sid]

    def _allocate_session_id(self) -> str:
        while True:
            session_id = uuid.uuid4().hex[:12]
            if session_id not in self._sessions:
                return session_id

    def _find_matching_running_sessions(
        self,
        *,
        target: str,
        session_name: str | None,
    ) -> list[SshSession]:
        sessions = list(self._sessions.values())
        matches: list[SshSession] = []
        for session in sessions:
            if session.process.poll() is not None or session.target != target:
                continue
            if session_name is not None and session.session_name != session_name:
                continue
            matches.append(session)
        return matches

    def start(
        self,
        *,
        session_name: str | None,
        target: str,
        argv: list[str],
        remote_command: str | None,
        observer_mode: str,
        auto_close: bool = False,
    ) -> SshSession:
        with self._lock:
            self._prune_exited_locked()
            if session_name is not None:
                duplicates = self._find_matching_running_sessions(target=target, session_name=session_name)
                if duplicates:
                    raise ValidationError(
                        f"A running session named '{session_name}' already exists for target '{target}'. "
                        "Use 'ssh_ensure_session' to reuse it or choose a different 'session_name'."
                    )
            session_id = self._allocate_session_id()
            session_dir = self._state_dir / session_id
            transcript_path = session_dir / "transcript.log"
            process = InteractiveProcess.spawn(argv)
            try:
                session = SshSession(
                    session_id=session_id,
                    session_name=session_name,
                    target=target,
                    argv=argv,
                    remote_command=remote_command,
                    process=process,
                    transcript_path=transcript_path,
                    observer_mode=observer_mode,
                    tmux_binary=self._tmux_binary,
                    auto_close=auto_close,
                )
            except Exception:
                process.terminate_and_close(force=True)
                raise
            self._sessions[session_id] = session
        session.ensure_observer_mode(observer_mode)
        return session

    def ensure(
        self,
        *,
        session_name: str | None,
        target: str,
        argv: list[str],
        remote_command: str | None,
        observer_mode: str,
        auto_close: bool = False,
    ) -> tuple[SshSession, bool, str | None]:
        with self._lock:
            self._prune_exited_locked()
            matches = self._find_matching_running_sessions(target=target, session_name=session_name)
            if len(matches) > 1:
                if session_name is None:
                    raise ValidationError(
                        f"Multiple running sessions already exist for target '{target}'. "
                        "Provide a stable 'session_name' or inspect them with 'ssh_list_sessions' first."
                    )
                raise ValidationError(
                    f"Multiple running sessions already exist for target '{target}' with session_name "
                    f"'{session_name}'. Stop duplicates or use 'ssh_list_sessions' to choose a specific session_id."
                )
            if matches:
                session = matches[0]
                reused = True
                matched_by = "session_name" if session_name is not None else "target"
            else:
                session = self.start(
                    session_name=session_name,
                    target=target,
                    argv=argv,
                    remote_command=remote_command,
                    observer_mode=observer_mode,
                    auto_close=auto_close,
                )
                reused = False
                matched_by = None
        if reused:
            session.ensure_observer_mode(observer_mode)
        return session, reused, matched_by

    def get(self, session_id: str) -> SshSession:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValidationError("'session_id' must be a non-empty string.")
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise SessionNotFoundError(f"Unknown session_id '{session_id}'.")
        return session

    def list_sessions(
        self,
        *,
        include_exited: bool,
        target: str | None = None,
        session_name: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._prune_exited_locked()
            sessions = list(self._sessions.values())
        summaries = []
        for session in sessions:
            summary = session.summary()
            if not include_exited and not summary["running"]:
                continue
            if target is not None and summary["target"] != target:
                continue
            if session_name is not None and summary["session_name"] != session_name:
                continue
            summaries.append(summary)
        return {"count": len(summaries), "sessions": summaries}

    def close(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
        for session in sessions:
            try:
                session.stop(force=True, wait_seconds=0.5, max_output_chars=1)
            except Exception:
                continue


class SshToolService:
    def __init__(
        self,
        *,
        ssh_binary: str | None = None,
        scp_binary: str | None = None,
        rsync_binary: str | None = None,
        tmux_binary: str | None = None,
        state_dir: str | Path | None = None,
    ) -> None:
        self._configured_ssh_binary = ssh_binary or os.environ.get("SSH_MCP_SSH_BIN", "ssh")
        self._configured_scp_binary = scp_binary or os.environ.get("SSH_MCP_SCP_BIN", "scp")
        self._configured_rsync_binary = rsync_binary or os.environ.get("SSH_MCP_RSYNC_BIN", "rsync")
        self._configured_tmux_binary = tmux_binary or os.environ.get("SSH_MCP_TMUX_BIN", "tmux")
        self._state_dir = Path(state_dir).expanduser() if state_dir is not None else _default_state_dir()
        self._state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._sessions = SessionManager(state_dir=self._state_dir, tmux_binary=self._configured_tmux_binary)
        self._forwards = ForwardManager()

    def close(self) -> None:
        self._forwards.close()
        self._sessions.close()

    def _run_remote_script(
        self,
        connection: ConnectionSettings,
        script: str,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        if timeout is None:
            timeout = DEFAULT_REMOTE_SCRIPT_TIMEOUT_SECONDS
        ssh_binary = _resolve_ssh_binary(self._configured_ssh_binary)
        remote_command = _build_script_command(script, args)
        # Scripts that write a remote file (ssh_create, ssh_edit write-back)
        # receive the content on stdin, so '-n' must stay off for them.
        argv = connection.build_argv(
            ssh_binary, remote_command, tty=False, stdin_payload=input_text is not None
        )
        return _run_without_pty_binary_safe(argv, timeout=timeout, input_text=input_text)

    def ssh_exec(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        validated = _validate_arguments(arguments)
        connection = ConnectionSettings.from_arguments(validated)
        command = _string_argument(validated, "command", required=True, strip=False)
        cwd = _string_argument(validated, "cwd")
        shell = _string_argument(validated, "shell")
        environment = _env_argument(validated)
        timeout = _float_argument(
            validated, "timeout", default=DEFAULT_EXEC_TIMEOUT_SECONDS, minimum=0.0, allow_zero=False
        )
        tty = _bool_argument(validated, "tty", default=False)
        max_output_chars = _int_argument(
            validated, "max_output_chars", default=DEFAULT_MAX_OUTPUT_CHARS, minimum=1, allow_zero=False
        )
        ssh_binary = _resolve_ssh_binary(self._configured_ssh_binary)
        remote_command = build_exec_remote_command(
            command,
            cwd=cwd,
            environment=environment,
            shell=shell,
        )
        argv = connection.build_argv(ssh_binary, remote_command, tty=tty)
        result = _run_with_pty(argv, timeout=timeout) if tty else _run_without_pty(argv, timeout=timeout)
        for stream in ("stdout", "stderr"):
            result[stream], result[f"{stream}_truncated"] = _clip_output(result[stream], max_output_chars)
        result["ok"] = result["exit_code"] == 0 and not result["timed_out"]
        result["target"] = connection.target
        result["command"] = command
        return result

    def ssh_scp(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        validated = _validate_arguments(arguments)
        connection = ConnectionSettings.from_arguments(validated)
        direction = _string_argument(validated, "direction", required=True)
        if direction not in {"upload", "download"}:
            raise ValidationError("'direction' must be one of: upload, download.")
        sources = _string_list_argument(validated, "sources", required=True, strip=False, minimum_length=1)
        destination = _string_argument(validated, "destination", required=True, strip=False)
        recursive = _bool_argument(validated, "recursive", default=False)
        preserve_times = _bool_argument(validated, "preserve_times", default=False)
        timeout = _float_argument(validated, "timeout", default=DEFAULT_TRANSFER_TIMEOUT_SECONDS, minimum=0.0, allow_zero=False)
        scp_binary = _resolve_scp_binary(self._configured_scp_binary)
        argv = connection.build_transport_argv(scp_binary, port_flag="-P")
        argv[1:1] = ["-o", "BatchMode=yes"]
        if recursive:
            argv.append("-r")
        if preserve_times:
            argv.append("-p")
        ssh_binary = self._configured_ssh_binary
        if direction == "upload":
            resolved_local_paths = _normalize_local_sources(sources, recursive=recursive)
            argv.extend(resolved_local_paths)
            argv.append(_build_scp_remote_path(connection, destination, ssh_binary=ssh_binary))
        else:
            normalized_destination = _normalize_local_destination(
                destination, require_directory=len(sources) > 1
            )
            argv.extend(
                _build_scp_remote_path(connection, source, ssh_binary=ssh_binary) for source in sources
            )
            argv.append(normalized_destination)
            resolved_local_paths = [normalized_destination]
        result = _run_without_pty(argv, timeout=timeout)
        result["ok"] = result["exit_code"] == 0 and not result["timed_out"]
        result["target"] = connection.target
        result["direction"] = direction
        result["local_root"] = _reported_local_root()
        result["resolved_local_paths"] = resolved_local_paths
        return result

    def ssh_sync(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        validated = _validate_arguments(arguments)
        connection = ConnectionSettings.from_arguments(validated)
        direction = _string_argument(validated, "direction", required=True)
        if direction not in {"upload", "download"}:
            raise ValidationError("'direction' must be one of: upload, download.")
        source = _string_argument(validated, "source", required=True, strip=False)
        destination = _string_argument(validated, "destination", required=True, strip=False)
        delete = _bool_argument(validated, "delete", default=False)
        compress = _bool_argument(validated, "compress", default=True)
        dry_run = _bool_argument(validated, "dry_run", default=False)
        exclude = _exclude_argument(validated)
        timeout = _float_argument(validated, "timeout", default=DEFAULT_TRANSFER_TIMEOUT_SECONDS, minimum=0.0, allow_zero=False)
        extra_rsync_args = _extra_rsync_args_argument(validated)
        ssh_binary = _resolve_ssh_binary(self._configured_ssh_binary)
        rsync_binary = _resolve_rsync_binary(self._configured_rsync_binary)
        ssh_transport_argv = connection.build_transport_argv(ssh_binary, port_flag="-p")
        ssh_transport_argv[1:1] = ["-o", "BatchMode=yes"]
        argv = [rsync_binary, "-a"]
        if compress:
            argv.append("-z")
        if delete:
            argv.append("--delete")
        if dry_run:
            argv.append("--dry-run")
        if direction == "download":
            argv.append("--safe-links")
        for pattern in exclude:
            argv.extend(["--exclude", pattern])
        argv.extend(extra_rsync_args)
        argv.extend(["-e", shlex.join(ssh_transport_argv)])
        if direction == "upload":
            normalized_source = _normalize_local_sources([source], recursive=True)[0]
            resolved_local_paths = [normalized_source]
            argv.extend([normalized_source, _build_remote_path(connection.target, destination)])
        else:
            normalized_destination = _normalize_local_destination(destination)
            resolved_local_paths = [normalized_destination]
            argv.extend([_build_remote_path(connection.target, source), normalized_destination])
        result = _run_without_pty(argv, timeout=timeout)
        result["ok"] = result["exit_code"] == 0 and not result["timed_out"]
        result["target"] = connection.target
        result["direction"] = direction
        result["local_root"] = _reported_local_root()
        result["resolved_local_paths"] = resolved_local_paths
        return result

    def ssh_view(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        validated = _validate_arguments(arguments)
        connection = ConnectionSettings.from_arguments(validated)
        path = _string_argument(validated, "path", required=True)
        force_full = _bool_argument(validated, "force_read_large_files", default=False)
        max_bytes = _int_argument(
            validated, "max_bytes", default=DEFAULT_VIEW_MAX_BYTES, minimum=1, allow_zero=False
        )
        timeout = _float_argument(validated, "timeout", default=None, minimum=0.0, allow_zero=False)
        view_range = validated.get("view_range")

        start_line: int | None = None
        end_line: int | None = None
        shielded_path = _shield_leading_dash(path)
        if view_range is not None:
            start_line, end_line = _parse_view_range(view_range)
            mode = "range"
            script_args = [shielded_path, mode, str(start_line), str(end_line), ""]
        elif force_full:
            mode = "full"
            script_args = [shielded_path, mode, "", "", ""]
        else:
            mode = "auto"
            script_args = [shielded_path, mode, "", "", str(max_bytes)]

        result = self._run_remote_script(connection, _VIEW_SCRIPT, script_args, timeout=timeout)
        error = _remote_file_error_for_exit(
            result["exit_code"], path, timed_out=result["timed_out"], stderr=result["stderr"]
        )
        if error is not None:
            raise error

        stdout = result["stdout"]
        separator = stdout.find("\x00")
        header, payload = (stdout, "") if separator == -1 else (stdout[:separator], stdout[separator + 1 :])

        if header == "DIR":
            entries: list[dict[str, str]] = []
            for line in payload.split("\n"):
                if not line:
                    continue
                kind, _, entry_path = line.partition("\t")
                entries.append({"path": entry_path, "type": "directory" if kind == "d" else "file"})
            return {
                "ok": True,
                "target": connection.target,
                "path": path,
                "is_directory": True,
                "entries": entries,
            }

        header_parts = header.split("\t")
        if len(header_parts) != 3 or header_parts[0] != "FILE":
            raise RemoteFileError(f"Unexpected response reading remote file: {path}")
        size_bytes = int(header_parts[1])
        total_lines = int(header_parts[2])
        truncated = mode == "auto" and size_bytes > max_bytes
        response: dict[str, Any] = {
            "ok": True,
            "target": connection.target,
            "path": path,
            "is_directory": False,
            "content": payload,
            "size_bytes": size_bytes,
            "total_lines": total_lines,
            "truncated": truncated,
        }
        if start_line is not None:
            response["start_line"] = start_line
            response["end_line"] = end_line
        return response

    def ssh_create(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        validated = _validate_arguments(arguments)
        connection = ConnectionSettings.from_arguments(validated)
        path = _string_argument(validated, "path", required=True)
        content = arguments.get("content")
        if not isinstance(content, str):
            raise ValidationError("'content' is required and must be a string.")
        if "\x00" in content:
            raise ValidationError("'content' cannot contain NUL bytes.")
        timeout = _float_argument(validated, "timeout", default=None, minimum=0.0, allow_zero=False)

        result = self._run_remote_script(
            connection, _CREATE_SCRIPT, [_shield_leading_dash(path), str(len(content.encode("utf-8")))], input_text=content, timeout=timeout
        )
        error = _remote_file_error_for_exit(
            result["exit_code"], path, timed_out=result["timed_out"], stderr=result["stderr"]
        )
        if error is not None:
            raise error
        return {
            "ok": True,
            "target": connection.target,
            "path": path,
            "bytes_written": len(content.encode("utf-8")),
        }

    def ssh_edit(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        validated = _validate_arguments(arguments)
        connection = ConnectionSettings.from_arguments(validated)
        path = _string_argument(validated, "path", required=True)
        edits = _edits_argument(validated)
        timeout = _float_argument(validated, "timeout", default=None, minimum=0.0, allow_zero=False)
        shielded_path = _shield_leading_dash(path)

        read_result = self._run_remote_script(
            connection, _EXISTING_FILE_SCRIPT, [shielded_path, "read"], timeout=timeout
        )
        error = _remote_file_error_for_exit(
            read_result["exit_code"], path, timed_out=read_result["timed_out"], stderr=read_result["stderr"]
        )
        if error is not None:
            raise error

        if not read_result["valid_utf8"]:
            raise RemoteFileError(f"Refusing to edit a file that is not valid UTF-8: {path}")

        updated_content = _apply_edits(read_result["stdout"], edits)

        write_result = self._run_remote_script(
            connection,
            _EXISTING_FILE_SCRIPT,
            [shielded_path, "write", str(len(updated_content.encode("utf-8")))],
            input_text=updated_content,
            timeout=timeout,
        )
        error = _remote_file_error_for_exit(
            write_result["exit_code"], path, timed_out=write_result["timed_out"], stderr=write_result["stderr"]
        )
        if error is not None:
            raise error

        return {
            "ok": True,
            "target": connection.target,
            "path": path,
            "edits_applied": len(edits),
            "bytes_written": len(updated_content.encode("utf-8")),
        }

    def ssh_grep(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        validated = _validate_arguments(arguments)
        connection = ConnectionSettings.from_arguments(validated)
        pattern = _string_argument(validated, "pattern", required=True, strip=False)
        path = _string_argument(validated, "path", strip=False) or "."
        glob_filter = _string_argument(validated, "glob", strip=False)
        case_insensitive = _bool_argument(validated, "case_insensitive", default=False)
        output_mode = _string_argument(validated, "output_mode") or "files_with_matches"
        if output_mode not in _ALLOWED_GREP_OUTPUT_MODES:
            allowed = ", ".join(sorted(_ALLOWED_GREP_OUTPUT_MODES))
            raise ValidationError(f"'output_mode' must be one of: {allowed}.")
        context = _int_argument(validated, "context", default=None, minimum=0)
        context_before = _int_argument(validated, "context_before", default=0, minimum=0)
        context_after = _int_argument(validated, "context_after", default=0, minimum=0)
        if context is not None:
            context_before = context_after = context
        if (context_before or context_after) and output_mode != "content":
            raise ValidationError(
                "'context'/'context_before'/'context_after' only apply when output_mode is 'content'."
            )
        head_limit = _int_argument(validated, "head_limit", default=None, minimum=1, allow_zero=False)
        timeout = _float_argument(validated, "timeout", default=None, minimum=0.0, allow_zero=False)

        mode_flags: list[str] = []
        if output_mode == "files_with_matches":
            mode_flags.append("-l")
        elif output_mode == "count":
            mode_flags.append("-c")
        else:
            mode_flags.append("-n")
            if context_before and context_before == context_after:
                mode_flags.extend(["-C", str(context_before)])
            else:
                if context_before:
                    mode_flags.extend(["-B", str(context_before)])
                if context_after:
                    mode_flags.extend(["-A", str(context_after)])
        case_flags = ["-i"] if case_insensitive else []
        include_flags: list[str] = []
        if glob_filter:
            for variant in _expand_braces(glob_filter):
                include_flags.extend(["--include", variant])

        script_args = [_shield_leading_dash(path), *mode_flags, *case_flags, *include_flags, "--", pattern]
        result = self._run_remote_script(connection, _GREP_SCRIPT, script_args, timeout=timeout)

        exit_code = result["exit_code"]
        if result["timed_out"]:
            raise RemoteFileError(f"Remote search under '{path}' timed out.")
        if exit_code == _EXIT_NOT_FOUND:
            raise RemoteFileError(f"Remote path does not exist: {path}")
        if exit_code is not None and exit_code > 1:
            message = result["stderr"].strip() or f"grep exited with code {exit_code}."
            raise RemoteFileError(f"Remote search under '{path}' failed: {message}")

        lines = result["stdout"].split("\n")
        if lines and lines[-1] == "":
            lines.pop()

        matches: list[Any] = []
        if output_mode == "files_with_matches":
            matches = list(lines)
        elif output_mode == "count":
            for line in lines:
                file_path, _, count_str = line.rpartition(":")
                if not file_path:
                    continue
                try:
                    count = int(count_str)
                except ValueError:
                    continue
                if count > 0:
                    matches.append({"path": file_path, "count": count})
        else:
            for line in lines:
                found = _GREP_MATCH_LINE_RE.match(line)
                if found is None:
                    # Group separator lines (e.g. '--' between context blocks).
                    continue
                entry: dict[str, Any] = {
                    "path": found.group("path"),
                    "line_number": int(found.group("line")),
                    "line": found.group("text"),
                }
                if found.group("sep") == "-":
                    entry["is_context"] = True
                matches.append(entry)

        truncated = False
        if head_limit is not None and len(matches) > head_limit:
            matches = matches[:head_limit]
            truncated = True

        return {
            "ok": True,
            "target": connection.target,
            "pattern": pattern,
            "path": path,
            "output_mode": output_mode,
            "matches": matches,
            "truncated": truncated,
        }

    def ssh_glob(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        validated = _validate_arguments(arguments)
        connection = ConnectionSettings.from_arguments(validated)
        pattern = _string_argument(validated, "pattern", required=True, strip=False)
        path = _string_argument(validated, "path", strip=False) or "."
        head_limit = _int_argument(validated, "head_limit", default=None, minimum=1, allow_zero=False)
        timeout = _float_argument(validated, "timeout", default=None, minimum=0.0, allow_zero=False)

        result = self._run_remote_script(
            connection, _GLOB_SCRIPT, [_shield_leading_dash(path)], timeout=timeout
        )
        error = _remote_file_error_for_exit(
            result["exit_code"], path, timed_out=result["timed_out"], stderr=result["stderr"]
        )
        if error is not None:
            raise error

        regex = glob_to_regex(pattern)
        candidates = (
            line[2:] if line.startswith("./") else line
            for line in result["stdout"].split("\n")
            if line
        )
        matched = sorted(candidate for candidate in candidates if regex.fullmatch(candidate))

        truncated = False
        if head_limit is not None and len(matched) > head_limit:
            matched = matched[:head_limit]
            truncated = True

        return {
            "ok": True,
            "target": connection.target,
            "path": path,
            "pattern": pattern,
            "matches": matched,
            "truncated": truncated,
        }

    def _parse_session_arguments(self, arguments: Mapping[str, Any]) -> tuple[
        Mapping[str, Any], ConnectionSettings, str | None, str, bool,
        float, int, list[str], str | None,
    ]:
        validated = _validate_arguments(arguments)
        connection = ConnectionSettings.from_arguments(validated)
        session_name = _string_argument(validated, "session_name")
        cwd = _string_argument(validated, "cwd")
        shell = _string_argument(validated, "shell")
        environment = _env_argument(validated)
        observer_mode = _observer_mode_argument(validated)
        auto_close = _bool_argument(validated, "auto_close", default=False)
        wait_seconds = _float_argument(
            validated,
            "wait_seconds",
            default=DEFAULT_SESSION_START_WAIT_SECONDS,
            minimum=0.0,
        )
        max_output_chars = _int_argument(
            validated,
            "max_output_chars",
            default=DEFAULT_MAX_OUTPUT_CHARS,
            minimum=1,
            allow_zero=False,
        )
        ssh_binary = _resolve_ssh_binary(self._configured_ssh_binary)
        remote_command = build_session_remote_command(cwd=cwd, environment=environment, shell=shell)
        argv = connection.build_argv(ssh_binary, remote_command, tty=True, keepalive=True)
        return (
            validated, connection, session_name, observer_mode, auto_close,
            wait_seconds, max_output_chars, argv, remote_command,
        )

    def ssh_start_session(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        (_, connection, session_name, observer_mode, auto_close,
         wait_seconds, max_output_chars, argv, remote_command) = self._parse_session_arguments(arguments)
        session = self._sessions.start(
            session_name=session_name,
            target=connection.target,
            argv=argv,
            remote_command=remote_command,
            observer_mode=observer_mode,
            auto_close=auto_close,
        )
        result = session.read(wait_seconds=wait_seconds, max_output_chars=max_output_chars)
        return result

    def ssh_ensure_session(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        (_, connection, session_name, observer_mode, auto_close,
         wait_seconds, max_output_chars, argv, remote_command) = self._parse_session_arguments(arguments)
        session, reused, matched_by = self._sessions.ensure(
            session_name=session_name,
            target=connection.target,
            argv=argv,
            remote_command=remote_command,
            observer_mode=observer_mode,
            auto_close=auto_close,
        )
        result = session.read(wait_seconds=wait_seconds, max_output_chars=max_output_chars)
        result["created"] = not reused
        result["reused"] = reused
        result["matched_by"] = matched_by
        return result

    def ssh_read_session(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        validated = _validate_arguments(arguments)
        session_id = _string_argument(validated, "session_id", required=True)
        wait_seconds = _float_argument(
            validated, "wait_seconds", default=DEFAULT_SESSION_READ_WAIT_SECONDS, minimum=0.0,
        )
        max_output_chars = _int_argument(
            validated,
            "max_output_chars",
            default=DEFAULT_MAX_OUTPUT_CHARS,
            minimum=1,
            allow_zero=False,
        )
        session = self._sessions.get(session_id)
        return session.read(wait_seconds=wait_seconds, max_output_chars=max_output_chars)

    def ssh_write_session(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        validated = _validate_arguments(arguments)
        session_id = _string_argument(validated, "session_id", required=True)
        input_text = arguments.get("input")
        if not isinstance(input_text, str):
            raise ValidationError("'input' is required and must be a string.")
        wait_seconds = _float_argument(
            validated, "wait_seconds", default=DEFAULT_SESSION_WRITE_WAIT_SECONDS, minimum=0.0,
        )
        max_output_chars = _int_argument(
            validated,
            "max_output_chars",
            default=DEFAULT_MAX_OUTPUT_CHARS,
            minimum=1,
            allow_zero=False,
        )
        session = self._sessions.get(session_id)
        return session.write(
            input_text=input_text,
            wait_seconds=wait_seconds,
            max_output_chars=max_output_chars,
        )

    def ssh_stop_session(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        validated = _validate_arguments(arguments)
        session_id = _string_argument(validated, "session_id", required=True)
        force = _bool_argument(validated, "force", default=False)
        wait_seconds = _float_argument(
            validated,
            "wait_seconds",
            default=DEFAULT_SESSION_STOP_WAIT_SECONDS,
            minimum=0.0,
        )
        max_output_chars = _int_argument(
            validated,
            "max_output_chars",
            default=DEFAULT_MAX_OUTPUT_CHARS,
            minimum=1,
            allow_zero=False,
        )
        session = self._sessions.get(session_id)
        return session.stop(force=force, wait_seconds=wait_seconds, max_output_chars=max_output_chars)

    def ssh_list_sessions(self, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        validated = _validate_arguments(arguments or {})
        include_exited = _bool_argument(validated, "include_exited", default=True)
        target = _string_argument(validated, "target")
        session_name = _string_argument(validated, "session_name")
        return self._sessions.list_sessions(
            include_exited=include_exited,
            target=target,
            session_name=session_name,
        )

    def ssh_forward(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        validated = _validate_arguments(arguments)
        connection = ConnectionSettings.from_arguments(validated)
        direction = _string_argument(validated, "direction", required=True)
        if direction not in {"local", "remote"}:
            raise ValidationError("'direction' must be one of: local, remote.")
        local_port = _int_argument(validated, "local_port", minimum=1, allow_zero=False)
        if local_port is None:
            raise ValidationError("'local_port' is required.")
        if local_port > 65535:
            raise ValidationError("'local_port' must be <= 65535.")
        remote_host = _string_argument(validated, "remote_host", required=True)
        remote_port = _int_argument(validated, "remote_port", minimum=1, allow_zero=False)
        if remote_port is None:
            raise ValidationError("'remote_port' is required.")
        if remote_port > 65535:
            raise ValidationError("'remote_port' must be <= 65535.")
        bind_address = _string_argument(validated, "bind_address") or "127.0.0.1"
        ssh_binary = _resolve_ssh_binary(self._configured_ssh_binary)
        argv = connection.build_argv(ssh_binary, None, tty=False, keepalive=True)
        target_index = argv.index(connection.target)
        forward_spec = f"{bind_address}:{local_port}:{remote_host}:{remote_port}"
        flag = "-L" if direction == "local" else "-R"
        argv[target_index:target_index] = ["-N", flag, forward_spec]
        entry = self._forwards.start(
            target=connection.target,
            direction=direction,
            local_port=local_port,
            remote_host=remote_host,
            remote_port=remote_port,
            bind_address=bind_address,
            argv=argv,
        )
        # Wait briefly to detect immediate SSH failures.
        time.sleep(DEFAULT_FORWARD_STARTUP_WAIT)
        result = entry.summary()
        if not result["running"]:
            try:
                _, stderr_bytes = entry.process.communicate(timeout=0.1)
                stderr = stderr_bytes.decode("utf-8", errors="replace").strip() if stderr_bytes else ""
            except Exception:
                stderr = ""
            if stderr:
                result["stderr"] = stderr
        return result

    def ssh_list_forwards(self, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        validated = _validate_arguments(arguments or {})
        include_stopped = _bool_argument(validated, "include_stopped", default=False)
        target = _string_argument(validated, "target")
        return self._forwards.list_forwards(include_stopped=include_stopped, target=target)

    def ssh_stop_forward(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        validated = _validate_arguments(arguments)
        forward_id = _string_argument(validated, "forward_id", required=True)
        return self._forwards.stop(forward_id)
