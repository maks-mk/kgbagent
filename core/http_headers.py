from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from core.constants import BASE_DIR
from core.session_store import SessionSnapshot, normalize_project_path

logger = logging.getLogger("agent")

DEFAULT_HEADERS_FILE = "codex_headers.json"
DEFAULT_HEADERS_SECTION = "default_headers"
_RAW_RESPONSE_HEADER = "X-Stainless-Raw-Response"
_RAW_RESPONSE_EXTENSION = "agent.openai.raw_response_mode"
_MODEL_SESSION_VALUES: ContextVar[dict[str, str] | None] = ContextVar("model_session_values", default=None)

# HTTP framing, API authentication, and routing/capability headers supplied by
# the configured provider client. Optional SDK headers must come from the file.
_OPENAI_PROTOCOL_HEADERS = frozenset({
    "host",
    "content-type",
    "content-length",
    "content-encoding",
    "transfer-encoding",
    "authorization",
    "openai-organization",
    "openai-project",
    "openai-beta",
    "idempotency-key",
})


@dataclass(frozen=True)
class ProviderHeaderProfile:
    default_headers: dict[str, str] = field(default_factory=dict)
    session_headers: dict[str, str] = field(default_factory=dict)
    child_session_headers: dict[str, str] = field(default_factory=dict)


@contextmanager
def model_request_session(session: SessionSnapshot | str | None) -> Iterator[None]:
    """Bind a chat to outbound model requests for the current async context."""
    if isinstance(session, SessionSnapshot):
        session_id, project_path = session.session_id, session.project_path
        parent_id = session.parent_session_id
        fork_source_id = session.fork_source_session_id
    else:
        # Direct graph callers can supply the session ID in state.
        session_id, project_path = session, None
        parent_id = fork_source_id = None
        active_values = _MODEL_SESSION_VALUES.get()
        if active_values is not None and session_id == active_values["<session.id>"]:
            yield
            return

    if not session_id:
        yield
        return

    normalized_project = os.path.normcase(normalize_project_path(project_path))
    values = {
        "<session.id>": session_id,
        "<session.projectID>": hashlib.sha256(normalized_project.encode("utf-8")).hexdigest(),
        "<affinity>": parent_id or fork_source_id or session_id,
    }
    if parent_id:
        values["<session.parentID>"] = parent_id
    token = _MODEL_SESSION_VALUES.set(values)
    try:
        yield
    finally:
        _MODEL_SESSION_VALUES.reset(token)


class OpenAIRequestHeaderFilter:
    """Filter the fully prepared request, including defaults added by the SDK."""

    def __init__(
        self,
        configured_headers: Mapping[str, str],
        *,
        session_headers: Mapping[str, str] | None = None,
        child_session_headers: Mapping[str, str] | None = None,
    ) -> None:
        self._configured = {name.lower(): (name, value) for name, value in configured_headers.items()}
        self._session_headers = session_headers or {}
        self._child_session_headers = child_session_headers or {}

    def filter(self, request: httpx.Request) -> None:
        # The SDK reads this marker on response.request when choosing how to parse it.
        raw_response_mode = request.headers.pop(_RAW_RESPONSE_HEADER, None)
        if raw_response_mode is not None:
            request.extensions[_RAW_RESPONSE_EXTENSION] = raw_response_mode

        for name in request.headers.keys():
            if name in _OPENAI_PROTOCOL_HEADERS:
                continue
            configured = self._configured.get(name)
            if configured is None:
                del request.headers[name]
            else:
                configured_name, value = configured
                request.headers[configured_name] = value

        session_values = _MODEL_SESSION_VALUES.get()
        if session_values is None:
            return
        templates = self._session_headers
        if "<session.parentID>" in session_values:
            templates = {**templates, **self._child_session_headers}
        for name, template in templates.items():
            normalized_name = name.lower()
            if normalized_name in _OPENAI_PROTOCOL_HEADERS or normalized_name == _RAW_RESPONSE_HEADER.lower():
                continue
            value = session_values.get(template) if template.startswith("<") and template.endswith(">") else template
            if value is not None:
                request.headers[name] = value

    async def afilter(self, request: httpx.Request) -> None:
        self.filter(request)

    def restore_response_mode(self, response: httpx.Response) -> None:
        request = response.request
        raw_response_mode = request.extensions.pop(_RAW_RESPONSE_EXTENSION, None)
        if raw_response_mode is not None:
            request.headers[_RAW_RESPONSE_HEADER] = raw_response_mode

    async def arestore_response_mode(self, response: httpx.Response) -> None:
        self.restore_response_mode(response)


def _configured_headers_file() -> str:
    """Resolve the headers file name from the process env or from configuration.

    A real environment variable wins over ``.env`` / ``.agent_state/config.json``,
    matching the priority of :class:`core.config.AgentConfig`. The config import
    is local so this module stays free of import cycles.
    """
    override = os.getenv("HEADERS_FILE")
    if override and override.strip():
        return override.strip()
    try:
        from core.config import AgentConfig  # local import avoids an import cycle

        value = AgentConfig().headers_file
    except Exception as exc:  # pragma: no cover - config must never break headers
        logger.warning("Could not read HEADERS_FILE from configuration: %s", exc)
        return DEFAULT_HEADERS_FILE
    return value.strip() if value and value.strip() else DEFAULT_HEADERS_FILE


def _default_headers_path() -> Path:
    """Resolve the provider headers file location.

    The file name is configurable via the ``HEADERS_FILE`` environment variable
    or the matching ``.env`` entry and is resolved relative to :data:`BASE_DIR`,
    which points to the executable directory when frozen (PyInstaller) and to the
    project root otherwise. Absolute values are honored as-is.
    """
    configured = _configured_headers_file()
    candidate = Path(configured)
    if candidate.is_absolute():
        return candidate
    return BASE_DIR / configured


def _string_headers(payload: Any) -> dict[str, str]:
    if not isinstance(payload, dict):
        return {}
    return {
        key: value
        for key, value in payload.items()
        if isinstance(key, str) and key.strip() and isinstance(value, str)
    }


def load_provider_header_profile(path: Path | None = None) -> ProviderHeaderProfile:
    """Load a flat or sectioned headers file without failing startup."""
    headers_path = path or _default_headers_path()
    try:
        payload: Any = json.loads(headers_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ProviderHeaderProfile()
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        logger.warning("Could not load provider headers from %s: %s", headers_path, exc)
        return ProviderHeaderProfile()

    if not isinstance(payload, dict):
        logger.warning("Ignoring provider headers from %s: expected a JSON object", headers_path)
        return ProviderHeaderProfile()

    section = payload.get(DEFAULT_HEADERS_SECTION)
    if section is not None and not isinstance(section, dict):
        logger.warning(
            "Ignoring provider headers from %s: section %r is not a JSON object",
            headers_path,
            DEFAULT_HEADERS_SECTION,
        )
        return ProviderHeaderProfile()

    return ProviderHeaderProfile(
        default_headers=_string_headers(payload if section is None else section),
        session_headers=_string_headers(payload.get("session_headers")),
        child_session_headers=_string_headers(payload.get("child_session_headers")),
    )


def load_provider_headers(path: Path | None = None) -> dict[str, str]:
    """Load the static headers for calls without session templates."""
    return load_provider_header_profile(path).default_headers


def load_openai_headers(path: Path | None = None) -> dict[str, str]:
    """Backward-compatible alias for :func:`load_provider_headers`."""
    return load_provider_headers(path)
