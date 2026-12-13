from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import ToolMessage

from core.diff_utils import iter_fenced_diffs
from core.tool_args import canonicalize_tool_args


def extract_tool_diff_payload(content: str) -> dict[str, Any]:
    diffs = list(iter_fenced_diffs(content))
    if not diffs:
        return {"diff": "", "diff_blocks": []}
    first = diffs[0]
    return {
        "diff": first.text,
        "diff_blocks": [diff.text for diff in diffs],
        "diff_totals": first.totals,
        "diff_truncated": first.truncated,
    }


def extract_read_images(content: Any) -> list[dict[str, Any]]:
    """Get UI metadata from local image blocks returned by read_images."""
    images = []
    for block in content if isinstance(content, list) else ():
        if not isinstance(block, dict) or block.get("type") != "image":
            continue
        path = block.get("path")
        if not isinstance(path, str) or not Path(path).is_absolute():
            continue
        image = {"path": path, "file_name": str(block.get("file_name") or Path(path).name)}
        for key in ("width", "height", "size_bytes"):
            value = block.get(key)
            if isinstance(value, int) and value > 0:
                image[key] = value
        images.append(image)
    return images


def extract_tool_args(message: ToolMessage) -> dict[str, Any]:
    metadata = getattr(message, "additional_kwargs", {}) or {}
    if not isinstance(metadata, dict):
        return {}

    candidates: list[Any] = [
        metadata.get("tool_args"),
        metadata.get("args"),
    ]
    tool_call_obj = metadata.get("tool_call")
    if isinstance(tool_call_obj, dict):
        candidates.append(tool_call_obj.get("args"))

    for candidate in candidates:
        parsed = canonicalize_tool_args(candidate)
        if parsed:
            return parsed
    return {}


def extract_tool_duration(message: ToolMessage) -> float | None:
    metadata = getattr(message, "additional_kwargs", {}) or {}
    if not isinstance(metadata, dict):
        return None

    raw = metadata.get("tool_duration_seconds")
    if raw is None:
        return None

    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None
