"""Shared helpers for provider adapter factories.

These utilities are provider-agnostic: model-name normalization, reasoning-effort
normalization, and pydantic-field introspection for chat-model kwargs.
"""

from __future__ import annotations

from typing import Any


def normalized_model_name(model_name: str | None) -> str:
    """Return a trimmed, lowercased model name."""
    return str(model_name or "").strip().lower()


def normalized_gemini_model_name(model_name: str | None) -> str:
    """Strip the ``models/`` prefix used by some Gemini endpoints."""
    normalized = normalized_model_name(model_name)
    if normalized.startswith("models/"):
        normalized = normalized[len("models/") :]
    return normalized


def gemini_model_supports_thinking_budget(model_name: str | None) -> bool:
    """Whether a Gemini model accepts the ``thinking_budget`` parameter."""
    normalized = normalized_gemini_model_name(model_name)
    return normalized.startswith("gemini-2.5") or normalized in {
        "gemini-flash-latest",
        "gemini-flash-lite-latest",
        "gemini-pro-latest",
    }


def gemini_model_supports_thinking_level(model_name: str | None) -> bool:
    """Whether a Gemini model accepts the ``thinking_level`` parameter."""
    normalized = normalized_gemini_model_name(model_name)
    return normalized.startswith(("gemini-3", "gemini-4", "gemini-helium")) or normalized.startswith("gemma-4")


def chat_model_accepts_kwarg(model_cls: type, name: str) -> bool:
    """Check whether *model_cls* declares *name* as a pydantic field or alias.

    Falls back to ``True`` when the class does not expose ``model_fields``
    (e.g. non-pydantic base), so callers can still attempt to pass the kwarg.
    """
    fields = getattr(model_cls, "model_fields", None)
    if isinstance(fields, dict):
        if name in fields:
            return True
        return any(getattr(field, "alias", None) == name for field in fields.values())
    return True


def normalized_reasoning_effort(value: str | None) -> str:
    """Clamp *value* to a known reasoning-effort label, defaulting to ``medium``."""
    normalized = str(value or "").strip().lower()
    if normalized in {"none", "true", "minimal", "low", "medium", "high", "xhigh", "max"}:
        return normalized
    return "medium"


def normalized_gemini_thinking_level(value: str | None, model_name: str | None = None) -> str:
    """Map a reasoning-effort label to the model's Gemini ``thinking_level`` vocabulary."""
    normalized = normalized_reasoning_effort(value)
    model = normalized_gemini_model_name(model_name)
    if normalized in {"none", "minimal"}:
        # Gemini 4 models except Helium do not expose a minimal level. Keep the
        # historical model-less mapping for saved profiles and older callers.
        if model.startswith("gemini-4") and not model.startswith(
            ("gemini-4-neon", "gemini-4-hydrogen", "gemini-4-helium", "gemini-helium")
        ):
            return "low"
        return "minimal"
    if normalized in {"xhigh", "max"}:
        # Only Neon, Hydrogen, and Helium currently accept Gemini's xhigh level.
        if model.startswith(("gemini-4-neon", "gemini-4-hydrogen", "gemini-4-helium", "gemini-helium")):
            return "xhigh"
        return "high"
    return normalized
