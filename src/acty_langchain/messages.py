"""LangChain message serialization helpers for acty payloads."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

_LANGCHAIN_CACHE: tuple[type, Any, Any] | None = None


def _load_langchain():
    global _LANGCHAIN_CACHE
    if _LANGCHAIN_CACHE is not None:
        return _LANGCHAIN_CACHE
    try:
        from langchain_core.messages import BaseMessage, messages_from_dict, messages_to_dict
    except ImportError as exc:  # pragma: no cover - dependency is optional
        raise ImportError(
            "acty-langchain requires langchain-core to be installed"
        ) from exc
    _LANGCHAIN_CACHE = (BaseMessage, messages_from_dict, messages_to_dict)
    return _LANGCHAIN_CACHE


def _is_serialized_message(item: Mapping[str, Any]) -> bool:
    return "type" in item and "data" in item


def to_acty_messages(
    messages: Iterable[Any] | Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Convert LangChain messages to JSON-safe dicts for acty payloads.

    Accepts either BaseMessage objects or already-serialized dicts produced
    by langchain_core.messages.messages_to_dict.
    """
    items = list(messages)
    if not items:
        return []

    if isinstance(items[0], Mapping):
        if not all(isinstance(m, Mapping) and _is_serialized_message(m) for m in items):
            raise ValueError("Serialized messages must be dicts with 'type' and 'data'")
        return [dict(m) for m in items]

    BaseMessage, _messages_from_dict, messages_to_dict = _load_langchain()
    if not all(isinstance(m, BaseMessage) for m in items):
        raise ValueError("Expected BaseMessage objects or serialized dicts")
    return messages_to_dict(items)


def from_acty_messages(messages: Iterable[Mapping[str, Any]]) -> list[Any]:
    """Convert serialized LangChain message dicts back to BaseMessage objects."""
    items = list(messages)
    if not items:
        return []
    if not all(isinstance(m, Mapping) and _is_serialized_message(m) for m in items):
        raise ValueError("Serialized messages must be dicts with 'type' and 'data'")
    BaseMessage, messages_from_dict, _messages_to_dict = _load_langchain()
    return messages_from_dict(items)


def messages_to_acty_payload(
    messages: Iterable[Any] | Sequence[Mapping[str, Any]],
    *,
    key: str = "messages",
    payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach serialized LangChain messages under payload[key]."""
    base = dict(payload or {})
    base[key] = to_acty_messages(messages)
    return base


def messages_from_acty_payload(
    payload: Mapping[str, Any],
    *,
    key: str = "messages",
) -> list[Any]:
    """Extract LangChain messages from payload[key]."""
    if key not in payload:
        raise KeyError(f"payload missing '{key}'")
    return from_acty_messages(payload[key])
