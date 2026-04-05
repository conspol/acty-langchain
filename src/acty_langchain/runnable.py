"""LangChain runnable payload helpers (dict-only)."""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Mapping

RetryPayloadFn = Callable[
    [int, Exception, Mapping[str, Any]],
    Mapping[str, Any] | Awaitable[Mapping[str, Any]] | None,
]


def select_runnable_payload(payload: Mapping[str, Any], *, payload_key: str = "payload") -> Mapping[str, Any]:
    """Select the mapping that carries runnable inputs for execution."""
    inner = payload.get(payload_key)
    if isinstance(inner, Mapping):
        if "input" in inner and "input" not in payload:
            return inner
    return payload


def validate_runnable_payload(payload: Mapping[str, Any], *, payload_key: str = "payload") -> Mapping[str, Any]:
    """Validate payload contains runnable + input or exec_id + input."""
    if not isinstance(payload, Mapping):
        raise ValueError("Runnable payload must be a mapping")
    candidate = select_runnable_payload(payload, payload_key=payload_key)
    if not isinstance(candidate, Mapping):
        raise ValueError("Runnable payload must be a mapping")
    if "input" not in candidate:
        raise ValueError("Runnable payload must include 'input'")
    exec_id_present = "exec_id" in candidate or "exec_id" in payload
    runnable_present = "runnable" in candidate
    if not runnable_present and not exec_id_present:
        raise ValueError("Runnable payload must include 'runnable' or 'exec_id'")
    return candidate
