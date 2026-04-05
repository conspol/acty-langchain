"""Prompted JSON repair helpers for LangChain message payloads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol


class PromptedJsonRepairer(Protocol):
    def build_repair_payload(
        self,
        *,
        raw_text: str,
        messages: list[Any],
        attempt: int,
        schema_json: str | None = None,
        error_hint: str | None = None,
    ) -> Mapping[str, Any] | None: ...


_DEFAULT_REPAIR_JSON_INSTRUCTION = "Return only valid JSON. Do not include any extra text."
_DEFAULT_REPAIR_REQUEST = "Please repair the assistant output above."
_DEFAULT_SCHEMA_HINT_LABEL = "Schema"


@dataclass(frozen=True)
class DefaultPromptedJsonRepairer:
    system_instruction: str | None = _DEFAULT_REPAIR_JSON_INSTRUCTION
    repair_request: str | None = _DEFAULT_REPAIR_REQUEST
    include_schema_hint: bool = False
    schema_hint_label: str = _DEFAULT_SCHEMA_HINT_LABEL
    schema_hint_max_chars: int = 2000

    def build_repair_payload(
        self,
        *,
        raw_text: str,
        messages: list[Any],
        attempt: int,
        schema_json: str | None = None,
        error_hint: str | None = None,
    ) -> Mapping[str, Any] | None:
        _ = attempt
        if not isinstance(messages, list):
            return None
        try:
            from langchain_core.messages import AIMessage, HumanMessage
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError("langchain-core is required for prompted JSON repair") from exc
        updated = list(messages)
        updated.append(AIMessage(content=raw_text))
        repair_parts: list[str] = []
        instruction = self.system_instruction
        if instruction:
            repair_parts.append(str(instruction))
        if self.include_schema_hint and schema_json:
            hint = schema_json
            if self.schema_hint_max_chars > 0 and len(hint) > self.schema_hint_max_chars:
                hint = hint[: self.schema_hint_max_chars] + "..."
            label = self.schema_hint_label or _DEFAULT_SCHEMA_HINT_LABEL
            if label:
                repair_parts.append(f"{label}: {hint}")
            else:
                repair_parts.append(hint)
        if error_hint:
            repair_parts.append(str(error_hint))
        request = self.repair_request
        if request:
            repair_parts.append(str(request))
        updated.append(HumanMessage(content="\n".join(repair_parts)))
        return {"messages": updated}


__all__ = [
    "DefaultPromptedJsonRepairer",
    "PromptedJsonRepairer",
]
