import pytest


def test_default_prompted_json_repairer_appends_messages():
    try:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    except Exception as exc:  # pragma: no cover - optional dependency
        pytest.skip(f"langchain-core unavailable: {exc}")

    from acty_langchain.repairer import DefaultPromptedJsonRepairer

    repairer = DefaultPromptedJsonRepairer(
        system_instruction="Return valid JSON only.",
        repair_request="Please fix the output.",
    )
    messages = [SystemMessage(content="system"), HumanMessage(content="user")]
    payload = repairer.build_repair_payload(
        raw_text="bad output",
        messages=messages,
        attempt=1,
    )
    assert payload is not None
    updated = payload.get("messages")
    assert isinstance(updated, list)
    assert len(updated) == len(messages) + 2
    assert isinstance(updated[-2], AIMessage)
    assert updated[-2].content == "bad output"
    assert isinstance(updated[-1], HumanMessage)
    assert "Return valid JSON only." in updated[-1].content
    assert "Please fix the output." in updated[-1].content


def test_default_prompted_json_repairer_includes_schema_and_error_hint():
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
    except Exception as exc:  # pragma: no cover - optional dependency
        pytest.skip(f"langchain-core unavailable: {exc}")

    from acty_langchain.repairer import DefaultPromptedJsonRepairer

    repairer = DefaultPromptedJsonRepairer(
        system_instruction="Return JSON.",
        repair_request="Repair it.",
        include_schema_hint=True,
        schema_hint_label="Schema",
        schema_hint_max_chars=10,
    )
    messages = [SystemMessage(content="system")]
    payload = repairer.build_repair_payload(
        raw_text="bad output",
        messages=messages,
        attempt=1,
        schema_json='{"a": 1, "b": 2}',
        error_hint="Hint: missing field",
    )
    assert payload is not None
    updated = payload.get("messages")
    assert isinstance(updated, list)
    assert isinstance(updated[-1], HumanMessage)
    content = updated[-1].content
    assert "Schema:" in content
    assert '{"a": 1' in content
    assert "Hint: missing field" in content
