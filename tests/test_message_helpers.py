import pytest

langchain_messages = pytest.importorskip("langchain_core.messages")

from acty_langchain import (  # noqa: E402  - optional dependency
    from_acty_messages,
    messages_from_acty_payload,
    messages_to_acty_payload,
    to_acty_messages,
)


def test_messages_roundtrip_preserves_fields() -> None:
    SystemMessage = langchain_messages.SystemMessage
    HumanMessage = langchain_messages.HumanMessage
    AIMessage = langchain_messages.AIMessage
    ToolMessage = langchain_messages.ToolMessage

    msgs = [
        SystemMessage(content="sys", name="system"),
        HumanMessage(content="hi", name="user", additional_kwargs={"x": 1}),
        AIMessage(content="ok", additional_kwargs={"foo": "bar"}, response_metadata={"tokens": 5}),
        ToolMessage(content="tool out", tool_call_id="tool1", artifact={"a": 1}),
    ]

    payload = messages_to_acty_payload(msgs, payload={"exec_id": "chat"})
    assert payload["exec_id"] == "chat"
    serialized = payload["messages"]
    assert all("type" in item and "data" in item for item in serialized)

    roundtrip = messages_from_acty_payload(payload)
    assert isinstance(roundtrip[0], SystemMessage)
    assert isinstance(roundtrip[1], HumanMessage)
    assert isinstance(roundtrip[2], AIMessage)
    assert isinstance(roundtrip[3], ToolMessage)

    assert roundtrip[0].content == "sys"
    assert roundtrip[0].name == "system"
    assert roundtrip[1].additional_kwargs == {"x": 1}
    assert roundtrip[2].response_metadata == {"tokens": 5}
    assert roundtrip[3].tool_call_id == "tool1"
    assert roundtrip[3].artifact == {"a": 1}


def test_helpers_accept_serialized_messages() -> None:
    HumanMessage = langchain_messages.HumanMessage
    messages_to_dict = langchain_messages.messages_to_dict

    msgs = [HumanMessage(content="hello")]
    serialized = messages_to_dict(msgs)

    assert to_acty_messages(serialized) == serialized
    roundtrip = from_acty_messages(serialized)
    assert isinstance(roundtrip[0], HumanMessage)
    assert roundtrip[0].content == "hello"


def test_missing_payload_key_raises() -> None:
    with pytest.raises(KeyError, match="messages"):
        messages_from_acty_payload({"other": []})
