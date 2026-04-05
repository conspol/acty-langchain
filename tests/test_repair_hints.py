import json

from acty_langchain.repair_hints import format_json_parse_error, summarize_validation_errors


def test_summarize_validation_errors_groups_common_types():
    errors = [
        {"loc": ("a",), "type": "missing"},
        {"loc": ("b",), "type": "int_type", "input": "x"},
        {"loc": ("c",), "type": "literal_error", "ctx": {"expected": [1, 2]}, "input": 3},
        {"loc": ("d",), "type": "extra_forbidden", "input": "foo"},
    ]
    hint = summarize_validation_errors(errors)
    assert hint is not None
    assert "Missing fields" in hint
    assert "Type mismatches" in hint
    assert "Enum mismatches" in hint
    assert "Extra fields" in hint


def test_format_json_parse_error_includes_location_and_snippet():
    raw = '{"a": 1, "b": }'
    try:
        json.loads(raw)
    except Exception as exc:  # pragma: no cover - expected
        hint = format_json_parse_error(exc, raw_text=raw)
    else:  # pragma: no cover - defensive
        hint = None
    assert hint is not None
    assert "line" in hint
    assert "column" in hint
    assert "near:" in hint
