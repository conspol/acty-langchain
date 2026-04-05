"""English-only repair hint helpers (Pydantic-free)."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

_MAX_ITEMS = 5
_MAX_CHARS = 500
_MAX_VALUE_CHARS = 80

_ENUM_ERROR_TYPES = {"literal_error", "enum", "enum_error", "enum_values"}
_CONSTRAINT_ERROR_TYPES = {
    "string_too_short",
    "string_too_long",
    "too_short",
    "too_long",
    "greater_than",
    "greater_than_equal",
    "less_than",
    "less_than_equal",
    "multiple_of",
    "finite_number",
    "string_pattern_mismatch",
    "bytes_too_short",
    "bytes_too_long",
    "byte_size",
    "decimal_max_digits",
    "decimal_max_places",
    "decimal_whole_digits",
    "date_too_early",
    "date_too_late",
    "datetime_too_early",
    "datetime_too_late",
}
_FORMAT_ERROR_TYPES = {
    "date_parsing",
    "datetime_parsing",
    "time_parsing",
    "duration_parsing",
    "uuid_parsing",
    "url_parsing",
    "email_parsing",
    "ip_any_address",
    "ip_v4_address",
    "ip_v6_address",
    "json_invalid",
    "json_type",
}
_TYPE_ERROR_TYPES = {
    "string_type",
    "bytes_type",
    "bytes_parsing",
    "int_type",
    "int_parsing",
    "float_type",
    "float_parsing",
    "bool_type",
    "bool_parsing",
    "list_type",
    "set_type",
    "tuple_type",
    "dict_type",
    "mapping_type",
    "model_type",
    "dataclass_type",
}
_TYPE_NAME_BY_ERROR = {
    "string_type": "string",
    "bytes_type": "bytes",
    "bytes_parsing": "bytes",
    "int_type": "integer",
    "int_parsing": "integer",
    "float_type": "number",
    "float_parsing": "number",
    "bool_type": "boolean",
    "bool_parsing": "boolean",
    "list_type": "list",
    "set_type": "set",
    "tuple_type": "tuple",
    "dict_type": "object",
    "mapping_type": "object",
    "model_type": "object",
    "dataclass_type": "object",
    "date_parsing": "date",
    "datetime_parsing": "datetime",
    "time_parsing": "time",
    "duration_parsing": "duration",
    "uuid_parsing": "uuid",
    "url_parsing": "url",
    "email_parsing": "email",
}

_DEFAULT_LABELS: dict[str, str] = {
    "root": "root",
    "more_suffix": "... and {count} more",
    "missing_fields": "Missing fields",
    "type_mismatches": "Type mismatches",
    "enum_mismatches": "Enum mismatches",
    "extra_fields": "Extra fields",
    "constraint_violations": "Constraint violations",
    "union_mismatches": "Union mismatches",
    "format_errors": "Format errors",
    "other_issues": "Other issues",
    "allowed_values": "allowed values",
    "expected": "expected",
    "min_length": "min length",
    "max_length": "max length",
    "min_items": "min items",
    "max_items": "max items",
    "must_match_pattern": "must match pattern",
    "multiple_of": "multiple of",
    "finite_number": "must be finite",
    "union_tag_missing": "missing discriminator tag",
    "union_tag_invalid": "invalid discriminator tag",
    "union_no_match": "no union branch matched",
    "expected_one_of": "expected one of",
    "json_parse_error": "JSON parse error",
}


def summarize_validation_errors(
    errors: Sequence[Mapping[str, Any]],
    *,
    labels: Mapping[str, str] | None = None,
) -> str | None:
    if not errors:
        return None
    label_map = dict(_DEFAULT_LABELS)
    if labels:
        label_map.update(labels)

    missing: list[str] = []
    type_mismatches: list[str] = []
    enum_mismatches: list[str] = []
    extra_fields: list[str] = []
    constraints: list[str] = []
    union_issues: list[str] = []
    format_issues: list[str] = []
    other: list[str] = []

    for item in errors:
        error_type = str(item.get("type") or "")
        ctx = item.get("ctx")
        if not isinstance(ctx, Mapping):
            ctx = {}
        input_value = item.get("input")
        value_hint = _format_got_value(input_value)
        loc = _format_error_loc(item.get("loc"), label_map["root"])
        msg = str(item.get("msg") or "")

        if error_type == "missing":
            missing.append(loc)
            continue
        if error_type == "extra_forbidden":
            if value_hint:
                extra_fields.append(f"{loc} got {value_hint}")
            else:
                extra_fields.append(loc)
            continue
        if error_type.startswith("union_") or error_type == "union":
            union_issues.append(_format_union_error(loc, error_type, ctx, label_map))
            continue
        if error_type in _ENUM_ERROR_TYPES or error_type.startswith("literal_") or error_type.startswith("enum_"):
            expected = ctx.get("expected") or ctx.get("allowed_values") or ctx.get("permitted")
            if isinstance(expected, (list, tuple, set)):
                expected = ", ".join(str(value) for value in expected)
            if expected:
                if value_hint:
                    enum_mismatches.append(
                        f"{loc} got {value_hint}; {label_map['allowed_values']}: {expected}"
                    )
                else:
                    enum_mismatches.append(f"{loc} {label_map['allowed_values']}: {expected}")
            elif msg:
                if value_hint:
                    enum_mismatches.append(f"{loc} got {value_hint}: {msg}")
                else:
                    enum_mismatches.append(f"{loc}: {msg}")
            else:
                enum_mismatches.append(loc)
            continue
        if error_type in _CONSTRAINT_ERROR_TYPES:
            constraint = _format_constraint_error(loc, error_type, ctx, label_map)
            if value_hint:
                constraints.append(f"{loc} got {value_hint} ({constraint})")
            else:
                constraints.append(constraint)
            continue
        if error_type in _FORMAT_ERROR_TYPES:
            expected_type = _expected_type_from_error(error_type)
            if expected_type:
                if value_hint:
                    format_issues.append(
                        f"{loc} got {value_hint} {label_map['expected']} {expected_type}"
                    )
                else:
                    format_issues.append(f"{loc} {label_map['expected']} {expected_type}")
            elif msg:
                if value_hint:
                    format_issues.append(f"{loc} got {value_hint}: {msg}")
                else:
                    format_issues.append(f"{loc}: {msg}")
            else:
                format_issues.append(loc)
            continue
        if error_type in _TYPE_ERROR_TYPES or error_type.endswith("_type") or error_type.endswith("_parsing"):
            expected_type = _expected_type_from_error(error_type)
            if expected_type:
                if value_hint:
                    type_mismatches.append(
                        f"{loc} got {value_hint} {label_map['expected']} {expected_type}"
                    )
                else:
                    type_mismatches.append(f"{loc} {label_map['expected']} {expected_type}")
            elif msg:
                if value_hint:
                    type_mismatches.append(f"{loc} got {value_hint}: {msg}")
                else:
                    type_mismatches.append(f"{loc}: {msg}")
            else:
                type_mismatches.append(loc)
            continue
        if msg:
            other.append(f"{loc}: {msg}")
        else:
            other.append(loc)

    sections: list[str] = []
    missing = _truncate_items(missing, _MAX_ITEMS, label_map["more_suffix"])
    type_mismatches = _truncate_items(type_mismatches, _MAX_ITEMS, label_map["more_suffix"])
    enum_mismatches = _truncate_items(enum_mismatches, _MAX_ITEMS, label_map["more_suffix"])
    extra_fields = _truncate_items(extra_fields, _MAX_ITEMS, label_map["more_suffix"])
    constraints = _truncate_items(constraints, _MAX_ITEMS, label_map["more_suffix"])
    union_issues = _truncate_items(union_issues, _MAX_ITEMS, label_map["more_suffix"])
    format_issues = _truncate_items(format_issues, _MAX_ITEMS, label_map["more_suffix"])
    other = _truncate_items(other, _MAX_ITEMS, label_map["more_suffix"])

    if missing:
        sections.append(f"{label_map['missing_fields']}: {', '.join(missing)}")
    if type_mismatches:
        sections.append(f"{label_map['type_mismatches']}: {', '.join(type_mismatches)}")
    if enum_mismatches:
        sections.append(f"{label_map['enum_mismatches']}: {', '.join(enum_mismatches)}")
    if extra_fields:
        sections.append(f"{label_map['extra_fields']}: {', '.join(extra_fields)}")
    if constraints:
        sections.append(f"{label_map['constraint_violations']}: {', '.join(constraints)}")
    if union_issues:
        sections.append(f"{label_map['union_mismatches']}: {', '.join(union_issues)}")
    if format_issues:
        sections.append(f"{label_map['format_errors']}: {', '.join(format_issues)}")
    if other:
        sections.append(f"{label_map['other_issues']}: {', '.join(other)}")

    if not sections:
        return None
    hint = ". ".join(sections)
    if len(hint) > _MAX_CHARS:
        hint = hint[: _MAX_CHARS - 3] + "..."
    return hint


def format_json_parse_error(exc: Exception, raw_text: str | None = None) -> str | None:
    if isinstance(exc, json.JSONDecodeError):
        parts: list[str] = []
        if exc.msg:
            parts.append(exc.msg)
        if exc.lineno and exc.colno:
            parts.append(f"line {exc.lineno} column {exc.colno}")
        snippet = None
        if raw_text is not None and exc.pos is not None:
            start = max(0, exc.pos - 40)
            end = min(len(raw_text), exc.pos + 40)
            snippet = raw_text[start:end].replace("\n", " ").strip()
        if snippet:
            parts.append(f"near: {snippet!r}")
        return "; ".join(parts) if parts else None
    message = str(exc) if exc else ""
    return message or None


def _format_error_loc(loc: Any, root_label: str) -> str:
    if not isinstance(loc, (list, tuple)) or not loc:
        return root_label
    has_field = any(isinstance(item, str) for item in loc)
    parts: list[str] = []
    for item in loc:
        if isinstance(item, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{item}]"
            else:
                parts.append(f"[{item}]")
        else:
            parts.append(str(item))
    path = ".".join(parts) if parts else root_label
    if has_field:
        return f"\"{path}\" field"
    return path


def _truncate_items(items: list[str], max_items: int, more_suffix: str) -> list[str]:
    if max_items <= 0 or len(items) <= max_items:
        return items
    extra = len(items) - max_items
    trimmed = items[:max_items]
    trimmed.append(more_suffix.format(count=extra))
    return trimmed


def _expected_type_from_error(error_type: str) -> str | None:
    key = _TYPE_NAME_BY_ERROR.get(error_type)
    if key is None:
        if error_type.endswith("_type"):
            key = error_type[: -len("_type")]
        elif error_type.endswith("_parsing"):
            key = error_type[: -len("_parsing")]
    if not key:
        return None
    return str(key)


def _format_got_value(value: Any) -> str | None:
    if value is None:
        return None
    try:
        rendered = json.dumps(value, ensure_ascii=True)
    except Exception:
        rendered = repr(value)
    if len(rendered) > _MAX_VALUE_CHARS:
        rendered = rendered[: _MAX_VALUE_CHARS - 3] + "..."
    return rendered


def _format_constraint_error(
    loc: str,
    error_type: str,
    ctx: Mapping[str, Any],
    labels: Mapping[str, str],
) -> str:
    if error_type in {"string_too_short", "too_short", "bytes_too_short"}:
        if "min_length" in ctx:
            return f"{loc} {labels['min_length']}: {ctx['min_length']}"
        if "min_items" in ctx:
            return f"{loc} {labels['min_items']}: {ctx['min_items']}"
    if error_type in {"string_too_long", "too_long", "bytes_too_long"}:
        if "max_length" in ctx:
            return f"{loc} {labels['max_length']}: {ctx['max_length']}"
        if "max_items" in ctx:
            return f"{loc} {labels['max_items']}: {ctx['max_items']}"
    if error_type == "string_pattern_mismatch":
        pattern = ctx.get("pattern")
        if pattern:
            return f"{loc} {labels['must_match_pattern']}: {pattern}"
    if error_type == "greater_than" and "gt" in ctx:
        return f"{loc} > {ctx['gt']}"
    if error_type == "greater_than_equal" and "ge" in ctx:
        return f"{loc} >= {ctx['ge']}"
    if error_type == "less_than" and "lt" in ctx:
        return f"{loc} < {ctx['lt']}"
    if error_type == "less_than_equal" and "le" in ctx:
        return f"{loc} <= {ctx['le']}"
    if error_type == "multiple_of" and "multiple_of" in ctx:
        return f"{loc} {labels['multiple_of']}: {ctx['multiple_of']}"
    if error_type == "finite_number":
        return f"{loc} {labels['finite_number']}"
    message = ctx.get("error") or ""
    return f"{loc}: {message}".rstrip(": ").strip() or loc


def _format_union_error(
    loc: str,
    error_type: str,
    ctx: Mapping[str, Any],
    labels: Mapping[str, str],
) -> str:
    expected_tags = ctx.get("expected_tags") or ctx.get("expected")
    if isinstance(expected_tags, (list, tuple, set)):
        expected_tags = ", ".join(str(tag) for tag in expected_tags)
    if error_type == "union_tag_not_found":
        detail = labels["union_tag_missing"]
    elif error_type == "union_tag_invalid":
        detail = labels["union_tag_invalid"]
    else:
        detail = labels["union_no_match"]
    if expected_tags:
        return f"{loc} {detail} ({labels['expected_one_of']} {expected_tags})"
    return f"{loc} {detail}"


__all__ = [
    "format_json_parse_error",
    "summarize_validation_errors",
]
