"""Bonus S3: Strict JSON output verifier for the `net_quantity` field."""

import json


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Verify JSON completion containing an exact integer `net_quantity` field.

    Rejects duplicate keys, bool values, floats/strings, non-object JSON,
    extra trailing text, and truncated completions.
    """
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated:
        return 0.0
    try:
        expected = int(answer)
    except ValueError:
        return 0.0
    if str(expected) != answer:
        return 0.0
    try:
        parsed = json.loads(text.strip(), object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError):
        return 0.0
    if not isinstance(parsed, dict) or "net_quantity" not in parsed:
        return 0.0
    val = parsed["net_quantity"]
    if type(val) is not int:
        return 0.0
    return 1.0 if val == expected else 0.0
