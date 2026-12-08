"""Bonus S3: Strict verifier for JSON completions containing `net_quantity`.

Rejects duplicate keys (including nested objects), Python bool traps
(`True == 1`, `False == 0`), floats/strings/nulls, extra keys, markdown
wrappers, NaN/Infinity constants, and truncated completions.
"""

import json
import re

_CANON_INT = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def parse_json_net_quantity(text: str, *, allow_extra_keys: bool = False) -> int | None:
    """Parse a strict JSON object with integer field `net_quantity`.

    Returns the integer value if valid, or None otherwise.
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        return None
    try:
        payload = json.loads(
            stripped,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, ValueError, TypeError):
        return None

    if not isinstance(payload, dict) or "net_quantity" not in payload:
        return None
    if not allow_extra_keys and set(payload.keys()) != {"net_quantity"}:
        return None

    value = payload["net_quantity"]
    # Explicit `type(value) is int` blocks bool (`isinstance(True, int) == True`) and float.
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(
    text: str,
    answer: str,
    truncated: bool = False,
    *,
    allow_extra_keys: bool = False,
) -> float:
    """Strict RLVR verifier for JSON `{"net_quantity": <int>}` completions."""
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or _CANON_INT.fullmatch(answer) is None:
        return 0.0
    value = parse_json_net_quantity(text, allow_extra_keys=allow_extra_keys)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0
