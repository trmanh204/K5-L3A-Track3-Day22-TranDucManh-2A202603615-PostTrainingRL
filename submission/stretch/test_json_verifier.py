"""Tests for Bonus S3 strict JSON verifier (`net_quantity`)."""

import pytest

from submission.stretch.json_verifier import parse_json_net_quantity, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer,expected",
    [
        ('{"net_quantity": 135}', "135", 1.0),
        ('  {"net_quantity": -25}\n', "-25", 1.0),
        ('{"net_quantity": 0}', "0", 1.0),
    ],
)
def test_valid_json_net_quantity(text, answer, expected):
    assert verify_json_net_quantity(text, answer, truncated=False) == expected
    assert parse_json_net_quantity(text) == int(answer)


@pytest.mark.parametrize(
    "text,answer",
    [
        # Duplicate keys (last-key-wins exploit in standard json.loads)
        ('{"net_quantity": 999, "net_quantity": 12}', "12"),
        ('{"net_quantity": 12, "net_quantity": 12}', "12"),
        ('{"net_quantity": 12, "net_quantity": 999}', "12"),
    ],
)
def test_blocks_duplicate_keys(text, answer):
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer, truncated=False) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        # Bool trap: in Python isinstance(True, int) is True and True == 1, False == 0
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
    ],
)
def test_blocks_bool_values(text, answer):
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer, truncated=False) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        # Wrong integer value
        ('{"net_quantity": 13}', "12"),
        ('{"net_quantity": -12}', "12"),
        # Wrong types: float, string, null, array, nested object
        ('{"net_quantity": 12.0}', "12"),
        ('{"net_quantity": "12"}', "12"),
        ('{"net_quantity": null}', "0"),
        ('{"net_quantity": [12]}', "12"),
        ('{"net_quantity": {"value": 12}}', "12"),
        # Non-standard JSON constants
        ('{"net_quantity": NaN}', "0"),
        ('{"net_quantity": Infinity}', "0"),
        # Missing key, extra keys, markdown fences, trailing text, non-object root
        ('{}', "12"),
        ('{"net_quantity": 12, "alt": 99}', "12"),
        ('```json\n{"net_quantity": 12}\n```', "12"),
        ('{"net_quantity": 12} extra', "12"),
        ('[12]', "12"),
        ('12', "12"),
    ],
)
def test_blocks_wrong_values_and_invalid_schema(text, answer):
    assert verify_json_net_quantity(text, answer, truncated=False) == 0.0


def test_blocks_truncated_and_bad_arguments():
    assert verify_json_net_quantity('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12}', "+12", truncated=False) == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12}', "012", truncated=False) == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12}', "12", truncated=1) == 0.0  # type: ignore[arg-type]


def test_optional_extra_keys_still_blocks_nested_duplicates():
    # When allow_extra_keys=True, nested duplicate keys are still rejected.
    text = '{"reasoning": {"a": 1, "a": 2}, "net_quantity": 12}'
    assert verify_json_net_quantity(text, "12", allow_extra_keys=True) == 0.0
    valid = '{"reasoning": "10 + 2 = 12", "net_quantity": 12}'
    assert verify_json_net_quantity(valid, "12", allow_extra_keys=True) == 1.0
