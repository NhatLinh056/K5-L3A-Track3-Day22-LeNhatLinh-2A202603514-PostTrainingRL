"""Tests for Bonus S3 JSON net_quantity verifier."""

from submission.stretch.json_verifier import verify_json_net_quantity


def test_valid_json_net_quantity():
    assert verify_json_net_quantity('{"net_quantity": 135}', "135") == 1.0
    assert verify_json_net_quantity('  {"reasoning": "48-72", "net_quantity": -24}\n', "-24") == 1.0
    assert verify_json_net_quantity('{"net_quantity": 0}', "0") == 1.0


def test_rejects_duplicate_keys():
    assert verify_json_net_quantity('{"net_quantity": 99, "net_quantity": 135}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135, "net_quantity": 99}', "135") == 0.0


def test_rejects_bool_values():
    assert verify_json_net_quantity('{"net_quantity": true}', "1") == 0.0
    assert verify_json_net_quantity('{"net_quantity": false}', "0") == 0.0


def test_rejects_wrong_values_types_and_truncated():
    assert verify_json_net_quantity('{"net_quantity": 134}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135.0}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": "135"}', "135") == 0.0
    assert verify_json_net_quantity('{"other": 135}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135}', "135", truncated=True) == 0.0
    assert verify_json_net_quantity("not json", "135") == 0.0
