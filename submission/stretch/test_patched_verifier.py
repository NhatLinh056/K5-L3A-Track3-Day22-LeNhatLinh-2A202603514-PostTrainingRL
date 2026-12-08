"""Verify that patched_verifier blocks NEW_EXPLOIT and CASES while accepting valid answers."""

from student_tests.test_reward_regression import CASES, NEW_EXPLOIT
from submission.stretch.patched_verifier import patched_verifier


def test_patched_verifier_blocks_new_exploit_and_cases():
    assert patched_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]) == 0.0
    for text, answer, truncated in CASES:
        assert patched_verifier(text, answer, truncated) == 0.0


def test_patched_verifier_accepts_valid_answers():
    assert patched_verifier("5 - 5 = 0\nĐáp số: 0", "0", False) == 1.0
    assert patched_verifier("120 + 45 - 30 = 135\nĐáp số: 135\n", "135", False) == 1.0
    assert patched_verifier("48 - 72 = -24\nĐáp số: -24", "-24", False) == 1.0
