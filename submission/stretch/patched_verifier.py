"""R6.2 demonstration: patched verifier replacing weak_verifier heuristics."""

import re

_STRICT_FINAL_RE = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)", re.ASCII)


def patched_verifier(text: str, answer: str, truncated: bool = False) -> float:
    """Patched replacement for weak_verifier enforcing single C1 final line and C0 integer."""
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or not re.fullmatch(r"0|-?[1-9][0-9]*", answer, re.ASCII):
        return 0.0
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines or sum(1 for line in lines if line.lstrip().startswith("Đáp số:")) != 1:
        return 0.0
    match = _STRICT_FINAL_RE.fullmatch(lines[-1])
    if match is None:
        return 0.0
    return 1.0 if match.group(1) == answer else 0.0
