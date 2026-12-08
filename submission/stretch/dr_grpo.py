"""Bonus S4: Dr. GRPO objective variant (unbiased advantage and constant length scale)."""


def dr_grpo_advantages(rewards: list[float], group_size: int) -> list[float]:
    """Compute Dr. GRPO advantages: A_i = r_i - mean(group) without std division."""
    if group_size < 1 or len(rewards) % group_size != 0:
        raise ValueError("Invalid group_size or rewards length")
    advantages: list[float] = []
    for start in range(0, len(rewards), group_size):
        group = rewards[start : start + group_size]
        mean_g = sum(group) / group_size
        advantages.extend(float(r) - mean_g for r in group)
    return advantages


def dr_grpo_aggregate_loss(
    per_token: list[list[float]], mask: list[list[int]], max_completion_length: int
) -> float:
    """Aggregate masked token losses normalized by (batch_size * max_completion_length)."""
    if max_completion_length <= 0 or len(per_token) != len(mask):
        raise ValueError("Invalid max_completion_length or mismatched shapes")
    if not per_token:
        return 0.0
    total = 0.0
    for row_loss, row_mask in zip(per_token, mask):
        if len(row_loss) != len(row_mask):
            raise ValueError("Row length mismatch")
        total += sum(float(v) for v, m in zip(row_loss, row_mask) if m == 1)
    return total / (len(per_token) * max_completion_length)
