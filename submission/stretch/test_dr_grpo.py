"""Hand-worked test cases for Bonus S4 Dr. GRPO objective."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_aggregate_loss


def test_dr_grpo_removes_std_difficulty_bias():
    # Group 1 has high variance [1, 0, 0, 0] (mean=0.25); Group 2 has [1, 0.9, 0.9, 0.9] (mean=0.925).
    # Standard GRPO divides by sample std, inflating small differences in Group 2; Dr. GRPO keeps raw centering.
    rewards = [1.0, 0.0, 0.0, 0.0, 1.0, 0.9, 0.9, 0.9]
    dr_adv = dr_grpo_advantages(rewards, group_size=4)
    assert dr_adv == pytest.approx([0.75, -0.25, -0.25, -0.25, 0.075, -0.025, -0.025, -0.025])
    grpo_adv, _ = group_advantages(rewards, G=4, scale="group")
    assert grpo_adv[4] > dr_adv[4]  # dividing by small std=0.05 inflates adv to ~1.5


def test_dr_grpo_removes_response_length_bias():
    # Two completions: length 1 with token loss -1, length 3 with token losses [1, 1, 1] (all mask=1).
    # GRPO gives ((-1)/1 + (3)/3)/2 = 0.0; DAPO gives (-1 + 3)/4 = 0.5;
    # Dr. GRPO with L_max=4 gives (-1 + 1 + 1 + 1) / (2 * 4) = 2 / 8 = 0.25.
    per_token = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(per_token, mask, max_completion_length=4) == pytest.approx(0.25)
