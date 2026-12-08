"""Hand-worked numerical tests for Bonus S4 objective variants (Dr. GRPO & GSPO)."""

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages
from submission.stretch.objective_variants import dr_grpo_loss, gspo_sequence_loss


def test_dr_grpo_hand_worked_example_and_length_bias_contrast():
    # Two completions in one group (G=2):
    #   Completion 0 (correct, short len=1): r=1.0, ratio=[1.25]
    #   Completion 1 (wrong,   long  len=3): r=0.0, ratio=[1.0, 1.0, 1.0]
    ratios = [[1.25], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    rewards = [1.0, 0.0]

    # Dr. GRPO: A = [+0.5, -0.5]; token losses = [[-0.6], [0.5, 0.5, 0.5]]
    # Sum = +0.90; divide by B * L_max = 2 * 4 = 8 -> +0.1125
    loss, advs = dr_grpo_loss(ratios, mask, rewards, G=2, max_completion_length=4, eps_low=0.2, eps_high=0.2)
    assert advs == pytest.approx([0.5, -0.5])
    assert loss == pytest.approx(0.90 / 8.0)

    # Contrast with standard GRPO per-sequence averaging (same scale='none' advantages):
    # Seq 0 mean = -0.60 / 1 = -0.60; Seq 1 mean = 1.50 / 3 = +0.50 -> batch mean = -0.05
    per_tok = [[clipped_token_loss(r, a, 0.2, 0.2) for r in row] for row, a in zip(ratios, advs)]
    grpo_loss = aggregate_loss(per_tok, mask, "grpo")
    assert grpo_loss == pytest.approx(-0.05)
    assert loss > grpo_loss, "Dr. GRPO penalizes long wrong completions proportionally to length."


def test_dr_grpo_removes_difficulty_bias_across_groups():
    # Group A (std small): [0.9, 1.0, 1.0, 1.0] -> std ~ 0.05 -> standard GRPO explodes advantage
    # Group B (std large): [0.0, 0.0, 1.0, 1.0] -> std ~ 0.577
    rewards = [0.9, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    grpo_adv, _ = group_advantages(rewards, G=4, scale="group")
    _, dr_adv = dr_grpo_loss([[1.0]] * 8, [[1]] * 8, rewards, G=4, max_completion_length=1)

    # In standard GRPO, the minor 0.1-reward dip in Group A has larger |adv| than a full 1.0 error in Group B!
    assert abs(grpo_adv[0]) > abs(grpo_adv[4])
    # In Dr. GRPO (scale='none'), |adv| scales linearly with true reward gap: 0.075 < 0.5
    assert dr_adv[0] == pytest.approx(-0.075)
    assert dr_adv[4] == pytest.approx(-0.5)
    assert abs(dr_adv[0]) < abs(dr_adv[4])


def test_gspo_hand_worked_example_and_masking():
    # Seq 0: [0.5, 2.0] (both masked=1) -> geometric mean s_0 = sqrt(0.5 * 2.0) = 1.0 -> L_0 = -1.0
    # Seq 1: [1.44, 1.0, 9.99] (last token masked=0) -> s_1 = sqrt(1.44) = 1.2 -> L_1 = -1.2
    ratios = [[0.5, 2.0], [1.44, 1.0, 9.99]]
    mask = [[1, 1], [1, 1, 0]]
    advs = [1.0, 1.0]

    loss, seq_ratios = gspo_sequence_loss(ratios, mask, advs, eps_low=0.2, eps_high=0.2)
    assert seq_ratios == pytest.approx([1.0, 1.2])
    assert loss == pytest.approx(-1.1)


def test_gspo_clip_higher_and_negative_advantage():
    # Seq 0: ratios=[1.25, 1.25], adv=+1.0 -> s_0=1.25; with eps_high=0.28 unclipped -> L_0=-1.25
    # Seq 1: ratios=[0.75, 0.75], adv=-1.0 -> s_1=0.75; clipped at 1-0.2=0.8 -> -min(-0.75, -0.8) = +0.8
    loss, seq_ratios = gspo_sequence_loss(
        [[1.25, 1.25], [0.75, 0.75]],
        [[1, 1], [1, 1]],
        [1.0, -1.0],
        eps_low=0.2,
        eps_high=0.28,
    )
    assert seq_ratios == pytest.approx([1.25, 0.75])
    assert loss == pytest.approx((-1.25 + 0.8) / 2.0)


def test_gspo_rejects_nonpositive_masked_ratio():
    with pytest.raises(ValueError):
        gspo_sequence_loss([[0.0, 1.0]], [[1, 1]], [1.0])
