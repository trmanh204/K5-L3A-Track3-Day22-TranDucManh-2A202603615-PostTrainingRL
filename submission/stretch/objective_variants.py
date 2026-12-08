"""Bonus S4: Objective variants beyond GRPO/DAPO (Dr. GRPO and GSPO).

Implements two literature RLVR objective variants in pure Python stdlib
with exact analytical hand-worked examples verified in `test_objective_variants.py`:

1. Dr. GRPO (Liu et al., 2025, "Understanding R1-Zero-Like Training"):
   - Removes per-group std division in advantage: A_i = r_i - mean(r_group)
     to eliminate question-level difficulty bias (easy/hard groups with tiny std
     otherwise receive disproportionately huge advantages).
   - Replaces per-sequence length normalization 1/|o_i| with a fixed constant
     max_completion_length L_max:
         L_dr_grpo = (1 / (B * L_max)) * sum_{i=1..B} sum_{t in mask_i} l_{i,t}
     so long wrong responses are not rewarded via smaller negative gradient per token.

2. GSPO (Zheng et al., 2025, "Group Sequence Policy Optimization"):
   - Computes a sequence-level geometric-mean importance ratio:
         s_i = exp( (1 / |o_i|) * sum_{t in mask_i} log(ratio_{i,t}) )
     and clips at the sequence level:
         L_i = -min(s_i * A_i, clip(s_i, 1 - eps_low, 1 + eps_high) * A_i)
     avoiding high-variance per-token ratio noise on long completions.
"""

import math

from rlvr.objectives import clipped_token_loss, group_advantages


def _is_finite(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def dr_grpo_loss(
    ratios: list[list[float]],
    mask: list[list[int]],
    rewards: list[float],
    G: int,
    max_completion_length: int,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> tuple[float, list[float]]:
    """Compute Dr. GRPO batch loss and unnormalized advantages (scale='none').

    Hand-worked example (verified in tests):
      rewards = [1.0, 0.0], G = 2, max_completion_length = 4, eps_low = eps_high = 0.2
      -> advantages = [+0.5, -0.5]  (no division by sample std = 0.7071)
      Completion 0 (correct, len=1): ratios=[1.25], mask=[1]
         clipped_token_loss(1.25, +0.5, 0.2, 0.2) = -min(0.625, 0.60) = -0.60
      Completion 1 (wrong,   len=3): ratios=[1.0, 1.0, 1.0], mask=[1, 1, 1]
         each token loss = -min(-0.5, -0.5) = +0.50 -> sum = +1.50
      Total masked loss = -0.60 + 1.50 = +0.90
      Dr. GRPO loss = 0.90 / (2 * 4) = 0.1125
      (Compare standard GRPO with scale='none': (-0.60/1 + 1.50/3)/2 = -0.05,
       which shrinks the penalty per token of the longer wrong completion by 3x.)
    """
    if type(max_completion_length) is not int or max_completion_length < 1:
        raise ValueError("max_completion_length phải là int dương.")
    if not isinstance(ratios, list) or not isinstance(mask, list) or len(ratios) != len(mask) or len(ratios) != len(rewards):
        raise ValueError("ratios, mask và rewards phải cùng số lượng completion.")

    advantages, _ = group_advantages(rewards, G, scale="none")
    if not ratios:
        return 0.0, []

    total_loss = 0.0
    for row_ratios, row_mask, adv in zip(ratios, mask, advantages, strict=True):
        if not isinstance(row_ratios, list) or not isinstance(row_mask, list) or len(row_ratios) != len(row_mask):
            raise ValueError("Mỗi completion phải có ratios và mask cùng độ dài.")
        for ratio, m in zip(row_ratios, row_mask, strict=True):
            if type(m) is not int or m not in (0, 1):
                raise ValueError("Mask phải là int 0 hoặc 1.")
            if m == 1:
                total_loss += clipped_token_loss(ratio, adv, eps_low=eps_low, eps_high=eps_high)

    return float(total_loss / (len(ratios) * max_completion_length)), advantages


def gspo_sequence_loss(
    ratios: list[list[float]],
    mask: list[list[int]],
    advantages: list[float],
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> tuple[float, list[float]]:
    """Compute GSPO sequence-level importance-sampling loss and sequence ratios s_i.

    Hand-worked example (verified in tests):
      Completion 0: ratios=[0.5, 2.0], mask=[1, 1], adv=+1.0, eps_low=eps_high=0.2
         geo-mean ratio s_0 = exp((ln(0.5) + ln(2.0)) / 2) = exp(0) = 1.0
         L_0 = -min(1.0 * 1.0, 1.0 * 1.0) = -1.0
      Completion 1: ratios=[1.44, 1.0, 9.99], mask=[1, 1, 0], adv=+1.0, eps_low=0.2, eps_high=0.2
         masked ratios = [1.44, 1.0] -> s_1 = sqrt(1.44 * 1.0) = 1.2
         L_1 = -min(1.2 * 1.0, 1.2 * 1.0) = -1.2
      Batch GSPO loss = (-1.0 + -1.2) / 2 = -1.1
    """
    if not isinstance(ratios, list) or not isinstance(mask, list) or not isinstance(advantages, list):
        raise ValueError("ratios, mask, advantages phải là list.")
    if not (len(ratios) == len(mask) == len(advantages)):
        raise ValueError("ratios, mask và advantages phải cùng độ dài.")
    if not _is_finite(eps_low) or eps_low < 0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    hi = float(eps_low) if eps_high is None else float(eps_high)
    if eps_high is not None and (not _is_finite(eps_high) or eps_high < 0):
        raise ValueError("eps_high phải là số hữu hạn không âm hoặc None.")

    if not ratios:
        return 0.0, []

    seq_ratios: list[float] = []
    seq_losses: list[float] = []
    for row_ratios, row_mask, adv in zip(ratios, mask, advantages, strict=True):
        if not isinstance(row_ratios, list) or not isinstance(row_mask, list) or len(row_ratios) != len(row_mask):
            raise ValueError("Mỗi completion phải có ratios và mask cùng độ dài.")
        if not _is_finite(adv):
            raise ValueError("Advantage phải là số hữu hạn.")
        log_sum = 0.0
        count = 0
        for ratio, m in zip(row_ratios, row_mask, strict=True):
            if type(m) is not int or m not in (0, 1):
                raise ValueError("Mask phải là int 0 hoặc 1.")
            if not _is_finite(ratio) or ratio < 0:
                raise ValueError("Ratio phải là số hữu hạn không âm.")
            if m == 1:
                if ratio <= 0:
                    raise ValueError("GSPO yêu cầu ratio dương trên token có mask=1.")
                log_sum += math.log(float(ratio))
                count += 1
        if count == 0:
            seq_ratios.append(1.0)
            seq_losses.append(0.0)
        else:
            s_i = math.exp(log_sum / count)
            seq_ratios.append(s_i)
            seq_losses.append(clipped_token_loss(s_i, float(adv), eps_low=eps_low, eps_high=hi))

    return float(sum(seq_losses) / len(seq_losses)), seq_ratios
