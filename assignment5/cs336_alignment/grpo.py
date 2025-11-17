from typing import Callable, Literal
import torch
import numpy as np
from einops import repeat


def compute_group_normalized_rewards(
		reward_fn: Callable[[str, str], dict[str, float]],
		rollout_responses: list[str],
		repeated_ground_truths: list[str],
		group_size: int,
		advantage_eps: float,
		normalize_by_std: bool,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
	roll_out_batch_size = len(repeated_ground_truths)
	i = 0
	raw_rewards = np.zeros((roll_out_batch_size))
	advantages = torch.zeros((roll_out_batch_size))
	metadata: dict[str, float] = {}

	for response, ground_truth in zip(rollout_responses, repeated_ground_truths):
		reward = reward_fn(response, ground_truth)["reward"]
		raw_rewards[i] = reward
		i += 1
		if i % group_size == 0:
			mean = raw_rewards[range(i-group_size, i)].mean()
			std = raw_rewards[range(i-group_size, i)].std(ddof=1)
			for j in range(i - group_size, i):
				advantages[j] = raw_rewards[j] - mean
				if normalize_by_std:
					advantages[j] /= std + advantage_eps
			sum_reward = 0
	return advantages, raw_rewards, metadata

def compute_naive_policy_gradient(
		raw_rewards_or_advantages: torch.Tensor,
		policy_log_probs: torch.Tensor,
) -> torch.Tensor:
	B, S = policy_log_probs.shape
	raw_rewards_or_advantages = repeat(raw_rewards_or_advantages, "B 1 -> B S", S=S)
	return - raw_rewards_or_advantages * policy_log_probs
	
def compute_grpo_clip_loss(
		advantages: torch.Tensor,
		policy_log_probs:torch.Tensor,
		old_log_probs: torch.Tensor,
		cliprange: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
	B, S = policy_log_probs.shape
	advantages = repeat(advantages, "B 1 -> B S", S=S)
	ratios = torch.exp(policy_log_probs - old_log_probs)
	clipped_ratios = torch.clamp(ratios, 1-cliprange, 1+cliprange)

	loss1 = ratios * advantages
	loss2 = clipped_ratios * advantages

	loss = -torch.min(loss1, loss2)
	is_clipped = (loss1 > loss2)

	metadata = {
		"is_clipped": is_clipped,
	}

	return loss, metadata


def compute_policy_gradient_loss(
		policy_log_probs: torch.Tensor,
		loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
		raw_rewards: torch.Tensor | None = None,
		advantages: torch.Tensor | None = None,
		old_log_probs: torch.Tensor | None = None,
		cliprange: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
	loss: torch.Tensor
	metadata: dict[str, torch.Tensor] = {}
	if loss_type == "no_baseline" and raw_rewards is not None:
		loss = compute_naive_policy_gradient(raw_rewards, policy_log_probs) # type: ignore
	elif loss_type == "reinforce_with_baseline" and advantages is not None:
		loss = compute_naive_policy_gradient(advantages, policy_log_probs) # type: ignore
	else:
		loss, metadata = compute_grpo_clip_loss(advantages, policy_log_probs, old_log_probs, cliprange) # type: ignore
	return loss, metadata

def masked_mean(
		tensor: torch.Tensor,
		mask: torch.Tensor,
		dim: int | None = None,
) -> torch.Tensor:
	masked_tensor = tensor * mask
	if dim is None:
		return masked_tensor.sum() / mask.sum()
	else:
		return masked_tensor.sum(dim=dim) / mask.sum(dim=dim)
	
def grpo_microbatch_train_step(
	policy_log_probs: torch.Tensor, 
	response_mask: torch.Tensor, 
	gradient_accumulation_steps: int,
	loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
	raw_rewards: torch.Tensor | None = None,
	advantages: torch.Tensor | None = None, 
	old_log_probs: torch.Tensor | None = None, 
	cliprange: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
	metadata:dict[str, torch.Tensor] = {}

	loss, metadata = compute_policy_gradient_loss(policy_log_probs, loss_type, raw_rewards, advantages, old_log_probs, cliprange)

	loss = masked_mean(loss, response_mask)
	loss /= gradient_accumulation_steps
	loss.backward()

	return loss, metadata