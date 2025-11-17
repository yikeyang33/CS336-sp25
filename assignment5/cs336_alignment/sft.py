from email import policy
from transformers import PreTrainedModel, PreTrainedTokenizerBase
import torch
import torch.nn.functional as F
from einops import einsum

def tokenize_prompt_and_output(
		prompt_strs: list[str],
		output_strs: list[str],
		tokenizer: PreTrainedTokenizerBase
) -> dict[str, torch.Tensor]:
	input_ids = []
	response_masks = []
	max_len = -1

	for prompt, output in zip(prompt_strs, output_strs):
		prompt_id = tokenizer.encode(prompt)
		output_id = tokenizer.encode(output)

		combined_id = prompt_id + output_id
		input_ids.append(combined_id)
		mask = [0]*len(prompt_id) + [1] * len(output_id)
		response_masks.append(mask)
		max_len = max(max_len, len(combined_id))


	input_ids_padded = []
	response_masks_padded = []
	for ids, mask in zip(input_ids, response_masks):
		pad_len = max_len - len(ids)
		input_ids_padded.append(ids + [tokenizer.pad_token_id] * pad_len)
		response_masks_padded.append(mask + [0] * pad_len)

	input_ids_tensor = torch.tensor(input_ids_padded, dtype=torch.long)
	labels_tensor = input_ids_tensor[:, 1:]
	input_ids_tensor = input_ids_tensor[:, :-1]
	response_masks_tensor = torch.tensor(response_masks_padded, dtype=torch.bool)[:, 1:]



	return {
		"input_ids": input_ids_tensor,
		"labels": labels_tensor,
		"response_mask": response_masks_tensor
	}

def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
	max_logits, _ = logits.max(dim=-1, keepdim=True)
	logits_stable = logits - max_logits
	exp_logits = torch.exp(logits_stable)
	sum_exp = torch.sum(exp_logits, dim=-1, keepdim=True)
	log_sum_exp = torch.log(sum_exp)
	log_probs = logits_stable - log_sum_exp
	probs = torch.exp(log_probs)
	entropy = -(probs * log_probs).sum(dim=-1)

	return entropy

def get_response_log_probs(
		model: PreTrainedModel,
		input_ids: torch.Tensor,
		labels: torch.Tensor, 
		return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
	logits = model(input_ids).logits # (batch_size, sequence_length, vocab_size)

	log_probs = F.log_softmax(logits, dim=-1)

	B, L, V = log_probs.shape

	one_hot = F.one_hot(labels, num_classes=V).to(dtype=log_probs.dtype)
	token_log_probs = einsum(log_probs, one_hot, "B L V, B L V -> B L")

	result: dict[str, torch.Tensor] = {}

	result["log_probs"] = token_log_probs

	if return_token_entropy:
		result["token_entropy"] = compute_entropy(logits)
	
	return result

def masked_normalize(
		tensor: torch.Tensor,
		mask: torch.Tensor,
		normalize_constant: float,
		dim: int | None = None,
) -> torch.Tensor:
	masked_tensor = tensor * mask
	masked_normalization = torch.sum(masked_tensor, dim=dim)
	masked_normalization /= normalize_constant
	return masked_normalization

def sft_microbatch_train_step(
		policy_log_probs: torch.Tensor,
		response_mask: torch.Tensor,
		gradient_accumulation_steps: int, 
		normalize_constant: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
	batch_size, sequence_length = policy_log_probs.shape
	loss = masked_normalize(policy_log_probs, response_mask, normalize_constant)
	loss = - loss / gradient_accumulation_steps / batch_size
	loss.backward()

	metadata = {
		"num_response_tokens": response_mask.sum(),
	}

	return loss, metadata
