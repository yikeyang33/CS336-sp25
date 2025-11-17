import torch
from transformers import PreTrainedTokenizerBase
import torch.nn.functional as F
from einops import einsum, rearrange, reduce
from typing import List

def compute_per_instance_dpo_loss(
        lm: torch.nn.Module,
        lm_ref: torch.nn.Module,
        tokenizer: PreTrainedTokenizerBase,
        beta: float,
        prompt: str,
        response_chosen: str,
        response_rejected: str,
) -> torch.Tensor:
    # tokenzie the prompt and outputs
    chosen_sequence   = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{prompt}\n\n### Response:\n{response_chosen}"""
    rejected_sequence = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{prompt}\n\n### Response:\n{response_rejected}"""
    chosen_sequence += tokenizer.eos_token     # type: ignore
    rejected_sequence += tokenizer.eos_token # type: ignore

    chosen_input_ids = tokenizer.encode(chosen_sequence, return_tensors="pt")
    rejected_input_ids = tokenizer.encode(rejected_sequence, return_tensors="pt")

    with torch.no_grad():
        chosen_logits = lm(chosen_input_ids).logits
        rejected_logits = lm(rejected_input_ids).logits

    chosen_ref_logits = lm_ref(chosen_input_ids).logits
    rejected_ref_logits = lm_ref(rejected_input_ids).logits

    # print(chosen_logits.shape)
    # torch.Size([1, 41, 50257]) batch, seq_len, vocab_size
    # print(chosen_input_ids.shape)
    # torch.Size([1, 41])

    chosen_log_probs = torch.log_softmax(chosen_logits, dim=-1) # shape: [1, 41, 50527]
    rejected_log_probs = torch.log_softmax(rejected_logits, dim=-1)
    chosen_ref_log_probs = torch.log_softmax(chosen_ref_logits, dim=-1)
    rejected_ref_log_probs = torch.log_softmax(rejected_ref_logits, dim=-1)

    # 求解per_instance log概率总和
    chosen_log_prob = _get_log_prob(chosen_log_probs, chosen_input_ids)
    rejected_log_prob = _get_log_prob(rejected_log_probs, rejected_input_ids)
    chosen_ref_log_prob = _get_log_prob(chosen_ref_log_probs, chosen_input_ids)
    rejected_ref_log_prob = _get_log_prob(rejected_ref_log_probs, rejected_input_ids)

    chosen_ratios, rejected_ratios = chosen_log_prob - chosen_ref_log_prob, rejected_log_prob - rejected_ref_log_prob

    dpo_loss = -F.logsigmoid(beta * (chosen_ratios - rejected_ratios))

    return dpo_loss

def _get_log_prob(log_probs: torch.Tensor, input_ids: List[int]):
    # log_probs [1, 41, 50527]
    # input_ids [1, 41]
    log_probs = log_probs[:, :-1, :]
    labels = input_ids[:, 1:]
    
    print(log_probs.shape)
    token_log_probs = log_probs.gather(-1, rearrange(labels, 'batch seq -> batch seq 1'))
    token_log_probs = rearrange(token_log_probs, "batch seq 1 -> batch seq")
    log_prob = reduce(token_log_probs, "batch seq -> batch", "sum")

    return log_prob



    


