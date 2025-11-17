from collections.abc import Iterable
import torch
import torch.nn
from torch import Tensor
from einops import einsum
from jaxtyping import Float, Int
import math
import numpy as np
import numpy.typing as npt
import os
import typing

def softmax(x:torch.Tensor, dim:int) -> torch.Tensor:
    x_max = torch.max(x, dim=dim, keepdim=True).values
    x_stable = x - x_max
    exp_x = torch.exp(x_stable)
    sum_exp = torch.sum(exp_x, dim=dim, keepdim=True)
    softmax_x = exp_x / sum_exp

    return softmax_x


def scaled_dot_product_attention(
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: torch.Tensor | None = None
	) -> torch.Tensor:
    d_k = Q.shape[-1]
    scores = einsum(Q, K, "... queries d_k, ... keys d_k -> ... queries keys") / (d_k ** 0.5)
    if mask is not None:
        scores = scores.masked_fill(~mask, float('-inf'))
    attn = softmax(scores, dim=-1)
    output = einsum(attn, V, "... queries keys, ... keys d_v -> ... queries d_v")
    return output
	
def cross_entropy(
    inputs: Float[Tensor, "... vocab_size"], targets: Int[Tensor, "..."]
) -> Float[Tensor, ""]:
    inputs_max = torch.max(inputs, dim=-1, keepdim=True).values
    inputs_stable = inputs - inputs_max
    #log_sum_exp
    exp_x = torch.exp(inputs_stable)
    sum_exp = torch.sum(exp_x, dim=-1, keepdim=True)
    log_sum_exp = torch.log(sum_exp).squeeze(-1)
    targets_onehot = torch.zeros_like(inputs).scatter(-1, targets.unsqueeze(-1), 1.0)
    gathered = einsum(inputs_stable, targets_onehot, "... vocab_size, ... vocab_size -> ...")
    losses = - (gathered - log_sum_exp)
    loss = torch.mean(losses)
    return loss
    
def learning_rate_schedule(it: int, max_learning_rate: float, min_learning_rate: float, warmup_iters: int, cosine_cycle_iters: int):
    alpha_t: float
    if it < warmup_iters:
        alpha_t = it / warmup_iters * max_learning_rate
    elif it <= cosine_cycle_iters:
        alpha_t = min_learning_rate + 1/2 * (1 + math.cos((it - warmup_iters)/(warmup_iters - cosine_cycle_iters) * math.pi)) * (max_learning_rate - min_learning_rate)
    else:
        alpha_t = min_learning_rate
    return alpha_t

def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    eps = 1e-6
    p_grads = [p.grad.view(-1) for p in parameters if p.grad is not None]
    flat_grads = torch.cat(p_grads)
    total_norm = torch.norm(flat_grads, p=2)
    if total_norm >= max_l2_norm:
        clip_coef = max_l2_norm / (total_norm + eps)
        for p in parameters:
            if p.grad is not None:
                p.grad.data *= clip_coef

def data_loading(
        dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(dataset)
    if n <= context_length:
        raise ValueError("Dataset is too small for the given context length.")
    
    start_indices = np.random.randint(0, n - context_length, size=batch_size)

    x_batch = np.zeros((batch_size, context_length), dtype=np.int16)
    y_batch = np.zeros((batch_size, context_length), dtype=np.int16)

    for i, start in enumerate(start_indices):
        x_batch[i] = dataset[start : start + context_length]
        y_batch[i] = dataset[start + 1 : start + context_length + 1]

    x_batch_tensor = torch.tensor(x_batch, dtype=torch.long, device=device)
    y_batch_tensor = torch.tensor(y_batch, dtype=torch.long, device=device)

    return x_batch_tensor, y_batch_tensor


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, iteration: int, out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]):
    checkpoint = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "iteration": iteration
    }
    torch.save(checkpoint, out)

def load_checkpoint(src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
                    model: torch.nn.Module, 
                    optimizer: torch.optim.Optimizer):
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    iteration = checkpoint["iteration"]
    return iteration
