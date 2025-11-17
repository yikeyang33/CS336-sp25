import torch
import torch.nn as nn
from einops import einsum, rearrange 

class RotaryPositionalEmbedding(nn.Module):
	def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
		super().__init__()
		assert d_k % 2 == 0, "dimension of query and key vectors must be even for RoPE"
		self.d_k = d_k
		self.max_seq_len = max_seq_len
		self.device = device

		inv_freq = 1.0 / (theta ** (torch.arange(0, d_k, 2, device=device).float() / d_k))
		t = torch.arange(max_seq_len, device=device).float()

		freqs = einsum(t, inv_freq, 'seq_len, d_k -> seq_len d_k')
		cos = freqs.cos()
		sin = freqs.sin()

		self.register_buffer("cos", cos, persistent=False)
		self.register_buffer("sin", sin, persistent=False)
		self.cos: torch.Tensor
		self.sin: torch.Tensor
	def forward(self, x:torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
		*batch, seq_len, d_k = x.shape
		if token_positions is None:
			# 进行填充 0 ~ seq_len-1
			default_positions = torch.arange(seq_len, device=x.device) 
			token_positions = torch.empty(*batch, seq_len, dtype=torch.long, device=x.device)
			token_positions = token_positions.clone() 
			token_positions[..., :] = default_positions  

		cos = self.cos.to(x.device)[token_positions]
		sin = self.sin.to(x.device)[token_positions]
		x_even = x[...,0::2]
		x_odd = x[..., 1::2]
		rope_x1 = x_even * cos - x_odd * sin
		rope_x2 = x_even * sin + x_odd * cos
		rope_out = torch.empty_like(x)
		rope_out[..., 0::2] = rope_x1
		rope_out[..., 1::2] = rope_x2
		return rope_out

		







