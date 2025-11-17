from sympy import N
import torch
import torch.nn as nn
from .attention import CausalMultiHeadSelfAttention
from .swiglu import SwiGLU
from .rms_norm import RMSNorm

class TransformerBlock(nn.Module):
	def __init__(self, d_model:int, num_heads:int, d_ff:int, theta:float | None = None, token_positions:torch.Tensor | None = None, max_seq_len:int | None = None):
		super().__init__()
		self.attn = CausalMultiHeadSelfAttention(d_model, num_heads, theta, token_positions, max_seq_len)
		self.ln = SwiGLU(d_model, d_ff)
		self.norm1 = RMSNorm(d_model)
		self.norm2 = RMSNorm(d_model)
	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = x + self.attn(self.norm1(x))
		x = x + self.ln(self.norm2(x))
		return x
		