import torch
import math
import torch.nn as nn
from einops import einsum
from .linear import Linear
from jaxtyping import Float
from torch import Tensor

def silu(in_features: Float[Tensor, "..."]) -> Float[Tensor, "..."]:
	return in_features * torch.sigmoid(in_features)

class SwiGLU(nn.Module):
	def __init__(self, d_model:int, d_ff:int | None=None, device=None, dtype=None):
		super().__init__()
		self.d_model = d_model
		self.device = device
		self.dtype = dtype
		if d_ff is None:
			d_ff = int(round((8/3)*d_model/64)*64)
		self.d_ff = d_ff

		self.W1 = Linear(d_model, d_ff)
		self.W2 = Linear(d_ff, d_model)
		self.W3 = Linear(d_model, d_ff)
		'''
		self.W1 = nn.Parameter(torch.empty((d_ff, d_model), device=device, dtype=dtype))
		self.W2 = nn.Parameter(torch.empty((d_model, d_ff), device=device, dtype=dtype))
		self.W3 = nn.Parameter(torch.empty((d_ff, d_model), device=device, dtype=dtype))
		sigma = math.sqrt(2/d_ff+d_model)

		nn.init.trunc_normal_(self.W1, 0, -3*sigma, 3*sigma)
		nn.init.trunc_normal_(self.W2, 0, -3*sigma, 3*sigma)
		nn.init.trunc_normal_(self.W3, 0, -3*sigma, 3*sigma)
		'''
	def forward(self, x: torch.Tensor) -> torch.Tensor:
		'''
		# 线性变换
		z1 = einsum(x, self.W1, '... d_model, d_ff d_model -> ... d_ff')  # W1 x
		z3 = einsum(x, self.W3, '... d_model, d_ff d_model -> ... d_ff')  # W3 x
		'''
		z1 = self.W1(x)
		z3 = self.W3(x)
		# siLU
		silu = z1 * torch.sigmoid(z1)
		# GLU
		glu = silu * z3
		'''
		# 最后映射回d_model
		out = einsum(glu, self.W2, '... d_ff, d_model d_ff -> ... d_model')
		'''
		out = self.W2(glu)
		return out
		