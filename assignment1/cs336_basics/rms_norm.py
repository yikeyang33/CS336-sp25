from einops import rearrange, einsum, repeat, reduce
from numpy import float32
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
	def __init__(self, d_model:int, eps:float = 1e-5, device=None, dtype=None):
		super().__init__()
		self.d_model = d_model
		self.eps = eps
		self.device = device
		self.dtype = dtype
		self.g = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		# (batch_size, sequence_length, d_model) -> (batch_size, sequence_length, d_model)
		in_type = x.dtype
		x = x.to(torch.float32)
		rms = torch.sqrt(reduce(x*x, "... d_model-> ...", "sum") / self.d_model + self.eps)
		rms = repeat(rms, "... -> ... 1")
		normalized_x = x / rms
		result = normalized_x * self.g
		return result.to(in_type)
