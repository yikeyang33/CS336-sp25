from typing import Mapping
import torch
import torch.nn as nn
from einops import rearrange, einsum
import math


class Linear(nn.Module):
    def __init__(self, d_in, d_out, device=None, dtype=None):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.device = device
        self.dtype = dtype
        self.W = nn.Parameter(torch.empty((d_out, d_in), device=device, dtype=dtype))
        sigma = math.sqrt(2/(d_in + d_out))
        nn.init.trunc_normal_(self.W, 0, sigma, -3*sigma, 3*sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, d_in)
        # W: (d_in, d_out)
        return einsum(x, self.W, "... d_in, d_out d_in -> ... d_out")


