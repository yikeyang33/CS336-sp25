import torch
import torch.nn as nn
from einops import rearrange, repeat
from .rope import RotaryPositionalEmbedding
from .linear import Linear
from .utils import scaled_dot_product_attention

class CausalMultiHeadSelfAttention(nn.Module):
	def __init__(self, d_model:int, num_heads:int,   
			  theta: float | None = None,
			  token_positions: torch.Tensor | None = None,
			  max_seq_len : int | None = None
			  
			  ):
		super().__init__()
		assert d_model % num_heads == 0, 'd_model must be divisible by num_heads'
		self.d_model = d_model
		self.num_heads = num_heads
		self.head_dim = d_model // num_heads
		self.token_positions = token_positions
		self.theta = theta
		self.max_seq_len = max_seq_len

		self.Wq = Linear(d_model, d_model)
		self.Wk = Linear(d_model, d_model)
		self.Wv = Linear(d_model, d_model)
		self.Wo = Linear(d_model, d_model)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		*batch, seq_len , d_in = x.shape
		Q = self.Wq(x)
		K = self.Wk(x)
		V = self.Wv(x)

		# Q, K, V矩阵按头拆分
		Q = rearrange(Q, '... seq_len (num_heads head_dim) -> ... num_heads seq_len head_dim', num_heads=self.num_heads, head_dim=self.head_dim)
		K = rearrange(K, '... seq_len (num_heads head_dim) -> ... num_heads seq_len head_dim', num_heads=self.num_heads, head_dim=self.head_dim)
		V = rearrange(V, '... seq_len (num_heads head_dim) -> ... num_heads seq_len head_dim', num_heads=self.num_heads, head_dim=self.head_dim)

		# 位置编码
		if self.theta is not None and self.max_seq_len is not None:
			rope =  RotaryPositionalEmbedding(
				theta = self.theta,
				d_k= self.head_dim,
				max_seq_len= self.max_seq_len
			)
			Q = rope(Q, self.token_positions)
			K = rope(K, self.token_positions)

		masks = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))

		attn = scaled_dot_product_attention(Q, K, V, masks)
		attn = rearrange(attn, "... h s d -> ... s (h d)")

		output = self.Wo(attn)

		return output

		


		