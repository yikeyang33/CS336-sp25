import torch
import torch.nn as nn
from .embedding import Embedding
from .transformer_block import TransformerBlock
from .rms_norm import RMSNorm
from .linear import Linear
from .utils import softmax

class LanguageModel(nn.Module):
	def __init__(self, vocab_size:int, context_length:int, d_model:int, num_layers:int, num_heads:int, d_ff:int, rope_theta:float):
		super().__init__()
		self.vocab_size = vocab_size
		self.context_length = context_length
		self.d_model = d_model
		self.num_layers = num_layers
		self.num_heads = num_heads
		self.d_ff = d_ff
		self.theta = rope_theta

		self.in_embedding = Embedding(vocab_size, d_model)


		self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                theta=rope_theta,
                max_seq_len=context_length
            )
            for _ in range(num_layers)
        ])

		self.norm = RMSNorm(d_model)
		self.out_embedding = Linear(d_model, vocab_size)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = self.in_embedding(x)
		for block in self.transformer_blocks:
			x = block(x)
		x = self.norm(x)
		x = self.out_embedding(x)
		return x


