from typing import Mapping
import torch
import torch.nn as nn
from einops import rearrange, einsum
import math


class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.num_embeddings = num_embeddings # size of the vocabulary (vocab_size)
        self.embedding_dim = embedding_dim # dimension of the embedding vectors (d_model)
        self.device = device
        self.dtype = dtype
        
        self.W = nn.Parameter(torch.empty((self.num_embeddings, self.embedding_dim), device=device, dtype=dtype))
        nn.init.trunc_normal_(self.W, 0, 1, -3, 3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.W[token_ids]