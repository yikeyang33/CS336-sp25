import torch
import torch.nn as nn
from collections.abc import Callable
from typing import Optional
import math

class AdamW(torch.optim.Optimizer):
	def __init__(self, params, lr=1e-1, weight_decay=1, betas=(0.9, 0.999), eps=1e-8):
		if lr < 0:
			raise ValueError(f"Invalid learning rate: {lr}")
		defaults = {"lr": lr, "beta_1": betas[0], "beta_2": betas[1], "weight_decay":weight_decay, "eps":eps}
		super().__init__(params, defaults)
	def step(self, closure: Optional[Callable] = None): #type: ignore
		loss = None if closure is None else closure()
		for group in self.param_groups:
			lr = group['lr']
			beta_1 = group['beta_1']
			beta_2 = group['beta_2']
			weight_decay = group['weight_decay']
			eps = group['eps']

			for p in group['params']:
				if p.grad is None:
					continue
				state = self.state[p]
				if len(state) == 0:
					state['t'] = 0
					state['m'] = torch.zeros_like(p.data)
					state['v'] = torch.zeros_like(p.data)
				m, v = state['m'], state['v']
				state['t'] += 1
				t = state['t']

				g = p.grad.data
				m = beta_1 * m + (1-beta_1) * g
				v = beta_2 * v + (1 - beta_2) * g**2
				alpha = lr * math.sqrt(1 - beta_2 ** t) / (1 -beta_1 ** t)
				p.data -= alpha * m / (torch.sqrt(v) + eps)
				p.data -= lr*weight_decay*p.data

				state['t'] = t
				state['m'] = m
				state['v'] = v
		return loss