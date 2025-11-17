from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import cross_entropy
import numpy as np
import argparse
import torch
import timeit
import torch.cuda.nvtx as nvtx

def select_free_gpu(min_free_mem=2000) -> torch.device:
    """选择显存最充足的 GPU，如果都不够则返回 CPU"""
    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        return torch.device("cpu")

    import subprocess
    free_mem_list = []

    for i in range(n_gpus):
        result = subprocess.check_output(
            f"nvidia-smi --id={i} --query-gpu=memory.free --format=csv,noheader,nounits",
            shell=True
        )
        free_mem = int(result.decode("utf-8").strip())
        free_mem_list.append(free_mem)

    for i, mem in enumerate(free_mem_list):
        if mem > min_free_mem:
            return torch.device(f"cuda:{i}")

    return torch.device("cpu")

def create_batch(batch_size: int, context_length: int, vocab_size: int, device: torch.device):
    x_train = torch.randint(low=0, high=vocab_size-1, size=(batch_size, context_length), device=device, dtype=torch.long)
    y_train = torch.randint(low=0, high=vocab_size-1, size=(batch_size, context_length), device=device, dtype=torch.long)
    return x_train, y_train


def main():
	parser = argparse.ArgumentParser(description="Benchmarking forward/backward passes")
	parser.add_argument("--vocab_size", type=int, default=10000, help="size of vocabulary")
	parser.add_argument("--batch_size", type=int, default=32, help="size of batch")
	parser.add_argument("--context_length", type=int, default=256, help="Length of context")
	parser.add_argument("--d_model", type=int, default=768, help="Input feature dimension")
	parser.add_argument("--d_ff", type=int, default=3072, help="Hidden dimension")
	parser.add_argument("--num_layers", type=int, default=12, help="Number of layers in the model")
	parser.add_argument("--num_heads", type=int, default=12, help="Number of layers in the model")
	parser.add_argument("--rope_theta", type=float, default=10000, help="Theta of rope")
	parser.add_argument("--warmup", type=int, default=5, help="Number of warm-up steps")
	parser.add_argument("--steps", type=int, default=10, help="Number of steps to measure")
	parser.add_argument("--mode", type=str, choices=["forward", "forward_backward"], default="forward",
						help="Measure only forward pass or both forward and backward")
	args = parser.parse_args()
	
	device = select_free_gpu()
	print(f"Using device: {device}")
	model = BasicsTransformerLM(args.vocab_size, args.context_length, args.d_model, args.num_layers, args.num_heads, args.d_ff, args.rope_theta).to(device)
	optimizer = AdamW(model.parameters())
	x_train, y_train = create_batch(args.batch_size, args.context_length, args.vocab_size, device)
	print("Starting warm-up")
	# --- warm-up steps ---
	for i in range(args.warmup):
		print(i)
		logits = model(x_train)
		loss = cross_entropy(logits, y_train)
		optimizer.zero_grad()
		loss.backward()
		optimizer.step()
		if device.type == "cuda":
			torch.cuda.synchronize()
	print("Warm up finished")
	print("Strating timing")
	# --- timing forward and backward separately ---
	forward_times = []
	backward_times = []

	for i in range(args.steps):
		print(i)
		with nvtx.range("foward pass"):
			start = timeit.default_timer()
			logits = model(x_train)
			if device.type == "cuda":
				torch.cuda.synchronize()
			end = timeit.default_timer()
			forward_times.append(end - start)

		with nvtx.range("backward pass"):
			loss = cross_entropy(logits, y_train)
			optimizer.zero_grad()
			start = timeit.default_timer()
			loss.backward()
			if device.type == "cuda":
				torch.cuda.synchronize()
			end = timeit.default_timer()
			backward_times.append(end - start)
		with nvtx.range("optimizer step"):
			optimizer.step()

    # --- 输出平均值和标准差 ---
	print(f"Forward pass: avg {np.mean(forward_times):.6f}s, std {np.std(forward_times):.6f}s")
	print(f"Backward pass: avg {np.mean(backward_times):.6f}s, std {np.std(backward_times):.6f}s")

if __name__ == "__main__":
	main()