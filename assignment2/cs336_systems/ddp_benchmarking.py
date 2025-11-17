import argparse
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.optim as optim
import timeit
import numpy as np
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import cross_entropy
from DDP import DDPIndividualParameters
import torch.cuda.nvtx as nvtx



def setup(rank, world_size, backend):
    import os
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group(backend, rank=rank, world_size=world_size)

def benchmark_ddp(rank, world_size, backend, args, results, X, Y):
    torch.manual_seed(42)
    device = torch.device(f"cuda:{rank+6}" if args.device_type == "cuda" else "cpu")
    print(f"[Rank {rank}] Using device {device}")
    setup(rank, world_size, backend)
    dist.barrier()

    # 创建模型并广播参数
    model = BasicsTransformerLM(
        args.vocab_size, args.context_length, args.d_model, args.num_layers,
        args.num_heads, args.d_ff, args.rope_theta
    ).to(device)
    for param in model.parameters():
        dist.broadcast(param.data, src=0)
    dist.barrier()
    # 创建优化器并广播参数
    optimizer = AdamW(model.parameters())
    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                dist.broadcast(v, src=0)
    dist.barrier()
    # 切分数据
    shard_size = args.batch_size // world_size
    local_X = X[rank*shard_size:(rank+1)*shard_size].to(device)
    local_Y = Y[rank*shard_size:(rank+1)*shard_size].to(device)
    

    # --- warm-up steps ---
    print(f"[Rank {rank}] Starting warm-up ({args.warmup} steps)...")
    for step in range(args.warmup):
        logits = model(local_X)
        loss = cross_entropy(logits, local_Y)
        optimizer.zero_grad()
        loss.backward()
        for param in model.parameters():
            dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
            param.grad.data /= world_size
        optimizer.step()
    print(f"[Rank {rank}] Warm-up finished.")

    # --- benchmarking steps ---
    forward_times, backward_times, comm_times = [], [], []
    print(f"[Rank {rank}] Starting benchmarking ({args.steps} steps)...")
    for step in range(args.steps):
        # forward
        start = timeit.default_timer()
        logits = model(local_X)
        torch.cuda.synchronize() if device.type == "cuda" else None
        forward_times.append(timeit.default_timer() - start)

        # backward
        loss = cross_entropy(logits, local_Y)
        optimizer.zero_grad()
        start = timeit.default_timer()
        loss.backward()
        torch.cuda.synchronize() if device.type == "cuda" else None
        backward_times.append(timeit.default_timer() - start)

        # all-reduce
        start = timeit.default_timer()
        for param in model.parameters():
            dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
            param.grad.data /= world_size
        torch.cuda.synchronize() if device.type == "cuda" else None
        comm_times.append(timeit.default_timer() - start)

        optimizer.step()

    # --- 汇总时间到 rank 0 ---
    forward_times_tensor = torch.tensor(forward_times, device=device)
    backward_times_tensor = torch.tensor(backward_times, device=device)
    comm_times_tensor = torch.tensor(comm_times, device=device)

    if rank == 0:
        forward_total = torch.zeros_like(forward_times_tensor)
        backward_total = torch.zeros_like(backward_times_tensor)
        comm_total = torch.zeros_like(comm_times_tensor)
    else:
        forward_total = backward_total = comm_total = None

    dist.reduce(forward_times_tensor, dst=0, op=dist.ReduceOp.SUM)
    dist.reduce(backward_times_tensor, dst=0, op=dist.ReduceOp.SUM)
    dist.reduce(comm_times_tensor, dst=0, op=dist.ReduceOp.SUM)

    if rank == 0:
        # 平均每个 rank
        forward_avg = forward_times_tensor.cpu().numpy() / world_size
        backward_avg = backward_times_tensor.cpu().numpy() / world_size
        comm_avg = comm_times_tensor.cpu().numpy() / world_size
        results.append({
            "forward": forward_avg,
            "backward": backward_avg,
            "comm": comm_avg
        })

    dist.destroy_process_group()

def benchmark_ddp_flat(rank, world_size, backend, args, results, X, Y):
    torch.manual_seed(42)
    device = torch.device(f"cuda:{rank+6}" if args.device_type == "cuda" else "cpu")
    print(f"[Rank {rank}] Using device {device}")
    setup(rank, world_size, backend)

    # 创建模型并广播参数
    model = BasicsTransformerLM(
        args.vocab_size, args.context_length, args.d_model, args.num_layers,
        args.num_heads, args.d_ff, args.rope_theta
    ).to(device)
    for param in model.parameters():
        dist.broadcast(param.data, src=0)
    
    # 创建优化器并广播参数
    optimizer = AdamW(model.parameters())
    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                dist.broadcast(v, src=0)

    # 切分数据
    shard_size = args.batch_size // world_size
    local_X = X[rank*shard_size:(rank+1)*shard_size].to(device)
    local_Y = Y[rank*shard_size:(rank+1)*shard_size].to(device)
    

    # --- warm-up steps ---
    print(f"[Rank {rank}] Starting warm-up ({args.warmup} steps)...")
    for step in range(args.warmup):
        logits = model(local_X)
        loss = cross_entropy(logits, local_Y)
        optimizer.zero_grad()
        loss.backward()
        for param in model.parameters():
            dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
            param.grad.data /= world_size
        optimizer.step()
    print(f"[Rank {rank}] Warm-up finished.")

    # --- benchmarking steps ---
    forward_times, backward_times, comm_times = [], [], []
    print(f"[Rank {rank}] Starting benchmarking ({args.steps} steps)...")
    for step in range(args.steps):
        # forward
        start = timeit.default_timer()
        logits = model(local_X)
        torch.cuda.synchronize() if device.type == "cuda" else None
        forward_times.append(timeit.default_timer() - start)

        # backward
        loss = cross_entropy(logits, local_Y)
        optimizer.zero_grad()
        start = timeit.default_timer()
        loss.backward()
        torch.cuda.synchronize() if device.type == "cuda" else None
        backward_times.append(timeit.default_timer() - start)

        # all-reduce
        start = timeit.default_timer()

        grads = [param.grad.data for param in model.parameters() if param.grad is not None]
        flat_grads = _flatten_dense_tensors(grads)
        dist.all_reduce(flat_grads, op=dist.ReduceOp.SUM)
        flat_grads /= world_size
        unflat_grads = _unflatten_dense_tensors(flat_grads, grads)
        for grad, unflat in zip(grads, unflat_grads):
            grad.copy_(unflat)

        torch.cuda.synchronize() if device.type == "cuda" else None
        comm_times.append(timeit.default_timer() - start)

        optimizer.step()

    # --- 汇总时间到 rank 0 ---
    forward_times_tensor = torch.tensor(forward_times, device=device)
    backward_times_tensor = torch.tensor(backward_times, device=device)
    comm_times_tensor = torch.tensor(comm_times, device=device)

    if rank == 0:
        forward_total = torch.zeros_like(forward_times_tensor)
        backward_total = torch.zeros_like(backward_times_tensor)
        comm_total = torch.zeros_like(comm_times_tensor)
    else:
        forward_total = backward_total = comm_total = None

    dist.reduce(forward_times_tensor, dst=0, op=dist.ReduceOp.SUM)
    dist.reduce(backward_times_tensor, dst=0, op=dist.ReduceOp.SUM)
    dist.reduce(comm_times_tensor, dst=0, op=dist.ReduceOp.SUM)

    if rank == 0:
        # 平均每个 rank
        forward_avg = forward_times_tensor.cpu().numpy() / world_size
        backward_avg = backward_times_tensor.cpu().numpy() / world_size
        comm_avg = comm_times_tensor.cpu().numpy() / world_size
        results.append({
            "forward": forward_avg,
            "backward": backward_avg,
            "comm": comm_avg
        })

    dist.destroy_process_group()

def benchmark_ddp_individual_parameters(rank, world_size, backend, args, results, X, Y):
    torch.manual_seed(42)
    device = torch.device(f"cuda:{rank+6}" if args.device_type == "cuda" else "cpu")
    print(f"[Rank {rank}] Using device {device}")
    setup(rank, world_size, backend)
    dist.barrier()

    # 创建模型并广播参数
    model = BasicsTransformerLM(
        args.vocab_size, args.context_length, args.d_model, args.num_layers,
        args.num_heads, args.d_ff, args.rope_theta
    ).to(device)
    ddp_model = DDPIndividualParameters(model)
    for param in ddp_model.parameters():
        dist.broadcast(param.data, src=0)
    dist.barrier()
    # 创建优化器并广播参数
    optimizer = AdamW(ddp_model.parameters())
    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                dist.broadcast(v, src=0)
    dist.barrier()
    # 切分数据
    shard_size = args.batch_size // world_size
    local_X = X[rank*shard_size:(rank+1)*shard_size].to(device)
    local_Y = Y[rank*shard_size:(rank+1)*shard_size].to(device)
    

    # --- warm-up steps ---
    print(f"[Rank {rank}] Starting warm-up ({args.warmup} steps)...")
    for step in range(args.warmup):
        logits = ddp_model(local_X)
        loss = cross_entropy(logits, local_Y)
        optimizer.zero_grad()
        loss.backward()
        ddp_model.finish_gradient_synchronization()
        optimizer.step()
    print(f"[Rank {rank}] Warm-up finished.")

    # --- benchmarking steps ---
    forward_times, backward_times, comm_times = [], [], []
    print(f"[Rank {rank}] Starting benchmarking ({args.steps} steps)...")
    for step in range(args.steps):
        # forward
        nvtx.range_push(f"Step {step} - Forward")
        start = timeit.default_timer()
        logits = ddp_model(local_X)
        torch.cuda.synchronize() if device.type == "cuda" else None
        forward_times.append(timeit.default_timer() - start)
        nvtx.range_pop()

        # backward
        loss = cross_entropy(logits, local_Y)
        optimizer.zero_grad()
        start = timeit.default_timer()
        nvtx.range_push(f"Step {step} - Backward")
        loss.backward()
        torch.cuda.synchronize() if device.type == "cuda" else None
        backward_times.append(timeit.default_timer() - start)
        nvtx.range_pop()

        # all-reduce
        start = timeit.default_timer()
        nvtx.range_push(f"Step {step} - AllReduce")
        ddp_model.finish_gradient_synchronization()
        torch.cuda.synchronize() if device.type == "cuda" else None
        comm_times.append(timeit.default_timer() - start)
        nvtx.range_pop()

        optimizer.step()

    # --- 汇总时间到 rank 0 ---
    forward_times_tensor = torch.tensor(forward_times, device=device)
    backward_times_tensor = torch.tensor(backward_times, device=device)
    comm_times_tensor = torch.tensor(comm_times, device=device)

    if rank == 0:
        forward_total = torch.zeros_like(forward_times_tensor)
        backward_total = torch.zeros_like(backward_times_tensor)
        comm_total = torch.zeros_like(comm_times_tensor)
    else:
        forward_total = backward_total = comm_total = None

    dist.reduce(forward_times_tensor, dst=0, op=dist.ReduceOp.SUM)
    dist.reduce(backward_times_tensor, dst=0, op=dist.ReduceOp.SUM)
    dist.reduce(comm_times_tensor, dst=0, op=dist.ReduceOp.SUM)

    if rank == 0:
        # 平均每个 rank
        forward_avg = forward_times_tensor.cpu().numpy() / world_size
        backward_avg = backward_times_tensor.cpu().numpy() / world_size
        comm_avg = comm_times_tensor.cpu().numpy() / world_size
        results.append({
            "forward": forward_avg,
            "backward": backward_avg,
            "comm": comm_avg
        })

    dist.destroy_process_group()

def run_ddp(args):
    manager = mp.Manager()
    results = manager.list()

    # Generate the data
    X = torch.randint(0, args.vocab_size, (args.batch_size, args.context_length))
    Y = torch.randint(0, args.vocab_size, (args.batch_size, args.context_length))

    mp.spawn(
        benchmark_ddp_individual_parameters,
        args=(args.world_size, args.backend, args, results, X, Y),
        nprocs=args.world_size,
        join=True
    )
    return list(results)[0]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--context_length", type=int, default=128)
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--d_ff", type=int, default=3072)
    parser.add_argument("--num_layers", type=int, default=12)
    parser.add_argument("--num_heads", type=int, default=12)
    parser.add_argument("--rope_theta", type=float, default=10000)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--world_size", type=int, default=2)
    parser.add_argument("--device_type", type=str, default="cuda")
    parser.add_argument("--backend", type=str, default="nccl")
    args = parser.parse_args()

    results = run_ddp(args)

    forward_avg = np.mean(results["forward"])
    backward_avg = np.mean(results["backward"])
    comm_avg = np.mean(results["comm"])
    total_avg = forward_avg + backward_avg + comm_avg

    print(f"\n=== Benchmarking Results ===")
    print(f"Avg total step time: {total_avg:.4f}s")
    print(f" - Forward: {forward_avg:.4f}s")
    print(f" - Backward: {backward_avg:.4f}s")
    print(f" - Gradient communication: {comm_avg:.4f}s ({comm_avg/total_avg*100:.2f}%)")

if __name__ == "__main__":
    main()
