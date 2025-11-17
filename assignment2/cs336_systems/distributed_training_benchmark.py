import os
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# 1MB, 10MB, 100MB, 1GB in float32 element counts
SIZES = {
    "1MB": 262_144,
    "10MB": 2_621_440,
    "100MB": 26_214_400,
    "1GB": 268_435_456,
}

def setup(rank, world_size, backend):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group(backend, rank=rank, world_size=world_size)

def benchmark_allreduce(rank, world_size, backend, device, results):
    if device == "cuda":
        local_device = 6 + rank
        torch.cuda.set_device(local_device)
        device = torch.device(f"cuda:{local_device}")
        print(f"Rank {rank} using device {device}")

        setup(rank, world_size, backend)
    else:
        setup(rank, world_size, backend)

    for size_name, numel in SIZES.items():
        data = torch.rand(numel, dtype=torch.float32, device=device)

        # Warmup (避免首次通信延迟影响结果)
        for _ in range(5):
            dist.all_reduce(data, async_op=False)
        if device == "cuda":
            torch.cuda.synchronize()

        # Benchmark
        iters = 10
        dist.barrier()  # 保证所有 rank 同步开始
        start = time.time()
        for _ in range(iters):
            dist.all_reduce(data, async_op=False)
            if device == "cuda":
                torch.cuda.synchronize()
        end = time.time()

        avg_time = (end - start) / iters

        # 收集所有 rank 的时间
        all_times = [None for _ in range(world_size)]
        dist.all_gather_object(all_times, avg_time)

        if rank == 0:
            results.append(
                (
                    backend,
                    str(device),
                    world_size,
                    size_name,
                    sum(all_times) / len(all_times),  # 平均
                    min(all_times),
                    max(all_times),
                )
            )

    dist.destroy_process_group()

def run_experiment(backend, device_type, world_size):
    manager = mp.Manager()
    results = manager.list()

    mp.spawn(
        fn=benchmark_allreduce,
        args=(world_size, backend, device_type, results),
        nprocs=world_size,
        join=True,
    )

    return list(results)

if __name__ == "__main__":
    final_results = []

    # Example runs: 可以根据机器修改
    settings = [
        ("gloo", "cpu", 6),
    ]

    for backend, device, ws in settings:
        final_results.extend(run_experiment(backend, device, ws))

    # 打印表格结果
    import pandas as pd
    df = pd.DataFrame(
        final_results,
        columns=[
            "Backend",
            "Device",
            "World Size",
            "Tensor Size",
            "Avg Time (s)",
            "Min Time (s)",
            "Max Time (s)",
        ],
    )
    print(df)
