import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))

project_root = os.path.dirname(current_dir)

# 如果项目根目录不在 sys.path，就加入
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import argparse
import os
import numpy as np
import torch
import wandb
from cs336_basics.utils import (
    save_checkpoint,
    load_checkpoint,
    cross_entropy,
    gradient_clipping,
    learning_rate_schedule,
    data_loading
)
from cs336_basics.language_model import LanguageModel
from cs336_basics.optimizer import AdamW

def select_free_gpu(min_free_mem=2000):  # 单位 MB
    # 获取可用 GPU 数量
    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        return "cpu"
    
    import subprocess
    free_mem_list = []

    # 查询每个 GPU 的显存占用
    for i in range(n_gpus):
        result = subprocess.check_output(
            f"nvidia-smi --id={i} --query-gpu=memory.free --format=csv,noheader,nounits",
            shell=True
        )
        free_mem = int(result.decode("utf-8").strip())
        free_mem_list.append(free_mem)

    # 选择显存最充足的 GPU
    for i, mem in enumerate(free_mem_list):
        if mem > min_free_mem:
            return f"cuda:{i}"
    
    # 如果都不够，退回 CPU
    return "cpu"

def train(args):
    os.environ["WANDB_BASE_URL"] = "https://api.bandw.top"

    device = select_free_gpu()
    print("Using device:", device)
    
    wandb.init(project=args.project_name, config=vars(args))
    wandb.config.update(args)

    train_set = np.load(args.train_data_path, mmap_mode="r")
    val_set = np.load(args.valid_data_path, mmap_mode="r")

    model = LanguageModel(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model = args.d_model, 
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta
    ).to(device)


    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, betas = (args.beta_1, args.beta_2), eps = args.eps)

    # 加速模型推理
    model = torch.compile(model)

    start_iter = 1

    '''
    # 导入checkpoint
    if args.checkpoint_path and os.path.exists(args.checkpoint_path) and not args.no_resume:
        print(f"Loading checkpoint from {args.checkpoint_path}")
        start_iter = load_checkpoint(args.checkpoint_path, model, optimizer) #type: ignore
    '''
        

    # 开始循环
    for iteration in range(start_iter, args.max_iter+1):
        x_train, y_train = data_loading(train_set, args.context_length, args.batch_size, device)

        x_train = x_train.long()
        y_train = y_train.long()
        # 前向计算
        logits = model(x_train) 
        loss = cross_entropy(logits, y_train)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        gradient_clipping(model.parameters(), args.max_grad_norm) #type: ignore
        optimizer.step()

        # 更新学习率
        lr = learning_rate_schedule(iteration, args.max_learning_rate, args.min_learning_rate, args.warmup_iters, args.cosine_cycle_iters)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr


        if iteration % args.log_interval == 0:
            print(f"Iteration {iteration}, loss: {loss.item():.4f}")
            wandb.log({"train_loss": loss.item(), "iteration": iteration, "learning_rate": lr})

        
        # 验证集评估
        if iteration % args.eval_interval == 0 and val_set is not None:
            x_val, y_val = data_loading(val_set, args.context_length, args.batch_size, device)
            with torch.no_grad():
                x_val = x_val.long()
                y_val = y_val.long()
                val_logits = model(x_val) # type: ignore
                val_loss = cross_entropy(val_logits, y_val)
            print(f"[Validation] Iteration {iteration}, val_loss: {val_loss.item():.4f}")
            wandb.log({"val_loss": val_loss.item(), "iteration": iteration})

        # 保存检查点
        if args.checkpoint_path and iteration % args.checkpoint_interval == 0:
            save_checkpoint(model, optimizer, iteration, args.checkpoint_path) # type: ignore
            print(f"Checkpoint saved at iteration {iteration}")
            '''
            artifact = wandb.Artifact(
                name = f"model-{wandb.run.id}-iter{iteration}", # type: ignore
                type = "model",
                description = f"Checkpoint at iteration {iteration}",
                metadata = {"iteration": iteration}
            )
            artifact.add_file(args.checkpoint_path)
            wandb.log_artifact(artifact)
            '''

    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Language Model")
    parser.add_argument("--train_data_path", type=str, default="/home/yangyike/self-learning/cs336/assignment1/data/TinyStoriesV2-GPT4-train.npy")
    parser.add_argument("--valid_data_path", type=str, default="/home/yangyike/self-learning/cs336/assignment1/data/TinyStoriesV2-GPT4-valid.npy")
    parser.add_argument("--context_length", type=int, default=256)
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--d_ff", type=int, default=1344)
    parser.add_argument("--rope_theta", type=float, default=10000)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--beta_1", type=float, default=0.9)
    parser.add_argument("--beta_2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_learning_rate", type=float, default=1e-3)
    parser.add_argument("--min_learning_rate", type=float, default=1e-4)
    parser.add_argument("--warmup_iters", type=int, default=400)
    parser.add_argument("--cosine_cycle_iters", type=int, default=2500)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--max_iter", type=int, default=5000)
    parser.add_argument("--checkpoint_interval", type=int, default=1000)
    parser.add_argument("--checkpoint_path", type=str, default="./checkpoint.pth")
    parser.add_argument("--project_name", type=str, default="cs336_language_model") 
    parser.add_argument("--no_resume", action="store_true", help="Do not resume from checkpoint")

    
    args = parser.parse_args()
    train(args)
