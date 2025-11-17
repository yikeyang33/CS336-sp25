import torch
import torch.nn as nn
import torch.distributed as dist


class DDPIndividualParameters(nn.Module):
    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module
        self.handles = []

        # Broadcast the parameters
        for param in self.module.parameters():
            dist.broadcast(param.data, src=0)
        dist.barrier()
        # Define the handle for each params (They need to call the gradient coommunication)
        for param in self.module.parameters():
            if param.requires_grad:
                param.register_post_accumulate_grad_hook(self._make_hook(param))
    def _make_hook(self, param):
        def hook(param):
            handle = dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM, async_op=True)
            self.handles.append(handle)
        return hook

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)
    def finish_gradient_synchronization(self):
        for handle in self.handles:
            handle.wait()
        for param in self.module.parameters():
            if param.grad is not None:
                param.grad.data /= dist.get_world_size()
        self.handles.clear()

class DDPBucketedParameters(nn.Module):
    def __init__(self, module: torch.nn.Module, bucket_size_mb: float):
        super().__init__()
        self.module = module
        self.handles = [] # (handle, flat_grad, grads)
        self.bucket_size_bytes = int(bucket_size_mb * 1024 * 1024)
        self.world_size = dist.get_world_size()

        for param in self.module.parameters():
            dist.broadcast(param.data, src=0)
        dist.barrier()

        # Construct the bucket, and define the hook for each bucket
        self.buckets = self._build_buckets()
        self.bucket_states = []



        for bucket_idx, bucket in enumerate(self.buckets):
            state = {"ready_count":0, "handles": []}
            self.bucket_states.append(state)
            for p in bucket:
                if p.requires_grad:
                    p.register_post_accumulate_grad_hook(self._make_hook(bucket_idx, bucket))


    def _build_buckets(self):
        buckets = []
        current_size = 0
        current_bucket = []

        for p in reversed(list(self.module.parameters())):
            if p.requires_grad:
                param_size = p.numel() * p.element_size()
                if current_size + param_size > self.bucket_size_bytes:
                    buckets.append(current_bucket)
                    current_bucket.clear()
                    current_size = 0
                else:
                    current_bucket.append(p)
                    current_size += param_size
        
        if current_bucket:
            buckets.append(current_bucket)
        return buckets
                    
    def _make_hook(self, bucket_idx, bucket):
        def hook(bucket_idx, bucket):
            state = self.bucket_states[bucket_idx]
            state["ready_count"] += 1

            if state["ready_count"] == len(bucket):
                grads = [p.grad.data for p in bucket if p.grad is not None]
                flat = _flatten_dense_tensors(grads)
                handle = dist.all_reduce(flat, op=dist.ReduceOp.SUM, async_op=True)
                state["handles"].append((handle, grads, flat))
        return hook
    
    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)
    def finish_gradient_synchronization(self):
        for state in self.bucket_states:
            for handle, grads, flat in state["handles"]:
                handle.wait()
                flat /= dist.get_world_size()
                unflat = _unflatten_dense_tensors(flat, grads)
                for g, u in zip(grads, unflat):
                    g.copy_(u)
            state["handles"].clear()
            state["ready_count"] = 0