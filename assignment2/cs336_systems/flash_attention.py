from numpy import float32
import torch
import triton
import triton.language as tl
import math
from einops import einsum, repeat,rearrange


class FlashAttn2PlainPytorch(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx, 
        Q: torch.Tensor, 
        K: torch.Tensor, 
        V: torch.Tensor, 
        is_causal: bool = False,
        ):
        Bq = 16
        Bk = 16
        *Batch, Nq, d = Q.shape
        *Batch, Nk, d = K.shape

        Q = rearrange(Q, "... Nq d -> (...) Nq d")
        K = rearrange(K, "... Nk d -> (...) Nk d")
        V = rearrange(V, "... Nk d -> (...) Nk d")
        
        B = Q.shape[0]
        scale = 1.0 / math.sqrt(d)
        ctx.scale = scale

        O = torch.empty_like(Q)
        L = torch.empty(B, Nq)
        # Compute the number of tiles
        Tq = math.ceil(Nq / Bq)
        Tk = math.ceil(Nk / Bk)

        for i in range(Tq):
            i_start = i * Bq
            i_end = min((i+1) * Bq, Nq)
            Qi = Q[:, i_start:i_end, :]
            Oij = torch.zeros((B, Bq, d))
            lij = torch.zeros((B, Bq))
            mij = torch.full((B, Bq), float('-inf'))
            for j in range(Tk):
                j_start = j * Bk
                j_end = min((j+1) * Bk, Nk)
                Kj = K[: ,j_start:j_end, :]
                Vj = V[:, j_start:j_end, :]
                Sij = scale * einsum(Qi, Kj, "B Bq d, B Bk d -> B Bq Bk")
                mij_old = mij # save the original value of m
                mij = torch.maximum(mij_old, Sij.max(dim=-1).values)
                Pij = torch.exp(Sij - mij.unsqueeze(-1)) # Broadcasting
                lij = torch.exp(mij_old - mij) * lij + torch.sum(Pij, dim=-1)
                Oij = torch.exp(mij_old-mij).unsqueeze(-1) * Oij + Pij @ Vj  
            Oi = Oij / lij.unsqueeze(-1)
            Li = mij + torch.log(lij)
            O[:, i_start:i_end, :] = Oi
            L[:, i_start:i_end] = Li

        O = O.view(*Batch, Nq, d)
        L = L.view(*Batch, Nq)
        Q = Q.view(*Batch, Nq, d)
        K = K.view(*Batch, Nk, d)
        V = V.view(*Batch, Nk, d)

        ctx.save_for_backward(Q, K, V, L, O)
        return O

    @staticmethod
    def backward(ctx, grad_out): # type: ignore
        dO = grad_out
        Q, K, V, L, O = ctx.saved_tensors
        scale = ctx.scale
        *Batch, Nq, d = Q.shape
        *Batch, Nk, d = K.shape
        # merge the batch dimension
        D = torch.sum(O * dO, dim=-1)

        # Starting the backward process
        S = scale * einsum(Q, K, "... Nq d, ... Nk d -> ... Nq Nk")
        P = torch.exp(S - L.unsqueeze(-1))
        dV = einsum(P, dO, "... Nq Nk, ... Nq d -> ... Nk d")
        dP = einsum(dO, V, "... Nq d, ... Nk d -> ... Nq Nk")
        dS = P * (dP - D.unsqueeze(-1))
        dQ = scale * einsum(dS, K, "... Nq Nk, ... Nk d -> ... Nq d")
        dK = scale * einsum(dS, Q, "... Nq Nk, ... Nq d -> ... Nk d")

        return dQ, dK, dV, None


@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
):
    # Program indices
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    # Offset each pointer with the corresponding batch index
    # multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape = (N_QUERIES, D),
        strides = (stride_qq, stride_qd),
        offsets = (query_tile_index * Q_TILE_SIZE, 0),
        block_shape = (Q_TILE_SIZE, D),
        order = (1, 0)
    )

    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape = (N_KEYS, D),
        strides = (stride_kk, stride_kd),
        offsets = (0, 0),
        block_shape = (K_TILE_SIZE, D),
        order = (1,0)
    )
    
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape = (N_KEYS, D),
        strides = (stride_vk, stride_vd),
        offsets = (0, 0),
        block_shape = (K_TILE_SIZE, D),
        order = (1, 0)
    )
   
    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape = (N_QUERIES, D),
        strides = (stride_oq, stride_od),
        offsets = (query_tile_index * Q_TILE_SIZE, 0),
        block_shape = (Q_TILE_SIZE, D),
        order = (1, 0)
    )

    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape = (N_QUERIES, ),
        strides = (stride_lq, ),
        offsets = (query_tile_index * Q_TILE_SIZE, ),
        block_shape = (Q_TILE_SIZE, ),
        order = (0, )
    )

    Qi = tl.load(Q_block_ptr, boundary_check = (0,1), padding_option = "zero")
    mij = tl.full((Q_TILE_SIZE,), float("-inf"), dtype=tl.float32)
    lij = tl.zeros((Q_TILE_SIZE, ), dtype=tl.float32)
    # Initialize buffer to write to
    Oij = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    Li = tl.zeros((Q_TILE_SIZE, ), dtype=tl.float32)

    for j in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        Kj = tl.load(K_block_ptr, boundary_check = (0,1), padding_option = "zero") # (K_TILE_SIZE, D)
        Vj = tl.load(V_block_ptr, boundary_check = (0,1), padding_option = "zero") # (K_TILE_SIZE, D)
        Sij = scale * tl.dot(Qi, tl.trans(Kj))
        if is_causal:
            q_index = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
            k_index = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
            causal_mask = q_index[:, None] >= k_index[None, :]
            Sij = tl.where(causal_mask, Sij, -1e6)

        mij_old = mij
        mij = tl.maximum(mij, tl.max(Sij, axis=-1))
        Pij = tl.exp(Sij - tl.expand_dims(mij, 1))
        lij = tl.exp(mij_old - mij) * lij + tl.sum(Pij, axis=-1)
        Oij = tl.expand_dims(tl.exp(mij_old - mij), 1) * Oij + tl.dot(Pij.to(Vj.dtype), Vj)
        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))
    
    Oij = Oij / tl.expand_dims(lij, axis=-1)
    Li = mij + tl.log(lij)
    tl.store(O_block_ptr, Oij.to(O_block_ptr.type.element_ty), boundary_check = (0,1) )
    tl.store(L_block_ptr, Li, boundary_check = (0, ))



class FlashAttn2Triton(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, 
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        is_causal: bool= False
    ):
        # basic checks
        assert Q.is_cuda and K.is_cuda and V.is_cuda, "Expected CUDA tensors"
        assert Q.is_contiguous() and K.is_contiguous() and V.is_contiguous(), "Tensors must be contiguous"
        assert Q.shape[-1] == K.shape[-1] == V.shape[-1], "Embedding dimension mismatch"

        # get the dimensions for QKV
        *Batch, Nq, d = Q.shape
        *Batch, Nk, d = K.shape

        # reshape the input tensor to 3D, and save them
        Q = rearrange(Q, "... Nq d -> (...) Nq d")
        K = rearrange(K, "... Nk d -> (...) Nk d")
        V = rearrange(V, "... Nk d -> (...) Nk d")

        ctx.D = d
        ctx.scale = 1.0 / math.sqrt(d)
        ctx.Q_TILE_SIZE = 16
        ctx.K_TILE_SIZE = 16
        ctx.is_causal = is_causal

        # Initialize the empty output tensor
        B = Q.shape[0]
        Tq = math.ceil(Nq / ctx.Q_TILE_SIZE)

        O = torch.empty_like(Q)
        L = torch.empty((B, Nq), device=Q.device, dtype=Q.dtype)
        
        # Launch our kernel in the 2D grid
        flash_fwd_kernel[(Tq, B)](
            Q, K, V,
            O, L,
            Q.stride(0), Q.stride(1), Q.stride(2),
            K.stride(0), K.stride(1), K.stride(2),
            V.stride(0), V.stride(1), V.stride(2),
            O.stride(0), O.stride(1), O.stride(2),
            L.stride(0), L.stride(1),
            N_QUERIES = Nq, N_KEYS = Nk,
            scale = 1.0 / math.sqrt(d),
            D = ctx.D, # type: ignore
            Q_TILE_SIZE = ctx.Q_TILE_SIZE, # type: ignore
            K_TILE_SIZE = ctx.K_TILE_SIZE,  # type: ignore
            is_causal = ctx.is_causal,  # type: ignore
        )
        O = O.view(*Batch, Nq, d)
        L = L.view(*Batch, Nq)
        Q = Q.view(*Batch, Nq, d)
        K = K.view(*Batch, Nk, d)
        V = V.view(*Batch, Nk, d)
        ctx.save_for_backward(Q, K, V, L, O)
        return O
    
    @staticmethod
    def backward(ctx, grad_out): # type: ignore
        dO = grad_out
        Q, K, V, L, O = ctx.saved_tensors
        scale = ctx.scale
        *Batch, Nq, d = Q.shape
        *Batch, Nk, d = K.shape

        # merge the batch dimension
        D = torch.sum(O * dO, dim=-1)

        # Starting the backward process
        S = scale * einsum(Q, K, "... Nq d, ... Nk d -> ... Nq Nk")
        if ctx.is_causal:
            q_index = torch.arange(Nq, device=S.device)
            k_index = torch.arange(Nk, device=S.device)
            causal_mask = q_index[:, None] >= k_index[None , :]
            causal_mask = causal_mask.expand(*Batch, Nq, Nk)
            S = torch.where(causal_mask, S, -1e6)
        P = torch.exp(S - L.unsqueeze(-1))
        dV = einsum(P, dO, "... Nq Nk, ... Nq d -> ... Nk d")
        dP = einsum(dO, V, "... Nq d, ... Nk d -> ... Nq Nk")
        dS = P * (dP - D.unsqueeze(-1))
        dQ = scale * einsum(dS, K, "... Nq Nk, ... Nk d -> ... Nq d")
        dK = scale * einsum(dS, Q, "... Nq Nk, ... Nq d -> ... Nk d")

        return dQ, dK, dV, None