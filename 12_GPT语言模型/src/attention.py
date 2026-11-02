"""自注意力的多种实现、因果掩码、KV Cache 与 GQA。

同一个 Self-Attention 在这里有 4 种等价实现，用于性能对比实验：

    1. `loop_attention`     逐 query 的 Python 双重循环（最直观，最慢）
    2. `naive_attention`    批量矩阵乘法，显式生成 (B,H,T,T) 注意力矩阵（内存 O(T²)）
    3. `online_softmax_attention`  手写 FlashAttention 的在线 softmax 分块算法（内存 O(T)）
    4. `F.scaled_dot_product_attention`  PyTorch 融合算子（底层是 flash / mem-efficient 内核）

数值上四者是等价的（见 tests/自检测试.py 的对拍测试）。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GPTConfig


# ------------------------------------------------------------------ 因果掩码工具
def causal_additive_mask(q_len: int, kv_len: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """构造加性因果掩码，形状 (q_len, kv_len)：允许位置 i 看到 j <= i + (kv_len - q_len)。

    当 q_len == kv_len 时即标准的下三角掩码；增量解码（q_len=1）时全部可见。
    """
    offset = kv_len - q_len
    i = torch.arange(q_len, device=device).view(-1, 1) + offset
    j = torch.arange(kv_len, device=device).view(1, -1)
    return torch.where(j <= i, 0.0, float("-inf")).to(dtype)


# ---------------------------------------------------------------------- 四种实现
def loop_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   scale: float | None = None) -> torch.Tensor:
    """最朴素的实现：对每个 head、每个 query 位置单独做 softmax（教学用，非常慢）。

    q/k/v: (batch, n_head, T, head_dim)
    """
    B, H, T, hs = q.shape
    Tk = k.size(-2)
    offset = Tk - T
    scale = scale if scale is not None else hs ** -0.5
    out = torch.empty_like(q)
    for b in range(B):
        for h in range(H):
            for i in range(T):
                scores = torch.zeros(Tk, device=q.device, dtype=q.dtype)
                for j in range(Tk):
                    if j <= i + offset:
                        scores[j] = torch.dot(q[b, h, i], k[b, h, j]) * scale
                    else:
                        scores[j] = float("-inf")
                weights = torch.softmax(scores, dim=-1)
                acc = torch.zeros(hs, device=q.device, dtype=q.dtype)
                for j in range(Tk):
                    acc += weights[j] * v[b, h, j]
                out[b, h, i] = acc
    return out


def naive_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    scale: float | None = None) -> torch.Tensor:
    """批量实现：一次算出 (B,H,T,T) 的注意力权重矩阵，简单直接但显存开销 O(T²)。"""
    scale = scale if scale is not None else q.size(-1) ** -0.5
    scores = (q * scale) @ k.transpose(-2, -1)                    # (B,H,T,T_kv)
    mask = causal_additive_mask(q.size(-2), k.size(-2), q.device, scores.dtype)
    scores = scores + mask
    weights = torch.softmax(scores, dim=-1)
    return weights @ v


def online_softmax_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                             scale: float | None = None, chunk_size: int = 64) -> torch.Tensor:
    """手写的“在线 softmax”分块注意力（FlashAttention 的核心思想）。

    不保存整张 T×T 矩阵，而是把 K/V 按 chunk 切块，用 running max / running sum
    逐步修正已累加的输出，从而把注意力部分的内存从 O(T²) 降到 O(T·chunk)。
    数学上与标准 softmax 完全等价。
    """
    scale = scale if scale is not None else q.size(-1) ** -0.5
    B, H, T, hs = q.shape
    Tk = k.size(-2)
    offset = Tk - T
    q = q * scale

    out = torch.zeros_like(q)
    running_max = torch.full((B, H, T, 1), float("-inf"), device=q.device, dtype=q.dtype)
    running_sum = torch.zeros((B, H, T, 1), device=q.device, dtype=q.dtype)

    i_idx = torch.arange(T, device=q.device).view(1, 1, -1, 1) + offset
    for start in range(0, Tk, chunk_size):
        end = min(start + chunk_size, Tk)
        kc = k[:, :, start:end]                                    # (B,H,c,hs)
        vc = v[:, :, start:end]
        scores = q @ kc.transpose(-2, -1)                          # (B,H,T,c)
        j_idx = torch.arange(start, end, device=q.device).view(1, 1, 1, -1)
        scores = scores.masked_fill(j_idx > i_idx, float("-inf"))  # 因果掩码

        block_max = scores.max(dim=-1, keepdim=True).values
        new_max = torch.maximum(running_max, block_max)
        # 修正因子：把此前累积的 out / sum 重新缩放到新的最大值基准
        alpha = torch.exp(running_max - new_max)
        probs = torch.exp(scores - new_max)
        running_sum = running_sum * alpha + probs.sum(dim=-1, keepdim=True)
        out = out * alpha + probs @ vc
        running_max = new_max

    return out / running_sum


def sdpa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
                   is_causal: bool = True, dropout_p: float = 0.0,
                   attn_mask: torch.Tensor | None = None) -> torch.Tensor:
    """PyTorch 融合注意力算子（等价于上述实现，但底层用 flash / mem-efficient 内核）。

    注意：`is_causal=True` 时 PyTorch 生成的是**左上对齐**的下三角掩码，
    只有 q_len == kv_len 时才等价于我们需要的因果掩码。增量解码
    （q_len < kv_len，例如带 KV Cache 时 q_len=1）必须显式传 attn_mask，
    详见 CausalSelfAttention.forward 里的三种分支。
    """
    if attn_mask is not None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)
    return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=is_causal)


IMPLS = ("naive", "online", "sdpa")


def run_attention(impl: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                  scale: float | None = None, dropout_p: float = 0.0, chunk_size: int = 64) -> torch.Tensor:
    """按名字分派到不同实现，方便统一对比。"""
    if impl == "naive":
        return naive_attention(q, k, v, scale) if dropout_p == 0 else F.dropout(
            naive_attention(q, k, v, scale), dropout_p, training=True)
    if impl == "online":
        return online_softmax_attention(q, k, v, scale, chunk_size) if dropout_p == 0 else F.dropout(
            online_softmax_attention(q, k, v, scale, chunk_size), dropout_p, training=True)
    if impl == "sdpa":
        return sdpa_attention(q, k, v, is_causal=True, dropout_p=dropout_p)
    raise ValueError(f"未知的注意力实现：{impl}")


# ------------------------------------------------------------------------ KV Cache
class KVCache:
    """逐层缓存历史的 K/V，用于增量解码（生成时每次只算 1 个新 token）。

    缓存的是 **n_kv_head** 个头的 K/V（GQA / MQA 下比 Q 头少），
    这样 GQA 的省显存效果在缓存上也体现出来。
    """

    def __init__(self, n_layer: int, batch_size: int, n_kv_head: int, head_dim: int,
                 device=None, dtype: torch.dtype = torch.float32) -> None:
        self.n_layer = n_layer
        self.batch_size = batch_size
        self.n_kv_head = n_kv_head
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        self.keys: list[torch.Tensor | None] = [None] * n_layer
        self.values: list[torch.Tensor | None] = [None] * n_layer
        self.length = 0                     # 已缓存的 token 数

    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor):
        """把新来的 K/V 接到该层缓存后面，并返回完整的 K/V。"""
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = k
            self.values[layer_idx] = v
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], k], dim=-2)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], v], dim=-2)
        if layer_idx == 0:
            self.length += k.size(-2)
        return self.keys[layer_idx], self.values[layer_idx]

    def reset(self) -> None:
        self.keys = [None] * self.n_layer
        self.values = [None] * self.n_layer
        self.length = 0

    @property
    def nbytes(self) -> int:
        """当前缓存占用的字节数。"""
        total = 0
        for k, v in zip(self.keys, self.values):
            if k is not None:
                total += (k.numel() + v.numel()) * k.element_size()
        return total

    def theoretical_nbytes(self, n_kv_head: int, dtype_bytes: int = 4) -> int:
        """假设 K/V 头数为 n_kv_head 时的缓存字节数（用于对比 MHA / GQA / MQA）。"""
        return kv_cache_bytes(self.batch_size, self.n_layer, n_kv_head,
                              self.head_dim, self.length, dtype_bytes)


# ------------------------------------------------------------------ 自注意力模块
class CausalSelfAttention(nn.Module):
    """GPT-2 的因果多头自注意力（支持 MHA / MQA / GQA 与 KV Cache）。"""

    def __init__(self, cfg: GPTConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv
        self.head_dim = cfg.head_dim
        self.attn_impl = cfg.attn_impl
        self.dropout = cfg.dropout
        self.chunk_size = 64

        self.q_proj = nn.Linear(cfg.n_embd, self.n_head * self.head_dim, bias=cfg.bias)
        self.k_proj = nn.Linear(cfg.n_embd, self.n_kv_head * self.head_dim, bias=cfg.bias)
        self.v_proj = nn.Linear(cfg.n_embd, self.n_kv_head * self.head_dim, bias=cfg.bias)
        self.out_proj = nn.Linear(self.n_head * self.head_dim, cfg.n_embd, bias=cfg.bias)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    # ------------------------------------------------------------------ 前向
    def forward(self, x: torch.Tensor, cache: KVCache | None = None,
                attn_impl: str | None = None) -> torch.Tensor:
        B, T, C = x.shape
        impl = attn_impl or self.attn_impl

        # 1) 线性投影 → 拆成多头： (B,T,H*hs) → (B,H,T,hs)
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        # 2) 若有缓存，把历史 K/V 接上（缓存里存的是未复制的 n_kv_head）
        if cache is not None:
            k, v = cache.update(self.layer_idx, k, v)

        # 3) GQA / MQA：把 K/V 头复制到与 Q 头数一致（注意要在缓存之后再复制，省显存）
        if self.n_kv_head != self.n_head:
            repeat = self.n_head // self.n_kv_head
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)

        # 4) 注意力计算
        if impl == "sdpa":
            # 三种情形分开处理，既保证正确又保留最快的内核路径：
            #   q_len == kv_len : 标准因果掩码，直接用 is_causal（flash 内核最快）
            #   q_len == 1      : 增量解码，能看到全部历史，无需掩码
            #   q_len < kv_len  : 分块预填充，需要带偏移量的显式掩码
            dropout_p = self.dropout if self.training else 0.0
            if q.size(-2) == k.size(-2):
                y = sdpa_attention(q, k, v, is_causal=True, dropout_p=dropout_p)
            elif q.size(-2) == 1:
                y = sdpa_attention(q, k, v, is_causal=False, dropout_p=dropout_p)
            else:
                mask = causal_additive_mask(q.size(-2), k.size(-2), q.device, q.dtype)
                y = sdpa_attention(q, k, v, dropout_p=dropout_p, attn_mask=mask)
        else:
            y = run_attention(impl, q, k, v, scale=self.cfg.attn_scale,
                              dropout_p=self.dropout if self.training else 0.0,
                              chunk_size=self.chunk_size)

        # 5) 合并多头并输出投影
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(y))

    def extra_repr(self) -> str:
        scale = f"MQA" if self.n_kv_head == 1 else (f"GQA-{self.n_kv_head}" if self.n_kv_head != self.n_head else "MHA")
        return f"n_head={self.n_head}, n_kv_head={self.n_kv_head}({scale}), impl={self.attn_impl}"


# ------------------------------------------------------------------ FLOPs 估算
def attention_flops(batch: int, n_head: int, seq_len: int, head_dim: int, causal: bool = True) -> float:
    """注意力部分（QK^T 与 AV 两个矩阵乘法）的前向 FLOPs 近似。"""
    factor = 0.5 if causal else 1.0           # 因果掩码下约有一半的位置被算掉
    qk = 2 * batch * n_head * seq_len * seq_len * head_dim * factor
    av = 2 * batch * n_head * seq_len * seq_len * head_dim * factor
    return qk + av


def kv_cache_bytes(batch: int, n_layer: int, n_kv_head: int, head_dim: int, seq_len: int,
                   dtype_bytes: int = 4) -> int:
    """KV Cache 的理论字节数（K 和 V 各一份）。"""
    return 2 * batch * n_layer * n_kv_head * head_dim * seq_len * dtype_bytes
