"""注意力性能对比实验：正确性对拍、耗时、内存、KV Cache 与 GQA。"""

from __future__ import annotations

import time

import torch

from .attention import (CausalSelfAttention, attention_flops, kv_cache_bytes, naive_attention,
                        online_softmax_attention, sdpa_attention)
from .config import GPTConfig
from .generate import generate
from .model import GPT
from .utils import peak_rss_mb


# ------------------------------------------------------------------ 1) 正确性对拍
@torch.no_grad()
def check_equivalence(T: int = 64, batch: int = 2, n_head: int = 4, head_dim: int = 32,
                      device="cpu") -> dict:
    """三种实现（批量矩阵乘 / 在线 softmax / SDPA）两两互相对拍。"""
    torch.manual_seed(0)
    shape = (batch, n_head, T, head_dim)
    q = torch.randn(shape, device=device)
    k = torch.randn(shape, device=device)
    v = torch.randn(shape, device=device)
    ref = naive_attention(q, k, v)
    return {
        "online_softmax_vs_naive": (online_softmax_attention(q, k, v) - ref).abs().max().item(),
        "sdpa_vs_naive": (sdpa_attention(q, k, v, is_causal=True) - ref).abs().max().item(),
    }


@torch.no_grad()
def check_loop_equivalence(T: int = 8, batch: int = 1, n_head: int = 2, head_dim: int = 8) -> float:
    """与逐元素 Python 循环版对拍（序列必须很短，因为循环版很慢）。"""
    from .attention import loop_attention
    torch.manual_seed(0)
    shape = (batch, n_head, T, head_dim)
    q, k, v = (torch.randn(shape) for _ in range(3))
    return (loop_attention(q, k, v) - naive_attention(q, k, v)).abs().max().item()


@torch.no_grad()
def check_causal_property(T: int = 16, batch: int = 1, n_head: int = 2, head_dim: int = 8) -> float:
    """因果性检验：改动最后一个位置的 K/V，不应影响前面任何位置的输出。"""
    torch.manual_seed(0)
    shape = (batch, n_head, T, head_dim)
    q, k, v = (torch.randn(shape) for _ in range(3))
    base = naive_attention(q, k, v)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, -1] += 5.0
    v2[:, :, -1] += 5.0
    changed = naive_attention(q, k2, v2)
    return (base[:, :, :-1] - changed[:, :, :-1]).abs().max().item()


# ---------------------------------------------------------------------- 2) 耗时
def _time_op(fn, repeats: int = 3, warmup: int = 2) -> float:
    for _ in range(warmup):
        fn()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats * 1000  # ms


def bench_attention_layer(cfg: GPTConfig, seq_lens, batch: int = 8, repeats: int = 3,
                          impls=("naive", "online", "sdpa"), backward: bool = True,
                          device="cpu") -> list:
    """单独测一层自注意力（前向 + 反向）的耗时与内存，隔离注意力本身的开销。"""
    rows = []
    for T in seq_lens:
        for impl in impls:
            layer = CausalSelfAttention(cfg.with_overrides(attn_impl=impl), 0).to(device)
            layer.train()
            x = torch.randn(batch, T, cfg.n_embd, device=device, requires_grad=backward)

            def op():
                y = layer(x)
                if backward:
                    y.sum().backward()
                    layer.zero_grad(set_to_none=True)
                    x.grad = None

            peak_before = peak_rss_mb()
            try:
                ms = _time_op(op, repeats=repeats)
                peak_after = peak_rss_mb()
                rows.append({
                    "seq_len": T, "impl": impl, "batch": batch, "ms": round(ms, 3),
                    "flops_G": round(attention_flops(batch, cfg.n_head, T, cfg.head_dim) / 1e9, 3),
                    "attn_matrix_MB": round(batch * cfg.n_head * T * T * 4 / 1024 ** 2, 2),
                    "peak_delta_MB": round(max(peak_after - peak_before, 0.0), 1),
                    "ok": True,
                })
            except RuntimeError as e:                       # 例如序列太长导致内存不足
                rows.append({"seq_len": T, "impl": impl, "batch": batch,
                             "ms": float("nan"), "flops_G": float("nan"),
                             "attn_matrix_MB": float("nan"), "peak_delta_MB": float("nan"),
                             "ok": False, "error": str(e)[:80]})
            del layer, x
    return rows


# ---------------------------------------------------------------------- 3) 解码
@torch.no_grad()
def bench_decode(model: GPT, prompt_len: int = 32, new_tokens: int = 32, device="cpu") -> list:
    """对比“每步重算全序列”与“KV Cache 增量解码”的生成速度。"""
    rows = []
    for use_cache in (False, True):
        idx = torch.randint(0, model.cfg.vocab_size, (1, prompt_len), device=device)
        generate(model, idx, 2, greedy=True, use_cache=use_cache)          # 预热
        _, stats = generate(model, idx, new_tokens, greedy=True, use_cache=use_cache)
        rows.append({
            "mode": "KV Cache 增量解码" if use_cache else "每步重算全序列",
            "new_tokens": stats["new_tokens"],
            "elapsed_s": round(stats["elapsed_s"], 3),
            "tokens_per_s": round(stats["tokens_per_s"], 1),
            "kv_cache_MB": round(stats["kv_cache_bytes"] / 1024 ** 2, 4),
        })
    return rows


@torch.no_grad()
def bench_gqa(cfg: GPTConfig, n_kv_heads=(8, 4, 2, 1), prompt_len: int = 32, new_tokens: int = 24,
              device="cpu") -> list:
    """GQA / MQA：减少 K/V 头数后缓存大小与解码速度的变化。"""
    rows = []
    for n_kv in n_kv_heads:
        if n_kv is None or cfg.n_head % n_kv != 0:
            continue
        sub_cfg = cfg.with_overrides(n_kv_head=n_kv, dropout=0.0)
        torch.manual_seed(0)
        model = GPT(sub_cfg).to(device).eval()
        idx = torch.randint(0, sub_cfg.vocab_size, (1, prompt_len), device=device)
        generate(model, idx, 2, greedy=True)
        _, stats = generate(model, idx, new_tokens, greedy=True)
        name = "MHA" if n_kv == cfg.n_head else ("MQA" if n_kv == 1 else f"GQA-{n_kv}")
        rows.append({
            "变体": name,
            "n_kv_head": sub_cfg.n_kv,
            "缓存_MB": round(kv_cache_bytes(1, sub_cfg.n_layer, sub_cfg.n_kv, sub_cfg.head_dim,
                                           prompt_len + new_tokens) / 1024 ** 2, 4),
            "tokens_per_s": round(stats["tokens_per_s"], 1),
            "elapsed_s": round(stats["elapsed_s"], 3),
        })
        del model
    return rows
