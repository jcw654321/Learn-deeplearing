"""文本生成：贪心 / 温度采样 / Top-k / Top-p，以及 KV Cache 增量解码。"""

from __future__ import annotations

import time

import torch

from .attention import KVCache
from .model import GPT


# ---------------------------------------------------------------------- 采样工具
def apply_repetition_penalty(logits: torch.Tensor, generated: torch.Tensor, penalty: float) -> torch.Tensor:
    """对已经出现过的 token 调整 logit（CTRL 论文做法，缓解重复输出）。"""
    if penalty == 1.0:
        return logits
    for b in range(logits.size(0)):
        ids = torch.unique(generated[b])
        values = logits[b, ids]
        logits[b, ids] = torch.where(values > 0, values / penalty, values * penalty)
    return logits


def top_k_filter(logits: torch.Tensor, k: int | None) -> torch.Tensor:
    """只保留概率最高的 k 个 token，其余置为 -inf。"""
    if k is None or k <= 0 or k >= logits.size(-1):
        return logits
    threshold = torch.topk(logits, k, dim=-1).values[..., -1, None]
    return logits.masked_fill(logits < threshold, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: float | None) -> torch.Tensor:
    """核采样：保留累计概率刚好达到 p 的最小 token 集合（nucleus sampling）。"""
    if p is None or p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = torch.softmax(sorted_logits, dim=-1)
    cumulative = torch.cumsum(probs, dim=-1)
    remove = cumulative - probs >= p          # 累计概率已超过 p 的尾部全部屏蔽
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    return sorted_logits.scatter(-1, sorted_idx, sorted_logits)


@torch.no_grad()
def sample_next_token(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                      top_p: float | None = None, greedy: bool = False,
                      generator: torch.Generator | None = None) -> torch.Tensor:
    """从 (B, vocab) 的 logits 采样下一个 token，返回 (B, 1)。"""
    if greedy or temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / max(temperature, 1e-6)
    logits = top_k_filter(logits, top_k)
    logits = top_p_filter(logits, top_p)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


# ---------------------------------------------------------------------- 生成主函数
@torch.no_grad()
def generate(model: GPT, idx: torch.Tensor, max_new_tokens: int, *, temperature: float = 0.9,
             top_k: int | None = None, top_p: float | None = 0.95, greedy: bool = False,
             use_cache: bool = True, repetition_penalty: float = 1.0, seed: int | None = None,
             stop_ids: set[int] | None = None, callback=None) -> tuple[torch.Tensor, dict]:
    """自回归生成新文本。

    idx: (B, T0) 的 prompt token，返回 (完整 token 序列, 统计信息)。

    两种解码路径：
        use_cache=True   增量解码：每步只把 1 个新 token 送进网络，K/V 复用历史缓存
        use_cache=False  每步都重算整个序列（朴素做法，用来对比加速比）
    """
    was_training = model.training
    model.eval()
    device = idx.device
    generator = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None

    prompt_len = idx.size(1)
    cache = None
    if use_cache:
        cache = KVCache(model.n_layer, idx.size(0), model.cfg.n_kv, model.cfg.head_dim, device,
                        dtype=next(model.parameters()).dtype)

    start = time.perf_counter()
    logits, _ = model(idx, cache=cache, crop_last=True)   # 预填充（prefill）：一次算完 prompt
    stopped = False
    for _ in range(max_new_tokens):
        step_logits = logits[:, -1, :].clone()
        step_logits = apply_repetition_penalty(step_logits, idx, repetition_penalty)
        next_token = sample_next_token(step_logits, temperature, top_k, top_p, greedy, generator).to(device)
        idx = torch.cat([idx, next_token], dim=1)
        if callback is not None:
            callback(next_token)
        if stop_ids and int(next_token[0, 0]) in stop_ids:
            stopped = True
            break
        if cache is not None:
            logits, _ = model(next_token, cache=cache, crop_last=True)   # 只喂 1 个新 token
        else:
            logits, _ = model(idx[:, -model.cfg.block_size:], crop_last=True)   # 重算整段
    elapsed = time.perf_counter() - start

    if was_training:
        model.train()
    new_tokens = idx.size(1) - prompt_len
    stats = {
        "prompt_len": prompt_len,
        "new_tokens": new_tokens,
        "elapsed_s": elapsed,
        "tokens_per_s": new_tokens / elapsed if elapsed > 0 else float("nan"),
        "use_cache": use_cache,
        "stopped_early": stopped,
        "kv_cache_bytes": cache.nbytes if cache is not None else 0,
    }
    return idx, stats


def generate_text(model: GPT, tokenizer, prompt: str, max_new_tokens: int = 200, **kwargs) -> tuple[str, dict]:
    """面向字符串的便捷封装：编码 prompt → 生成 → 解码回字符串。"""
    device = next(model.parameters()).device
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    out, stats = generate(model, idx, max_new_tokens, **kwargs)
    return tokenizer.decode(out[0].tolist()), stats


def stream_generate(model: GPT, tokenizer, prompt: str, max_new_tokens: int = 200, **kwargs) -> tuple[str, dict]:
    """边生成边打印（命令行演示用）。"""
    device = next(model.parameters()).device
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)

    def _cb(tok: torch.Tensor) -> None:
        print(tokenizer.decode([int(tok[0, 0])]), end="", flush=True)

    out, stats = generate(model, idx, max_new_tokens, callback=_cb, **kwargs)
    print()
    return tokenizer.decode(out[0].tolist()), stats


def demo_samples(model: GPT, tokenizer, prompts, max_new_tokens: int = 80,
                 samples_per_prompt: int = 2, **kwargs) -> str:
    """对一组提示词各生成若干条样例，返回可直接写进日志/报告的文本。"""
    base_seed = kwargs.pop("seed", 1000)      # 每条样例用不同随机种子，避免结果重复
    chunks = []
    for i, prompt in enumerate(prompts):
        chunks.append(f"【提示词】{prompt}")
        for j in range(samples_per_prompt):
            text, stats = generate_text(model, tokenizer, prompt, max_new_tokens,
                                        seed=base_seed + i * 10 + j, **kwargs)
            chunks.append(f"【生成 {j + 1}】{text}")
            chunks.append(f"          （{stats['new_tokens']} token，{stats['elapsed_s']:.2f}s，"
                          f"{stats['tokens_per_s']:.0f} tok/s）")
        chunks.append("")
    return "\n".join(chunks)
