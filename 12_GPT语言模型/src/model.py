"""完整 GPT-2 架构（从零实现）。

组成：
    词嵌入 + 可学习位置编码  →  N × Transformer Block  →  最终 LayerNorm  →  LM Head
    其中每个 Block = LayerNorm → 因果多头自注意力 → 残差
                    + LayerNorm → 前馈网络(FFN/GELU) → 残差

与 GPT-2 保持一致的关键细节：
    * pre-LN 结构 + 最终 LayerNorm
    * Dropout 0.1
    * GELU(tanh 近似)
    * 参数初始化 N(0, 0.02)，残差分支输出层再除以 sqrt(2·n_layer)
    * 词嵌入与输出层权重共享（weight tying）
    * 所有 Linear 和 LayerNorm 都带偏置
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import KVCache, attention_flops, CausalSelfAttention
from .config import GPTConfig


# --------------------------------------------------------------------- 基础组件
class LayerNorm(nn.Module):
    """手写层归一化（等价于 nn.LayerNorm，这里自己写一遍便于理解公式）。"""

    def __init__(self, n_embd: int, eps: float = 1e-5, bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_embd))
        self.bias = nn.Parameter(torch.zeros(n_embd)) if bias else None
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        x = x * self.weight
        if self.bias is not None:
            x = x + self.bias
        return x


class GELU(nn.Module):
    """GELU 激活：tanh 近似（GPT-2 原文）或精确形式。"""

    def __init__(self, approximate: str = "tanh") -> None:
        super().__init__()
        self.approximate = approximate
        self._inner = nn.GELU(approximate=approximate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._inner(x)


class MLP(nn.Module):
    """前馈网络：d → 4d → d（GPT-2 用 GELU）。"""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.act = GELU(cfg.gelu)
        self.fc2 = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class Block(nn.Module):
    """一个 Transformer 块：pre-LN + 注意力 + FFN + 两条残差连接。"""

    def __init__(self, cfg: GPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.ln_1 = LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg, layer_idx)
        self.ln_2 = LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None,
                attn_impl: str | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), cache=cache, attn_impl=attn_impl)
        x = x + self.mlp(self.ln_2(x))
        return x


# -------------------------------------------------------------------- 位置编码
def sinusoidal_table(max_len: int, n_embd: int) -> torch.Tensor:
    """正弦位置编码（Vaswani et al., 2017），返回 (max_len, n_embd)。"""
    if n_embd % 2 != 0:
        raise ValueError("正弦位置编码要求 n_embd 为偶数")
    pe = torch.zeros(max_len, n_embd)
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, n_embd, 2, dtype=torch.float32) * (-math.log(10000.0) / n_embd))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


# ------------------------------------------------------------------------ GPT
class GPT(nn.Module):
    """GPT-2 语言模型。"""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        if cfg.pos_emb == "learned":
            self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        else:
            self.register_buffer("pos_table", sinusoidal_table(cfg.block_size, cfg.n_embd), persistent=False)
            self.pos_emb = None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layer))
        self.ln_f = LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        # 残差分支的输出层做特殊缩放初始化，让深层网络的激活值方差保持稳定
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc2.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=cfg.init_std / math.sqrt(2 * cfg.n_layer))
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight      # weight tying

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)

    # ------------------------------------------------------------------ 前向
    def position_embedding(self, past_len: int, T: int, device) -> torch.Tensor:
        """取出 [past_len, past_len+T) 这一段位置编码，支持增量解码。"""
        if past_len + T > self.cfg.block_size:
            raise ValueError(f"序列长度 {past_len + T} 超过 block_size={self.cfg.block_size}")
        if self.pos_emb is not None:
            idx = torch.arange(past_len, past_len + T, device=device)
            return self.pos_emb(idx).unsqueeze(0)
        return self.pos_table[past_len: past_len + T].unsqueeze(0).to(device)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                cache: KVCache | None = None, attn_impl: str | None = None,
                crop_last: bool = False):
        """idx: (B,T) 的整数 token。

        返回 (logits, loss)：
            logits 形状 (B,T,vocab_size)；若 crop_last=True 则只保留最后一个位置的输出
            （自回归生成时只需要最后一步的 logits，可以省掉大部分 lm_head 计算）
            loss 为交叉熵（targets 为 None 时返回 None）
        """
        B, T = idx.shape
        past_len = cache.length if cache is not None else 0

        x = self.tok_emb(idx) + self.position_embedding(past_len, T, idx.device)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x, cache=cache, attn_impl=attn_impl)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
        if crop_last:
            logits = logits[:, -1:, :]
        return logits, loss

    # ---------------------------------------------------------------- 可训练参数
    def configure_optimizers(self, weight_decay: float, lr: float, betas=(0.9, 0.95),
                             device_type: str = "cpu"):
        """把参数分成“需要权重衰减”和“不需要”两组（GPT-2 / nanoGPT 的做法）。

        只对维度 ≥ 2 的张量（Linear 权重、Embedding）做 weight decay，
        LayerNorm 的 weight/bias 和所有 bias 不做衰减。
        """
        decay, no_decay = [], []
        for _, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        fused = device_type == "cuda"
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=fused)

    # ------------------------------------------------------------------ 统计
    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and self.pos_emb is not None:
            n -= self.pos_emb.weight.numel()
        return n

    def flops_per_token(self, seq_len: int | None = None) -> float:
        """单 token 前向 FLOPs 粗略估计：2N（非嵌入参数）+ 注意力项。"""
        T = seq_len or self.cfg.block_size
        attn = 2 * 2 * self.cfg.n_layer * T * self.cfg.n_embd         # QK^T + AV
        mlp = 2 * 2 * 4 * self.cfg.n_layer * self.cfg.n_embd ** 2     # 两个 4d 的线性层
        proj = 2 * 4 * self.cfg.n_layer * self.cfg.n_embd ** 2        # QKV + 输出投影
        return attn + mlp + proj

    def attn_flops(self, batch: int, seq_len: int) -> float:
        return attention_flops(batch, self.cfg.n_head, seq_len, self.cfg.head_dim)

    def summary(self) -> str:
        return (
            f"GPT({self.cfg.summary()})\n"
            f"  参数量：{self.num_params() / 1e6:.2f}M（不含位置编码 {self.num_params(True) / 1e6:.2f}M）\n"
            f"  单 token 前向 FLOPs ≈ {self.flops_per_token() / 1e6:.2f}M @ T={self.cfg.block_size}"
        )

    # --------------------------------------------------------------- 存取
    def save(self, path: str | Path, extra: dict | None = None) -> None:
        payload = {
            "format": "gpt-from-scratch-v1",
            "model_config": self.cfg.to_dict(),
            "state_dict": self.state_dict(),
            "extra": extra or {},
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, map_location="cpu") -> tuple["GPT", dict]:
        payload = torch.load(path, map_location=map_location, weights_only=False)
        cfg = GPTConfig.from_dict(payload["model_config"])
        model = cls(cfg)
        model.load_state_dict(payload["state_dict"])
        return model, payload.get("extra", {})

    @property
    def n_layer(self) -> int:
        return self.cfg.n_layer
