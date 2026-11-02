"""模型与训练超参数配置。

本项目的核心约束：**不使用 transformers 等高层库**，只用 PyTorch 的
基础张量算子（matmul / softmax / embedding / linear）从零搭建 GPT。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path


@dataclass
class GPTConfig:
    """GPT 模型结构超参数（默认值对应本机 CPU 可训练的小模型）。"""

    vocab_size: int = 4000          # 词表大小，由字符级分词器决定
    block_size: int = 128           # 上下文窗口（最大序列长度）
    n_layer: int = 6                # Transformer 块层数
    n_head: int = 8                 # 注意力头数
    n_embd: int = 256               # 隐藏层维度 d_model
    n_kv_head: int | None = None    # KV 头数：None=标准 MHA，1=MQA，其他=GQA
    dropout: float = 0.1            # Dropout 概率（GPT-2 预训练为 0.1）
    bias: bool = True               # Linear / LayerNorm 是否带偏置（GPT-2 为 True）
    pos_emb: str = "learned"        # learned=可学习绝对位置编码(GPT-2) | sinusoidal=正弦编码
    attn_impl: str = "sdpa"         # naive | online | sdpa
    gelu: str = "tanh"              # tanh=GPT-2 原文近似 | exact=精确 GELU
    tie_weights: bool = True        # 词嵌入权重与输出层共享（GPT-2 做法）
    init_std: float = 0.02          # 参数初始化标准差

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd({self.n_embd}) 必须能被 n_head({self.n_head}) 整除")
        if self.n_kv_head is not None and self.n_head % self.n_kv_head != 0:
            raise ValueError(f"n_head({self.n_head}) 必须是 n_kv_head({self.n_kv_head}) 的整数倍")
        if self.pos_emb not in {"learned", "sinusoidal"}:
            raise ValueError("pos_emb 只能是 learned 或 sinusoidal")
        if self.attn_impl not in {"naive", "online", "sdpa"}:
            raise ValueError("attn_impl 只能是 naive / online / sdpa")

    # ---------------------------------------------------------------- 派生属性
    @property
    def head_dim(self) -> int:
        """单个注意力头的维度。"""
        return self.n_embd // self.n_head

    @property
    def kv_head_dim(self) -> int:
        """K / V 每个头的维度（GQA 下 K/V 头数可以比 Q 少）。"""
        return self.n_embd // (self.n_kv_head or self.n_head)

    @property
    def n_kv(self) -> int:
        """K / V 的头数（None 视为 n_head）。"""
        return self.n_kv_head or self.n_head

    @property
    def attn_scale(self) -> float:
        """缩放因子 1/sqrt(d_head)。"""
        return self.head_dim ** -0.5

    # ------------------------------------------------------------ 序列化 / 变换
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GPTConfig":
        known = set(cls.__dataclass_fields__)  # 忽略多余字段，兼容旧配置
        return cls(**{k: v for k, v in d.items() if k in known})

    def with_overrides(self, **kwargs) -> "GPTConfig":
        """返回覆盖了部分字段的新配置（不修改原对象）。"""
        return replace(self, **{k: v for k, v in kwargs.items() if v is not None})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "GPTConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def summary(self) -> str:
        if self.n_kv_head in (None, self.n_head):
            kv = "MHA"
        elif self.n_kv_head == 1:
            kv = "MQA"
        else:
            kv = f"GQA({self.n_kv_head})"
        return (
            f"{self.n_layer}层 / d_model={self.n_embd} / {self.n_head}头({self.head_dim}维) / {kv} / "
            f"block_size={self.block_size} / 位置编码={self.pos_emb} / 注意力={self.attn_impl}"
        )

    # ---------------------------------------------------------------- 预设配置
    @classmethod
    def small(cls) -> "GPTConfig":
        """本机（CPU）默认训练的小模型：约 6.8M 参数。"""
        return cls(n_layer=6, n_head=8, n_embd=256, block_size=128, dropout=0.1)

    @classmethod
    def tiny(cls) -> "GPTConfig":
        """跑通流程 / 单元自检用的小模型。"""
        return cls(n_layer=2, n_head=4, n_embd=128, block_size=64, dropout=0.0)

    @classmethod
    def gpt2_124m(cls, vocab_size: int = 50257) -> "GPTConfig":
        """完整 GPT-2 (124M) 的结构超参数，用于说明实现的可扩展性。

        这里只搭建与 GPT-2 完全一致的**结构**并统计参数量，
        不加载官方权重（本项目全程从零训练）。
        """
        return cls(
            vocab_size=vocab_size,
            block_size=1024,
            n_layer=12,
            n_head=12,
            n_embd=768,
            dropout=0.0,
            bias=True,
            pos_emb="learned",
        )


# --------------------------------------------------------------------- 训练配置
@dataclass
class TrainConfig:
    """训练循环超参数（预训练 / 微调共用）。"""

    out_name: str = "pretrain"      # 权重与日志的文件名前缀
    lr: float = 3e-3                # 最大学习率
    min_lr: float = 3e-4            # cosine 衰减的最终学习率
    warmup_iters: int = 100         # 预热步数
    max_iters: int = 1500           # 总训练步数
    batch_size: int = 32            # 批大小
    grad_accum: int = 1             # 梯度累积步数（等效批大小 = batch_size * grad_accum）
    weight_decay: float = 0.1       # 只作用于 Linear/Embedding 权重（GPT-2 做法）
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0          # 梯度裁剪阈值
    eval_interval: int = 50         # 每隔多少步评估一次
    eval_iters: int = 20            # 评估时采样多少个 batch
    log_interval: int = 10          # 每多少步打印一次日志
    seed: int = 1337
    device: str = "auto"            # auto | cpu | cuda
    num_threads: int = 0            # >0 时限制 PyTorch 线程数
    resume_from: str | None = None  # 从指定权重继续训练（微调时使用）

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    def with_overrides(self, **kwargs) -> "TrainConfig":
        return replace(self, **{k: v for k, v in kwargs.items() if v is not None})
