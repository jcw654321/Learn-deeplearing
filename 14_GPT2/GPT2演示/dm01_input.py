import torch
import torch.nn as nn
import numpy as np
import math
import matplotlib.pyplot as plt


class Embedding(nn.Module):
    def __init__(self,vocab_size,d_model):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.embed = nn.Embedding(vocab_size,d_model)

    def forward(self,x):
        return self.embed(x)




class PositionalEncoding(nn.Module):
    """正弦位置编码（Vaswani et al., 2017）。

    公式（pos 为位置，i 为维度对下标）：
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    偶数维用 sin、奇数维用 cos；频率随维度递减，
    使每个位置拥有一组唯一编码，且可推广到训练时未见过的更长序列。
    """

    def __init__(self, dropout, d_model, max_len = 60):
        super(PositionalEncoding, self).__init__()
        self.max_len = max_len
        self.dropout = nn.Dropout(p = dropout)
        self.d_model = d_model
        # 1) 预分配编码表：行 = 位置，列 = 维度
        pe = torch.zeros(max_len, d_model)
        # 2) 位置序号 [0, max_len)，形状 (max_len, 1)，方便与频率向量广播相乘
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # 3) 各维度对的分母倒数 10000^(-2i/d_model)（i = 0, 1, ..., d_model/2 - 1）；
        #    用 exp(-log(10000) * 2i / d_model) 等价实现，数值更稳定
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # 4) 广播相乘得到 (max_len, d_model/2)：每个位置 × 每个频率的相位角
        position_value = position * div_term
        # 5) 偶数维填 sin、奇数维填 cos（0::2 / 1::2 按步长 2 交错写入）
        pe[:, 0::2] = torch.sin(position_value)
        pe[:, 1::2] = torch.cos(position_value)
        # 6) 增加 batch 维 -> (1, max_len, d_model)，便于与 (B, T, d_model) 的词嵌入广播相加
        pe = pe.unsqueeze(0)
        # 7) 注册为 buffer：随 .to(device) 迁移设备，但不参与梯度更新
        #    persistent=False: 不进 state_dict（正弦表是算出来的，换 max_len 也不会 size mismatch）
        self.register_buffer('pe', pe, persistent=False)

    def forward(self, x):
        assert x.size(1) <= self.max_len, f"序列长度 {x.size(1)} 超过 max_len={self.max_len}"
        # 词嵌入与位置编码做加性融合，再经过 dropout
        x = x + self.pe[:, :x.size(1), :]    # (1, T, d_model) → 广播到 (B, T, d_model)
        return self.dropout(x)


class LearnedPositionalEncoding(nn.Module):
    """可学习绝对位置编码（GPT-2 的 wpe）：把每个位置当成一个可训练的"词向量"去查表。"""

    def __init__(self, dropout, d_model, max_len=60):
        super().__init__()
        self.max_len = max_len
        self.d_model = d_model
        self.pos = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, past_len=0):
        T = x.size(1)
        assert past_len + T <= self.max_len, f"位置 {past_len + T} 超过 max_len={self.max_len}"
        idx = torch.arange(past_len, past_len + T, device=x.device)
        return self.dropout(x + self.pos(idx))   # (T, d) 广播到 (B, T, d)
