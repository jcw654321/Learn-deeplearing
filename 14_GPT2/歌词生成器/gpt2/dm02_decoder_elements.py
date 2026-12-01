from .dm01_input import *
import copy

import torch
import torch.nn as nn
import math
import torch.nn.functional as F


def attention(query, key, value, is_causal=False, dropout_p=0.0):
    """SDPA: 后端自动选 flash/mem-efficient/math。

    比手写 matmul->mask->softmax->matmul 快的原因:
      1. 不把 (B,H,T,T) 的 score 矩阵写回显存(flash 分块在 SRAM 里算完);
      2. softmax 与两次 matmul 融合成单 kernel, 小 head_dim 下省掉大量启动开销;
      3. is_causal=True 由 kernel 内部处理, 完全不需要构造掩码张量。
    """
    return F.scaled_dot_product_attention(
        query, key, value,
        attn_mask=None,
        dropout_p=dropout_p,
        is_causal=is_causal,
    )


def clones(module, N):
    """产生 N 个结构相同的层"""
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, head, dropout_p=0.1):
        super().__init__()

        assert embed_dim % head == 0  # 只有条件成立才会继续向下运行

        self.d_k = embed_dim // head
        self.head = head

        # 定义4个线性层前3个负责:Q,K,V的投影(映射),最后一个用于输出(多头注意力机制)的结果
        self.linears = clones(nn.Linear(embed_dim, embed_dim), 4)

        self.dropout = nn.Dropout(p=dropout_p)

    def forward(self, query, key, value, is_causal=False, past_kv=None):
        """is_causal: 预填充时填 True(不允许看未来); 增量解码单个 token 时填 False
           past_kv:   上一轮的 (k, v), 不为 None 时把历史拼到当前步前面
        """
        B, T = query.size(0), query.size(1)

        query, key, value = [
            l(x).view(x.size(0), -1, self.head, self.d_k).transpose(1, 2)
            # 将x的shape由(batch_size,seq_len,embed_dim)改为(batch_size,head,seq_len,d_k)
            for l, x in zip(self.linears, (query, key, value))  # zip将多个容器中的元素打包成一个个元组，返回由这些元组组成的列表
        ]

        # 增量解码: 历史 K/V 直接拼在当前步前面, 只给新 token 做投影
        #   past_kv=None      -> 预填充, 一次算完整段
        #   past_kv 不为 None -> 每步只算 1 个 token, key/value 长度 = 已缓存长度 + 1
        if past_kv is not None:
            key = torch.cat([past_kv[0], key], dim=2)
            value = torch.cat([past_kv[1], value], dim=2)
        present = (key, value)

        # SDPA 内部处理 dropout, 注意要传 p 而不是 Dropout 模块, 且 eval 时必须为 0
        x = attention(query, key, value, is_causal,
                      self.dropout.p if self.training else 0.0)

        # reshape 等价于 contiguous().view, 但少一次显式调用
        attn_x = x.transpose(1, 2).reshape(B, T, self.head * self.d_k)

        return self.linears[-1](self.dropout(attn_x)), present


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout_p=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout_p)

    def forward(self, x):
        x = self.linear1(x)
        x = F.gelu(x, approximate="tanh")
        x = self.linear2(x)

        return self.dropout(x)


class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-5):
        super().__init__()
        self.a = nn.Parameter(torch.ones(features))
        self.b = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        x_mean = x.mean(-1, keepdim=True)
        x_var = x.var(-1, keepdim=True, unbiased=False)
        return self.a * (x - x_mean) / torch.sqrt(x_var + self.eps) + self.b

def causal_mask(q_len, k_len, device=None):
    """因果(下三角)掩码, 形状 (1, q_len, k_len), 1=可见 0=屏蔽。

    q_len != k_len 用于解码器 cross-attention: query 是解码器长度, key 是编码器长度。
    效果: 位置 i 只能看到 key 中 j <= i 的部分, 保证不偷看未来。
    """
    return torch.tril(torch.ones(q_len, k_len, device=device)).unsqueeze(0)