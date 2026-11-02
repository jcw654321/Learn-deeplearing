import copy

import torch
import torch.nn as nn
import numpy as np
import math
import matplotlib.pyplot as plt
import torch.nn.functional as F



def attention(query,key,value,mask = None,dropout = None):
    d_k = query.size(-1)
    scores = torch.matmul(query,key.transpose(-2,-1))/math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    p_attn = torch.softmax(scores,dim = -1)

    if dropout is not None:
        p_attn = dropout(p_attn)

    return torch.matmul(p_attn,value),p_attn


def clones(module, N):
    """产生 N 个结构相同的层"""
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class MultiHeadAttention(nn.Module):
    def __init__(self,embed_dim,head,dropout_p = 0.1):
        super().__init__()
        
        assert embed_dim % head == 0 #只有条件成立才会继续向下运行
        
        self.d_k = embed_dim // head
        self.head = head
        
        #定义4个线性层前3个负责:Q,K,V的投影(映射),最后一个用于输出(多头注意力机制)的结果
        self.linears = clones(nn.Linear(embed_dim,embed_dim), 4)
        
        self.dropout = nn.Dropout(p = dropout_p)
        self.attn = None

    def forward(self,query,key,value,mask = None):
        if mask is not None:
            mask = mask.unsqueeze(1)

        query,key,value = [
            l(x).view(x.size(0), -1, self.head, self.d_k).transpose(1, 2) #将x的shape由(batch_size,seq_len,embed_dim)改为(batch_size,seq_len,head,d_k)
            for l, x in zip(self.linears, (query, key, value)) #zip将多个容器中的元素打包成一个个元组，返回由这些元组组成的列表
        ]

        x,self.attn = attention(query,key,value,mask,self.dropout)

        attn_x = x.transpose(1,2).contiguous().view(x.size(0),-1,self.head*self.d_k)

        return self.linears[-1](attn_x)


class FeedForward(nn.Module):
    def __init__(self,d_model,d_ff,dropout_p = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model,d_ff)
        self.linear2 = nn.Linear(d_ff,d_model)
        self.dropout = nn.Dropout(p = dropout_p)

    def forward(self,x):
        x = self.linear1(x)
        x = self.dropout(F.relu(x))
        x = self.linear2(x)

        return x


class LayerNorm(nn.Module):
    def __init__(self,features,eps = 1e-6):
        super().__init__()
        self.a = nn.Parameter(torch.ones(features))
        self.b = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self,x):
        x_mean = x.mean(-1,keepdim = True)
        x_std = x.std(-1,keepdim = True)

        return self.a * (x - x_mean) / (x_std + self.eps) + self.b