import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)              # 保证 "./data/..." 这类相对路径可用
sys.path.insert(0, HERE)    # 保证能 import transformer 包

print("工作目录:", os.getcwd())
print("Python   :", sys.version.split()[0])
print("sys.path[0]:", sys.path[0])

import torch
from transformer import make_model

model = make_model(vocab_size=100, N=2, d_model=256, head=4, d_ff=1024, max_len=512)
print("参数量: %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6))

x = torch.randint(0, 100, (2, 16))
mask = torch.tril(torch.ones(16, 16)).unsqueeze(0)   # 因果掩码 (1, 16, 16)
print("输出形状:", tuple(model(x, x, mask, mask).shape))   # 应为 (2, 16, 100)