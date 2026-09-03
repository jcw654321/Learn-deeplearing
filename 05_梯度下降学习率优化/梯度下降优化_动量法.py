# 解决的问题：
# 1.遇到平缓区域，权重更新慢
# 2.遇到梯度为0，参数停止更新
# 3.可能遇到局部最小值
# 公式：St = β*St-1 + (1-β)*Gt  β越大表示越依赖历史梯度，越不依赖当前梯度


import torch
import torch.optim as optim

w = torch.tensor([1.0], requires_grad=True)
optimizer = optim.SGD([w], lr=0.01, momentum=0.9) #参2：学习率 参3：动量因子（即β默认为0）

for i in range(10):
    criterion = ((w ** 2) / 2.0)
    optimizer.zero_grad()
    criterion.sum().backward()
    optimizer.step()
    print(w)

