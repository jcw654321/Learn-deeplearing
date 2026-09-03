# 累计平方梯度:St = St-1 + Gt*Gt(各个分量相乘)
# 学习率:学习率 = 学习率/(sqrt(St)+小常数)
# 梯度下降公式:W新 = W旧 - 调整后学习率*Gt
# 缺点:可能导致学习率过早过量降低，导致后期模型学习率太小，较难找到最优解

import torch
import torch.optim as optim

w = torch.tensor([1.0], requires_grad=True)
optimizer = optim.Adagrad([w], lr=0.01) #参2：学习率 参3：动量因子（即β默认为0）

for i in range(10):
    criterion = ((w ** 2) / 2.0)
    optimizer.zero_grad()
    criterion.sum().backward()
    optimizer.step()
    print(w)

