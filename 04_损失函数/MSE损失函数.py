#误差平方的平均
#优点：可以放大异常值  缺点：容易导致梯度爆炸
import torch
import torch.nn as nn

y_pred = torch.tensor([2.0,2.0,1.0])
y_true = torch.tensor([1.0,2.0,3.0])
loss = nn.MSELoss()
print(loss(y_pred,y_true))
