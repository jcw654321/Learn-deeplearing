#误差绝对值平均  类似于L1正则化，对异常值敏感，权重可降为0
#弊端 在0点不平滑，可能错过最小值

import torch
import torch.nn as nn

y_pred = torch.tensor([2.0,2.0,1.0])
y_true = torch.tensor([1.0,2.0,3.0])
loss = nn.L1Loss()
print(loss(y_pred,y_true))
