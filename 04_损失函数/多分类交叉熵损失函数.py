#Loss = -E(y*log(S(f(x))))
#结果为正确类别概率取对数的负数的和 其越小说明判断正确概率越大

import torch
import torch.nn as nn

y_true = torch.tensor([[0,1,0],[1,0,0]],dtype=torch.float32) #等效于[1,0]
y_pred = torch.tensor([[0.2,0.7,0.1],[0.6,0.2,0.2]],dtype=torch.float32)

loss = nn.CrossEntropyLoss()
print(loss(y_pred,y_true))
