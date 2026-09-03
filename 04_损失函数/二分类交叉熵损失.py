#loss = -ylog(预测值) - (1-y)log(1-预测值)
import torch
import torch.nn as nn

y_true = torch.tensor([0,0,1,0],dtype=torch.float32)  # 每个样本一个标签
y_pred = torch.tensor([0.3,0.6,0.8,0.2],dtype=torch.float32)  # 每个样本一个正类概率 p

loss = nn.BCELoss()
print(loss(y_pred,y_true))

