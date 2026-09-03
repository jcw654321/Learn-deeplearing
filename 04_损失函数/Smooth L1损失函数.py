#[-1,1] 0.5x^2     其他：|x|-0.5

import torch
import torch.nn as nn

y_pred = torch.tensor([0.8,1.0,2.0,1.0])
y_true = torch.tensor([0.3,1.0,2.0,3.0])
loss = nn.SmoothL1Loss()
print(loss(y_pred,y_true))
