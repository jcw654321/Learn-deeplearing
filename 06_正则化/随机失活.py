#作用:缓解模型过拟合
#方式:L1正则化:权重可以变为0相当于降维
#    L2正正则化:权重可以无限阶进0
#Dropout:随机失活，每批次样本训练时，随机让一部分神经元死亡，防止一些特征对结果影响较大（防止过拟合）

import torch
import torch.nn as nn
from torch.nn.functional import linear

t1 = torch.tensor([-1.0,2.0,3.0,-4.0,6.0],dtype=torch.float32)
linear = nn.Linear(in_features=5, out_features=6)
t2 = linear(t1).relu()
print(f"随机失活前{t2}")
dropout = nn.Dropout(p=0.5)

t3 = dropout(t2)   #未失活权重变为1/(1-p)
print(f"随机失活后{t3}")


